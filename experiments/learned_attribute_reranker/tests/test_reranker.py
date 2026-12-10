"""真实词表/检查点接口与固定种子合成特征测试，不评估图像准确率。"""

from __future__ import annotations

import importlib.util
import inspect
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.learned_attribute_reranker.losses import (
    compute_reranker_losses,
    pairwise_ranking_loss,
)
from experiments.learned_attribute_reranker.memberb_adapter import MemberBAttributeAdapter
from experiments.learned_attribute_reranker.model import AttributeTransitionReranker, OPERATION_NAMES
from experiments.learned_attribute_reranker.schema import AttributeSchema
from experiments.learned_attribute_reranker.data_interface import (
    ResumableCache,
    build_constraint_supervision,
    build_model_input_shard,
    load_imaterialist_bundle,
)
from experiments.learned_attribute_reranker.frozen_runtime import (
    FrozenContextI2W,
    FrozenMemberB12Heads,
    _freeze_eval,
    assert_frozen_eval,
)


SEED = 20261210
TEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_DIR.parents[2]
VOCABULARY_PATH = TEST_DIR / "fixtures" / "memberb_image_attribute_vocabulary.json"
VOCABULARY = json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))
SCHEMA = AttributeSchema.from_memberb_vocabulary(VOCABULARY)


def make_batch(batch: int = 2, candidates: int = 5, schema: AttributeSchema = SCHEMA):
    torch.manual_seed(SEED + batch + candidates)
    return {
        "text_features": torch.randn(batch, 768),
        "reference_attributes": torch.rand(batch, schema.num_classes),
        "candidate_attributes": torch.rand(batch, candidates, schema.num_classes),
        "original_scores": torch.randn(batch, candidates),
        "attribute_valid_mask": torch.ones(batch, schema.num_classes, dtype=torch.bool),
        "candidate_valid_mask": torch.ones(batch, candidates, dtype=torch.bool),
    }


def make_supervision(schema: AttributeSchema = SCHEMA, batch: int = 2, candidates: int = 5):
    return {
        "candidate_satisfied": torch.full((batch, candidates), -1.0),
        "candidate_supervision_mask": torch.zeros(batch, candidates, dtype=torch.bool),
        "candidate_valid_mask": torch.ones(batch, candidates, dtype=torch.bool),
        "operation_targets": torch.full((batch, schema.num_heads), -1, dtype=torch.long),
        "operation_mask": torch.zeros(batch, schema.num_heads, dtype=torch.bool),
        "value_targets": torch.full((batch, schema.num_classes), -1.0),
        "value_mask": torch.zeros(batch, schema.num_classes, dtype=torch.bool),
        "attribute_satisfaction_targets": torch.full(
            (batch, candidates, schema.num_heads), -1.0
        ),
        "attribute_satisfaction_mask": torch.zeros(
            batch, candidates, schema.num_heads, dtype=torch.bool
        ),
    }


def dimension_index(schema: AttributeSchema, name: str) -> int:
    return schema.dimensions.index(name)


def class_index(schema: AttributeSchema, attribute_id: str) -> int:
    return schema.attribute_ids.index(attribute_id)


def configure_operation(
    model: AttributeTransitionReranker,
    dimension: str,
    operation: str,
    target_ids: tuple[str, ...] = (),
) -> None:
    """固定解析器 logits，构造可读的逻辑案例；不改变真实类别布局。"""
    with torch.no_grad():
        model.text_parser.operation_head.weight.zero_()
        model.text_parser.operation_head.bias.view(SCHEMA.num_heads, len(OPERATION_NAMES)).fill_(-20.0)
        model.text_parser.operation_head.bias.view(SCHEMA.num_heads, len(OPERATION_NAMES))[:, 4] = 20.0
        head = dimension_index(model.schema, dimension)
        operation_index = OPERATION_NAMES.index(operation)
        logits = model.text_parser.operation_head.bias.view(
            model.schema.num_heads, len(OPERATION_NAMES)
        )
        logits[head, operation_index] = 2.0
        logits[head, 4] = 0.0
        model.text_parser.value_head.weight.zero_()
        model.text_parser.value_head.bias.fill_(-20.0)
        for attribute_id in target_ids:
            model.text_parser.value_head.bias[class_index(model.schema, attribute_id)] = 2.0


def memberb_blob(relative_path: str) -> bytes:
    result = subprocess.run(
        ["git", "show", f"origin/memberb:{relative_path}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    return result.stdout


def load_actual_memberb_predictor(experiment: str, checkpoint_bytes: bytes, temp_dir: Path):
    inference_dir = temp_dir / "inference"
    inference_dir.mkdir(parents=True, exist_ok=True)
    (inference_dir / "inference_12_heads.py").write_bytes(
        memberb_blob("classification head/inference/inference_12_heads.py")
    )
    (inference_dir / "model_12_heads.py").write_bytes(
        memberb_blob("classification head/inference/model_12_heads.py")
    )
    checkpoint_path = temp_dir / f"attribute_heads_{experiment}.pt"
    checkpoint_path.write_bytes(checkpoint_bytes)
    sys.path.insert(0, str(inference_dir))
    module_name = f"memberb_test_inference_{experiment}"
    spec = importlib.util.spec_from_file_location(
        module_name, inference_dir / "inference_12_heads.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 memberb 官方推理接口")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.Predictor(checkpoint_path), module_name, inference_dir


class AttributeTransitionRerankerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(SEED)

    def test_schema_preserves_vocabulary_order_and_258_class_layout(self):
        self.assertEqual(SCHEMA.num_heads, 12)
        self.assertEqual(SCHEMA.num_classes, 258)
        self.assertEqual(SCHEMA.dimensions[0], "category")
        self.assertEqual(SCHEMA.attribute_ids[0], "category::Athletic Pants")
        self.assertEqual(SCHEMA.head_indices[0], tuple(range(0, 106)))
        # 头输出顺序和扁平词表顺序不同，适配器必须保留真实索引映射。
        self.assertEqual(SCHEMA.dimensions[2], "sleeve_length")
        self.assertEqual(SCHEMA.head_indices[2], tuple(range(232, 238)))
        self.assertEqual(SCHEMA.head_indices[9], tuple(range(135, 154)))
        self.assertEqual(SCHEMA.head_indices[-1], tuple(range(157, 161)))

    def test_real_memberb_a_b_checkpoints_and_inference_order_are_compatible(self):
        try:
            vocab_copy = json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))
            checkpoint_blobs = {
                tag: memberb_blob(f"classification head/checkpoints/attribute_heads_{tag}.pt")
                for tag in ("A", "B")
            }
        except (subprocess.CalledProcessError, FileNotFoundError):
            self.skipTest("本地未获取 origin/memberb 分支；接口快照仍保留真实词表")

        torch.manual_seed(SEED)
        features = torch.randn(4, 768)
        for tag, expected_trained in (("A", 206), ("B", 256)):
            checkpoint = torch.load(
                io.BytesIO(checkpoint_blobs[tag]), map_location="cpu", weights_only=True
            )
            adapter = MemberBAttributeAdapter.from_checkpoint(vocab_copy, checkpoint, tag)
            self.assertEqual(adapter.schema.num_classes, 258)
            self.assertEqual(adapter.schema.num_heads, 12)
            self.assertEqual(int(adapter.trained_class_mask.sum()), expected_trained)
            with tempfile.TemporaryDirectory(prefix="memberb-interface-") as directory:
                predictor, module_name, import_path = load_actual_memberb_predictor(
                    tag, checkpoint_blobs[tag], Path(directory)
                )
                try:
                    _freeze_eval(predictor.model)
                    memberb_runtime = FrozenMemberB12Heads(
                        predictor,
                        MemberBAttributeAdapter.from_predictor(vocab_copy, predictor),
                        torch.device("cpu"),
                        sys.modules[module_name],
                    )
                    before = {
                        key: value.detach().clone()
                        for key, value in predictor.model.state_dict().items()
                    }
                    raw = predictor.predict_from_features(features)
                    flat = adapter.flatten_prediction(raw)
                    from_predictor = MemberBAttributeAdapter.from_predictor(vocab_copy, predictor)
                    self.assertEqual(from_predictor.experiment, tag)
                    self.assertEqual(flat["scores"].shape, (4, 258))
                    self.assertEqual(flat["attribute_valid_mask"].shape, (4, 258))
                    self.assertEqual(int(flat["trained_class_mask"].sum()), expected_trained)
                    self.assertFalse(bool(flat["scores_are_calibrated_probabilities"]))
                    self.assertTrue(torch.isfinite(flat["scores"]).all())
                    runtime_scores = memberb_runtime.predict(features)
                    self.assertEqual(runtime_scores["scores"].shape, (4, 258))
                    memberb_runtime.assert_frozen()
                    self.assertTrue(
                        all(
                            torch.equal(value, predictor.model.state_dict()[key])
                            for key, value in before.items()
                        )
                    )
                    self.assertTrue(
                        all(parameter.grad is None for parameter in predictor.model.parameters())
                    )
                    for head in adapter.schema.heads:
                        self.assertTrue(
                            torch.equal(
                                flat["scores"][:, list(head.indices)],
                                torch.as_tensor(raw[head.name]["scores"]),
                            ),
                            head.name,
                        )
                    if tag == "B":
                        reranker = AttributeTransitionReranker(
                            adapter.schema, hidden_dim=64, dropout=0.0
                        ).train()
                        configure_operation(reranker, "color", "add", ("color::Red",))
                        train_inputs = make_batch(1, 3, adapter.schema)
                        train_inputs["attribute_valid_mask"] = adapter.trained_class_mask.unsqueeze(0)
                        rerank_outputs = reranker(**train_inputs)
                        self.assertEqual(rerank_outputs["value_logits"].shape, (1, 258))
                        rerank_outputs["scores"].sum().backward()
                        self.assertIsNotNone(reranker.text_parser.value_head.weight.grad)
                        self.assertGreater(reranker.num_trainable_parameters, 0)
                finally:
                    sys.path.remove(str(import_path))
                    sys.modules.pop(module_name, None)

    def test_variable_batch_and_candidate_shapes_are_finite(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).eval()
        for batch, candidates in ((1, 1), (2, 7), (3, 13)):
            outputs = model(**make_batch(batch, candidates))
            self.assertEqual(outputs["scores"].shape, (batch, candidates))
            self.assertEqual(outputs["delta_scores"].shape, (batch, candidates))
            self.assertEqual(outputs["operation_logits"].shape, (batch, 12, 5))
            self.assertEqual(outputs["value_logits"].shape, (batch, 258))
            self.assertTrue(all(torch.isfinite(value).all() for value in outputs.values()))
            self.assertTrue((outputs["delta_scores"].abs() <= 1).all())
        self.assertLess(model.num_trainable_parameters, 200_000)

    def test_alpha_zero_restores_original_scores_exactly(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).eval()
        inputs = make_batch(2, 4)
        outputs = model(**inputs, alpha=0.0)
        self.assertTrue(torch.equal(outputs["scores"], inputs["original_scores"]))

    def test_unspecified_disabled_and_masked_attributes_do_not_correct(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).eval()
        with torch.no_grad():
            model.text_parser.operation_head.weight.zero_()
            model.text_parser.operation_head.bias.view(12, 5)[:, :4] = -20.0
            model.text_parser.operation_head.bias.view(12, 5)[:, 4] = 20.0
        inputs = make_batch(2, 3)
        outputs = model(**inputs)
        self.assertTrue(torch.equal(outputs["delta_scores"], torch.zeros_like(inputs["original_scores"])))
        inputs["attribute_valid_mask"].zero_()
        masked = model(**inputs)
        self.assertTrue(torch.equal(masked["delta_scores"], torch.zeros_like(inputs["original_scores"])))

        subset = AttributeTransitionReranker(
            SCHEMA, dropout=0.0, enabled_heads=["color"]
        ).eval()
        with torch.no_grad():
            subset.text_parser.operation_head.weight.zero_()
            subset.text_parser.operation_head.bias.view(12, 5)[:, :4] = -20.0
            subset.text_parser.operation_head.bias.view(12, 5)[:, 4] = 20.0
        result = subset(**make_batch(1, 2))
        self.assertEqual(result["head_valid_mask"].sum().item(), 0)

    def test_unknown_labels_and_all_masked_supervision_have_zero_finite_loss(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).train()
        outputs = model(**make_batch(2, 3))
        supervision = make_supervision(SCHEMA, 2, 3)
        supervision["candidate_satisfied"].fill_(float("nan"))
        supervision["candidate_supervision_mask"].fill_(True)
        supervision["operation_targets"].fill_(-1)
        supervision["operation_mask"].fill_(True)
        supervision["value_targets"].fill_(float("nan"))
        supervision["value_mask"].fill_(True)
        supervision["attribute_satisfaction_targets"].fill_(float("nan"))
        supervision["attribute_satisfaction_mask"].fill_(True)
        losses = compute_reranker_losses(outputs, supervision, SCHEMA)
        for name in ("loss", "rank_loss", "text_loss", "attribute_loss"):
            self.assertTrue(torch.isfinite(losses[name]))
            self.assertEqual(losses[name].item(), 0.0)
        losses["loss"].backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_known_labels_produce_each_configured_loss(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).train()
        configure_operation(model, "color", "add", ("color::Red",))
        outputs = model(**make_batch(1, 2))
        supervision = make_supervision(SCHEMA, 1, 2)
        color_head = dimension_index(SCHEMA, "color")
        red = class_index(SCHEMA, "color::Red")
        supervision["candidate_satisfied"][0] = torch.tensor([1.0, 0.0])
        supervision["candidate_supervision_mask"][0] = True
        supervision["operation_targets"][0, color_head] = OPERATION_NAMES.index("add")
        supervision["operation_mask"][0, color_head] = True
        supervision["value_targets"][0, red] = 1.0
        supervision["value_mask"][0, red] = True
        supervision["attribute_satisfaction_targets"][0, :, color_head] = torch.tensor([1.0, 0.0])
        supervision["attribute_satisfaction_mask"][0, :, color_head] = True
        losses = compute_reranker_losses(outputs, supervision, SCHEMA)
        self.assertEqual(losses["rank_pair_count"].item(), 1)
        self.assertGreater(losses["operation_loss"].item(), 0.0)
        self.assertGreater(losses["value_loss"].item(), 0.0)
        self.assertGreater(losses["attribute_loss"].item(), 0.0)

    def test_pairwise_loss_backpropagates_into_both_new_modules(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).train()
        configure_operation(model, "color", "add", ("color::Red",))
        outputs = model(**make_batch(1, 3))
        labels = torch.tensor([[1.0, 0.0, 0.0]])
        rank_loss, count = pairwise_ranking_loss(
            outputs["scores"], labels, torch.ones_like(labels, dtype=torch.bool), margin=0.3
        )
        self.assertEqual(count.item(), 2)
        rank_loss.backward()
        for grad in (
            model.text_parser.operation_head.weight.grad,
            model.text_parser.value_head.weight.grad,
            model.operation_scales.grad,
        ):
            self.assertIsNotNone(grad)
            self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_optimization_ranks_explicitly_satisfied_candidate_higher(self):
        model = AttributeTransitionReranker(SCHEMA, alpha=1.0, dropout=0.0).train()
        configure_operation(model, "color", "add", ("color::Red",))
        batch = make_batch(1, 2)
        red = class_index(SCHEMA, "color::Red")
        blue = class_index(SCHEMA, "color::Blue")
        batch["reference_attributes"].zero_()
        batch["candidate_attributes"].zero_()
        batch["candidate_attributes"][0, 0, red] = 0.95
        batch["candidate_attributes"][0, 1, red] = 0.05
        batch["candidate_attributes"][0, :, blue] = 0.8
        batch["original_scores"].zero_()
        labels = torch.tensor([[1.0, 0.0]])
        mask = torch.ones_like(labels, dtype=torch.bool)
        optimizer = torch.optim.SGD([model.operation_scales], lr=0.02)
        for _ in range(10):
            optimizer.zero_grad(set_to_none=True)
            outputs = model(**batch)
            loss, _ = pairwise_ranking_loss(outputs["scores"], labels, mask, margin=0.2)
            loss.backward()
            optimizer.step()
        model.eval()
        outputs = model(**batch)
        self.assertGreater(outputs["scores"][0, 0].item(), outputs["scores"][0, 1].item())

    def test_forward_api_does_not_accept_training_labels(self):
        signature = inspect.signature(AttributeTransitionReranker.forward)
        self.assertNotIn("labels", signature.parameters)
        self.assertNotIn("supervision", signature.parameters)
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0)
        with self.assertRaises(TypeError):
            model(**make_batch(1, 1), labels=torch.zeros(1, 1))

    def test_add_red_is_not_penalized_by_coexisting_blue(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).eval()
        configure_operation(model, "color", "add", ("color::Red",))
        batch = make_batch(1, 2)
        red, blue = class_index(SCHEMA, "color::Red"), class_index(SCHEMA, "color::Blue")
        batch["reference_attributes"].zero_()
        batch["candidate_attributes"].zero_()
        batch["candidate_attributes"][0, :, red] = 0.9
        batch["candidate_attributes"][0, 0, blue] = 0.05
        batch["candidate_attributes"][0, 1, blue] = 0.95
        batch["original_scores"].zero_()
        outputs = model(**batch)
        self.assertAlmostEqual(outputs["delta_scores"][0, 0].item(), outputs["delta_scores"][0, 1].item(), places=7)

    def test_remove_stripes_scores_disappearance_above_retention(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).eval()
        configure_operation(model, "pattern", "remove", ("pattern::Stripes",))
        batch = make_batch(1, 2)
        stripes = class_index(SCHEMA, "pattern::Stripes")
        batch["reference_attributes"].zero_()
        batch["reference_attributes"][0, stripes] = 0.9
        batch["candidate_attributes"].zero_()
        batch["candidate_attributes"][0, 0, stripes] = 0.9
        batch["candidate_attributes"][0, 1, stripes] = 0.1
        batch["original_scores"].zero_()
        outputs = model(**batch)
        self.assertGreater(outputs["delta_scores"][0, 1].item(), outputs["delta_scores"][0, 0].item())

    def test_keep_works_without_explicit_target_value(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).eval()
        configure_operation(model, "sleeve_length", "keep")
        batch = make_batch(1, 2)
        long_sleeved = class_index(SCHEMA, "sleeve_length::Long Sleeved")
        batch["reference_attributes"].zero_()
        batch["reference_attributes"][0, long_sleeved] = 0.8
        batch["candidate_attributes"].zero_()
        batch["candidate_attributes"][0, 0, long_sleeved] = 0.8
        batch["candidate_attributes"][0, 1, long_sleeved] = 0.1
        batch["original_scores"].zero_()
        outputs = model(**batch)
        self.assertLess(outputs["value_probs"].max().item(), 1e-7)
        self.assertGreater(outputs["delta_scores"][0, 0].item(), outputs["delta_scores"][0, 1].item())

    def test_untrained_target_is_not_mapped_to_another_class(self):
        try:
            checkpoint = torch.load(
                io.BytesIO(memberb_blob("classification head/checkpoints/attribute_heads_B.pt")),
                map_location="cpu",
                weights_only=True,
            )
        except subprocess.CalledProcessError:
            self.skipTest("本地未获取 origin/memberb 检查点")
        adapter = MemberBAttributeAdapter.from_checkpoint(VOCABULARY, checkpoint, "B")
        model = AttributeTransitionReranker(adapter.schema, dropout=0.0).eval()
        configure_operation(model, "category", "add", ("category::Maternity",))
        batch = make_batch(1, 2, adapter.schema)
        batch["attribute_valid_mask"] = adapter.trained_class_mask.unsqueeze(0)
        outputs = model(**batch)
        maternity = class_index(adapter.schema, "category::Maternity")
        self.assertFalse(outputs["effective_attribute_mask"][0, maternity].item())
        self.assertTrue(torch.equal(outputs["delta_scores"], torch.zeros_like(outputs["delta_scores"])))

    def test_extra_unspecified_heads_do_not_dilute_active_constraint(self):
        focused = AttributeTransitionReranker(SCHEMA, dropout=0.0, enabled_heads=["color"]).eval()
        complete = AttributeTransitionReranker(SCHEMA, dropout=0.0).eval()
        configure_operation(focused, "color", "add", ("color::Red",))
        shared_state = {
            key: value for key, value in focused.state_dict().items() if key != "enabled_head_mask"
        }
        complete.load_state_dict(shared_state, strict=False)
        batch = make_batch(1, 2)
        red = class_index(SCHEMA, "color::Red")
        batch["reference_attributes"].zero_()
        batch["candidate_attributes"].zero_()
        batch["candidate_attributes"][0, 0, red] = 0.8
        batch["candidate_attributes"][0, 1, red] = 0.1
        batch["original_scores"].zero_()
        focused_outputs, complete_outputs = focused(**batch), complete(**batch)
        self.assertTrue(torch.allclose(focused_outputs["delta_scores"], complete_outputs["delta_scores"]))
        focused.train()
        complete.train()
        focused_train, complete_train = focused(**batch), complete(**batch)
        self.assertTrue(
            torch.allclose(
                focused_train["delta_scores"], complete_train["delta_scores"], atol=1e-7
            )
        )

    def test_candidate_pair_mask_limits_comparable_positive_negative_pairs(self):
        scores = torch.tensor([[0.8, 0.2, 0.5]])
        labels = torch.tensor([[1.0, 0.0, 1.0]])
        known = torch.ones_like(labels, dtype=torch.bool)
        pairs = torch.zeros(1, 3, 3, dtype=torch.bool)
        pairs[0, 0, 1] = True
        loss, count = pairwise_ranking_loss(scores, labels, known, candidate_pair_mask=pairs)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(count.item(), 1)

    def test_loss_function_does_not_mutate_supervision_inputs(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).train()
        outputs = model(**make_batch(2, 3))
        supervision = make_supervision(SCHEMA, 2, 3)
        supervision["candidate_satisfied"][0] = torch.tensor([1.0, 0.0, float("nan")])
        supervision["candidate_supervision_mask"].fill_(True)
        supervision["candidate_pair_mask"] = torch.ones(2, 3, 3, dtype=torch.bool)
        supervision["operation_targets"][0, 0] = 0
        supervision["operation_mask"].fill_(True)
        supervision["value_targets"][0, 0] = float("nan")
        supervision["value_mask"].fill_(True)
        supervision["attribute_satisfaction_targets"].fill_(float("nan"))
        supervision["attribute_satisfaction_mask"].fill_(True)
        before = {key: value.clone() for key, value in supervision.items()}
        losses = compute_reranker_losses(outputs, supervision, SCHEMA)
        self.assertTrue(torch.isfinite(losses["loss"]))
        for key, original in before.items():
            if original.is_floating_point():
                unchanged = torch.allclose(supervision[key], original, equal_nan=True)
            else:
                unchanged = torch.equal(supervision[key], original)
            self.assertTrue(unchanged, key)

    def test_real_schema_forward_backward_and_parameter_count(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).train()
        configure_operation(model, "color", "add", ("color::Red",))
        inputs = make_batch(2, 4)
        outputs = model(**inputs)
        self.assertEqual(outputs["value_logits"].shape, (2, 258))
        self.assertGreater(model.num_trainable_parameters, 0)
        self.assertLess(model.num_trainable_parameters, 200_000)
        outputs["scores"].sum().backward()
        self.assertIsNotNone(model.text_parser.value_head.weight.grad)
        self.assertIsNotNone(model.operation_scales.grad)

    def test_default_initialization_pairwise_loss_reaches_both_parser_heads(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).train()
        inputs = make_batch(1, 3)
        outputs = model(**inputs)
        labels = torch.tensor([[1.0, 0.0, 0.0]])
        loss, _ = pairwise_ranking_loss(
            outputs["scores"], labels, torch.ones_like(labels, dtype=torch.bool)
        )
        loss.backward()
        for gradient in (
            model.text_parser.operation_head.weight.grad,
            model.text_parser.value_head.weight.grad,
        ):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_training_soft_gate_and_inference_confidence_gate_differ(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0)
        with torch.no_grad():
            logits = model.text_parser.operation_head.bias.view(12, 5)
            logits.zero_()
            logits[:, 4] = 2.0
        inputs = make_batch(1, 3)
        model.train()
        train_outputs = model(**inputs)
        train_outputs["scores"].sum().backward()
        self.assertGreater(train_outputs["delta_scores"].abs().max().item(), 0.0)
        self.assertIsNotNone(model.text_parser.operation_head.bias.grad)
        self.assertGreater(model.text_parser.operation_head.bias.grad.abs().sum().item(), 0.0)
        model.eval()
        eval_outputs = model(**inputs)
        self.assertTrue(torch.equal(eval_outputs["delta_scores"], torch.zeros_like(eval_outputs["delta_scores"])))

    def test_modify_rewards_direction_toward_target_not_absolute_change(self):
        model = AttributeTransitionReranker(SCHEMA, dropout=0.0).eval()
        configure_operation(model, "sleeve_length", "modify", ("sleeve_length::Long Sleeved",))
        batch = make_batch(1, 2)
        target = class_index(SCHEMA, "sleeve_length::Long Sleeved")
        batch["reference_attributes"].zero_()
        batch["reference_attributes"][0, target] = 0.9
        batch["candidate_attributes"].zero_()
        batch["candidate_attributes"][0, 0, target] = 0.1
        batch["candidate_attributes"][0, 1, target] = 0.9
        batch["original_scores"].zero_()
        outputs = model(**batch)
        self.assertGreater(outputs["delta_scores"][0, 1], outputs["delta_scores"][0, 0])

    def test_context_runtime_uses_official_compose_methods_and_freezes_weights(self):
        class FakeContext(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = torch.nn.Linear(3, 768, bias=False)
                self.calls = []
                self.embed_dim = 768

            def encode_image(self, images):
                return self.projection(images)

            def encode_text(self, tokens):
                self.calls.append("encode_text")
                return torch.ones(tokens.shape[0], 768)

            def encode_image_tokens(self, images):
                self.calls.append("encode_image_tokens")
                return torch.ones(images.shape[0], 3)

            def encode_text_img_retrieval(self, tokens, pseudo, split_ind, repeat):
                self.calls.append(("encode_text_img_retrieval", split_ind, repeat))
                return torch.full((tokens.shape[0], 768), 2.0)

        class FakeMapper(torch.nn.Module):
            def forward(self, text, image_tokens):
                self.seen = (text.shape, image_tokens.shape)
                return torch.ones(text.shape[0], 3)

        def fake_tokenize(texts):
            return torch.tensor([[10, 99, 11, 12] for _ in texts])

        model = FakeContext()
        mapper = FakeMapper()
        _freeze_eval(model)
        _freeze_eval(mapper)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        runtime = FrozenContextI2W(model, mapper, None, fake_tokenize, torch.device("cpu"))
        result = runtime.compose_queries(torch.ones(2, 3), ["a", "b"], ["c", "d"])
        self.assertEqual(result["text_features"].shape, (2, 768))
        self.assertEqual(result["composed_features"].shape, (2, 768))
        self.assertIn("encode_text", model.calls)
        self.assertIn("encode_image_tokens", model.calls)
        self.assertIn(("encode_text_img_retrieval", 99, False), model.calls)
        self.assertEqual(mapper.seen[0], (2, 768))
        gallery = runtime.encode_gallery(torch.ones(3, 3))
        self.assertEqual(gallery.shape, (3, 768))
        runtime.assert_frozen_eval()
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertTrue(all(torch.equal(value, model.state_dict()[key]) for key, value in before.items()))
        token_result = runtime.compose_queries(
            None,
            ["single caption one", "single caption two"],
            ["", ""],
            reference_image_tokens=torch.ones(2, 5, 3),
        )
        self.assertEqual(token_result["composed_features"].shape, (2, 768))
        self.assertEqual(model.calls.count("encode_image_tokens"), 1)
        values, indices = runtime.topk(result["composed_features"], gallery, 2)
        self.assertEqual(values.shape, (2, 2))
        self.assertEqual(indices.shape, (2, 2))

    def test_context_loader_uses_configured_cir_and_epoch30_weights(self):
        class TinyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.embed_dim = 768

        with tempfile.TemporaryDirectory(prefix="context-runtime-load-") as directory:
            root = Path(directory)
            checkpoint = root / "epoch_30.pt"
            clip_weights = root / "cir_clip.pt"
            checkpoint.write_bytes(b"checkpoint")
            clip_weights.write_bytes(b"clip")
            model, mapper = TinyModule(), TinyModule()
            captured = {}

            def clip_load(name, device, jit):
                captured["clip"] = (name, device, jit)
                return model, None, lambda image: image

            def official_load_model(args):
                # 官方 load_model 先用 args.model 建立 CLIP，再加载 resume epoch 检查点。
                module.load(args.model, jit=False)
                captured["resume"] = args.resume
                return model, mapper, lambda image: image

            module = SimpleNamespace(load=clip_load, load_model=official_load_model)
            with patch(
                "experiments.learned_attribute_reranker.frozen_runtime._official_context_module",
                return_value=module,
            ):
                runtime = FrozenContextI2W.load(
                    root,
                    checkpoint,
                    clip_model_path=clip_weights,
                    device="cpu",
                )
            self.assertEqual(captured["clip"], (str(clip_weights), "cpu", False))
            self.assertEqual(captured["resume"], str(checkpoint.resolve()))
            runtime.assert_frozen_eval()

    def test_imaterialist_mapping_excludes_shard_in_pairs_and_keeps_unknown_unknown(self):
        with tempfile.TemporaryDirectory(prefix="imaterialist-interface-") as directory:
            root = Path(directory)
            np.save(root / "features.npy", np.arange(1536, dtype=np.float32).reshape(2, 768))
            (root / "manifest.csv").write_text(
                "idx,item_ID,feature_row,shard_id,image_path\n"
                "17,item-a,1,00011,a.jpg\n"
                "18,item-b,0,00012,b.jpg\n",
                encoding="utf-8",
            )
            np.savez(
                root / "labels.npz",
                item_ID=np.array(["item-a", "item-b"]),
                targets=np.zeros((2, 258), dtype=np.float32),
                known_mask=np.zeros((2, 258), dtype=bool),
                attribute_ids=np.array(SCHEMA.attribute_ids),
            )
            (root / "split.json").write_text('{"train":["item-a"]}', encoding="utf-8")
            config = {
                "data": {
                    "row_manifest": str(root / "manifest.csv"),
                    "features": str(root / "features.npy"),
                    "labels": str(root / "labels.npz"),
                    "original_split": str(root / "split.json"),
                    "excluded_shard_ids": ["00012"],
                    "expected_effective_rows": 1,
                }
            }
            bundle = load_imaterialist_bundle(config, SCHEMA)
            self.assertEqual(bundle.item_ids, ("item-a",))
            self.assertEqual(bundle.excluded_item_ids, ("item-b",))
            self.assertEqual(bundle.excluded_row_manifest[0]["idx"], "18")
            self.assertEqual(bundle.excluded_row_manifest[0]["feature_row"], "0")
            self.assertEqual(bundle.row_manifest[0]["idx"], "17")
            self.assertEqual(bundle.row_manifest[0]["feature_row"], "1")
            self.assertEqual(bundle.row_manifest[0]["cache_row"], "0")
            self.assertTrue(torch.equal(bundle.features[0], torch.from_numpy(np.load(root / "features.npy")[1])))
            self.assertFalse(bundle.label_known_mask.any())
            self.assertEqual(bundle.original_split["train"], ["item-a"])
            config["data"]["labels"] = str(root / "not-loaded-yet.npz")
            features_only = load_imaterialist_bundle(config, SCHEMA, include_labels=False)
            self.assertIsNone(features_only.labels)
            self.assertIsNone(features_only.label_known_mask)
            config["data"]["original_split"] = str(root / "missing.json")
            with self.assertRaises(FileNotFoundError):
                load_imaterialist_bundle(config, SCHEMA)

    def test_cache_shards_resume_only_with_matching_metadata(self):
        with tempfile.TemporaryDirectory(prefix="reranker-cache-") as directory:
            cache = ResumableCache(directory, {"schema": "v1", "rows": 3})
            path = cache.save("gallery", 0, {"rows": torch.arange(3)})
            self.assertTrue(cache.is_complete("gallery", 0))
            resumed = ResumableCache(directory, {"schema": "v1", "rows": 3}, reuse=True)
            self.assertTrue(resumed.is_complete("gallery", 0))
            self.assertTrue(torch.equal(torch.load(path, weights_only=True)["rows"], torch.arange(3)))
            with self.assertRaises(ValueError):
                ResumableCache(directory, {"schema": "v2", "rows": 3}, reuse=True)

    def test_unknown_candidate_attributes_remain_unlabeled_not_negative(self):
        stripe = class_index(SCHEMA, "pattern::Stripes")
        labels = {"ref": torch.zeros(258), "cand": torch.zeros(258)}
        known = {"ref": torch.zeros(258, dtype=torch.bool), "cand": torch.zeros(258, dtype=torch.bool)}
        labels["ref"][stripe] = 1.0
        known["ref"][stripe] = True
        rows = [{
            "query_id": "q",
            "reference_item_ID": "ref",
            "dimension": "pattern",
            "operation": "remove",
            "target_attribute_ids": '["pattern::Stripes"]',
            "keep_attribute_ids": "",
        }]
        supervision = build_constraint_supervision(rows, ["q"], [["cand"]], labels, known, SCHEMA)
        self.assertFalse(supervision["candidate_supervision_mask"].any())
        self.assertFalse(supervision["attribute_satisfaction_mask"].any())
        self.assertTrue(supervision["operation_mask"].any())

    def test_keep_supervision_can_use_state_consistency_without_target_values(self):
        head_index = dimension_index(SCHEMA, "sleeve_length")
        indices = list(SCHEMA.head_indices[head_index])
        labels = {"ref": torch.zeros(258), "cand": torch.zeros(258)}
        known = {
            item_id: torch.zeros(258, dtype=torch.bool)
            for item_id in labels
        }
        for item_id in labels:
            known[item_id][indices] = True
        rows = [{
            "query_id": "keep-q",
            "reference_item_ID": "ref",
            "dimension": "sleeve_length",
            "operation": "keep",
            "target_attribute_ids": "",
            "keep_attribute_ids": "",
        }]
        supervision = build_constraint_supervision(
            rows, ["keep-q"], [["cand"]], labels, known, SCHEMA
        )
        self.assertEqual(supervision["operation_targets"][0, head_index].item(), 3)
        self.assertFalse(supervision["value_mask"].any())
        self.assertTrue(supervision["candidate_supervision_mask"][0, 0])
        self.assertEqual(supervision["candidate_satisfied"][0, 0].item(), 1.0)

    def test_inference_input_builder_has_no_label_channel_and_uses_static_model_mask(self):
        signature = inspect.signature(build_model_input_shard)
        self.assertNotIn("labels", signature.parameters)
        self.assertNotIn("label_known_mask", signature.parameters)
        scores = torch.rand(4, 258)
        text = torch.rand(1, 768)
        indices = torch.tensor([[1, 3]])
        mask = torch.ones(258, dtype=torch.bool)
        mask[0] = False
        inputs, mapping = build_model_input_shard(
            ["q"], text, scores[[0]], indices, torch.tensor([[0.7, 0.6]]), scores, mask,
            ["a", "b", "c", "d"],
        )
        self.assertEqual(inputs["candidate_attributes"].shape, (1, 2, 258))
        self.assertFalse(inputs["attribute_valid_mask"][0, 0])
        self.assertEqual(mapping["candidate_item_ids"], (("b", "d"),))


if __name__ == "__main__":
    unittest.main()
