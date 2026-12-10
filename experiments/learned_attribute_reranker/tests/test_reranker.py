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

import torch

from experiments.learned_attribute_reranker.losses import (
    compute_reranker_losses,
    pairwise_ranking_loss,
)
from experiments.learned_attribute_reranker.memberb_adapter import MemberBAttributeAdapter
from experiments.learned_attribute_reranker.model import AttributeTransitionReranker, OPERATION_NAMES
from experiments.learned_attribute_reranker.schema import AttributeSchema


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
                    raw = predictor.predict_from_features(features)
                    flat = adapter.flatten_prediction(raw)
                    from_predictor = MemberBAttributeAdapter.from_predictor(vocab_copy, predictor)
                    self.assertEqual(from_predictor.experiment, tag)
                    self.assertEqual(flat["scores"].shape, (4, 258))
                    self.assertEqual(flat["attribute_valid_mask"].shape, (4, 258))
                    self.assertEqual(int(flat["trained_class_mask"].sum()), expected_trained)
                    self.assertFalse(bool(flat["scores_are_calibrated_probabilities"]))
                    self.assertTrue(torch.isfinite(flat["scores"]).all())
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
        complete.load_state_dict(focused.state_dict())
        batch = make_batch(1, 2)
        red = class_index(SCHEMA, "color::Red")
        batch["reference_attributes"].zero_()
        batch["candidate_attributes"].zero_()
        batch["candidate_attributes"][0, 0, red] = 0.8
        batch["candidate_attributes"][0, 1, red] = 0.1
        batch["original_scores"].zero_()
        focused_outputs, complete_outputs = focused(**batch), complete(**batch)
        self.assertTrue(torch.allclose(focused_outputs["delta_scores"], complete_outputs["delta_scores"]))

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


if __name__ == "__main__":
    unittest.main()
