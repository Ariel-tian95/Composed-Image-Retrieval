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
import csv
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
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
    resolve_memberb_package_paths,
)
from experiments.learned_attribute_reranker.data_interface import (
    CONDITIONAL_SLEEVE_ATTRIBUTE_IDS,
    CONDITIONAL_SLEEVE_SCOPE,
    cross_split_duplicate_features,
    load_attribute_provenance,
    load_conditional_contrast_states,
    load_split_assignments,
    overlay_conditional_contrast_states,
    read_csv_rows,
)
from experiments.learned_attribute_reranker.prepare_data import (
    construct_unique_sleeve_contrast_records,
    convert_attribute_labels,
    import_prepared_handoff_bundle,
    convert_feature_shards,
    convert_original_split,
)
from experiments.learned_attribute_reranker.simulate_queries import (
    construct_simulated_queries,
    query_statistics,
    validate_simulated_query_split_isolation,
    write_reference_image_manifest,
)
from experiments.learned_attribute_reranker.restore_reference_images import restore_reference_images
from experiments.learned_attribute_reranker.cache_audit import summarize_cache_supervision
from experiments.learned_attribute_reranker.kaggle_cache import _query_groups
from experiments.learned_attribute_reranker.training import (
    CachedQueryDataset,
    _capture_rng_state,
    _loader,
    assert_optimizer_only_reranker,
    collate_cached_queries,
    evaluate_cache,
    seed_everything,
    train_from_cache,
    train_one_epoch,
    save_checkpoint,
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


def make_synthetic_cache(root: Path, schema: AttributeSchema = SCHEMA) -> None:
    """为三集合训练循环写小型冻结特征与独立监督缓存。"""
    root.mkdir(parents=True, exist_ok=True)
    split_map = {}
    all_ids = []
    index_by_split = {}
    for split in ("train", "validation", "test"):
        ids = [f"{split}-reference", f"{split}-satisfied", f"{split}-violated"]
        index_by_split[split] = ids
        for item_id in ids:
            split_map[item_id] = split
            all_ids.append(item_id)
    red = schema.attribute_ids.index("color::Red")
    color_head = schema.dimensions.index("color")
    row_mapping = {
        "cache_row": list(range(len(all_ids))),
        "idx": [str(500 + i) for i in range(len(all_ids))],
        "item_ID": all_ids,
        "feature_row": [str(900 + i) for i in range(len(all_ids))],
        "source_split": [split_map[item_id] for item_id in all_ids],
        "split_by_item_id": split_map,
    }
    metadata = {
        "original_split_loaded": True,
        "cross_split_duplicate_feature_count": 0,
        "attribute_ids": list(schema.attribute_ids),
        "head_indices": [list(indices) for indices in schema.head_indices],
        "dimensions": list(schema.dimensions),
        "trained_class_mask": list(schema.trained_class_mask or [True] * schema.num_classes),
        "enabled_heads": list(schema.dimensions),
    }
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (root / "row_mapping.json").write_text(json.dumps(row_mapping), encoding="utf-8")
    for shard, split in enumerate(("train", "validation", "test")):
        reference, positive, negative = index_by_split[split]
        torch.manual_seed(SEED + shard)
        candidate_attributes = torch.zeros(1, 2, schema.num_classes)
        candidate_attributes[0, 0, red] = 0.95
        candidate_attributes[0, 1, red] = 0.05
        inputs = {
            "query_ids": (f"q-{split}",),
            "text_features": torch.randn(1, 768),
            "reference_attributes": torch.zeros(1, schema.num_classes),
            "candidate_attributes": candidate_attributes,
            "original_scores": torch.zeros(1, 2),
            "attribute_valid_mask": torch.ones(1, schema.num_classes, dtype=torch.bool),
            "candidate_valid_mask": torch.ones(1, 2, dtype=torch.bool),
            "topk_indices": torch.tensor([[all_ids.index(positive), all_ids.index(negative)]]),
        }
        operation_targets = torch.full((1, schema.num_heads), -1, dtype=torch.long)
        operation_mask = torch.zeros(1, schema.num_heads, dtype=torch.bool)
        operation_targets[0, color_head] = OPERATION_NAMES.index("add")
        operation_mask[0, color_head] = True
        value_targets = torch.zeros(1, schema.num_classes)
        value_mask = torch.zeros(1, schema.num_classes, dtype=torch.bool)
        value_targets[0, red] = 1.0
        value_mask[0, red] = True
        satisfaction = torch.full((1, 2, schema.num_heads), -1.0)
        satisfaction_mask = torch.zeros(1, 2, schema.num_heads, dtype=torch.bool)
        satisfaction[0, 0, color_head] = 1.0
        satisfaction[0, 1, color_head] = 0.0
        satisfaction_mask[0, :, color_head] = True
        pair_mask = torch.zeros(1, 2, 2, dtype=torch.bool)
        pair_mask[0, 0, 1] = True
        supervision = {
            "candidate_satisfied": torch.tensor([[1.0, 0.0]]),
            "candidate_supervision_mask": torch.ones(1, 2, dtype=torch.bool),
            "candidate_valid_mask": torch.ones(1, 2, dtype=torch.bool),
            "candidate_pair_mask": pair_mask,
            "operation_targets": operation_targets,
            "operation_mask": operation_mask,
            "value_targets": value_targets,
            "value_mask": value_mask,
            "attribute_satisfaction_targets": satisfaction,
            "attribute_satisfaction_mask": satisfaction_mask,
        }
        mapping = {
            "query_ids": (f"q-{split}",),
            "reference_item_ids": (reference,),
            "candidate_item_ids": ((positive, negative),),
            "query_split": (split,),
        }
        for group, payload in (
            ("model_inputs", inputs), ("mapping", mapping), ("supervision", supervision)
        ):
            directory = root / group
            directory.mkdir(parents=True, exist_ok=True)
            torch.save(payload, directory / f"part-{shard:06d}.pt")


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
    def test_context_topk_excludes_reference_image_from_initial_candidates(self):
        gallery = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
        scores, indices = FrozenContextI2W.topk(
            torch.tensor([[1.0, 0.0]]), gallery, k=2, exclude_indices=torch.tensor([0])
        )
        self.assertNotIn(0, indices.tolist()[0])
        self.assertEqual(indices.tolist(), [[1, 2]])
        self.assertTrue(torch.isfinite(scores).all())

    def test_reference_image_manifest_deduplicates_ids_and_preserves_query_map(self):
        with tempfile.TemporaryDirectory(prefix="reference-list-") as directory:
            output = Path(directory) / "references.csv"
            write_reference_image_manifest(
                [
                    {"query_id": "q1", "reference_item_ID": "item-a", "split": "train"},
                    {"query_id": "q2", "reference_item_ID": "item-a", "split": "train"},
                    {"query_id": "q3", "reference_item_ID": "item-b", "split": "validation"},
                ],
                [
                    {"item_ID": "item-a", "idx": "17", "feature_row": "4", "shard_id": "00001", "split": "train"},
                    {"item_ID": "item-b", "idx": "29", "feature_row": "8", "source_shard": "00002", "split": "validation"},
                ],
                output,
            )
            rows = read_csv_rows(output)
            self.assertEqual(len(rows), 2)
            by_id = {row["item_ID"]: row for row in rows}
            self.assertEqual(json.loads(by_id["item-a"]["query_ids"]), ["q1", "q2"])
            self.assertEqual(by_id["item-a"]["idx"], "17")
            self.assertEqual(by_id["item-a"]["feature_row"], "4")
            self.assertEqual(by_id["item-b"]["shard_id"], "00002")

    def test_simulated_reference_target_and_reversed_pairs_cannot_cross_splits(self):
        rows = [
            {"query_id": "q1", "reference_item_ID": "a", "target_item_ID_for_audit_only": "b", "split": "train"},
            {"query_id": "q2", "reference_item_ID": "b", "target_item_ID_for_audit_only": "a", "split": "test"},
        ]
        with self.assertRaisesRegex(ValueError, "参考图跨集合"):
            validate_simulated_query_split_isolation(rows, {"a": "train", "b": "train"})

    def test_reference_restore_downloads_only_requested_ids_and_resumes(self):
        with tempfile.TemporaryDirectory(prefix="restore-reference-") as directory:
            root = Path(directory)
            manifest = root / "references.csv"
            manifest.write_text(
                "item_ID,idx,feature_row,split,query_id,query_ids\n42,9,3,train,q1,\"[\\\"q1\\\"]\"\n",
                encoding="utf-8",
            )
            image_bytes = BytesIO()
            from PIL import Image

            Image.new("RGB", (4, 4), color="red").save(image_bytes, format="JPEG")

            class Response:
                def __init__(self, payload=None, content=b""):
                    self.payload, self.content = payload, content

                def raise_for_status(self):
                    return None

                def json(self):
                    return self.payload

            class Session:
                calls = []

                def get(self, url, **kwargs):
                    self.calls.append((url, kwargs))
                    if url.endswith("/filter"):
                        return Response({"partial": True, "rows": [{"row_idx": 12, "row": {"item_ID": 42, "image": {"src": "https://datasets-server.huggingface.co/cached-assets/test.jpg"}}}]})
                    return Response(content=image_bytes.getvalue())

            session = Session()
            result = restore_reference_images(manifest, root / "images", session=session)
            self.assertEqual(result["downloaded_count"], 1)
            self.assertEqual(len(session.calls), 2)
            self.assertTrue((root / "images" / "42.jpg").is_file())
            self.assertEqual(read_csv_rows(root / "images" / "restored_reference_images.csv")[0]["source_row_idx"], "12")

    def test_reference_restore_fails_explicitly_for_partial_index_misses(self):
        with tempfile.TemporaryDirectory(prefix="restore-reference-miss-") as directory:
            root = Path(directory)
            manifest = root / "references.csv"
            manifest.write_text(
                "item_ID,idx,feature_row,split,query_id\n43,10,4,train,q2\n",
                encoding="utf-8",
            )

            class Response:
                def raise_for_status(self):
                    return None

                def json(self):
                    return {"partial": True, "rows": []}

            class Session:
                def get(self, *args, **kwargs):
                    return Response()

            with self.assertRaisesRegex(RuntimeError, "部分索引"):
                restore_reference_images(manifest, root / "images", session=Session())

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

    def test_kaggle_direct_memberb_package_layout_loads_without_checkout_root(self):
        try:
            checkpoint = memberb_blob("classification head/checkpoints/attribute_heads_B.pt")
            inference = memberb_blob("classification head/inference/inference_12_heads.py")
            head_model = memberb_blob("classification head/inference/model_12_heads.py")
        except subprocess.CalledProcessError:
            self.skipTest("本地未获取 origin/memberb 分支资源")
        with tempfile.TemporaryDirectory(prefix="kaggle-direct-12heads-") as directory:
            root = Path(directory)
            inference_dir, vocabulary_dir, checkpoint_dir = (
                root / "inference", root / "vocabulary", root / "checkpoints"
            )
            inference_dir.mkdir()
            vocabulary_dir.mkdir()
            checkpoint_dir.mkdir()
            (inference_dir / "inference_12_heads.py").write_bytes(inference)
            (inference_dir / "model_12_heads.py").write_bytes(head_model)
            (vocabulary_dir / "image_attribute_vocabulary.json").write_bytes(
                VOCABULARY_PATH.read_bytes()
            )
            (checkpoint_dir / "attribute_heads_B.pt").write_bytes(checkpoint)
            inference_file, vocabulary_file, checkpoint_file = resolve_memberb_package_paths(
                root, "B"
            )
            self.assertEqual(inference_file, inference_dir / "inference_12_heads.py")
            self.assertEqual(vocabulary_file, vocabulary_dir / "image_attribute_vocabulary.json")
            self.assertEqual(checkpoint_file, checkpoint_dir / "attribute_heads_B.pt")
            runtime = FrozenMemberB12Heads.load(root, "B", device="cpu")
            prediction = runtime.predict(torch.randn(2, 768))
            self.assertEqual(prediction["scores"].shape, (2, 258))
            self.assertEqual(int(prediction["trained_class_mask"].sum()), 256)
            runtime.assert_frozen()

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

    def test_untrained_target_is_excluded_from_candidate_and_text_supervision(self):
        red = class_index(SCHEMA, "color::Red")
        color_head = dimension_index(SCHEMA, "color")
        labels = {"ref": torch.zeros(258), "cand": torch.zeros(258)}
        labels["cand"][red] = 1.0
        known = {item_id: torch.zeros(258, dtype=torch.bool) for item_id in labels}
        known["ref"][red] = True
        known["cand"][red] = True
        trained = torch.ones(258, dtype=torch.bool)
        trained[red] = False
        rows = [{
            "query_id": "unsupported-red",
            "reference_item_ID": "ref",
            "dimension": "color",
            "operation": "add",
            "target_attribute_ids": '["color::Red"]',
            "keep_attribute_ids": "[]",
        }]
        supervision = build_constraint_supervision(
            rows, ["unsupported-red"], [["cand"]], labels, known, SCHEMA, trained
        )
        self.assertFalse(supervision["operation_mask"][0, color_head])
        self.assertFalse(supervision["value_mask"].any())
        self.assertFalse(supervision["candidate_supervision_mask"].any())
        self.assertFalse(supervision["attribute_satisfaction_mask"].any())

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

    def test_context_loader_rebuilds_clip_from_official_epoch30_checkpoint(self):
        class TinyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.embed_dim = 768
                self.transformer_width = 4
                self.vision_width = 4
                self.token_embedding = torch.nn.Embedding(2, 4)
                self.visual = SimpleNamespace(input_resolution=224)

        with tempfile.TemporaryDirectory(prefix="context-runtime-load-") as directory:
            root = Path(directory)
            checkpoint = root / "epoch_30.pt"
            model, mapper = TinyModule(), TinyModule()
            captured = {}
            torch.save(
                {
                    "epoch": 30,
                    "state_dict": {"clip_weight": torch.ones(1)},
                    "state_dict_img2text": mapper.state_dict(),
                },
                checkpoint,
            )
            module = SimpleNamespace(
                IM2TEXT_OWM_Attn=lambda **kwargs: mapper,
                _transform=lambda size, is_train: (size, is_train),
            )
            def build_clip(state):
                captured["clip_state"] = dict(state)
                return model

            fake_third_party = ModuleType("third_party")
            fake_third_party.__path__ = []
            fake_open_clip = ModuleType("third_party.open_clip")
            fake_open_clip.__path__ = []
            fake_clip_tokenizer = ModuleType("third_party.open_clip.clip")
            fake_clip_tokenizer.tokenize = lambda texts: torch.zeros(len(texts), 77, dtype=torch.long)

            with patch(
                "experiments.learned_attribute_reranker.frozen_runtime._official_context_module",
                return_value=module,
            ), patch.dict(
                sys.modules, {"model.model": SimpleNamespace(build_model=build_clip)}
            ), patch.dict(
                sys.modules,
                {
                    "third_party": fake_third_party,
                    "third_party.open_clip": fake_open_clip,
                    "third_party.open_clip.clip": fake_clip_tokenizer,
                },
            ):
                runtime = FrozenContextI2W.load(
                    root,
                    checkpoint,
                    device="cpu",
                )
            self.assertEqual(captured["clip_state"], {"clip_weight": torch.ones(1)})
            self.assertEqual(runtime.preprocess, (224, False))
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

    def test_split_conversion_uses_ids_and_rejects_cross_split_feature_duplicates(self):
        with tempfile.TemporaryDirectory(prefix="split-isolation-") as directory:
            root = Path(directory)
            manifest = root / "rows.csv"
            manifest.write_text(
                "idx,item_ID,feature_row,shard_id\n"
                "11,item-a,0,00011\n12,item-b,1,00011\n13,item-c,2,00013\n",
                encoding="utf-8",
            )
            source_split = root / "split.csv"
            source_split.write_text(
                "idx,item_ID,feature_row,split\n"
                "11,item-a,0,train\n12,item-b,1,validation\n13,item-c,2,test\n",
                encoding="utf-8",
            )
            converted = convert_original_split(
                source_split, manifest, root / "canonical.json", index_field="idx"
            )
            assignment = load_split_assignments(converted, read_csv_rows(manifest))
            self.assertEqual(assignment, {"item-a": "train", "item-b": "validation", "item-c": "test"})
            np.savez(
                root / "split.npz",
                train=np.asarray(["item-a"]),
                validation=np.asarray(["item-b"]),
                test=np.asarray(["item-c"]),
            )
            npz_assignment = load_split_assignments(root / "split.npz", read_csv_rows(manifest))
            self.assertEqual(npz_assignment, assignment)
            duplicate_pairs = cross_split_duplicate_features(
                np.asarray([[1, 2], [3, 4], [1, 2]], dtype=np.float32),
                ["item-a", "item-b", "item-c"],
                assignment,
            )
            self.assertEqual(duplicate_pairs, [("item-a", "item-c")])
            source_split.write_text(
                "idx,item_ID,feature_row,split\n11,item-b,0,train\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_split_assignments(source_split, read_csv_rows(manifest), index_field="idx")

    def test_excluded_split_cannot_be_a_query_reference(self):
        with self.assertRaisesRegex(ValueError, "excluded"):
            _query_groups(
                [{"query_id": "excluded-query", "reference_item_ID": "excluded-id", "caption1": "Keep Red."}],
                {"excluded-id": "excluded"},
            )

    def test_prepared_handoff_bundle_preserves_source_code_mapping_and_excluded_split(self):
        with tempfile.TemporaryDirectory(prefix="handoff-bundle-") as directory:
            root = Path(directory)
            features = np.arange(4 * 768, dtype=np.float32).reshape(4, 768)
            features_path = root / "valid_features.npy"
            np.save(features_path, features)
            split_path = root / "original_split.csv"
            split_path.write_text(
                "item_ID,idx,feature_row,split,source_shard,source_row\n"
                "10,0,0,train,00000,0\n"
                "11,1,1,val,00000,1\n"
                "12,26624,2,test,00001,0\n"
                "13,26625,3,excluded,00001,1\n",
                encoding="utf-8",
            )
            targets = np.zeros((4, SCHEMA.num_classes), dtype=np.uint8)
            known = np.zeros((4, SCHEMA.num_classes), dtype=bool)
            source_code = np.zeros((4, SCHEMA.num_classes), dtype=np.uint8)
            red = class_index(SCHEMA, "color::Red")
            targets[0, red], known[0, red], source_code[0, red] = 1, True, 1
            labels_path = root / "attribute_labels.npz"
            np.savez_compressed(
                labels_path,
                item_ID=np.asarray([10, 11, 12, 13], dtype=np.int64),
                idx=np.asarray([0, 1, 26624, 26625], dtype=np.int64),
                feature_row=np.arange(4, dtype=np.int64),
                split=np.asarray(["train", "val", "test", "excluded"]),
                targets=targets,
                known_mask=known,
                attribute_ids=np.asarray(SCHEMA.attribute_ids),
                source_code=source_code,
                active_class_mask=np.ones(SCHEMA.num_classes, dtype=bool),
            )
            safe_split_path = root / "safe_split_indices.npz"
            np.savez(
                safe_split_path,
                train=np.asarray([0], dtype=np.int64),
                val=np.asarray([1], dtype=np.int64),
                test=np.asarray([2], dtype=np.int64),
                excluded=np.asarray([3], dtype=np.int64),
            )
            result = import_prepared_handoff_bundle(
                features_path,
                split_path,
                labels_path,
                SCHEMA,
                root / "prepared",
                safe_split_indices_path=safe_split_path,
                expected_rows=4,
                expected_dimension=768,
                expected_valid_shards=2,
            )
            rows = read_csv_rows(result["row_manifest"])
            # 交接包 prepare 输出不含 image_path，也必须能直接进入缓存加载器。
            loaded = load_imaterialist_bundle({"data": {
                "features": str(result["features"]), "row_manifest": str(result["row_manifest"]),
                "original_split": str(result["split"]), "labels": str(result["labels"]),
                "expected_effective_rows": 4, "image_filename_template": "{item_ID}.jpg",
            }}, SCHEMA)
            self.assertEqual(loaded.item_ids, ("10", "11", "12", "13"))
            self.assertEqual(loaded.labels.shape, (4, SCHEMA.num_classes))
            assignments = load_split_assignments(result["split"], rows)
            self.assertEqual(assignments, {
                "10": "train", "11": "validation", "12": "test", "13": "excluded"
            })
            self.assertEqual(rows[2]["idx"], "26624")
            self.assertEqual(rows[2]["feature_row"], "2")
            self.assertEqual(np.load(result["features"]).shape, (4, 768))
            with np.load(result["labels"], allow_pickle=False) as archive:
                self.assertEqual(int(archive["source_code"][0, red]), 1)
                self.assertEqual(int(archive["label_source"][0, red]), 1)
                self.assertFalse(bool(archive["known_mask"][0, class_index(SCHEMA, "color::Blue")]))
            # 原始交接键名 source_code 可直接读取，未知项仍为来源 0。
            provenance = load_attribute_provenance(labels_path, SCHEMA, ["10", "13"])
            self.assertEqual(int(provenance[0, red]), 1)
            self.assertEqual(int(provenance[1, red]), 0)
            np.savez(
                safe_split_path,
                train=np.asarray([1], dtype=np.int64),
                val=np.asarray([0], dtype=np.int64),
                test=np.asarray([2], dtype=np.int64),
                excluded=np.asarray([3], dtype=np.int64),
            )
            with self.assertRaisesRegex(ValueError, "safe_split_indices.train"):
                import_prepared_handoff_bundle(
                    features_path,
                    split_path,
                    labels_path,
                    SCHEMA,
                    root / "mismatched_split",
                    safe_split_indices_path=safe_split_path,
                    expected_rows=4,
                    expected_dimension=768,
                    expected_valid_shards=2,
                )

    def test_conditional_sleeve_contrast_generates_only_supported_modify_and_rank_labels(self):
        long_id = "sleeve_length::Long Sleeved"
        short_id = "sleeve_length::Short Sleeves"
        sleeveless_id = "sleeve_length::Sleeveless"
        item_ids = []
        rows = []
        split_map = {}
        item_by_split_source = {}
        source_row_counts = {long_id: 9, short_id: 3, sleeveless_id: 6}
        for split in ("train", "validation", "test"):
            for source_id in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS:
                for repeat in range(source_row_counts[source_id]):
                    item_id = (
                        f"{split}-{source_id.rsplit('::', 1)[-1].lower().replace(' ', '-')}-{repeat}"
                    )
                    item_by_split_source.setdefault((split, source_id), []).append(item_id)
                    item_ids.append(item_id)
                    split_map[item_id] = split
                    rows.append({
                        "feature_row": len(rows),
                        "item_ID": item_id,
                        "source_positive": source_id,
                        "reliable_contrast_classes": [
                            attribute_id for attribute_id in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS
                            if attribute_id != source_id
                        ],
                        "scope": CONDITIONAL_SLEEVE_SCOPE,
                        "safe_split": split,
                    })
        with tempfile.TemporaryDirectory(prefix="conditional-sleeve-") as directory:
            path = Path(directory) / "contrast.json"
            path.write_text(json.dumps({
                "format": "conditional_attribute_contrast_v1",
                "record_count": len(rows),
                "records": rows,
            }), encoding="utf-8")
            states, normalized = load_conditional_contrast_states(
                path,
                SCHEMA,
                item_ids,
                split_map,
                feature_rows={item_id: index for index, item_id in enumerate(item_ids)},
            )
        self.assertEqual(len(normalized), 54)

        targets = np.zeros((len(item_ids), SCHEMA.num_classes), dtype=np.float32)
        known = np.zeros_like(targets, dtype=bool)
        source = np.zeros_like(targets, dtype=np.uint8)
        for row, record in enumerate(rows):
            attribute_id = record["source_positive"]
            index = class_index(SCHEMA, attribute_id)
            targets[row, index], known[row, index], source[row, index] = 1.0, True, 1
        labels_by_id = {
            item_id: torch.from_numpy(targets[index].copy())
            for index, item_id in enumerate(item_ids)
        }
        known_by_id = {
            item_id: torch.from_numpy(known[index].copy())
            for index, item_id in enumerate(item_ids)
        }
        labels_by_id, known_by_id = overlay_conditional_contrast_states(
            labels_by_id, known_by_id, states, SCHEMA
        )
        queries = construct_simulated_queries(
            item_ids,
            targets,
            known,
            source,
            split_map,
            SCHEMA,
            conditional_contrast_records=normalized,
            conditional_contrast_only=True,
            supported_dimensions=("sleeve_length",),
            max_queries_per_split={"train": 10, "validation": 10, "test": 10},
            seed=SEED,
        )
        self.assertEqual(len(queries), 30)
        self.assertEqual({row["operation"] for row in queries}, {"modify"})
        self.assertEqual({row["label_provenance"] for row in queries}, {"derived_conditional_contrast"})
        stats = query_statistics(queries, normalized)
        self.assertEqual(
            stats["conditional_sleeve_supervision"]["record_count_by_split"],
            {"train": 18, "validation": 18, "test": 18},
        )
        self.assertEqual(
            stats["conditional_sleeve_supervision"]["generated_modify_query_count_by_split"],
            {"train": 10, "validation": 10, "test": 10},
        )
        for split in ("train", "validation", "test"):
            targets_by_state = [
                row for row in stats["conditional_sleeve_supervision"][
                    "generated_modify_query_count_by_target_state"
                ] if row["key"].startswith(f"{split}/")
            ]
            counts = [row["queries"] for row in targets_by_state]
            self.assertEqual(len(counts), 3)
            self.assertLessEqual(max(counts) - min(counts), 1)

        # 每个 split 只用本集合参考图和候选图构造监督，且局部对照不扩展到其他属性。
        for split in ("train", "validation", "test"):
            reference_id = item_by_split_source[(split, long_id)][0]
            positive_id = item_by_split_source[(split, short_id)][0]
            negative_id = reference_id
            query_id = f"probe-{split}"
            modify = {
                "query_id": query_id,
                "reference_item_ID": reference_id,
                "dimension": "sleeve_length",
                "operation": "modify",
                "target_attribute_ids": json.dumps([short_id]),
            }
            supervision = build_constraint_supervision(
                [modify],
                [query_id],
                [[positive_id, negative_id]],
                labels_by_id,
                known_by_id,
                SCHEMA,
            )
            self.assertEqual(supervision["candidate_satisfied"].tolist(), [[1.0, 0.0]])
            self.assertTrue(bool(supervision["candidate_pair_mask"][0, 0, 1]))
            self.assertTrue(bool(supervision["operation_mask"][0, dimension_index(SCHEMA, "sleeve_length")]))
            for attribute_id in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS:
                self.assertTrue(bool(known_by_id[reference_id][class_index(SCHEMA, attribute_id)]))
            self.assertFalse(bool(known_by_id[reference_id][class_index(SCHEMA, "color::Red")]))

    def test_unique_sleeve_rule_keeps_exactly_one_of_the_three_source_positive_states(self):
        sleeve_ids = list(CONDITIONAL_SLEEVE_ATTRIBUTE_IDS)
        sleeve_indices = [class_index(SCHEMA, attribute_id) for attribute_id in sleeve_ids]
        targets = np.zeros((3, SCHEMA.num_classes), dtype=np.uint8)
        targets[0, sleeve_indices[2]] = 1
        targets[0, class_index(SCHEMA, "color::Red")] = 1
        targets[2, sleeve_indices[0:2]] = 1

        records = construct_unique_sleeve_contrast_records(
            [10, 11, 12], ["unique", "none", "multiple"], targets,
            SCHEMA, "val", record_origin="training_arrays.gt_val",
        )

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["feature_row"], 10)
        self.assertEqual(records[0]["item_ID"], "unique")
        self.assertEqual(records[0]["source_positive"], sleeve_ids[2])
        self.assertEqual(set(records[0]["reliable_contrast_classes"]), set(sleeve_ids[:2]))
        self.assertEqual(records[0]["safe_split"], "validation")

    def test_feature_and_label_converters_preserve_rows_provenance_and_unknowns(self):
        with tempfile.TemporaryDirectory(prefix="prepare-converters-") as directory:
            root = Path(directory)
            specs = []
            shard_payload = {
                "00011": (["a", "b"], np.asarray([[1, 2], [3, 4]], dtype=np.float32), [101, 102]),
                "00012": (["excluded"], np.asarray([[5, 6]], dtype=np.float32), [103]),
                "00013": (["c"], np.asarray([[7, 8]], dtype=np.float32), [104]),
            }
            for shard_id, (ids, features, indices) in shard_payload.items():
                feature_path = root / f"{shard_id}.npy"
                np.save(feature_path, features)
                manifest_path = root / f"{shard_id}.csv"
                lines = ["idx,item_ID,feature_row"] + [
                    f"{idx},{item_id},{local}" for local, (idx, item_id) in enumerate(zip(indices, ids))
                ]
                manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                specs.append({"shard_id": shard_id, "features": str(feature_path), "row_manifest": str(manifest_path)})
            features_out, manifest_out = convert_feature_shards(
                specs,
                root / "merged.npy",
                root / "merged.csv",
                expected_valid_shards=2,
                expected_effective_rows=3,
            )
            matrix = np.load(features_out)
            merged_rows = read_csv_rows(manifest_out)
            self.assertEqual(matrix.shape, (3, 2))
            self.assertEqual([row["item_ID"] for row in merged_rows], ["a", "b", "c"])
            self.assertEqual([row["idx"] for row in merged_rows], ["101", "102", "104"])
            self.assertEqual([row["feature_row"] for row in merged_rows], ["0", "1", "2"])
            self.assertEqual(merged_rows[-1]["source_feature_row"], "0")

            red = class_index(SCHEMA, "color::Red")
            blue = class_index(SCHEMA, "color::Blue")
            real_targets = np.zeros((2, SCHEMA.num_classes), dtype=np.float32)
            real_known = np.zeros_like(real_targets, dtype=bool)
            real_targets[0, red], real_known[0, red] = 1.0, True
            derived_targets = np.zeros((2, SCHEMA.num_classes), dtype=np.float32)
            derived_known = np.zeros_like(derived_targets, dtype=bool)
            derived_targets[0, red], derived_known[0, red] = 0.0, True
            derived_targets[1, blue], derived_known[1, blue] = 1.0, True
            pseudo_targets = np.zeros((1, SCHEMA.num_classes), dtype=np.float32)
            pseudo_known = np.zeros_like(pseudo_targets, dtype=bool)
            pseudo_targets[0, red], pseudo_known[0, red] = 1.0, True
            for name, ids, targets, known in (
                ("real", ["a", "b"], real_targets, real_known),
                ("derived", ["a", "b"], derived_targets, derived_known),
                ("pseudo", ["c"], pseudo_targets, pseudo_known),
            ):
                np.savez(
                    root / f"{name}.npz",
                    item_ID=np.asarray(ids),
                    targets=targets,
                    known_mask=known,
                    attribute_ids=np.asarray(SCHEMA.attribute_ids),
                )
            labels_path = convert_attribute_labels(
                [
                    {"path": str(root / "real.npz"), "source_type": "real"},
                    {"path": str(root / "derived.npz"), "source_type": "deterministic_derived"},
                    {"path": str(root / "pseudo.npz"), "source_type": "clip_pseudo"},
                ],
                manifest_out,
                SCHEMA,
                root / "labels.npz",
            )
            with np.load(labels_path, allow_pickle=False) as archive:
                self.assertEqual(float(archive["targets"][0, red]), 1.0)  # real 优先
                self.assertEqual(int(archive["label_source"][0, red]), 1)
                self.assertFalse(bool(archive["known_mask"][2, blue]))
                self.assertEqual(int(archive["label_source"][1, blue]), 2)
                self.assertEqual(int(archive["label_source"][2, red]), 3)
            self.assertEqual(
                int(load_attribute_provenance(labels_path, SCHEMA, ["a", "b", "c"])[2, red]),
                3,
            )

            head_archive = {"item_ID": np.asarray(["a", "b", "c"])}
            head_target_keys, head_id_keys = {}, {}
            for head_index, head in enumerate(SCHEMA.heads):
                target_key, ids_key = f"head_{head_index}", f"ids_{head_index}"
                head_archive[target_key] = np.zeros((3, len(head.indices)), dtype=np.float32)
                head_archive[ids_key] = np.asarray(head.attribute_ids)
                head_target_keys[head.name] = target_key
                head_id_keys[head.name] = ids_key
            color_local = SCHEMA.heads[SCHEMA.dimensions.index("color")].attribute_ids.index("color::Red")
            head_archive[head_target_keys["color"]][0, color_local] = 1.0
            head_path = root / "head_labels.npz"
            np.savez(head_path, **head_archive)
            head_labels_path = convert_attribute_labels(
                [
                    {
                        "path": str(head_path),
                        "source_type": "real",
                        "head_target_keys": head_target_keys,
                        "head_attribute_ids_keys": head_id_keys,
                        "negative_labels_complete": True,
                    }
                ],
                manifest_out,
                SCHEMA,
                root / "head_labels_unified.npz",
            )
            with np.load(head_labels_path, allow_pickle=False) as archive:
                self.assertEqual(archive["targets"].shape, (3, 258))
                self.assertTrue(bool(archive["known_mask"][0, red]))
                self.assertEqual(float(archive["targets"][0, red]), 1.0)

    def test_simulated_queries_skip_unknown_and_pseudo_labels_and_keep_unmentioned_open(self):
        item_ids = ["ref", "target", "unknown", "pseudo", "keep-ref", "keep-target", "sleeve-ref", "sleeve-target"]
        targets = np.zeros((len(item_ids), SCHEMA.num_classes), dtype=np.float32)
        known = np.zeros_like(targets, dtype=bool)
        sources = np.zeros_like(targets, dtype=np.uint8)
        reliable_code = 1
        red, blue = class_index(SCHEMA, "color::Red"), class_index(SCHEMA, "color::Blue")
        stripes = class_index(SCHEMA, "pattern::Stripes")
        floral = class_index(SCHEMA, "pattern::Floral")
        # ref -> target: Add Red, 同时允许 Blue 共存；Remove Stripes。
        known[[0, 1], [red, red]] = True
        targets[1, red] = 1.0
        known[[0, 1], [blue, blue]] = True
        targets[[0, 1], blue] = 0.0
        known[[0, 1], [stripes, stripes]] = True
        targets[0, stripes] = 1.0
        targets[[0, 1], [red, red]] = [0.0, 1.0]
        # 目标图同时有 Blue，不影响 Add Red 的语义。
        targets[1, blue] = 1.0
        # 未知与 pseudo-only 的 Red 不可用于操作监督。
        known[2, red] = False
        known[3, red] = True
        targets[3, red] = 1.0
        sources[3, red] = 3
        # Keep 不需要指定一个修改目标值。
        for row in (4, 5):
            known[row, floral] = True
            targets[row, floral] = 1.0
        # Modify 只从两侧完整已知且各自单状态的袖长样本派生。
        sleeve_indices = list(SCHEMA.head_indices[dimension_index(SCHEMA, "sleeve_length")])
        for row, positive_local in ((6, 2), (7, 3)):
            known[row, sleeve_indices] = True
            targets[row, sleeve_indices[positive_local]] = 1.0
        for row in range(len(item_ids)):
            sources[row, known[row]] = reliable_code
        sources[3, red] = 3
        split_map = {item_id: "train" for item_id in item_ids}
        queries = construct_simulated_queries(
            item_ids,
            targets,
            known,
            sources,
            split_map,
            SCHEMA,
            max_queries_per_split=100,
            seed=SEED,
        )
        add_red = [row for row in queries if row["reference_item_ID"] == "ref" and row["target_item_ID_for_audit_only"] == "target" and row["operation"] == "add" and row["target_attribute_ids"] == json.dumps(["color::Red"])]
        self.assertTrue(add_red)
        remove_stripes = [row for row in queries if row["reference_item_ID"] == "ref" and row["target_item_ID_for_audit_only"] == "target" and row["operation"] == "remove" and row["target_attribute_ids"] == json.dumps(["pattern::Stripes"])]
        self.assertTrue(remove_stripes)
        keep_rows = [row for row in queries if row["reference_item_ID"] == "keep-ref" and row["target_item_ID_for_audit_only"] == "keep-target" and row["operation"] == "keep"]
        self.assertTrue(keep_rows)
        self.assertEqual(keep_rows[0]["target_attribute_ids"], "[]")
        self.assertTrue(keep_rows[0]["keep_attribute_ids"])
        self.assertTrue(any(row["operation"] == "modify" and row["dimension"] == "sleeve_length" for row in queries))
        self.assertFalse(any(row["reference_item_ID"] in {"unknown", "pseudo"} or row["target_item_ID_for_audit_only"] in {"unknown", "pseudo"} for row in queries))

    def test_cached_dataset_enforces_query_and_gallery_split_isolation(self):
        with tempfile.TemporaryDirectory(prefix="cached-splits-") as directory:
            root = Path(directory)
            make_synthetic_cache(root)
            for split in ("train", "validation", "test"):
                dataset = CachedQueryDataset(root, split)
                self.assertEqual(len(dataset), 1)
            mapping_path = root / "mapping" / "part-000002.pt"
            mapping = torch.load(mapping_path, map_location="cpu", weights_only=False)
            mapping["candidate_item_ids"] = (("validation-satisfied", "validation-violated"),)
            torch.save(mapping, mapping_path)
            inputs_path = root / "model_inputs" / "part-000002.pt"
            inputs = torch.load(inputs_path, map_location="cpu", weights_only=False)
            inputs["topk_indices"] = torch.tensor([[4, 5]])
            torch.save(inputs, inputs_path)
            with self.assertRaisesRegex(ValueError, "跨集合"):
                CachedQueryDataset(root, "train")

    def test_cache_audit_reports_split_attribute_operation_coverage(self):
        with tempfile.TemporaryDirectory(prefix="cache-supervision-audit-") as directory:
            root = Path(directory)
            cache_root = root / "cache"
            make_synthetic_cache(cache_root)
            query_path = root / "queries.csv"
            query_path.write_text(
                "query_id,reference_item_ID,split,dimension,operation\n"
                "q-train,train-reference,train,color,add\n"
                "q-validation,validation-reference,validation,color,add\n"
                "q-test,test-reference,test,color,add\n",
                encoding="utf-8",
            )
            summary = summarize_cache_supervision(
                cache_root, query_path, output_path=root / "coverage.json"
            )
            self.assertEqual(summary["by_split"]["train"]["comparable_rank_pairs"], 1)
            self.assertEqual(summary["by_split"]["validation"]["satisfied_candidates"], 1)
            self.assertEqual(
                summary["by_split"]["test"]["by_dimension_operation"]["color/add"]["violated_candidates"],
                1,
            )
            self.assertTrue((root / "coverage.json").is_file())

    def test_training_collate_pads_variable_candidate_counts_without_supervising_padding(self):
        with tempfile.TemporaryDirectory(prefix="variable-k-collate-") as directory:
            root = Path(directory)
            make_synthetic_cache(root)
            dataset = CachedQueryDataset(root, "train")
            one_candidate = dataset[0]
            one_candidate["inputs"]["candidate_attributes"] = one_candidate["inputs"]["candidate_attributes"][:1]
            one_candidate["inputs"]["original_scores"] = one_candidate["inputs"]["original_scores"][:1]
            one_candidate["inputs"]["candidate_valid_mask"] = one_candidate["inputs"]["candidate_valid_mask"][:1]
            one_candidate["supervision"]["candidate_satisfied"] = one_candidate["supervision"]["candidate_satisfied"][:1]
            one_candidate["supervision"]["candidate_supervision_mask"] = one_candidate["supervision"]["candidate_supervision_mask"][:1]
            one_candidate["supervision"]["candidate_valid_mask"] = one_candidate["supervision"]["candidate_valid_mask"][:1]
            one_candidate["supervision"]["attribute_satisfaction_targets"] = one_candidate["supervision"]["attribute_satisfaction_targets"][:1]
            one_candidate["supervision"]["attribute_satisfaction_mask"] = one_candidate["supervision"]["attribute_satisfaction_mask"][:1]
            one_candidate["supervision"]["candidate_pair_mask"] = one_candidate["supervision"]["candidate_pair_mask"][:1, :1]
            batch = collate_cached_queries([one_candidate, dataset[0]])
            self.assertEqual(batch["inputs"]["candidate_attributes"].shape, (2, 2, 258))
            self.assertEqual(batch["supervision"]["candidate_pair_mask"].shape, (2, 2, 2))
            self.assertFalse(batch["inputs"]["candidate_valid_mask"][0, 1])
            self.assertFalse(batch["supervision"]["candidate_supervision_mask"][0, 1])
            self.assertFalse(batch["supervision"]["candidate_pair_mask"][0, 1].any())

    def test_full_synthetic_training_update_validation_resume_and_reproducibility(self):
        with tempfile.TemporaryDirectory(prefix="reranker-training-") as directory:
            root = Path(directory)
            cache_root = root / "cache"
            make_synthetic_cache(cache_root)
            config = {
                "seed": SEED,
                "deterministic": True,
                "device": "cpu",
                "learning_rate": 0.002,
                "batch_size": 1,
                "epochs": 2,
                "weight_decay": 0.0,
                "patience": 4,
                "alpha": 0.5,
                "lambda_text": 1.0,
                "lambda_attr": 1.0,
                "rank_margin": 0.2,
            }
            seed_everything(SEED)
            initial_model = AttributeTransitionReranker(SCHEMA, alpha=0.5, dropout=0.0)
            initial_state = {key: value.clone() for key, value in initial_model.state_dict().items()}
            train_data = CachedQueryDataset(cache_root, "train")
            validation_data = CachedQueryDataset(cache_root, "validation")
            train_generator = torch.Generator().manual_seed(SEED)
            warm_model = AttributeTransitionReranker(SCHEMA, alpha=0.5, dropout=0.0)
            warm_model.load_state_dict(initial_state)
            warm_optimizer = torch.optim.AdamW(warm_model.parameters(), lr=config["learning_rate"], weight_decay=0.0)
            warm_loader = _loader(train_data, 1, True, SEED, 0, train_generator, True)
            seed_everything(SEED)
            warm_before = {key: value.clone() for key, value in warm_model.state_dict().items()}
            train_stats = train_one_epoch(warm_model, warm_loader, warm_optimizer, alpha=0.5)
            self.assertEqual(train_stats["updated_batch_count"], 1)
            self.assertEqual(train_stats["rank_pair_count"], 1)
            self.assertEqual(train_stats["positive_candidate_count"], 1)
            self.assertEqual(train_stats["negative_candidate_count"], 1)
            self.assertTrue(any(not torch.equal(warm_before[key], value) for key, value in warm_model.state_dict().items()))
            assert_optimizer_only_reranker(warm_model, warm_optimizer)
            val_loader = _loader(validation_data, 1, False, SEED + 1, 0, torch.Generator().manual_seed(SEED + 1), True)
            validation_stats = evaluate_cache(warm_model, val_loader, alpha=0.5)
            self.assertEqual(validation_stats["pair_count"], 1)
            self.assertIn("baseline_pairwise_accuracy", validation_stats)
            self.assertIn("top1_satisfaction_rate", validation_stats)

            checkpoint_dir = root / "resumed"
            checkpoint_dir.mkdir()
            warm_payload = {
                "epoch": 0,
                "model_state_dict": warm_model.state_dict(),
                "optimizer_state_dict": warm_optimizer.state_dict(),
                "best_validation_loss": validation_stats["val_loss"],
                "epochs_without_improvement": 0,
                "train_generator_state": train_generator.get_state(),
                "rng_state": _capture_rng_state(),
                "config": config,
                "validation_metrics": validation_stats,
            }
            save_checkpoint(checkpoint_dir / "last.pt", warm_payload)
            save_checkpoint(checkpoint_dir / "best.pt", warm_payload)

            full_model = AttributeTransitionReranker(SCHEMA, alpha=0.5, dropout=0.0)
            full_model.load_state_dict(initial_state)
            full_result = train_from_cache(full_model, cache_root, config, root / "full")
            resumed_model = AttributeTransitionReranker(SCHEMA, alpha=0.5, dropout=0.0)
            resumed_model.load_state_dict(initial_state)
            resumed_result = train_from_cache(
                resumed_model,
                cache_root,
                config,
                checkpoint_dir,
                resume_from=checkpoint_dir / "last.pt",
            )
            self.assertEqual(full_result["completed_epochs"], 2)
            self.assertEqual(resumed_result["completed_epochs"], 2)
            full_last = torch.load(root / "full" / "last.pt", map_location="cpu", weights_only=False)
            resumed_last = torch.load(checkpoint_dir / "last.pt", map_location="cpu", weights_only=False)
            for key, value in full_last["model_state_dict"].items():
                self.assertTrue(torch.equal(value, resumed_last["model_state_dict"][key]), key)
            repeat_model = AttributeTransitionReranker(SCHEMA, alpha=0.5, dropout=0.0)
            repeat_model.load_state_dict(initial_state)
            train_from_cache(repeat_model, cache_root, config, root / "repeat")
            repeat_last = torch.load(root / "repeat" / "last.pt", map_location="cpu", weights_only=False)
            for key, value in full_last["model_state_dict"].items():
                self.assertTrue(torch.equal(value, repeat_last["model_state_dict"][key]), key)
            for expected_path in (root / "full" / "best.pt", root / "full" / "training.jsonl", root / "full" / "evaluation.json"):
                self.assertTrue(expected_path.is_file())

    def test_training_refuses_text_only_selection_when_validation_has_no_rank_pairs(self):
        with tempfile.TemporaryDirectory(prefix="no-val-ranking-") as directory:
            root = Path(directory)
            cache_root = root / "cache"
            make_synthetic_cache(cache_root)
            validation_part = cache_root / "supervision" / "part-000001.pt"
            payload = torch.load(validation_part, map_location="cpu", weights_only=False)
            payload["candidate_pair_mask"].zero_()
            torch.save(payload, validation_part)
            model = AttributeTransitionReranker(SCHEMA, dropout=0.0)
            with self.assertRaisesRegex(RuntimeError, "只有文本解析损失不足以验收"):
                train_from_cache(
                    model,
                    cache_root,
                    {"epochs": 1, "patience": 1, "batch_size": 1, "seed": SEED},
                    root / "output",
                )
            self.assertFalse((root / "output" / "last.pt").exists())

    def test_zero_supervision_training_epoch_is_reported_as_failure(self):
        with tempfile.TemporaryDirectory(prefix="zero-supervision-") as directory:
            root = Path(directory)
            make_synthetic_cache(root)
            supervision_path = root / "supervision" / "part-000000.pt"
            supervision = torch.load(supervision_path, map_location="cpu", weights_only=False)
            for key in (
                "candidate_supervision_mask", "candidate_pair_mask", "operation_mask",
                "value_mask", "attribute_satisfaction_mask",
            ):
                supervision[key].zero_()
            torch.save(supervision, supervision_path)
            dataset = CachedQueryDataset(root, "train")
            loader = _loader(dataset, 1, False, SEED, 0, torch.Generator().manual_seed(SEED))
            model = AttributeTransitionReranker(SCHEMA, dropout=0.0)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            with self.assertRaisesRegex(RuntimeError, "没有有效监督"):
                train_one_epoch(model, loader, optimizer)


if __name__ == "__main__":
    unittest.main()
