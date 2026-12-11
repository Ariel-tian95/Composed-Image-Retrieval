"""对交接训练资源做只读索引、监督来源与12头词表验收。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .data_interface import _identifier_text, read_csv_rows, sha256_file
from .prepare_data import LABEL_SOURCE_CODES
from .schema import AttributeSchema


def audit_training_resources(
    resource_dir: str | Path,
    vocabulary_path: str | Path,
    *,
    checkpoint_a_path: str | Path | None = None,
    checkpoint_b_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """以交接包原始文件为准核对；不改标签、不重新划分、不写回数据包。"""
    root = Path(resource_dir).expanduser().resolve()
    paths = {
        "inventory": root / "file_inventory.csv",
        "verification": root / "verification_summary.json",
        "split": root / "original_split.csv",
        "features": root / "resources" / "step1" / "valid_features.npy",
        "labels": root / "attribute_labels.npz",
        "safe_split": root / "resources" / "step3a" / "safe_split_indices.npz",
        "training_arrays": root / "resources" / "step6_clip_pseudo_multihead_training" / "training_arrays.npz",
        "contrast": root / "resources" / "step6_clip_pseudo_multihead_training" / "derived_contrast_supervision.parquet",
        "ground_truth": root / "AB_actual_original_positive_train.parquet",
        "clip_pseudo": root / "B_actual_pseudo_positive_train.parquet",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("资源包缺少必要验收文件：\n" + "\n".join(missing))

    schema = AttributeSchema.from_files(vocabulary_path)
    verification = json.loads(paths["verification"].read_text(encoding="utf-8"))
    inventory_rows = read_csv_rows(paths["inventory"])
    if not inventory_rows or not {"package_path", "bytes", "sha256"}.issubset(inventory_rows[0]):
        raise ValueError("file_inventory.csv 缺少 package_path/bytes/sha256 字段")
    inventory_checks = []
    for entry in inventory_rows:
        artifact = (root / entry["package_path"]).resolve()
        if root not in artifact.parents:
            raise ValueError(f"file_inventory 路径超出资源目录：{entry['package_path']}")
        if not artifact.is_file():
            raise FileNotFoundError(f"file_inventory 声明的文件不存在：{artifact}")
        if artifact.stat().st_size != int(entry["bytes"]):
            raise ValueError(f"file_inventory 大小不匹配：{entry['package_path']}")
        digest = sha256_file(artifact)
        if digest.lower() != str(entry["sha256"]).lower():
            raise ValueError(f"file_inventory SHA256 不匹配：{entry['package_path']}")
        inventory_checks.append(entry["package_path"])
    rows = read_csv_rows(paths["split"])
    required = {"item_ID", "idx", "feature_row", "split", "source_shard", "source_row"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"original_split.csv 缺少字段：{sorted(required - set(rows[0] if rows else []))}")
    ordered = sorted(rows, key=lambda row: int(row["feature_row"]))
    if [int(row["feature_row"]) for row in ordered] != list(range(len(ordered))):
        raise ValueError("feature_row 未连续映射到特征矩阵行")
    if len({row["item_ID"] for row in ordered}) != len(ordered):
        raise ValueError("original_split.csv 的 item_ID 重复")
    split_names = ["validation" if row["split"].lower() in {"val", "valid", "dev"} else row["split"].lower() for row in ordered]
    split_counts = dict(Counter(split_names))
    declared_splits = verification.get("splits", {})
    normalized_declared_splits = {
        "validation" if key == "val" else key: int(value)
        for key, value in declared_splits.items()
    }
    if normalized_declared_splits != split_counts:
        raise ValueError("verification_summary.json split 计数与 original_split.csv 不一致")
    if verification.get("same_split_as_step3a") is not True:
        raise ValueError("verification_summary.json 未确认与 step3a 安全划分一致")

    features = np.load(paths["features"], mmap_mode="r", allow_pickle=False)
    if features.shape != (len(ordered), 768) or features.dtype != np.float32:
        raise ValueError(f"valid_features.npy 形状/类型异常：{features.shape}, {features.dtype}")
    if not np.isfinite(features).all():
        raise ValueError("valid_features.npy 含 NaN/Inf")
    norms = np.linalg.norm(np.asarray(features), axis=1)
    if not np.allclose(norms, 1.0, atol=2e-5, rtol=2e-5):
        raise ValueError("valid_features.npy 未按 L2 范数归一化")

    with np.load(paths["safe_split"], allow_pickle=False) as safe, np.load(paths["training_arrays"], allow_pickle=False) as arrays, np.load(paths["labels"], allow_pickle=False) as labels:
        split_rows = {
            "train": np.asarray([i for i, value in enumerate(split_names) if value == "train"], dtype=np.int64),
            "val": np.asarray([i for i, value in enumerate(split_names) if value == "validation"], dtype=np.int64),
            "test": np.asarray([i for i, value in enumerate(split_names) if value == "test"], dtype=np.int64),
            "excluded": np.asarray([i for i, value in enumerate(split_names) if value == "excluded"], dtype=np.int64),
        }
        for split, expected_rows in split_rows.items():
            actual = np.asarray(safe[split], dtype=np.int64)
            if not np.array_equal(np.sort(actual), expected_rows):
                raise ValueError(f"safe_split_indices.{split} 与 original_split.csv 不一致")
        if not np.array_equal(arrays["train"], safe["train"]):
            raise ValueError("12头 training_arrays.train 与安全划分 feature_row 顺序不一致")
        if not np.array_equal(arrays["val"], safe["val"]):
            raise ValueError("12头 training_arrays.val 与安全划分 feature_row 顺序不一致")
        item_ids = [_identifier_text(value) for value in labels["item_ID"].tolist()]
        csv_ids = [_identifier_text(row["item_ID"]) for row in ordered]
        if item_ids != csv_ids:
            raise ValueError("attribute_labels.item_ID 与 original_split feature_row 顺序不一致")
        if not np.array_equal(np.asarray(labels["idx"]), np.asarray([int(row["idx"]) for row in ordered])):
            raise ValueError("attribute_labels.idx 与 original_split.csv 不一致")
        if not np.array_equal(np.asarray(labels["feature_row"]), np.arange(len(ordered))):
            raise ValueError("attribute_labels.feature_row 与特征矩阵行不一致")
        attribute_ids = [_identifier_text(value) for value in labels["attribute_ids"].tolist()]
        if attribute_ids != list(schema.attribute_ids) or len(attribute_ids) != 258:
            raise ValueError("258 个 attribute_ids 顺序与 memberb 真实词表不一致")
        targets = np.asarray(labels["targets"])
        known = np.asarray(labels["known_mask"], dtype=bool)
        source = np.asarray(labels["source_code"], dtype=np.uint8)
        active = np.asarray(labels["active_class_mask"], dtype=bool)
        if targets.shape != (len(ordered), 258) or known.shape != targets.shape or source.shape != targets.shape:
            raise ValueError("attribute_labels 的 targets/known_mask/source_code 形状异常")
        if not np.array_equal(known, source > 0):
            raise ValueError("known_mask 与 source_code 非零位置不一致")
        if np.any(known & ~np.isin(targets, [0, 1])) or np.any(~known & (targets != 0)):
            raise ValueError("未知标签或已知标签的 targets 编码不正确")
        if not np.array_equal(np.asarray(arrays["active"], dtype=bool), active):
            raise ValueError("training_arrays.active 与 attribute_labels.active_class_mask 不一致")
        trusted = (source == LABEL_SOURCE_CODES["real"]) | (source == LABEL_SOURCE_CODES["deterministic_derived"])
        expected_gt_train = (targets[split_rows["train"]] >= 0.5) & trusted[split_rows["train"]]
        expected_gt_val = (targets[split_rows["val"]] >= 0.5) & trusted[split_rows["val"]]
        if not np.array_equal(np.asarray(arrays["gt_train"], dtype=bool), expected_gt_train):
            raise ValueError("training_arrays.gt_train 与真实/派生监督矩阵不一致")
        if not np.array_equal(np.asarray(arrays["gt_val"], dtype=bool), expected_gt_val):
            raise ValueError("training_arrays.gt_val 与真实/派生监督矩阵不一致")
        pseudo_matrix = np.asarray(arrays["pseudo_train"], dtype=bool)
        if pseudo_matrix.shape != expected_gt_train.shape or np.any(pseudo_matrix & expected_gt_train):
            raise ValueError("training_arrays.pseudo_train 形状错误或与真实正例重叠")
        # 交付标签不吸收 B 的 CLIP 伪标签；伪标签位置必须仍然是未知。

        source_counts = {
            split: {
                str(code): int(
                    np.count_nonzero(source[split_rows["val" if split == "validation" else split]] == code)
                )
                for code in (0, 1, 2, 3)
            }
            for split in ("train", "validation", "test", "excluded")
        }
        known_positive = int(np.count_nonzero(known & (targets == 1)))
        known_negative = int(np.count_nonzero(known & (targets == 0)))
        unknown_positions = int(np.count_nonzero(~known))
        if int(verification.get("npz_positive_relations", -1)) != known_positive:
            raise ValueError("attribute_labels 已知正例数与 verification_summary.json 不一致")

    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError("真实 Parquet 审计需要 pyarrow；Kaggle 默认环境已提供该依赖") from exc

    def table_rows(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        table = parquet.read_table(path)
        return table.to_pylist(), {"row_count": table.num_rows, "schema": str(table.schema)}

    gt_rows, gt_metadata = table_rows(paths["ground_truth"])
    pseudo_rows, pseudo_metadata = table_rows(paths["clip_pseudo"])
    contrast_rows, contrast_metadata = table_rows(paths["contrast"])
    if len(contrast_rows) != int(verification.get("contrast_rows", -1)):
        raise ValueError("条件对照行数与 verification_summary.json 不一致")
    id_to_row = {_identifier_text(row["item_ID"]): index for index, row in enumerate(ordered)}
    class_to_index = {attribute_id: index for index, attribute_id in enumerate(schema.attribute_ids)}
    gt_sources = Counter()
    gt_seen: set[tuple[int, int]] = set()
    for row in gt_rows:
        item_id = _identifier_text(row["item_ID"])
        feature_row = int(row["feature_index"])
        class_index = class_to_index.get(str(row["attribute_id"]))
        if item_id not in id_to_row or id_to_row[item_id] != feature_row or split_names[feature_row] != "train":
            raise ValueError("AB_actual_original_positive_train 的 item_ID/feature_index/split 映射错误")
        if class_index is None or not known[feature_row, class_index] or targets[feature_row, class_index] != 1:
            raise ValueError("AB 实际正例 Parquet 与属性标签来源矩阵不一致")
        expected_source = "ground_truth_direct" if source[feature_row, class_index] == 1 else "ground_truth_source_entailed"
        if row["label_source"] != expected_source or row["safe_split"] != "train":
            raise ValueError("AB 实际正例 Parquet 来源或 split 标记不一致")
        pair = (feature_row, class_index)
        if pair in gt_seen:
            raise ValueError("AB 原始正例 Parquet 出现重复 feature-row/attribute 对")
        gt_seen.add(pair)
        gt_sources[row["label_source"]] += 1
    expected_gt_pairs = {
        (int(split_rows["train"][local_row]), int(class_index))
        for local_row, class_index in zip(*np.nonzero(expected_gt_train))
    }
    if gt_seen != expected_gt_pairs:
        raise ValueError("AB 原始正例 Parquet 与 training_arrays.gt_train 逐项映射不一致")
    if int(pseudo_matrix.sum()) != len(pseudo_rows):
        raise ValueError("training_arrays.pseudo_train 正例数与 B_actual_pseudo_positive_train 不一致")
    observed_source_counts = {
        "ground_truth_direct": int(gt_sources["ground_truth_direct"]),
        "ground_truth_source_entailed": int(gt_sources["ground_truth_source_entailed"]),
        "pseudo_positive_train": len(pseudo_rows),
    }
    declared_source_counts = {
        key: int(value) for key, value in verification.get("source_counts", {}).items()
    }
    if observed_source_counts != declared_source_counts:
        raise ValueError("AB/B Parquet 来源计数与 verification_summary.json 不一致")
    pseudo_item_count = 0
    pseudo_seen: set[tuple[int, int]] = set()
    for row in pseudo_rows:
        item_id = _identifier_text(row["item_ID"])
        feature_row = int(row["feature_index"])
        class_index = class_to_index.get(str(row["attribute_id"]))
        if item_id not in id_to_row or id_to_row[item_id] != feature_row or split_names[feature_row] != "train":
            raise ValueError("B_actual_pseudo_positive_train 的 item_ID/feature_index/split 映射错误")
        if class_index is None or known[feature_row, class_index] or source[feature_row, class_index] != 0:
            raise ValueError("B 的 CLIP 伪标签意外覆盖已知真实/派生标签")
        if row["label_source"] != "pseudo_positive_train" or row["training_weight"] != 0.3:
            raise ValueError("B 伪正例来源或原训练权重不符合交接说明")
        pair = (feature_row, class_index)
        if pair in pseudo_seen:
            raise ValueError("B 伪正例 Parquet 出现重复 feature-row/attribute 对")
        pseudo_seen.add(pair)
        pseudo_item_count += 1

    contrast_sources = Counter()
    for row in contrast_rows:
        feature_row = int(row["feature_index"])
        item_id = _identifier_text(row["item_ID"])
        source_positive = str(row["source_positive"])
        if item_id not in id_to_row or id_to_row[item_id] != feature_row or split_names[feature_row] != "train":
            raise ValueError("derived_contrast_supervision 的 item_ID/feature_index/split 映射错误")
        source_index = class_to_index.get(source_positive)
        if source_index is None or schema.attribute_dimensions[source_index] != "sleeve_length":
            raise ValueError("条件对照 source_positive 超出袖长头")
        if not known[feature_row, source_index] or targets[feature_row, source_index] != 1:
            raise ValueError("条件袖长 source_positive 未被逐图真实/派生正例支持")
        alternative_ids = json.loads(row["reliable_contrast_classes"])
        supported_sleeves = {
            "sleeve_length::Sleeveless",
            "sleeve_length::Short Sleeves",
            "sleeve_length::Long Sleeved",
        }
        if (
            row["safe_split"] != "train"
            or set(alternative_ids) != supported_sleeves - {source_positive}
            or str(row["scope"])
            != "conditional source-labeled 3-way sleeve; no statement about other sleeve subclasses"
        ):
            raise ValueError("条件袖长对照超出三类范围、条件口径或训练集合")
        contrast_sources[source_positive] += 1

    # 仅利用文件给出的 excluded 标记检查正式保留集合；不据高余弦近重复自动删除样本。
    formal_feature_hashes: dict[bytes, set[str]] = defaultdict(set)
    for row_index, split_name in enumerate(split_names):
        if split_name == "excluded":
            continue
        digest = hashlib.sha256(np.ascontiguousarray(features[row_index]).view(np.uint8)).digest()
        formal_feature_hashes[digest].add(split_name)
    cross_split_identical_groups = sum(len(value) > 1 for value in formal_feature_hashes.values())
    if cross_split_identical_groups:
        raise ValueError(f"正式保留样本存在跨集合完全重复特征组：{cross_split_identical_groups}")

    with np.load(paths["safe_split"], allow_pickle=False) as safe:
        train_local = {int(feature_row): local for local, feature_row in enumerate(safe["train"])}
    with np.load(paths["training_arrays"], allow_pickle=False) as arrays:
        pseudo_matrix = np.asarray(arrays["pseudo_train"], dtype=bool)
    for feature_row, class_index in pseudo_seen:
        if feature_row not in train_local or not pseudo_matrix[train_local[feature_row], class_index]:
            raise ValueError("B 伪正例 Parquet 与原训练数组 pseudo_train 的逐项映射不一致")

    checkpoint_hashes: dict[str, str] = {}
    for experiment, checkpoint_path in (("A", checkpoint_a_path), ("B", checkpoint_b_path)):
        if checkpoint_path is None:
            continue
        actual_hash = sha256_file(checkpoint_path)
        expected_hash = str(verification["model_identity"][experiment]["sha256"]).lower()
        if actual_hash.lower() != expected_hash:
            raise ValueError(f"memberb {experiment} 检查点 SHA256 与 verification_summary.json 不一致")
        checkpoint_hashes[experiment] = actual_hash

    report: dict[str, Any] = {
        "resource_dir": str(root),
        "file_inventory_entries_verified": len(inventory_checks),
        "file_inventory_verified": True,
        "verification_summary_verified": True,
        "verification_summary_model_commit": {
            key: verification["model_identity"][key]["github_commit"] for key in ("A", "B")
        },
        "memberb_checkpoint_sha256_verified": checkpoint_hashes,
        "feature_shape": list(features.shape),
        "feature_dtype": str(features.dtype),
        "feature_l2_norm_min_median_max": [float(norms.min()), float(np.median(norms)), float(norms.max())],
        "split_counts": split_counts,
        "original_split_fields": list(rows[0]),
        "raw_idx_missing_count_between_min_max": int(max(int(row["idx"]) for row in ordered) - min(int(row["idx"]) for row in ordered) + 1 - len(ordered)),
        "source_shard_count": len({row["source_shard"] for row in ordered}),
        "source_code_counts_by_split": source_counts,
        "attribute_count": len(schema.attribute_ids),
        "head_order": list(schema.dimensions),
        "head_indices": {name: list(indices) for name, indices in zip(schema.dimensions, schema.head_indices)},
        "active_classes": int(active.sum()),
        "inactive_attribute_ids": [schema.attribute_ids[i] for i in np.flatnonzero(~active)],
        "known_positive_positions": known_positive,
        "known_negative_positions": known_negative,
        "unknown_positions": unknown_positions,
        "training_arrays": {
            "train_rows_match_safe_split": True,
            "val_rows_match_safe_split": True,
            "gt_train_positive_count": int(expected_gt_train.sum()),
            "pseudo_train_positive_count": int(pseudo_matrix.sum()),
            "gt_val_positive_count": int(expected_gt_val.sum()),
        },
        "ground_truth_parquet": {**gt_metadata, "source_counts": dict(gt_sources)},
        "clip_pseudo_parquet": {**pseudo_metadata, "pseudo_positive_count": pseudo_item_count, "kept_unknown_in_attribute_labels": True},
        "conditional_contrast_parquet": {**contrast_metadata, "source_positive_counts": dict(contrast_sources), "safe_split_values": dict(Counter(str(row["safe_split"]) for row in contrast_rows))},
        "formal_cross_split_exact_feature_duplicate_groups": cross_split_identical_groups,
        "training_supervision_policy": "仅真实/确定性派生；B CLIP 伪正例保留为单独审计来源，不进入新增模型监督",
        "formal_retrieval_candidates_generated": False,
        "formal_training_started": False,
    }
    if output_path:
        destination = Path(output_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-dir", required=True, help="解压后的交接资源根目录")
    parser.add_argument("--vocabulary", required=True, help="memberb 真实 image_attribute_vocabulary.json")
    parser.add_argument("--checkpoint-a", help="可选 memberb A 权重；提供时与交接 JSON SHA256 核验")
    parser.add_argument("--checkpoint-b", help="可选 memberb B 权重；提供时与交接 JSON SHA256 核验")
    parser.add_argument("--output", help="可选审计 JSON 输出路径")
    args = parser.parse_args()
    print(json.dumps(audit_training_resources(
        args.resource_dir,
        args.vocabulary,
        checkpoint_a_path=args.checkpoint_a,
        checkpoint_b_path=args.checkpoint_b,
        output_path=args.output,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
