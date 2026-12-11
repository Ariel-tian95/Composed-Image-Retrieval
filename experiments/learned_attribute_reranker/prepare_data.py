"""真实特征、属性标签与正式划分的可复用转换入口。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .data_interface import (
    CONDITIONAL_SLEEVE_ATTRIBUTE_IDS,
    CONDITIONAL_SLEEVE_SCOPE,
    _load_feature_array,
    _identifier_text,
    load_split_assignments,
    read_csv_rows,
    resolve_config_path,
    sha256_file,
)
from .schema import AttributeSchema


LABEL_SOURCE_CODES = {"unknown": 0, "real": 1, "deterministic_derived": 2, "clip_pseudo": 3}
EXPECTED_TRAIN_CONDITIONAL_SLEEVE_RECORDS = 18_976


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def convert_feature_shards(
    shard_specs: Sequence[Mapping[str, Any]],
    output_features: str | Path,
    output_manifest: str | Path,
    *,
    excluded_shard_ids: Sequence[str] = ("00012",),
    expected_valid_shards: int | None = 19,
    expected_effective_rows: int | None = 37952,
) -> tuple[Path, Path]:
    """合并成连续特征矩阵；原 shard idx/item_ID/feature_row 均写入 row_manifest。"""
    if not shard_specs:
        raise ValueError("必须显式提供原始特征分片清单")
    excluded = {str(value) for value in excluded_shard_ids}
    valid_specs = [spec for spec in shard_specs if str(spec["shard_id"]) not in excluded]
    if expected_valid_shards is not None and len(valid_specs) != expected_valid_shards:
        raise ValueError(
            f"有效特征分片数为 {len(valid_specs)}，期望 {expected_valid_shards}；"
            "请核对分片清单和 00012 配对排除配置。"
        )
    if len({str(spec["shard_id"]) for spec in shard_specs}) != len(shard_specs):
        raise ValueError("特征分片 shard_id 必须唯一")

    prepared: list[tuple[Mapping[str, Any], Path, list[dict[str, str]], int]] = []
    total_rows: int = 0
    width: int | None = None
    seen_ids: set[str] = set()
    seen_idx: set[str] = set()
    for spec in valid_specs:
        manifest_path = resolve_config_path(spec["row_manifest"])
        feature_path = resolve_config_path(spec["features"])
        manifest = read_csv_rows(manifest_path)
        features = _load_feature_array(feature_path, str(spec.get("feature_key") or "features"))
        if len(manifest) != features.shape[0]:
            raise ValueError(f"分片 {spec['shard_id']} 的标签清单行数与特征不一致")
        if not manifest or not {"idx", "item_ID", "feature_row"}.issubset(manifest[0]):
            raise ValueError("每个分片 row_manifest 必须有 idx、item_ID、feature_row")
        shard_ids: set[str] = set()
        for row in manifest:
            item_id = str(row["item_ID"])
            if item_id in seen_ids or item_id in shard_ids:
                raise ValueError(f"分片间 item_ID 重复：{item_id}")
            source_idx = str(row["idx"])
            if source_idx in seen_idx:
                raise ValueError(f"原始 idx 在有效分片间重复：{source_idx}")
            seen_idx.add(source_idx)
            shard_ids.add(item_id)
        seen_ids.update(shard_ids)
        if width is None:
            width = int(features.shape[1])
        elif features.shape[1] != width:
            raise ValueError("特征分片的 embedding 维度不一致")
        total_rows += features.shape[0]
        prepared.append((spec, feature_path, manifest, int(features.shape[0])))
        del features
    if expected_effective_rows is not None and total_rows != expected_effective_rows:
        raise ValueError(f"有效特征行数为 {total_rows}，期望 {expected_effective_rows}")
    if not prepared or width is None:
        raise ValueError("排除 00012 后没有有效特征分片")

    output_path = resolve_config_path(output_features)
    manifest_out = resolve_config_path(output_manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_features = output_path.with_suffix(output_path.suffix + ".tmp.npy")
    matrix = np.lib.format.open_memmap(
        temporary_features, mode="w+", dtype=np.float32, shape=(total_rows, width)
    )
    rows_out: list[dict[str, str]] = []
    offset = 0
    for spec, feature_path, manifest, row_count in prepared:
        features = _load_feature_array(feature_path, str(spec.get("feature_key") or "features"))
        stop = offset + row_count
        matrix[offset:stop] = features.astype(np.float32, copy=False)
        for local_row, source_row in enumerate(manifest):
            rows_out.append(
                {
                    "idx": source_row["idx"],
                    "item_ID": source_row["item_ID"],
                    "feature_row": str(offset + local_row),
                    "source_feature_row": source_row["feature_row"],
                    "shard_id": str(spec["shard_id"]),
                    "source_shard_row": str(local_row),
                    "image_path": source_row.get("image_path", ""),
                }
            )
        offset = stop
        del features
    matrix.flush()
    del matrix
    temporary_features.replace(output_path)
    fields = list(rows_out[0])
    _write_csv(manifest_out, rows_out, fields)
    return output_path, manifest_out


def convert_attribute_labels(
    label_sources: Sequence[Mapping[str, Any]],
    row_manifest_path: str | Path,
    schema: AttributeSchema,
    output_path: str | Path,
) -> Path:
    """按 item_ID 合并 12 头标签；未知保持未知，并逐类别记录来源。"""
    if not label_sources:
        raise FileNotFoundError(
            "尚未提供已清洗的 12 头标签；没有标签时不能构造正式训练监督。"
        )
    rows = read_csv_rows(resolve_config_path(row_manifest_path))
    item_ids = [_identifier_text(row["item_ID"]) for row in rows]
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("row_manifest item_ID 重复")
    by_id = {item_id: index for index, item_id in enumerate(item_ids)}
    targets = np.zeros((len(item_ids), schema.num_classes), dtype=np.float32)
    known = np.zeros_like(targets, dtype=bool)
    source_kind = np.zeros_like(targets, dtype=np.uint8)
    priority = {"real": 3, "deterministic_derived": 2, "clip_pseudo": 1}
    for source in label_sources:
        source_path = resolve_config_path(source["path"])
        if not source_path.is_file():
            raise FileNotFoundError(f"清洗标签源文件尚未交付：{source_path}")
        kind = str(source.get("source_type", ""))
        if kind not in priority:
            raise ValueError("每个标签源必须声明 real/deterministic_derived/clip_pseudo")
        with np.load(source_path, allow_pickle=False) as archive:
            if "item_ID" not in archive.files:
                raise ValueError(f"标签源 {source_path} 缺少 item_ID")
            label_ids = [_identifier_text(value) for value in archive["item_ID"].tolist()]
            if {"targets", "known_mask", "attribute_ids"}.issubset(archive.files):
                label_targets = np.asarray(archive["targets"], dtype=np.float32)
                raw_known = np.asarray(archive["known_mask"])
                attribute_ids = [_identifier_text(value) for value in archive["attribute_ids"].tolist()]
                if attribute_ids != list(schema.attribute_ids):
                    raise ValueError(f"标签源 {source_path} 的 attribute_ids 顺序与真实词表不一致")
            else:
                # 适配原有逐头缓存；头名、边界和类别顺序均从真实 schema 校验。
                head_target_keys = source.get("head_target_keys")
                if not isinstance(head_target_keys, Mapping) or not head_target_keys:
                    raise ValueError(
                        f"标签源 {source_path} 需为全局 targets/known_mask/attribute_ids，"
                        "或配置 head_target_keys 的逐头 NPZ"
                    )
                label_targets = np.zeros((len(label_ids), schema.num_classes), dtype=np.float32)
                raw_known = np.zeros_like(label_targets, dtype=bool)
                known_keys = source.get("head_known_mask_keys", {})
                id_keys = source.get("head_attribute_ids_keys", {})
                explicit_ids = source.get("head_attribute_ids", {})
                for dimension, target_key in head_target_keys.items():
                    if dimension not in schema.dimensions:
                        raise ValueError(f"逐头标签使用真实词表之外的头：{dimension}")
                    if target_key not in archive.files:
                        raise ValueError(f"标签源 {source_path} 缺少头数组 {target_key}")
                    head_indices = schema.head_indices[schema.dimensions.index(dimension)]
                    expected_ids = [schema.attribute_ids[index] for index in head_indices]
                    if dimension in id_keys:
                        actual_ids = [
                            _identifier_text(value) for value in archive[id_keys[dimension]].tolist()
                        ]
                    elif dimension in explicit_ids:
                        actual_ids = [_identifier_text(value) for value in explicit_ids[dimension]]
                    else:
                        raise ValueError(
                            f"逐头标签必须显式提供 {dimension} 的 attribute_ids 或其 NPZ key"
                        )
                    if actual_ids != expected_ids:
                        raise ValueError(f"逐头标签 {dimension} attribute_ids 顺序与真实词表不一致")
                    head_targets = np.asarray(archive[target_key], dtype=np.float32)
                    if head_targets.shape != (len(label_ids), len(head_indices)):
                        raise ValueError(f"逐头标签 {dimension} 应为 [N,{len(head_indices)}]")
                    if dimension in known_keys:
                        key = known_keys[dimension]
                        if key not in archive.files:
                            raise ValueError(f"标签源 {source_path} 缺少 known_mask 数组 {key}")
                        head_known = np.asarray(archive[key])
                        if head_known.shape != head_targets.shape or not np.isin(head_known, [0, 1]).all():
                            raise ValueError(f"逐头标签 {dimension} known_mask 必须与 targets 同形且为 0/1")
                        head_known = head_known.astype(bool)
                    elif "unknown_value" in source:
                        head_known = np.isin(head_targets, [0.0, 1.0]) & (
                            head_targets != float(source["unknown_value"])
                        )
                    elif bool(source.get("positive_only", False)):
                        head_known = head_targets == 1.0
                    elif bool(source.get("negative_labels_complete", False)):
                        head_known = np.isin(head_targets, [0.0, 1.0])
                    else:
                        raise ValueError(
                            f"逐头标签 {dimension} 未提供 known_mask；请声明 positive_only 或"
                            " negative_labels_complete，不能默认把缺失项当负例"
                        )
                    head_targets = np.nan_to_num(head_targets, nan=0.0, posinf=0.0, neginf=0.0)
                    label_targets[:, list(head_indices)] = head_targets
                    raw_known[:, list(head_indices)] = head_known
        if label_targets.shape != (len(label_ids), schema.num_classes) or raw_known.shape != label_targets.shape:
            raise ValueError(f"标签源 {source_path} 的 targets/known_mask 形状不匹配")
        if not np.isin(raw_known, [0, 1]).all():
            raise ValueError("known_mask 只能包含布尔值/0/1")
        label_known = raw_known.astype(bool)
        if np.any(label_known & ~np.isfinite(label_targets)):
            raise ValueError("已知标签值必须有限；未知项由 known_mask=false 表示")
        if np.any(label_known & ~np.isin(label_targets, [0.0, 1.0])):
            raise ValueError("已知多标签值必须为 0/1")
        if len(set(label_ids)) != len(label_ids):
            raise ValueError(f"标签源 {source_path} 的 item_ID 重复")
        code = LABEL_SOURCE_CODES[kind]
        for label_row, item_id in enumerate(label_ids):
            out_row = by_id.get(item_id)
            if out_row is None:
                continue
            for column in np.flatnonzero(label_known[label_row]):
                previous_code = int(source_kind[out_row, column])
                if previous_code and priority[
                    {1: "real", 2: "deterministic_derived", 3: "clip_pseudo"}[previous_code]
                ] == priority[kind]:
                    if targets[out_row, column] != label_targets[label_row, column]:
                        raise ValueError(
                            f"同优先级标签冲突：item_ID={item_id}, attribute_id={schema.attribute_ids[column]}"
                        )
                if not previous_code or priority[kind] > priority[
                    {1: "real", 2: "deterministic_derived", 3: "clip_pseudo"}[previous_code]
                ]:
                    targets[out_row, column] = label_targets[label_row, column]
                    known[out_row, column] = True
                    source_kind[out_row, column] = code
    targets[~known] = 0.0
    destination = resolve_config_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        item_ID=np.asarray(item_ids),
        targets=targets,
        known_mask=known,
        attribute_ids=np.asarray(schema.attribute_ids),
        label_source=source_kind,
        label_source_codes=json.dumps(LABEL_SOURCE_CODES, sort_keys=True),
    )
    return destination


def convert_original_split(
    source_path: str | Path,
    row_manifest_path: str | Path,
    output_path: str | Path,
    *,
    index_field: str = "item_ID",
) -> Path:
    """将原安全划分转换为无歧义、按 item_ID 对齐的 JSON。"""
    manifest = read_csv_rows(resolve_config_path(row_manifest_path))
    assignments = load_split_assignments(source_path, manifest, index_field=index_field)
    destination = resolve_config_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "item_id_split_v1",
        "index": "item_ID",
        "source_path": str(resolve_config_path(source_path)),
        "source_sha256": sha256_file(source_path),
        "assignments": assignments,
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)
    return destination


def import_prepared_handoff_bundle(
    features_path: str | Path,
    original_split_path: str | Path,
    attribute_labels_path: str | Path,
    schema: AttributeSchema,
    output_dir: str | Path,
    *,
    safe_split_indices_path: str | Path | None = None,
    expected_rows: int | None = 37952,
    expected_dimension: int | None = 768,
    expected_valid_shards: int | None = 19,
) -> dict[str, Path]:
    """适配已拼好的真实交接包，不重排特征或重建标签。"""
    features_file = resolve_config_path(features_path)
    split_file = resolve_config_path(original_split_path)
    labels_file = resolve_config_path(attribute_labels_path)
    for path, name in (
        (features_file, "valid_features.npy"),
        (split_file, "original_split.csv"),
        (labels_file, "attribute_labels.npz"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"真实资源包缺少 {name}：{path}")

    features = _load_feature_array(features_file, "features")
    if features.ndim != 2 or (expected_dimension is not None and features.shape[1] != expected_dimension):
        raise ValueError(
            f"valid_features.npy 应为 [N,{expected_dimension}]，实际 {features.shape}"
        )
    if expected_rows is not None and features.shape[0] != expected_rows:
        raise ValueError(f"valid_features.npy 行数为 {features.shape[0]}，期望 {expected_rows}")
    if features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError("valid_features.npy 必须为有限值 float32 矩阵")
    feature_shape = tuple(int(value) for value in features.shape)
    feature_dtype = str(features.dtype)
    feature_count = feature_shape[0]
    if isinstance(features, np.memmap) and getattr(features, "_mmap", None) is not None:
        features._mmap.close()
    del features

    split_rows = read_csv_rows(split_file)
    required_split_fields = {
        "item_ID", "idx", "feature_row", "split", "source_shard", "source_row"
    }
    if not split_rows or not required_split_fields.issubset(split_rows[0]):
        raise ValueError(
            "original_split.csv 必须包含 item_ID、idx、feature_row、split、source_shard、source_row"
        )
    if len(split_rows) != feature_count:
        raise ValueError("original_split.csv 与 valid_features.npy 行数不一致")
    try:
        ordered_rows = sorted(split_rows, key=lambda row: int(row["feature_row"]))
        feature_rows = [int(row["feature_row"]) for row in ordered_rows]
        raw_indices = [int(row["idx"]) for row in ordered_rows]
    except (TypeError, ValueError) as exc:
        raise ValueError("original_split.csv 的 idx/feature_row 必须是整数") from exc
    if feature_rows != list(range(feature_count)):
        raise ValueError("feature_row 必须连续覆盖 valid_features.npy 的 0..N-1 行")
    if len({row["item_ID"] for row in ordered_rows}) != len(ordered_rows):
        raise ValueError("original_split.csv 的 item_ID 不唯一")
    if len(set(raw_indices)) != len(raw_indices):
        raise ValueError("original_split.csv 的历史 idx 不唯一")
    split_values = {row["split"].strip().lower() for row in ordered_rows}
    if not split_values.issubset({"train", "val", "validation", "test", "excluded"}):
        raise ValueError(f"original_split.csv 含未知划分：{sorted(split_values)}")
    shard_ids = {row["source_shard"] for row in ordered_rows}
    if "00012" in shard_ids:
        raise ValueError("交接包已配对排除空分片 00012，但 original_split.csv 仍引用该分片")
    if expected_valid_shards is not None and len(shard_ids) != expected_valid_shards:
        raise ValueError(
            f"有效分片数为 {len(shard_ids)}，期望 {expected_valid_shards}；请核验交接包"
        )
    safe_split_file: Path | None = None
    if safe_split_indices_path is not None:
        safe_split_file = resolve_config_path(safe_split_indices_path)
        if not safe_split_file.is_file():
            raise FileNotFoundError(f"安全划分索引 NPZ 不存在：{safe_split_file}")
        expected_by_split = {
            "train": {
                int(row["feature_row"]) for row in ordered_rows
                if row["split"].strip().lower() == "train"
            },
            "val": {
                int(row["feature_row"]) for row in ordered_rows
                if row["split"].strip().lower() in {"val", "validation"}
            },
            "test": {
                int(row["feature_row"]) for row in ordered_rows
                if row["split"].strip().lower() == "test"
            },
            "excluded": {
                int(row["feature_row"]) for row in ordered_rows
                if row["split"].strip().lower() == "excluded"
            },
        }
        with np.load(safe_split_file, allow_pickle=False) as safe_split:
            if not set(expected_by_split).issubset(safe_split.files):
                raise ValueError("safe_split_indices.npz 必须含 train/val/test/excluded 数组")
            seen_safe_rows: set[int] = set()
            for split_name, expected_indices in expected_by_split.items():
                safe_row_indices = np.asarray(safe_split[split_name])
                if safe_row_indices.ndim != 1 or not np.issubdtype(safe_row_indices.dtype, np.integer):
                    raise ValueError(f"safe_split_indices.{split_name} 必须是一维整数 feature_row 数组")
                observed_indices = [int(value) for value in safe_row_indices.tolist()]
                if len(observed_indices) != len(set(observed_indices)):
                    raise ValueError(f"safe_split_indices.{split_name} 含重复 feature_row")
                if seen_safe_rows.intersection(observed_indices):
                    raise ValueError("safe_split_indices 的集合间存在重复 feature_row")
                seen_safe_rows.update(observed_indices)
                if set(observed_indices) != expected_indices:
                    raise ValueError(
                        f"safe_split_indices.{split_name} 与 original_split.csv 的 feature_row 不一致"
                    )
            if seen_safe_rows != set(range(feature_count)):
                raise ValueError("safe_split_indices 未完整覆盖 valid_features.npy 行")

    with np.load(labels_file, allow_pickle=False) as archive:
        required_label_fields = {
            "item_ID", "idx", "feature_row", "split", "targets", "known_mask",
            "attribute_ids", "source_code", "active_class_mask",
        }
        missing = required_label_fields - set(archive.files)
        if missing:
            raise ValueError(f"attribute_labels.npz 缺少交接字段：{sorted(missing)}")
        label_ids = [_identifier_text(value) for value in archive["item_ID"].tolist()]
        attribute_ids = [_identifier_text(value) for value in archive["attribute_ids"].tolist()]
        targets = np.asarray(archive["targets"])
        known = np.asarray(archive["known_mask"])
        source_code = np.asarray(archive["source_code"])
        active = np.asarray(archive["active_class_mask"])
        label_idx = np.asarray(archive["idx"])
        label_feature_row = np.asarray(archive["feature_row"])
        label_split = np.asarray(archive["split"]).astype(str)
    if attribute_ids != list(schema.attribute_ids):
        raise ValueError("attribute_labels.npz 的 attribute_ids 顺序不匹配 memberb 真实词表")
    expected_ids = [_identifier_text(row["item_ID"]) for row in ordered_rows]
    expected_splits = [
        "validation" if row["split"].strip().lower() in {"val", "validation"}
        else row["split"].strip().lower()
        for row in ordered_rows
    ]
    if label_ids != expected_ids:
        raise ValueError("attribute_labels.npz 的 item_ID 顺序未按 feature_row 对齐")
    if not np.array_equal(label_idx, np.asarray(raw_indices, dtype=label_idx.dtype)):
        raise ValueError("attribute_labels.npz 的 idx 与 original_split.csv 不匹配")
    if not np.array_equal(label_feature_row, np.arange(feature_count, dtype=label_feature_row.dtype)):
        raise ValueError("attribute_labels.npz 的 feature_row 与 valid_features.npy 不匹配")
    normalized_label_split = np.asarray(
        [
            "validation" if value.strip().lower() in {"val", "valid", "dev"}
            else value.strip().lower()
            for value in label_split
        ]
    )
    if not np.array_equal(normalized_label_split, np.asarray(expected_splits)):
        raise ValueError("attribute_labels.npz 的 split 与 original_split.csv 不匹配")
    if targets.shape != (feature_count, schema.num_classes):
        raise ValueError(f"targets 应为 [N,{schema.num_classes}]，实际 {targets.shape}")
    if known.shape != targets.shape or known.dtype != np.bool_:
        raise ValueError("known_mask 必须为与 targets 同形的布尔数组")
    if source_code.shape != targets.shape or not np.isin(source_code, [0, 1, 2, 3]).all():
        raise ValueError("source_code 必须为 [N,258]，且只含 0/1/2/3")
    if not np.array_equal(known, source_code > 0):
        raise ValueError("交接包 known_mask 必须且仅能标识 source_code 非零位置")
    if np.any(known & ~np.isfinite(targets)) or np.any(known & ~np.isin(targets, [0, 1])):
        raise ValueError("known_mask=true 的 targets 必须是有限 0/1")
    if np.any(~known & (targets != 0)):
        raise ValueError("交接包未知位置必须满足 targets=0，并由 known_mask=false 表示")
    if active.shape != (schema.num_classes,) or active.dtype != np.bool_:
        raise ValueError("active_class_mask 必须为 258 维布尔向量")
    if np.any(known[:, ~active]):
        raise ValueError("交接标签在 active_class_mask=false 的类别上含有已知监督")

    destination = resolve_config_path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "row_manifest.csv"
    manifest_rows = [
        {
            "idx": row["idx"],
            "item_ID": _identifier_text(row["item_ID"]),
            "feature_row": str(int(row["feature_row"])),
            "shard_id": row["source_shard"],
            "source_shard": row["source_shard"],
            "source_row": row["source_row"],
            "split": expected_splits[index],
        }
        for index, row in enumerate(ordered_rows)
    ]
    _write_csv(manifest_path, manifest_rows, list(manifest_rows[0]))
    split_assignments_path = convert_original_split(
        split_file, manifest_path, destination / "split_assignments.json", index_field="item_ID"
    )
    normalized_labels_path = destination / "attribute_labels.npz"
    np.savez_compressed(
        normalized_labels_path,
        item_ID=np.asarray(expected_ids),
        idx=label_idx,
        feature_row=label_feature_row,
        split=np.asarray(expected_splits),
        targets=np.asarray(targets, dtype=np.float32),
        known_mask=known,
        attribute_ids=np.asarray(attribute_ids),
        label_source=source_code.astype(np.uint8, copy=False),
        source_code=source_code.astype(np.uint8, copy=False),
        active_class_mask=active,
        label_source_codes=json.dumps(LABEL_SOURCE_CODES, sort_keys=True),
    )
    split_counts = dict(Counter(expected_splits))
    metadata = {
        "format": "prepared_imaterialist_handoff_v1",
        "features_path": str(features_file),
        "features_sha256": sha256_file(features_file),
        "original_split_sha256": sha256_file(split_file),
        "safe_split_indices_sha256": sha256_file(safe_split_file) if safe_split_file else None,
        "attribute_labels_sha256": sha256_file(labels_file),
        "feature_shape": list(feature_shape),
        "feature_dtype": feature_dtype,
        "attribute_ids": attribute_ids,
        "active_class_count": int(active.sum()),
        "inactive_attribute_ids": [
            attribute_ids[index] for index in np.flatnonzero(~active).tolist()
        ],
        "split_counts": split_counts,
        "known_positions_by_source_code": {
            str(code): int(np.count_nonzero(source_code == code))
            for code in np.unique(source_code).tolist()
        },
        "raw_idx_missing_count_between_min_max": int(
            max(raw_indices) - min(raw_indices) + 1 - len(set(raw_indices))
        ),
        "valid_shards": sorted(shard_ids),
        "excluded_split_item_count": split_counts.get("excluded", 0),
    }
    metadata_path = destination / "bundle_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "features": features_file,
        "row_manifest": manifest_path,
        "split": split_assignments_path,
        "labels": normalized_labels_path,
        "metadata": metadata_path,
    }


def construct_unique_sleeve_contrast_records(
    feature_rows: Sequence[int],
    item_ids: Sequence[str],
    positive_targets: np.ndarray,
    schema: AttributeSchema,
    split: str,
    *,
    source_weight: float = 1.0,
    loss: str = "",
    record_origin: str = "",
) -> list[dict[str, Any]]:
    """Apply train_12_heads.core_targets: exactly one source positive in the fixed three-class core."""
    if len(feature_rows) != len(item_ids):
        raise ValueError("feature_rows/item_ids 数量不一致")
    matrix = np.asarray(positive_targets)
    if matrix.shape != (len(item_ids), schema.num_classes):
        raise ValueError("袖长条件构造数组必须按本集合行为 [N,258]")
    if not np.isin(matrix, [0, 1, False, True]).all():
        raise ValueError("袖长条件构造数组必须为显式 0/1 正例 mask")
    if not np.isfinite(source_weight) or source_weight < 0:
        raise ValueError("袖长条件 source_weight 必须有限且非负")
    core_indices = [schema.attribute_ids.index(value) for value in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS]
    if any(schema.attribute_dimensions[index] != "sleeve_length" for index in core_indices):
        raise ValueError("条件袖长三类与真实词表的袖长头映射不一致")
    split_name = "validation" if str(split).lower() in {"val", "valid", "dev"} else str(split).lower()
    if split_name not in {"train", "validation", "test"}:
        raise ValueError(f"不支持的条件袖长 split：{split}")
    records: list[dict[str, Any]] = []
    for local_row, feature_row in enumerate(feature_rows):
        positive_positions = np.flatnonzero(matrix[local_row, core_indices])
        # 与 train_12_heads.py 的 core_targets 一致：sum(a)==1，否则输出 -1。
        if len(positive_positions) != 1:
            continue
        source_positive = CONDITIONAL_SLEEVE_ATTRIBUTE_IDS[int(positive_positions[0])]
        record = {
            "feature_row": int(feature_row),
            "item_ID": _identifier_text(item_ids[local_row]),
            "source_positive": source_positive,
            "reliable_contrast_classes": [
                attribute_id for attribute_id in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS
                if attribute_id != source_positive
            ],
            "scope": CONDITIONAL_SLEEVE_SCOPE,
            "source_weight": float(source_weight),
            "loss": str(loss),
            "safe_split": split_name,
        }
        if record_origin:
            record["record_origin"] = record_origin
        records.append(record)
    return records


def convert_derived_contrast_supervision(
    parquet_path: str | Path,
    row_manifest_path: str | Path,
    split_assignments_path: str | Path,
    labels_path: str | Path,
    schema: AttributeSchema,
    output_path: str | Path,
    *,
    training_arrays_path: str | Path,
    safe_split_indices_path: str | Path,
    training_script_path: str | Path,
    expected_train_record_count: int = EXPECTED_TRAIN_CONDITIONAL_SLEEVE_RECORDS,
) -> Path:
    """核对原训练规则和 parquet，再按原 split 为三集合构造袖长条件状态。"""
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError(
            "读取 derived_contrast_supervision.parquet 需要安装 pyarrow"
        ) from exc
    source_path = resolve_config_path(parquet_path)
    table = parquet.read_table(source_path)
    required = {
        "feature_index", "item_ID", "source_positive", "reliable_contrast_classes",
        "scope", "source_weight", "loss", "safe_split",
    }
    if not required.issubset(table.column_names):
        raise ValueError(f"对照监督 parquet 缺少字段：{sorted(required - set(table.column_names))}")
    manifest = read_csv_rows(resolve_config_path(row_manifest_path))
    if not manifest:
        raise ValueError("row_manifest 为空")
    by_feature_row = {int(row["feature_row"]): row for row in manifest}
    id_by_feature_row = {
        int(row["feature_row"]): _identifier_text(row["item_ID"]) for row in manifest
    }
    feature_row_by_id = {item_id: feature_row for feature_row, item_id in id_by_feature_row.items()}
    if len(by_feature_row) != len(manifest) or len(feature_row_by_id) != len(manifest):
        raise ValueError("row_manifest 的 feature_row/item_ID 不唯一")
    split_assignment_file = resolve_config_path(split_assignments_path)
    assignments_payload = json.loads(split_assignment_file.read_text(encoding="utf-8"))
    assignments = assignments_payload.get("assignments")
    if not isinstance(assignments, Mapping):
        raise ValueError("split_assignments 必须是 canonical item_ID JSON")
    with np.load(resolve_config_path(labels_path), allow_pickle=False) as archive:
        ids = [_identifier_text(value) for value in archive["item_ID"].tolist()]
        label_targets = np.asarray(archive["targets"], dtype=np.float32)
        label_known = np.asarray(archive["known_mask"], dtype=bool)
        source_key = "label_source" if "label_source" in archive.files else "source_code"
        label_source = np.asarray(archive[source_key], dtype=np.uint8)
        label_ids = [_identifier_text(value) for value in archive["attribute_ids"].tolist()]
    if label_ids != list(schema.attribute_ids):
        raise ValueError("对照监督标签顺序与真实 12 头词表不一致")
    labels_by_id = {item_id: row for row, item_id in enumerate(ids)}
    if len(labels_by_id) != len(ids) or set(labels_by_id) != set(feature_row_by_id):
        raise ValueError("attribute_labels.item_ID 与 row_manifest 不一致")
    training_arrays_file = resolve_config_path(training_arrays_path)
    safe_split_file = resolve_config_path(safe_split_indices_path)
    training_script_file = resolve_config_path(training_script_path)
    for required_path, description in (
        (training_arrays_file, "training_arrays.npz"),
        (safe_split_file, "safe_split_indices.npz"),
        (training_script_file, "train_12_heads.py"),
    ):
        if not required_path.is_file():
            raise FileNotFoundError(f"缺少袖长条件规则来源 {description}：{required_path}")
    script_text = training_script_file.read_text(encoding="utf-8")
    if "def core_targets(y,core):" not in script_text or "a.sum(1)==1" not in script_text:
        raise ValueError("train_12_heads.py 的 core_targets 规则与已核验的唯一三类正例规则不一致")
    core_indices = [schema.attribute_ids.index(value) for value in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS]
    trusted_positive = (
        np.isin(label_source, [LABEL_SOURCE_CODES["real"], LABEL_SOURCE_CODES["deterministic_derived"]])
        & label_known
        & (label_targets >= 0.5)
    )
    label_row_by_feature = {
        feature_row: labels_by_id[item_id]
        for feature_row, item_id in id_by_feature_row.items()
    }

    def trusted_rows_for(feature_rows: Sequence[int]) -> np.ndarray:
        label_rows = [label_row_by_feature[int(feature_row)] for feature_row in feature_rows]
        return trusted_positive[label_rows]

    with np.load(training_arrays_file, allow_pickle=False) as arrays, np.load(
        safe_split_file, allow_pickle=False
    ) as safe:
        train_rows = np.asarray(arrays["train"], dtype=np.int64)
        validation_rows = np.asarray(arrays["val"], dtype=np.int64)
        if not np.array_equal(train_rows, np.asarray(safe["train"], dtype=np.int64)):
            raise ValueError("training_arrays.train 顺序与 safe_split_indices.train 不一致")
        if not np.array_equal(validation_rows, np.asarray(safe["val"], dtype=np.int64)):
            raise ValueError("training_arrays.val 顺序与 safe_split_indices.val 不一致")
        gt_train = np.asarray(arrays["gt_train"], dtype=bool)
        gt_validation = np.asarray(arrays["gt_val"], dtype=bool)
        if gt_train.shape != (len(train_rows), schema.num_classes):
            raise ValueError("training_arrays.gt_train 维度与 12 头词表不一致")
        if gt_validation.shape != (len(validation_rows), schema.num_classes):
            raise ValueError("training_arrays.gt_val 维度与 12 头词表不一致")
        test_rows = np.asarray(safe["test"], dtype=np.int64)
    if not np.array_equal(gt_train[:, core_indices], trusted_rows_for(train_rows)[:, core_indices]):
        raise ValueError("training_arrays.gt_train 袖长三类与可信逐图真值不一致")
    if not np.array_equal(
        gt_validation[:, core_indices], trusted_rows_for(validation_rows)[:, core_indices]
    ):
        raise ValueError("training_arrays.gt_val 袖长三类与可信逐图真值不一致")
    if len(set(test_rows.tolist())) != len(test_rows) or any(
        int(feature_row) not in id_by_feature_row for feature_row in test_rows
    ):
        raise ValueError("safe_split_indices.test 含重复或无映射 feature_row")
    for feature_rows, split_name in (
        (train_rows, "train"),
        (validation_rows, "validation"),
        (test_rows, "test"),
    ):
        for feature_row in feature_rows.tolist():
            item_id = id_by_feature_row[int(feature_row)]
            assigned = str(assignments.get(item_id, "")).strip().lower()
            assigned = "validation" if assigned in {"val", "valid", "dev"} else assigned
            if assigned != split_name:
                raise ValueError(f"safe split 与正式 item_ID 划分不一致：{item_id}")
    records: list[dict[str, Any]] = []
    seen_feature_rows: set[int] = set()
    for raw in table.to_pylist():
        feature_row = int(raw["feature_index"])
        item_id = _identifier_text(raw["item_ID"])
        manifest_row = by_feature_row.get(feature_row)
        if manifest_row is None or _identifier_text(manifest_row["item_ID"]) != item_id:
            raise ValueError(f"对照监督 feature_index/item_ID 错位：{feature_row}/{item_id}")
        split = str(raw["safe_split"]).strip().lower()
        split = "validation" if split in {"val", "valid", "dev"} else split
        if assignments.get(item_id) != split:
            raise ValueError(f"对照监督划分与正式划分不一致：item_ID={item_id}")
        positive_id = str(raw["source_positive"])
        try:
            positive_index = schema.attribute_ids.index(positive_id)
        except ValueError as exc:
            raise ValueError(f"对照正类不在真实词表：{positive_id}") from exc
        dimension = schema.attribute_dimensions[positive_index]
        if dimension != "sleeve_length":
            raise ValueError(f"当前交接包只声明 sleeve_length 条件对照，收到 {dimension}")
        contrasts = json.loads(raw["reliable_contrast_classes"])
        if not isinstance(contrasts, list) or len(contrasts) != 2:
            raise ValueError("袖长条件对照必须列出两个 reliable_contrast_classes")
        if (
            positive_id not in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS
            or set(contrasts) != set(CONDITIONAL_SLEEVE_ATTRIBUTE_IDS) - {positive_id}
        ):
            raise ValueError("袖长对照类必须与 source_positive 不同且彼此唯一")
        if str(raw["scope"]) != CONDITIONAL_SLEEVE_SCOPE:
            raise ValueError("parquet scope 与已核验的三类袖长条件规则不一致")
        contrast_indices: list[int] = []
        for attribute_id in contrasts:
            if attribute_id not in schema.attribute_ids:
                raise ValueError(f"对照类不在真实词表：{attribute_id}")
            index = schema.attribute_ids.index(attribute_id)
            if schema.attribute_dimensions[index] != dimension:
                raise ValueError("可靠对照类必须与 source_positive 同属袖长头")
            contrast_indices.append(index)
        label_row = labels_by_id.get(item_id)
        if label_row is None or not label_known[label_row, positive_index] or label_targets[label_row, positive_index] != 1:
            raise ValueError(f"source_positive 未被 attribute_labels.npz 真实/派生标签支持：{item_id}")
        if label_source[label_row, positive_index] not in {1, 2}:
            raise ValueError(f"source_positive 来源不是可靠真实/派生标签：{item_id}")
        if any(label_known[label_row, index] and label_targets[label_row, index] == 1 for index in contrast_indices):
            raise ValueError(f"可靠对照类与逐图正例冲突：{item_id}")
        if feature_row in seen_feature_rows:
            raise ValueError(f"对照监督 feature_index 重复：{feature_row}")
        source_weight = float(raw["source_weight"])
        if not np.isfinite(source_weight) or source_weight < 0:
            raise ValueError(f"对照监督 source_weight 必须有限且非负：{item_id}")
        seen_feature_rows.add(feature_row)
        records.append(
            {
                "feature_row": feature_row,
                "item_ID": item_id,
                "source_positive": positive_id,
                "reliable_contrast_classes": [str(value) for value in contrasts],
                "scope": str(raw["scope"]),
                "source_weight": source_weight,
                "loss": str(raw["loss"]),
                "safe_split": split,
            }
        )
    if any(record["safe_split"] != "train" for record in records):
        raise ValueError("原 derived_contrast_supervision.parquet 必须全部属于 train")
    train_item_ids = [id_by_feature_row[int(row)] for row in train_rows]
    source_weights = {float(record["source_weight"]) for record in records}
    source_losses = {str(record["loss"]) for record in records}
    if len(source_weights) != 1 or len(source_losses) != 1:
        raise ValueError("原训练 parquet 的 source_weight/loss 不统一，不能为新 split 推定该元数据")
    train_expected = construct_unique_sleeve_contrast_records(
        train_rows,
        train_item_ids,
        gt_train,
        schema,
        "train",
        source_weight=next(iter(source_weights)),
        loss=next(iter(source_losses)),
        record_origin="training_arrays.gt_train",
    )

    def record_signature(record: Mapping[str, Any]) -> tuple[Any, ...]:
        alternatives = record["reliable_contrast_classes"]
        if isinstance(alternatives, str):
            alternatives = json.loads(alternatives)
        return (
            int(record.get("feature_row", record.get("feature_index"))),
            _identifier_text(record["item_ID"]),
            str(record["source_positive"]),
            frozenset(_identifier_text(value) for value in alternatives),
            str(record["scope"]),
            str(record["safe_split"]).lower(),
        )

    actual_train_signatures = {record_signature(record) for record in records}
    expected_train_signatures = {record_signature(record) for record in train_expected}
    if (
        len(records) != expected_train_record_count
        or len(train_expected) != expected_train_record_count
        or actual_train_signatures != expected_train_signatures
    ):
        missing = expected_train_signatures - actual_train_signatures
        extra = actual_train_signatures - expected_train_signatures
        raise ValueError(
            "原训练集条件对照与 train_12_heads.py/training_arrays 不一致："
            f"parquet={len(records)}, rule={len(train_expected)}, "
            f"missing={len(missing)}, extra={len(extra)}, "
            f"expected={expected_train_record_count}"
        )

    validation_item_ids = [id_by_feature_row[int(row)] for row in validation_rows]
    test_item_ids = [id_by_feature_row[int(row)] for row in test_rows]
    validation_records = construct_unique_sleeve_contrast_records(
        validation_rows,
        validation_item_ids,
        gt_validation,
        schema,
        "validation",
        source_weight=next(iter(source_weights)),
        loss=next(iter(source_losses)),
        record_origin="training_arrays.gt_val",
    )
    test_records = construct_unique_sleeve_contrast_records(
        test_rows,
        test_item_ids,
        trusted_rows_for(test_rows),
        schema,
        "test",
        source_weight=next(iter(source_weights)),
        loss=next(iter(source_losses)),
        record_origin="attribute_labels.trusted_positive",
    )
    all_records = records + validation_records + test_records
    if len({record["item_ID"] for record in all_records}) != len(all_records):
        raise ValueError("条件袖长 train/validation/test 记录存在重复 item_ID")
    payload = {
        "format": "conditional_attribute_contrast_v1",
        "source_path": str(source_path),
        "source_sha256": sha256_file(source_path),
        "training_script_path": str(training_script_file),
        "training_script_sha256": sha256_file(training_script_file),
        "training_arrays_sha256": sha256_file(training_arrays_file),
        "safe_split_indices_sha256": sha256_file(safe_split_file),
        "attribute_labels_sha256": sha256_file(labels_path),
        "split_assignments_sha256": sha256_file(split_assignment_file),
        "record_count": len(all_records),
        "record_count_by_split": {
            "train": len(records),
            "validation": len(validation_records),
            "test": len(test_records),
        },
        "train_rule_verification": {
            "rule": "train_12_heads.py::core_targets keeps rows with exactly one positive in the three-class sleeve core",
            "expected_record_count": expected_train_record_count,
            "parquet_record_count": len(records),
            "training_array_record_count": len(train_expected),
            "exact_parquet_match": True,
        },
        "scope": "仅 sleeve_length 的 Sleeveless/Short Sleeves/Long Sleeved 三类条件对照",
        "records": all_records,
    }
    destination = resolve_config_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)
    return destination


def prepare_from_config(config_path: str | Path) -> dict[str, str]:
    """运行完整转换；正式划分和清洗标签缺失时明确失败，不生成替代数据。"""
    path = resolve_config_path(config_path)
    config = json.loads(path.read_text(encoding="utf-8"))
    data = config.get("data", {})
    resource_bundle = data.get("resource_bundle")
    if resource_bundle:
        for field in (
            "features", "original_split", "safe_split_indices", "attribute_labels",
            "training_arrays", "training_script", "derived_contrast_supervision"
        ):
            if not resource_bundle.get(field):
                raise FileNotFoundError(f"真实交接包配置缺少 data.resource_bundle.{field}")
            if not resolve_config_path(resource_bundle[field]).is_file():
                raise FileNotFoundError(
                    f"真实交接资源未找到 data.resource_bundle.{field}: "
                    f"{resource_bundle[field]}"
                )
        if not data.get("vocabulary_path") or not resolve_config_path(data["vocabulary_path"]).is_file():
            raise FileNotFoundError("真实 memberb 12 头词表尚未提供 data.vocabulary_path")
        if not data.get("prepared_output_dir"):
            raise FileNotFoundError("缺少 data.prepared_output_dir")
        schema = AttributeSchema.from_files(resolve_config_path(data["vocabulary_path"]))
        bundle = import_prepared_handoff_bundle(
            resource_bundle["features"],
            resource_bundle["original_split"],
            resource_bundle["attribute_labels"],
            schema,
            data["prepared_output_dir"],
            safe_split_indices_path=resource_bundle["safe_split_indices"],
            expected_rows=data.get("expected_effective_rows", 37952),
            expected_dimension=data.get("expected_feature_dimension", 768),
            expected_valid_shards=data.get("expected_valid_shards", 19),
        )
        conditional = convert_derived_contrast_supervision(
            resource_bundle["derived_contrast_supervision"],
            bundle["row_manifest"],
            bundle["split"],
            bundle["labels"],
            schema,
            resolve_config_path(data["prepared_output_dir"])
            / "conditional_contrast_supervision.json",
            training_arrays_path=resource_bundle["training_arrays"],
            safe_split_indices_path=resource_bundle["safe_split_indices"],
            training_script_path=resource_bundle["training_script"],
        )
        return {**{key: str(value) for key, value in bundle.items()}, "conditional_contrast": str(conditional)}

    for key in ("original_split", "label_sources", "vocabulary_path", "prepared_output_dir"):
        if not data.get(key):
            raise FileNotFoundError(f"准备配置缺少必需正式输入 data.{key}")
    if data.get("shards"):
        shards = data["shards"]
    elif data.get("shards_manifest"):
        shard_list_path = resolve_config_path(data["shards_manifest"])
        if not shard_list_path.is_file():
            raise FileNotFoundError(f"特征分片清单尚未交付：{shard_list_path}")
        shards = read_csv_rows(shard_list_path)
    else:
        raise FileNotFoundError("准备配置缺少 data.shards 或 data.shards_manifest")
    if not data.get("label_sources"):
        raise FileNotFoundError("尚未提供正式清洗标签 data.label_sources；不生成替代标签")
    # 在创建大矩阵前先验证正式划分、词表及清洗标签均已交付。
    for required_path in [data["original_split"], data["vocabulary_path"]] + [
        source["path"] for source in data["label_sources"]
    ]:
        if not resolve_config_path(required_path).is_file():
            raise FileNotFoundError(f"正式划分/清洗标签/真实词表尚未交付：{required_path}")
    for entry in shards:
        for field in ("features", "row_manifest"):
            if not resolve_config_path(entry[field]).is_file():
                raise FileNotFoundError(f"尚未交付特征分片：{entry[field]}")
    schema = AttributeSchema.from_files(resolve_config_path(data["vocabulary_path"]))
    output = data["prepared_output_dir"]
    output_dir = resolve_config_path(output)
    merged_features, manifest = convert_feature_shards(
        shards,
        output_dir / "features.npy",
        output_dir / "row_manifest.csv",
        excluded_shard_ids=data.get("excluded_shard_ids", ["00012"]),
        expected_valid_shards=data.get("expected_valid_shards", 19),
        expected_effective_rows=data.get("expected_effective_rows", 37952),
    )
    split = convert_original_split(
        data["original_split"],
        manifest,
        output_dir / "split_assignments.json",
        index_field=data.get("split_index_field", "item_ID"),
    )
    labels = convert_attribute_labels(
        data["label_sources"],
        manifest,
        schema,
        output_dir / "attribute_labels.npz",
    )
    return {"features": str(merged_features), "row_manifest": str(manifest), "split": str(split), "labels": str(labels)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="外部 JSON 准备配置")
    args = parser.parse_args()
    for name, path in prepare_from_config(args.config).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
