"""真实特征、属性标签与正式划分的可复用转换入口。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .data_interface import (
    _load_feature_array,
    _identifier_text,
    load_split_assignments,
    read_csv_rows,
    resolve_config_path,
    sha256_file,
)
from .schema import AttributeSchema


LABEL_SOURCE_CODES = {"unknown": 0, "real": 1, "deterministic_derived": 2, "clip_pseudo": 3}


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


def prepare_from_config(config_path: str | Path) -> dict[str, str]:
    """运行完整转换；正式划分和清洗标签缺失时明确失败，不生成替代数据。"""
    path = resolve_config_path(config_path)
    config = json.loads(path.read_text(encoding="utf-8"))
    data = config.get("data", {})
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
