"""Kaggle 路径、iMaterialist 行映射和监督隔离缓存接口。"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch

from .schema import AttributeSchema


def resolve_config_path(value: str | os.PathLike[str]) -> Path:
    """展开配置中的环境变量；禁止把当前机器路径写入代码。"""
    raw = os.path.expandvars(os.fspath(value))
    unresolved = re.findall(r"\$\{[^}]+\}|%[^%]+%", raw)
    if unresolved:
        raise ValueError(f"配置路径包含未设置的环境变量：{', '.join(unresolved)}")
    return Path(raw).expanduser().resolve()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _identifier_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.generic):
        return str(value.item())
    return str(value)


def _load_feature_array(path: Path, key: str = "features") -> np.ndarray:
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r")
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive.files:
                raise KeyError(f"特征 NPZ 缺少 {key!r} 数组：{path}")
            array = archive[key]
    elif path.suffix in {".pt", ".pth"}:
        value = torch.load(path, map_location="cpu", weights_only=True)
        array = value[key] if isinstance(value, Mapping) else value
        array = array.detach().cpu().numpy() if isinstance(array, torch.Tensor) else np.asarray(array)
    else:
        raise ValueError("特征文件须为 .npy、.npz 或 .pt")
    if array.ndim != 2:
        raise ValueError(f"图库特征必须是二维矩阵，实际 shape={array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("图库特征含 NaN/Inf")
    return array


def load_reference_token_array(path: str | Path, key: str = "image_tokens") -> np.ndarray:
    """加载可选的官方 VTE image-token 缓存 [N,L,vision_width]。"""
    source = resolve_config_path(path)
    if source.suffix == ".npy":
        array = np.load(source, mmap_mode="r")
    elif source.suffix == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            if key not in archive.files:
                raise KeyError(f"token NPZ 缺少 {key!r} 数组")
            array = archive[key]
    elif source.suffix in {".pt", ".pth"}:
        payload = torch.load(source, map_location="cpu", weights_only=True)
        array = payload[key] if isinstance(payload, Mapping) else payload
        array = array.detach().cpu().numpy() if isinstance(array, torch.Tensor) else np.asarray(array)
    else:
        raise ValueError("VTE token 文件须为 .npy、.npz 或 .pt")
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError("官方 VTE token 必须是有限的 [N,L,vision_width] 数组")
    return array


@dataclass
class IMaterialistBundle:
    """有效样本按 cache_row 连续排列，原始 idx/item_ID/feature_row 原样保留。"""

    features: torch.Tensor
    item_ids: tuple[str, ...]
    row_manifest: tuple[dict[str, str], ...]
    labels: torch.Tensor | None
    label_known_mask: torch.Tensor | None
    original_split: Any
    excluded_item_ids: tuple[str, ...]
    excluded_row_manifest: tuple[dict[str, str], ...]


def load_attribute_labels(
    label_path: str | Path,
    schema: AttributeSchema,
    item_ids: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, str]]:
    """按 ID 延迟读取标签；缺少的图像行返回全未知，而不是负例。"""
    with np.load(resolve_config_path(label_path), allow_pickle=False) as label_archive:
        for field in ("item_ID", "targets", "known_mask", "attribute_ids"):
            if field not in label_archive.files:
                raise KeyError(f"标签 NPZ 缺少必需数组 {field!r}")
        label_ids = [_identifier_text(value) for value in label_archive["item_ID"].tolist()]
        label_targets = np.asarray(label_archive["targets"], dtype=np.float32)
        raw_label_known = np.asarray(label_archive["known_mask"])
        label_attribute_ids = [
            _identifier_text(value) for value in label_archive["attribute_ids"].tolist()
        ]
    if raw_label_known.dtype != np.bool_ and not np.isin(raw_label_known, [0, 1]).all():
        raise ValueError("known_mask 必须是布尔值或严格的 0/1")
    label_known = raw_label_known.astype(bool, copy=False)
    if label_attribute_ids != list(schema.attribute_ids):
        raise ValueError("标签 attribute_ids 顺序与 memberb 真实词表不一致")
    if label_targets.shape != label_known.shape or label_targets.shape != (
        len(label_ids), schema.num_classes
    ):
        raise ValueError("targets/known_mask 必须为 [label_rows,258]")
    if len(set(label_ids)) != len(label_ids):
        raise ValueError("标签 item_ID 不唯一")
    if np.any(label_known & ~np.isfinite(label_targets)):
        raise ValueError("known_mask=true 的标签值必须有限")
    if np.any(label_known & ~np.isin(label_targets, [0.0, 1.0])):
        raise ValueError("已知属性标签必须为 0/1；未知项必须由 known_mask=false 表示")
    label_by_id = {item_id: index for index, item_id in enumerate(label_ids)}
    mapped_targets = np.zeros((len(item_ids), schema.num_classes), dtype=np.float32)
    mapped_known = np.zeros((len(item_ids), schema.num_classes), dtype=bool)
    for row_index, item_id in enumerate(item_ids):
        label_row = label_by_id.get(item_id)
        if label_row is not None:
            mapped_targets[row_index] = label_targets[label_row]
            mapped_known[row_index] = label_known[label_row]
    return (
        torch.from_numpy(mapped_targets),
        torch.from_numpy(mapped_known),
        {item_id: str(index) for item_id, index in label_by_id.items()},
    )


def load_imaterialist_bundle(
    config: Mapping[str, Any],
    schema: AttributeSchema,
    *,
    include_labels: bool = True,
) -> IMaterialistBundle:
    """按原始行清单加载特征和显式标签 mask，不推断缺失值为负例。"""
    paths = config["data"]
    rows = read_csv_rows(resolve_config_path(paths["row_manifest"]))
    required = {
        "idx",
        "item_ID",
        "feature_row",
        paths.get("shard_column", "shard_id"),
    }
    if not paths.get("reference_token_features"):
        required.add(paths.get("image_path_column", "image_path"))
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"row_manifest 必须包含列：{sorted(required)}")
    if len({row["item_ID"] for row in rows}) != len(rows):
        raise ValueError("row_manifest 的 item_ID 不唯一")
    shard_column = paths.get("shard_column", "shard_id")
    excluded_shards = {str(item) for item in paths.get("excluded_shard_ids", ["00012"])}
    excluded = [row for row in rows if row[shard_column] in excluded_shards]
    retained = [row for row in rows if row[shard_column] not in excluded_shards]
    if not retained:
        raise ValueError("排除配置移除了全部样本")
    features_path = resolve_config_path(paths["features"])
    feature_array = _load_feature_array(features_path, paths.get("feature_key", "features"))
    feature_rows = [int(row["feature_row"]) for row in retained]
    if min(feature_rows) < 0 or max(feature_rows) >= feature_array.shape[0]:
        raise ValueError("feature_row 超出特征矩阵边界")
    if len(set(feature_rows)) != len(feature_rows):
        raise ValueError("retained feature_row 必须唯一")
    expected = int(paths.get("expected_effective_rows", 37952))
    if len(retained) != expected:
        raise ValueError(
            f"排除 shard {sorted(excluded_shards)} 后有效行数为 {len(retained)}，期望 {expected}；"
            "请核实对应特征和标签分片，不会自动构造替代划分。"
        )

    for cache_row, row in enumerate(retained):
        row["cache_row"] = str(cache_row)
        row["original_feature_row"] = row["feature_row"]
    split_path = resolve_config_path(paths["original_split"])
    if not split_path.is_file():
        raise FileNotFoundError(
            f"原始 12 头数据划分文件尚未提供：{split_path}；不创建随机/替代正式划分。"
        )
    if split_path.suffix.lower() == ".csv":
        split_payload: Any = read_csv_rows(split_path)
        if not split_payload:
            raise ValueError("原始划分 CSV 为空")
    elif split_path.suffix.lower() == ".json":
        split_payload = json.loads(split_path.read_text(encoding="utf-8"))
        if not isinstance(split_payload, (dict, list)):
            raise ValueError("原始划分 JSON 必须是对象或列表")
    else:
        raise ValueError("原始划分文件当前支持 JSON 或 CSV，按原格式读取")
    mapped_targets = mapped_known = None
    if include_labels:
        mapped_targets, mapped_known, label_rows = load_attribute_labels(
            paths["labels"], schema, [row["item_ID"] for row in retained]
        )
        for row in retained:
            row["label_row"] = label_rows.get(row["item_ID"], "")
    return IMaterialistBundle(
        features=torch.from_numpy(np.asarray(feature_array[feature_rows], dtype=np.float32)),
        item_ids=tuple(row["item_ID"] for row in retained),
        row_manifest=tuple(retained),
        labels=mapped_targets,
        label_known_mask=mapped_known,
        original_split=split_payload,
        excluded_item_ids=tuple(row["item_ID"] for row in excluded),
        excluded_row_manifest=tuple(excluded),
    )


class ResumableCache:
    """保留 metadata 校验、原子分批落盘和已完成 shard 复用。"""

    def __init__(self, root: str | Path, metadata: Mapping[str, Any], reuse: bool = True):
        self.root = Path(root)
        self.metadata = dict(metadata)
        self.reuse = reuse
        self.root.mkdir(parents=True, exist_ok=True)
        metadata_path = self.root / "metadata.json"
        if metadata_path.exists():
            prior = json.loads(metadata_path.read_text(encoding="utf-8"))
            if prior != self.metadata:
                raise ValueError("缓存 metadata 与当前模型/词表/数据划分不匹配")
        else:
            temporary = metadata_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(self.metadata, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            temporary.replace(metadata_path)

    def shard_path(self, group: str, shard_index: int) -> Path:
        path = self.root / group / f"part-{shard_index:06d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def is_complete(self, group: str, shard_index: int) -> bool:
        return self.reuse and self.shard_path(group, shard_index).is_file()

    def save(self, group: str, shard_index: int, payload: Mapping[str, Any]) -> Path:
        destination = self.shard_path(group, shard_index)
        if self.is_complete(group, shard_index):
            return destination
        temporary = destination.with_suffix(".pt.tmp")
        torch.save(dict(payload), temporary)
        temporary.replace(destination)
        return destination


def build_model_input_shard(
    query_ids: Sequence[str],
    text_features: torch.Tensor,
    reference_attributes: torch.Tensor,
    topk_indices: torch.Tensor,
    original_scores: torch.Tensor,
    gallery_attributes: torch.Tensor,
    trained_class_mask: torch.Tensor,
    gallery_item_ids: Sequence[str],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """只由冻结模型结果创建推理输入；不接受标签参数。"""
    if topk_indices.ndim != 2 or original_scores.shape != topk_indices.shape:
        raise ValueError("topk_indices/original_scores 必须为 [B,K]")
    if topk_indices.shape[1] < 1:
        raise ValueError("候选图数量 K 必须大于 0")
    if len(query_ids) != topk_indices.shape[0]:
        raise ValueError("query_ids batch 不匹配")
    if topk_indices.min().item() < 0 or topk_indices.max().item() >= len(gallery_item_ids):
        raise ValueError("Top-K 索引超出图库行范围")
    if gallery_attributes.shape != (len(gallery_item_ids), 258):
        raise ValueError("gallery_attributes 必须按词表顺序为 [N,258]")
    if trained_class_mask.shape != (258,):
        raise ValueError("trained_class_mask 必须为真实 258 类静态模型掩码")
    candidate_attributes = gallery_attributes.index_select(
        0, topk_indices.to(gallery_attributes.device).reshape(-1)
    ).reshape(
        topk_indices.shape[0], topk_indices.shape[1], gallery_attributes.shape[-1]
    )
    model_inputs = {
        "query_ids": tuple(str(value) for value in query_ids),
        "text_features": text_features.detach().cpu().float(),
        "reference_attributes": reference_attributes.detach().cpu().float(),
        "candidate_attributes": candidate_attributes.detach().cpu().float(),
        "original_scores": original_scores.detach().cpu().float(),
        "attribute_valid_mask": trained_class_mask.detach().cpu().bool().expand(
            topk_indices.shape[0], -1
        ).clone(),
        "candidate_valid_mask": torch.ones_like(topk_indices, dtype=torch.bool).cpu(),
        "topk_indices": topk_indices.detach().cpu().long(),
    }
    mapping = {
        "query_ids": tuple(str(value) for value in query_ids),
        "candidate_item_ids": tuple(
            tuple(str(gallery_item_ids[index]) for index in row)
            for row in topk_indices.detach().cpu().tolist()
        ),
    }
    return model_inputs, mapping


def parse_id_list(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return tuple(str(item) for item in parsed)
    except json.JSONDecodeError:
        pass
    return tuple(item.strip() for item in value.split(";") if item.strip())


def build_constraint_supervision(
    rows: Sequence[Mapping[str, str]],
    query_ids: Sequence[str],
    candidate_item_ids: Sequence[Sequence[str]],
    labels_by_id: Mapping[str, torch.Tensor],
    known_by_id: Mapping[str, torch.Tensor],
    schema: AttributeSchema,
) -> dict[str, torch.Tensor]:
    """从显式 query 操作和显式 known mask 构造损失监督；缺失标签保留未知。"""
    batch, candidates = len(query_ids), len(candidate_item_ids[0]) if query_ids else 0
    if len(candidate_item_ids) != batch or any(len(row) != candidates for row in candidate_item_ids):
        raise ValueError("candidate_item_ids 必须为等长 [B,K] 列表")
    heads, classes = schema.num_heads, schema.num_classes
    operations = {"modify": 0, "add": 1, "remove": 2, "keep": 3, "unspecified": 4}
    per_query: dict[str, list[Mapping[str, str]]] = {str(query_id): [] for query_id in query_ids}
    for row in rows:
        query_id = str(row["query_id"])
        if query_id in per_query:
            per_query[query_id].append(row)
    operation_targets = torch.full((batch, heads), -1, dtype=torch.long)
    operation_mask = torch.zeros((batch, heads), dtype=torch.bool)
    value_targets = torch.zeros((batch, classes), dtype=torch.float32)
    value_mask = torch.zeros((batch, classes), dtype=torch.bool)
    satisfied = torch.zeros((batch, candidates), dtype=torch.float32)
    candidate_mask = torch.zeros((batch, candidates), dtype=torch.bool)
    attr_satisfaction = torch.zeros((batch, candidates, heads), dtype=torch.float32)
    attr_mask = torch.zeros((batch, candidates, heads), dtype=torch.bool)
    candidate_pair_mask = torch.zeros((batch, candidates, candidates), dtype=torch.bool)

    for qi, query_id in enumerate(query_ids):
        constraints: list[tuple[int, str, tuple[int, ...], tuple[int, ...]]] = []
        for row in per_query.get(str(query_id), []):
            dimension = row["dimension"]
            if dimension not in schema.dimensions:
                raise ValueError(f"query 使用未知属性头 {dimension!r}")
            head_idx = schema.dimensions.index(dimension)
            op = row["operation"].strip().lower()
            if op not in operations:
                raise ValueError(f"未知操作类型：{op}")
            if operation_mask[qi, head_idx]:
                raise ValueError(
                    f"query {query_id} 的 {dimension} 头包含多个操作；该模型暂不压缩复杂组合"
                )
            operation_targets[qi, head_idx] = operations[op]
            operation_mask[qi, head_idx] = True
            target_ids = parse_id_list(row.get("target_attribute_ids"))
            keep_ids = parse_id_list(row.get("keep_attribute_ids"))
            target_indices = tuple(schema.attribute_ids.index(item) for item in target_ids)
            keep_indices = tuple(schema.attribute_ids.index(item) for item in keep_ids)
            if any(schema.attribute_dimensions[index] != dimension for index in target_indices + keep_indices):
                raise ValueError("query attribute_id 与声明的 dimension 不一致")
            if op in {"modify", "add", "remove"} and not target_indices:
                raise ValueError(f"{op} 操作必须提供 target_attribute_ids")
            if op == "keep" and not keep_indices:
                # 无显式目标值时对整头已标注状态做一致性比较；未知位置依旧不计入判断。
                keep_indices = schema.head_indices[head_idx]
            for index in target_indices:
                value_targets[qi, index] = 1.0
                value_mask[qi, index] = True
            constraints.append((head_idx, op, target_indices, keep_indices))

        for ci, candidate_id in enumerate(candidate_item_ids[qi]):
            ref_id = next(
                (row.get("reference_item_ID", "") for row in per_query.get(str(query_id), [])), ""
            )
            if not ref_id or ref_id not in labels_by_id or candidate_id not in labels_by_id:
                continue
            ref_labels, ref_known = labels_by_id[ref_id], known_by_id[ref_id]
            cand_labels, cand_known = labels_by_id[candidate_id], known_by_id[candidate_id]
            query_verdicts: list[bool] = []
            for head_idx, op, target_indices, keep_indices in constraints:
                verdict: bool | None = None
                if op in {"modify", "add", "remove"}:
                    states: list[bool | None] = []
                    for index in target_indices:
                        if not (ref_known[index] and cand_known[index]):
                            states.append(None)
                            continue
                        ref_positive = bool(ref_labels[index] >= 0.5)
                        cand_positive = bool(cand_labels[index] >= 0.5)
                        if op == "add" and ref_positive:
                            states.append(None)
                            continue
                        if op == "remove" and not ref_positive:
                            states.append(None)
                            continue
                        states.append(cand_positive if op != "remove" else not cand_positive)
                    if any(state is False for state in states):
                        verdict = False
                    elif states and all(state is True for state in states):
                        verdict = True
                elif op == "keep":
                    comparable = [
                        index
                        for index in keep_indices
                        if ref_known[index] and cand_known[index]
                    ]
                    keep_states = [
                            bool(ref_labels[index] >= 0.5) == bool(cand_labels[index] >= 0.5)
                            for index in comparable
                    ]
                    if any(not state for state in keep_states):
                        verdict = False
                    elif len(comparable) == len(keep_indices) and comparable:
                        verdict = True
                if verdict is not None:
                    attr_satisfaction[qi, ci, head_idx] = float(verdict)
                    attr_mask[qi, ci, head_idx] = True
                    query_verdicts.append(verdict)
            if query_verdicts:
                # 任一已知约束失败即可确认违反；只有全部约束均可判断且通过才确认满足。
                all_active_heads_known = all(
                    bool(attr_mask[qi, ci, head_idx])
                    for head_idx, op, *_ in constraints
                    if op != "unspecified"
                )
                if not all(query_verdicts):
                    satisfied[qi, ci] = 0.0
                    candidate_mask[qi, ci] = True
                elif all_active_heads_known:
                    satisfied[qi, ci] = 1.0
                    candidate_mask[qi, ci] = True

        positive = candidate_mask[qi] & (satisfied[qi] == 1)
        negative = candidate_mask[qi] & (satisfied[qi] == 0)
        candidate_pair_mask[qi] = positive[:, None] & negative[None, :]

    return {
        "candidate_satisfied": satisfied,
        "candidate_supervision_mask": candidate_mask,
        "operation_targets": operation_targets,
        "operation_mask": operation_mask,
        "value_targets": value_targets,
        "value_mask": value_mask,
        "attribute_satisfaction_targets": attr_satisfaction,
        "attribute_satisfaction_mask": attr_mask,
        "candidate_pair_mask": candidate_pair_mask,
    }
