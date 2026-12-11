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


CONDITIONAL_SLEEVE_ATTRIBUTE_IDS = (
    "sleeve_length::Sleeveless",
    "sleeve_length::Short Sleeves",
    "sleeve_length::Long Sleeved",
)
CONDITIONAL_SLEEVE_SCOPE = (
    "conditional source-labeled 3-way sleeve; no statement about other sleeve subclasses"
)
TEXT_SUPERVISION_VERSION = "core_sleeve_single_modify_v2"
SHARED_CACHE_GROUPS = ("gallery", "model_inputs", "mapping")


def cache_directory(root: str | Path, group: str) -> Path:
    """只读组可引用源缓存；监督始终在本缓存内，避免复制未变冻结特征。"""
    root = Path(root).resolve()
    manifest = root / "shared_groups.json"
    if manifest.is_file():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if payload.get("format") != "frozen_cache_references_v1":
            raise ValueError("不支持的共享缓存引用版本")
        if group in payload["groups"]:
            if group not in SHARED_CACHE_GROUPS:
                raise ValueError("禁止将监督或元数据指向共享源")
            path = Path(payload["groups"][group]["path"])
            return path if path.is_absolute() else (root / path).resolve()
    return root / group


def verify_shared_groups(root: str | Path) -> None:
    root = Path(root).resolve()
    manifest = root / "shared_groups.json"
    if not manifest.is_file():
        return
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    for group, record in payload["groups"].items():
        directory = cache_directory(root, group)
        observed = {p.name for p in directory.glob("part-*.pt")}
        if observed != set(record["files"]):
            raise FileNotFoundError(f"共享缓存文件集合变化或路径失效：{directory}")
        for name, digest in record["files"].items():
            if sha256_file(directory / name) != digest:
                raise ValueError(f"共享冻结缓存哈希变化：{directory / name}；停止使用，不重建或覆盖源")


def cache_file_map(root: str | Path) -> dict[str, Path]:
    """导出时将共享只读组流式展开为一个自包含缓存，不在磁盘创建中间副本。"""
    root = Path(root).resolve()
    verify_shared_groups(root)
    files = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()
             and p.name not in {"resource_manifest.json", "shared_groups.json"}}
    for group in SHARED_CACHE_GROUPS:
        for path in cache_directory(root, group).glob("part-*.pt"):
            key = f"{group}/{path.name}"
            if key in files and files[key].resolve() != path.resolve():
                raise ValueError(f"本地/共享组冲突：{key}")
            files[key] = path
    return files


def explicit_core_modify_target(row: Mapping[str, str]) -> str | None:
    """仅结构化、显式单目标的三类袖长 Modify；不从开放文本猜测互斥标签。"""
    targets = parse_id_list(row.get("target_attribute_ids"))
    if (row.get("dimension") == "sleeve_length"
            and row.get("operation", "").strip().lower() == "modify"
            and len(targets) == 1 and targets[0] in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS
            and not parse_id_list(row.get("keep_attribute_ids"))):
        return targets[0]
    return None


def apply_core_text_supervision(
    rows: Sequence[Mapping[str, str]], query_ids: Sequence[str],
    value_targets: torch.Tensor, value_mask: torch.Tensor, schema: AttributeSchema,
    supported_classes: torch.Tensor, enabled_heads: Sequence[str],
) -> None:
    """只修改文本选择监督；图像标签、候选满足状态和其他袖长类别保持原语义。"""
    if "sleeve_length" not in enabled_heads:
        return
    if not set(CONDITIONAL_SLEEVE_ATTRIBUTE_IDS).issubset(schema.attribute_ids):
        return
    core = [schema.attribute_ids.index(item) for item in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS]
    grouped = {}
    for row in rows:
        grouped.setdefault(str(row["query_id"]), []).append(row)
    for qi, query_id in enumerate(query_ids):
        constraints = grouped.get(str(query_id), [])
        # 本轮只支持整条查询恰好一个显式约束；复杂组合不扩大互斥监督。
        if len(constraints) != 1:
            continue
        target = explicit_core_modify_target(constraints[0])
        if target is None or not bool(supported_classes[schema.attribute_ids.index(target)]):
            continue
        for index in core:
            if bool(supported_classes[index]):
                value_targets[qi, index] = float(schema.attribute_ids[index] == target)
                value_mask[qi, index] = True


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
    split_by_item_id: dict[str, str]
    cross_split_duplicate_count: int
    excluded_item_ids: tuple[str, ...]
    excluded_row_manifest: tuple[dict[str, str], ...]


def _canonical_split(value: Any) -> str:
    name = str(value).strip().lower()
    aliases = {"valid": "validation", "val": "validation", "dev": "validation"}
    name = aliases.get(name, name)
    if name not in {"train", "validation", "test", "excluded"}:
        raise ValueError(
            f"未知数据划分名称：{value!r}；只接受 train/validation/test/excluded"
        )
    return name


def load_split_assignments(
    split_path: str | Path,
    row_manifest: Sequence[Mapping[str, str]],
    *,
    index_field: str = "item_ID",
) -> dict[str, str]:
    """把原始划分文件严格映射到 item_ID，并验证完整、互斥及索引映射。"""
    path = resolve_config_path(split_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"原始 12 头数据划分文件尚未提供：{path}；不创建随机/替代正式划分。"
        )
    by_id: dict[str, Mapping[str, str]] = {}
    by_field_index: dict[str, dict[str, str]] = {"idx": {}, "feature_row": {}}
    for row in row_manifest:
        item_id = _identifier_text(row.get("item_ID", ""))
        if not item_id or item_id in by_id:
            raise ValueError("row_manifest 的 item_ID 缺失或重复")
        by_id[item_id] = row
        for field in ("idx", "feature_row"):
            source_value = (
                row.get("source_feature_row", row.get(field, ""))
                if field == "feature_row"
                else row.get(field, "")
            )
            value = _identifier_text(source_value)
            if value:
                if value in by_field_index[field]:
                    raise ValueError(f"row_manifest 的 {field} 不唯一：{value}")
                by_field_index[field][value] = item_id
    if index_field not in {"item_ID", "idx", "feature_row"}:
        raise ValueError("split_index_field 只能是 item_ID、idx 或 feature_row")

    def item_for(raw: Any) -> str:
        value = _identifier_text(raw)
        if index_field == "item_ID":
            item_id = value
        else:
            item_id = by_field_index[index_field].get(value, "")
        if item_id not in by_id:
            raise ValueError(f"原始划分索引 {value!r} 无法映射到有效 item_ID")
        row = by_id[item_id]
        mapped_value = (
            row.get("source_feature_row", row.get("feature_row", ""))
            if index_field == "feature_row"
            else row[index_field]
        )
        if index_field != "item_ID" and _identifier_text(mapped_value) != value:
            raise ValueError(f"划分索引与 row_manifest 映射不一致：{index_field}={value}")
        return item_id

    raw_assignments: list[tuple[Any, Any]] = []
    split_records: list[Mapping[str, Any]] = []
    suffix = path.suffix.lower()
    if suffix == ".csv":
        rows = read_csv_rows(path)
        if not rows:
            raise ValueError("原始划分 CSV 为空")
        split_column = "split" if "split" in rows[0] else "set" if "set" in rows[0] else ""
        if not split_column or index_field not in rows[0]:
            raise ValueError(f"划分 CSV 必须有 {index_field} 和 split/set 两列")
        raw_assignments = [(row[index_field], row[split_column]) for row in rows]
        split_records = rows
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            split_records = [row for row in payload if isinstance(row, Mapping)]
            raw_assignments = [
                (row[index_field], row.get("split", row.get("set")))
                for row in payload
                if isinstance(row, Mapping) and index_field in row
            ]
        elif isinstance(payload, Mapping):
            if isinstance(payload.get("assignments"), Mapping):
                raw_assignments = list(payload["assignments"].items())
                index_field = str(payload.get("index", index_field))
            else:
                for split_name, values in payload.items():
                    if split_name not in {"train", "validation", "valid", "val", "dev", "test"}:
                        continue
                    if not isinstance(values, (list, tuple)):
                        continue
                    raw_assignments.extend((value, split_name) for value in values)
        else:
            raise ValueError("原始划分 JSON 必须为映射或行列表")
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "assignments" in archive.files:
                if index_field not in archive.files:
                    raise ValueError(f"划分 NPZ 的 assignments 格式还需要 {index_field} 数组")
                columns = {
                    field: archive[field].tolist()
                    for field in ("item_ID", "idx", "feature_row", "assignments")
                    if field in archive.files
                }
                if len({len(values) for values in columns.values()}) != 1:
                    raise ValueError("划分 NPZ 中索引、assignments 数组长度不一致")
                split_records = [
                    {field: values[row] for field, values in columns.items()}
                    for row in range(len(columns["assignments"]))
                ]
                raw_assignments = list(zip(archive[index_field].tolist(), archive["assignments"].tolist()))
            else:
                for split_name in ("train", "validation", "valid", "val", "dev", "test"):
                    if split_name in archive.files:
                        raw_assignments.extend(
                            (value, split_name) for value in archive[split_name].tolist()
                        )
    else:
        raise ValueError("原始划分只支持 NPZ、JSON 或 CSV")

    if not raw_assignments:
        raise ValueError("划分文件中没有可识别的 train/validation/test 索引")
    assignments: dict[str, str] = {}
    for raw_index, raw_split in raw_assignments:
        if raw_split is None:
            raise ValueError("划分文件存在缺失 split 标签的记录")
        item_id = item_for(raw_index)
        split = _canonical_split(raw_split)
        if item_id in assignments:
            raise ValueError(
                f"item_ID {item_id} 在划分文件中重复出现：{assignments[item_id]} 与 {split}"
            )
        assignments[item_id] = split
    missing = set(by_id) - set(assignments)
    extra = set(assignments) - set(by_id)
    if missing or extra:
        raise ValueError(
            f"划分必须恰好覆盖保留样本；missing={len(missing)} extra={len(extra)}"
        )
    # 如果划分行同时带有 item_ID/idx/feature_row，则逐项交叉核验，避免错位。
    for row in split_records:
        if index_field not in row:
            continue
        item_id = item_for(row[index_field])
        for field in ("item_ID", "idx", "feature_row"):
            if field in row and _identifier_text(row[field]) and field in by_id[item_id]:
                mapped_value = (
                    by_id[item_id].get("source_feature_row", by_id[item_id].get("feature_row", ""))
                    if field == "feature_row"
                    else by_id[item_id][field]
                )
                if _identifier_text(mapped_value) != _identifier_text(row[field]):
                    raise ValueError(f"划分文件 {field} 与 item_ID 映射不一致：{item_id}")
    return assignments


def cross_split_duplicate_features(
    features: np.ndarray | torch.Tensor,
    item_ids: Sequence[str],
    split_by_item_id: Mapping[str, str],
    feature_rows: Sequence[int] | None = None,
) -> list[tuple[str, str]]:
    """以逐行精确字节哈希检查跨集合重复特征，不做近似重复判定。"""
    array = features.detach().cpu().numpy() if isinstance(features, torch.Tensor) else np.asarray(features)
    selected_rows = list(feature_rows) if feature_rows is not None else list(range(array.shape[0]))
    if array.ndim != 2 or len(item_ids) != len(selected_rows):
        raise ValueError("特征与 item_ID 行数不匹配")
    if selected_rows and (min(selected_rows) < 0 or max(selected_rows) >= array.shape[0]):
        raise ValueError("重复特征检查的 feature_row 超出矩阵范围")
    seen: dict[str, tuple[str, str]] = {}
    duplicates: list[tuple[str, str]] = []
    for source_row, item_id in zip(selected_rows, item_ids):
        row = array[source_row]
        split = split_by_item_id[item_id]
        # excluded 记录保留用于索引审计，但不会进入任何图库或评估集合。
        if split == "excluded":
            continue
        digest = hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
        prior = seen.get(digest)
        if prior is not None and prior[1] != split:
            duplicates.append((prior[0], item_id))
        else:
            seen.setdefault(digest, (item_id, split))
    return duplicates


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


def load_attribute_provenance(
    label_path: str | Path,
    schema: AttributeSchema,
    item_ids: Sequence[str],
) -> torch.Tensor:
    """加载逐类别来源编码：0 未知、1 真实、2 确定性派生、3 CLIP 伪标签。"""
    with np.load(resolve_config_path(label_path), allow_pickle=False) as archive:
        source_key = "label_source" if "label_source" in archive.files else "source_code"
        if "item_ID" not in archive.files or "attribute_ids" not in archive.files or source_key not in archive.files:
            raise ValueError(
                "标签缓存必须含 item_ID、真实顺序的 attribute_ids 和 label_source/source_code 来源矩阵"
            )
        label_ids = [_identifier_text(value) for value in archive["item_ID"].tolist()]
        attribute_ids = [_identifier_text(value) for value in archive["attribute_ids"].tolist()]
        provenance = np.asarray(archive[source_key], dtype=np.uint8)
        if "known_mask" in archive.files:
            raw_known = np.asarray(archive["known_mask"])
            if not np.isin(raw_known, [0, 1]).all():
                raise ValueError("provenance 缓存的 known_mask 必须是严格 0/1")
            known = raw_known.astype(bool)
        else:
            known = None
    if attribute_ids != list(schema.attribute_ids):
        raise ValueError("label_source attribute_ids 顺序与真实 12 头词表不一致")
    if provenance.shape != (len(label_ids), schema.num_classes) or not np.isin(provenance, [0, 1, 2, 3]).all():
        raise ValueError("label_source 必须为 [N,258]，编码为 0/1/2/3")
    if known is not None:
        if known.shape != provenance.shape or np.any(known & (provenance == 0)):
            raise ValueError("known_mask=true 的标签必须带有非零来源编码")
        if np.any((~known) & (provenance != 0)):
            raise ValueError("未知标签的来源编码必须为 0")
    source_by_id = {item_id: row for row, item_id in enumerate(label_ids)}
    if len(source_by_id) != len(label_ids):
        raise ValueError("label_source 的 item_ID 重复")
    mapped = np.zeros((len(item_ids), schema.num_classes), dtype=np.uint8)
    for row_index, item_id in enumerate(item_ids):
        source_row = source_by_id.get(item_id)
        if source_row is not None:
            mapped[row_index] = provenance[source_row]
    return torch.from_numpy(mapped)


def load_conditional_contrast_states(
    contrast_path: str | Path,
    schema: AttributeSchema,
    item_ids: Sequence[str],
    split_by_item_id: Mapping[str, str],
    *,
    feature_rows: Mapping[str, int] | None = None,
) -> tuple[dict[str, dict[str, bool]], list[dict[str, Any]]]:
    """读取独立的条件对照；不把局部负类扩展成全局标签。"""
    path = resolve_config_path(contrast_path)
    if not path.is_file():
        raise FileNotFoundError(f"条件对照监督尚未提供：{path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "conditional_attribute_contrast_v1":
        raise ValueError("条件对照文件格式不匹配")
    rows = payload.get("records")
    if not isinstance(rows, list):
        raise ValueError("条件对照文件必须包含 records 列表")
    allowed_ids = {_identifier_text(value) for value in item_ids}
    states: dict[str, dict[str, bool]] = {}
    normalized: list[dict[str, Any]] = []
    seen_items: set[str] = set()
    for row in rows:
        item_id = _identifier_text(row.get("item_ID", ""))
        if item_id not in allowed_ids or item_id not in split_by_item_id:
            raise ValueError(f"条件对照 item_ID 不在当前图库：{item_id}")
        if item_id in seen_items:
            raise ValueError(f"条件对照 item_ID 重复：{item_id}")
        seen_items.add(item_id)
        expected_split = _canonical_split(split_by_item_id[item_id])
        row_split = _canonical_split(row.get("safe_split", ""))
        if row_split != expected_split:
            raise ValueError(f"条件对照划分与正式划分不一致：{item_id}")
        feature_row = int(row["feature_row"])
        if feature_rows is not None and int(feature_rows[item_id]) != feature_row:
            raise ValueError(f"条件对照 feature_row 与 row_manifest 不匹配：{item_id}")
        positive = _identifier_text(row.get("source_positive", ""))
        raw_contrasts = row.get("reliable_contrast_classes", [])
        if isinstance(raw_contrasts, str):
            raw_contrasts = json.loads(raw_contrasts)
        if not isinstance(raw_contrasts, list) or len(raw_contrasts) != 2:
            raise ValueError("当前袖长条件对照必须包含两个可靠对照类")
        all_ids = [positive, *(_identifier_text(value) for value in raw_contrasts)]
        if len(set(all_ids)) != 3:
            raise ValueError(f"条件对照类重复或 source_positive 被列为负类：{item_id}")
        if set(all_ids) != set(CONDITIONAL_SLEEVE_ATTRIBUTE_IDS):
            raise ValueError(
                f"条件袖长对照必须恰好覆盖三类声明状态：{item_id}"
            )
        scope = str(row.get("scope", ""))
        if scope != CONDITIONAL_SLEEVE_SCOPE:
            raise ValueError(f"条件袖长 scope 与已核验规则不一致：{item_id}")
        indices: list[int] = []
        for attribute_id in all_ids:
            if attribute_id not in schema.attribute_ids:
                raise ValueError(f"条件对照类别不在真实词表：{attribute_id}")
            index = schema.attribute_ids.index(attribute_id)
            if schema.attribute_dimensions[index] != "sleeve_length":
                raise ValueError("交接包条件对照只适用于 sleeve_length 头")
            indices.append(index)
        source_weight = float(row.get("source_weight", 1.0))
        if not np.isfinite(source_weight) or source_weight < 0:
            raise ValueError(f"条件对照 source_weight 必须有限且非负：{item_id}")
        status = {positive: True, **{attribute_id: False for attribute_id in all_ids[1:]}}
        states[item_id] = status
        normalized.append(
            {
                "feature_row": feature_row,
                "item_ID": item_id,
                "source_positive": positive,
                "reliable_contrast_classes": list(all_ids[1:]),
                "scope": scope,
                "source_weight": source_weight,
                "loss": str(row.get("loss", "")),
                "safe_split": row_split,
            }
        )
    if payload.get("record_count") != len(normalized):
        raise ValueError("条件对照 record_count 与 records 行数不一致")
    return states, normalized


def overlay_conditional_contrast_states(
    labels_by_id: Mapping[str, torch.Tensor],
    known_by_id: Mapping[str, torch.Tensor],
    states_by_id: Mapping[str, Mapping[str, bool]],
    schema: AttributeSchema,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """把三类袖长局部对照叠加到监督视图，其他标签与未知项保持原样。"""
    if set(labels_by_id) != set(known_by_id):
        raise ValueError("labels_by_id 与 known_by_id 的 item_ID 集合不一致")
    labels = dict(labels_by_id)
    known = dict(known_by_id)
    allowed = set(CONDITIONAL_SLEEVE_ATTRIBUTE_IDS)
    for raw_item_id, raw_states in states_by_id.items():
        item_id = _identifier_text(raw_item_id)
        if item_id not in labels:
            raise ValueError(f"条件袖长监督 item_ID 不在标签映射：{item_id}")
        if set(raw_states) != allowed or sum(bool(value) for value in raw_states.values()) != 1:
            raise ValueError(f"条件袖长监督必须恰含一个正状态和两个局部对照：{item_id}")
        label_row = labels[item_id].clone()
        known_row = known[item_id].bool().clone()
        if label_row.shape != (schema.num_classes,) or known_row.shape != (schema.num_classes,):
            raise ValueError(f"条件袖长监督标签行维度与词表不一致：{item_id}")
        for attribute_id, value in raw_states.items():
            class_index = schema.attribute_ids.index(attribute_id)
            expected = bool(value)
            if expected and (
                not bool(known_row[class_index]) or not bool(label_row[class_index] >= 0.5)
            ):
                raise ValueError(
                    f"条件对照正类没有对应的真实/派生标签：item_ID={item_id}, "
                    f"attribute_id={attribute_id}"
                )
            if bool(known_row[class_index]) and bool(label_row[class_index] >= 0.5) != expected:
                raise ValueError(
                    f"条件对照与来源标签冲突：item_ID={item_id}, attribute_id={attribute_id}"
                )
            label_row[class_index] = float(expected)
            known_row[class_index] = True
        labels[item_id] = label_row
        known[item_id] = known_row
    return labels, known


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
    # 图库只需要已有全局特征。原图路径仅在查询参考图编码前逐条核验，
    # 可由 image_filename_template 解析；候选行无需 image_path，不能伪造。
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"row_manifest 必须包含列：{sorted(required)}")
    if len({row["item_ID"] for row in rows}) != len(rows):
        raise ValueError("row_manifest 的 item_ID 不唯一")
    for field in ("idx", "feature_row"):
        values = [row[field] for row in rows]
        if any(value == "" for value in values) or len(set(values)) != len(values):
            raise ValueError(f"row_manifest 的 {field} 缺失或不唯一")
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
        row["original_feature_row"] = row.get("source_feature_row", row["feature_row"])
    split_path = resolve_config_path(paths["original_split"])
    if split_path.suffix.lower() == ".json":
        split_payload: Any = json.loads(split_path.read_text(encoding="utf-8"))
    elif split_path.suffix.lower() == ".csv":
        split_payload = read_csv_rows(split_path)
    else:
        with np.load(split_path, allow_pickle=False) as archive:
            split_payload = {key: archive[key].tolist() for key in archive.files}
    split_by_item_id = load_split_assignments(
        split_path,
        retained,
        index_field=str(paths.get("split_index_field", "item_ID")),
    )
    duplicates = cross_split_duplicate_features(
        feature_array,
        [row["item_ID"] for row in retained],
        split_by_item_id,
        feature_rows,
    )
    if duplicates and bool(paths.get("reject_cross_split_duplicate_features", True)):
        example = ", ".join(f"{left}<->{right}" for left, right in duplicates[:5])
        raise ValueError(
            f"发现 {len(duplicates)} 对跨集合完全重复特征（例如 {example}）；"
            "请核验数据划分/重复图片，不会静默继续。"
        )
    for row in retained:
        row["split"] = split_by_item_id[row["item_ID"]]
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
        split_by_item_id=split_by_item_id,
        cross_split_duplicate_count=len(duplicates),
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
        from .resources import ensure_disk_space
        compact = compact_tensor_payload(dict(payload))
        ensure_disk_space(destination.parent, tensor_payload_bytes(compact) + 1024**2, operation="缓存分片保存")
        if temporary.exists():
            raise FileExistsError(f"存在旧临时分片，请先检查：{temporary}")
        try:
            torch.save(compact, temporary)
            temporary.replace(destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return destination


def compact_tensor_payload(value: Any) -> Any:
    """切断切片/expand 的底层大 storage；contiguous() 对连续视图本身不足以压紧。"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone(memory_format=torch.contiguous_format)
    if isinstance(value, dict):
        return {key: compact_tensor_payload(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(compact_tensor_payload(item) for item in value)
    if isinstance(value, list):
        return [compact_tensor_payload(item) for item in value]
    return value


def tensor_payload_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, Mapping):
        return sum(tensor_payload_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_payload_bytes(item) for item in value)
    return 0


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
    trained_class_mask: torch.Tensor | None = None,
    enabled_heads: Sequence[str] | None = None,
) -> dict[str, torch.Tensor]:
    """从显式 query 操作和显式 known mask 构造损失监督；缺失标签保留未知。"""
    batch, candidates = len(query_ids), len(candidate_item_ids[0]) if query_ids else 0
    if len(candidate_item_ids) != batch or any(len(row) != candidates for row in candidate_item_ids):
        raise ValueError("candidate_item_ids 必须为等长 [B,K] 列表")
    heads, classes = schema.num_heads, schema.num_classes
    supported_classes = (
        torch.ones(classes, dtype=torch.bool)
        if trained_class_mask is None
        else torch.as_tensor(trained_class_mask, dtype=torch.bool).reshape(-1)
    )
    if supported_classes.shape != (classes,):
        raise ValueError("trained_class_mask 必须按真实词表为 [258]")
    enabled = set(schema.dimensions) if enabled_heads is None else set(enabled_heads)
    if enabled - set(schema.dimensions):
        raise ValueError(f"监督配置含未知属性头：{sorted(enabled - set(schema.dimensions))}")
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
        seen_heads: set[int] = set()
        unsupported_heads: set[int] = set()
        for row in per_query.get(str(query_id), []):
            dimension = row["dimension"]
            if dimension not in schema.dimensions:
                raise ValueError(f"query 使用未知属性头 {dimension!r}")
            head_idx = schema.dimensions.index(dimension)
            op = row["operation"].strip().lower()
            if op not in operations:
                raise ValueError(f"未知操作类型：{op}")
            if head_idx in seen_heads:
                raise ValueError(
                    f"query {query_id} 的 {dimension} 头包含多个操作；该模型暂不压缩复杂组合"
                )
            seen_heads.add(head_idx)
            if dimension not in enabled:
                unsupported_heads.add(head_idx)
                continue
            target_ids = parse_id_list(row.get("target_attribute_ids"))
            keep_ids = parse_id_list(row.get("keep_attribute_ids"))
            target_indices = tuple(schema.attribute_ids.index(item) for item in target_ids)
            keep_indices = tuple(schema.attribute_ids.index(item) for item in keep_ids)
            if any(schema.attribute_dimensions[index] != dimension for index in target_indices + keep_indices):
                raise ValueError("query attribute_id 与声明的 dimension 不一致")
            if op in {"modify", "add", "remove"} and not target_indices:
                raise ValueError(f"{op} 操作必须提供 target_attribute_ids")
            # 未训练目标状态不成为监督，也不重映射到该头其他已训练值。
            if target_indices and not all(bool(supported_classes[index]) for index in target_indices):
                unsupported_heads.add(head_idx)
                continue
            if op == "keep" and not keep_indices:
                # 无显式目标值时对整头已标注状态做一致性比较；未知位置依旧不计入判断。
                keep_indices = tuple(
                    index for index in schema.head_indices[head_idx]
                    if bool(supported_classes[index])
                )
            elif keep_indices and not all(bool(supported_classes[index]) for index in keep_indices):
                unsupported_heads.add(head_idx)
                continue
            if op == "keep" and not keep_indices:
                unsupported_heads.add(head_idx)
                continue
            operation_targets[qi, head_idx] = operations[op]
            operation_mask[qi, head_idx] = True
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
                ) and not unsupported_heads
                if not all(query_verdicts):
                    satisfied[qi, ci] = 0.0
                    candidate_mask[qi, ci] = True
                elif all_active_heads_known:
                    satisfied[qi, ci] = 1.0
                    candidate_mask[qi, ci] = True

        positive = candidate_mask[qi] & (satisfied[qi] == 1)
        negative = candidate_mask[qi] & (satisfied[qi] == 0)
        candidate_pair_mask[qi] = positive[:, None] & negative[None, :]

    apply_core_text_supervision(
        rows, query_ids, value_targets, value_mask, schema, supported_classes, tuple(enabled)
    )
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
