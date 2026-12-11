"""从显式可靠标签构造模拟组合查询；不执行图像检索或候选筛选。"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .data_interface import (
    CONDITIONAL_SLEEVE_ATTRIBUTE_IDS,
    CONDITIONAL_SLEEVE_SCOPE,
    _canonical_split,
    _identifier_text,
    load_conditional_contrast_states,
    parse_id_list,
    read_csv_rows,
    resolve_config_path,
)
from .frozen_runtime import resolve_memberb_package_paths
from .prepare_data import LABEL_SOURCE_CODES
from .schema import AttributeSchema


DIMENSION_TEXT = {
    "sleeve_length": "sleeve length",
    "neckline": "neckline",
    "color": "color",
    "pattern": "pattern",
}

TEMPLATES = {
    "modify": (
        "Change it to {value}.",
        "Make it {value} instead.",
        "Switch it to {value}.",
    ),
    "add": ("Add {value} to the design.", "Include {value} in the design."),
    "remove": ("Remove {value} from the design.", "Take away {value}."),
    "keep": ("Keep the {dimension} as {value}.", "Please retain the {value} {dimension}."),
}


def construct_simulated_queries(
    item_ids: Sequence[str],
    targets: np.ndarray,
    known_mask: np.ndarray,
    label_source: np.ndarray,
    split_by_item_id: Mapping[str, str],
    schema: AttributeSchema,
    *,
    supported_dimensions: Sequence[str] = ("sleeve_length", "neckline", "color", "pattern"),
    conditional_contrast_records: Sequence[Mapping[str, Any]] = (),
    conditional_contrast_only: bool = False,
    max_queries_per_split: int | Mapping[str, int] = 1000,
    max_pair_samples_per_split: int | Mapping[str, int] = 10000,
    seed: int = 20261211,
) -> list[dict[str, str]]:
    """按属性状态分组有界采样，不物化全量图像对，也不把未知当负例。"""
    count, classes = len(item_ids), schema.num_classes
    expected = (count, classes)
    if targets.shape != expected or known_mask.shape != expected or label_source.shape != expected:
        raise ValueError("模拟查询标签和来源必须与 item_ID 对齐并具有 [N,258] 形状")
    split_names = ("train", "validation", "test")

    def split_limits(value: int | Mapping[str, int], label: str, default: int) -> dict[str, int]:
        if isinstance(value, Mapping):
            result = {
                split: int(value.get(split, value.get({"validation": "val"}.get(split, split), default)))
                for split in split_names
            }
        else:
            result = {split: int(value) for split in split_names}
        if any(limit < 1 for limit in result.values()):
            raise ValueError(f"{label} 各集合配置必须大于 0")
        return result

    query_limits = split_limits(max_queries_per_split, "max_queries_per_split", 1000)
    pair_limits = split_limits(max_pair_samples_per_split, "max_pair_samples_per_split", 10000)
    missing = [item_id for item_id in item_ids if item_id not in split_by_item_id]
    if missing:
        raise ValueError(f"正式划分缺少 item_ID：{missing[0]}")
    unknown_dimensions = set(supported_dimensions) - set(schema.dimensions)
    if unknown_dimensions:
        raise ValueError(f"不支持的模拟属性头：{sorted(unknown_dimensions)}")
    if conditional_contrast_only and "sleeve_length" not in supported_dimensions:
        raise ValueError("conditional_contrast_only 要求启用 sleeve_length")
    if conditional_contrast_only and not conditional_contrast_records:
        raise ValueError("conditional_contrast_only 需要已核验的三类袖长条件监督")
    reliable = known_mask.astype(bool) & np.isin(
        label_source, [LABEL_SOURCE_CODES["real"], LABEL_SOURCE_CODES["deterministic_derived"]]
    )
    if np.any(reliable & ~np.isin(targets, [0, 1])):
        raise ValueError("可靠的已知属性标签必须为 0/1")

    by_split: dict[str, list[int]] = {name: [] for name in split_names}
    id_to_row = {_identifier_text(item_id): index for index, item_id in enumerate(item_ids)}
    if len(id_to_row) != count:
        raise ValueError("item_ID 不唯一")
    for index, item_id in enumerate(item_ids):
        split = split_by_item_id[item_id]
        if split in by_split:
            by_split[split].append(index)
    rng = random.Random(seed)
    output: list[dict[str, str]] = []
    global_query_index = 0
    category_head = schema.head_indices[schema.dimensions.index("category")] if "category" in schema.dimensions else ()
    supported_global_indices = {
        index
        for dimension in supported_dimensions
        for index in schema.head_indices[schema.dimensions.index(dimension)]
    }
    row_positive_sets: dict[int, set[int]] = {
        row: {
            int(index)
            for index in np.flatnonzero(reliable[row] & (targets[row] >= 0.5)).tolist()
            if index in supported_global_indices
        }
        for rows in by_split.values()
        for row in rows
    }

    def shared_category(reference_row: int, target_row: int) -> bool:
        if not category_head:
            return True
        ref_categories = {
            index for index in category_head
            if reliable[reference_row, index] and targets[reference_row, index] >= 0.5
        }
        target_categories = {
            index for index in category_head
            if reliable[target_row, index] and targets[target_row, index] >= 0.5
        }
        # 只有两侧类别均有可靠正标注时才据类别排除，不把缺失类别当作不匹配。
        return not ref_categories or not target_categories or bool(ref_categories & target_categories)

    def similarity(reference_row: int, target_row: int, dimension: str) -> float:
        ignored = set(schema.head_indices[schema.dimensions.index(dimension)])
        ref = row_positive_sets[reference_row] - ignored
        target = row_positive_sets[target_row] - ignored
        union = ref | target
        return len(ref & target) / len(union) if union else 0.0

    # 三类袖长局部互斥信息按其原正式集合单独生成 Modify，不跨集合借用。
    conditional_by_split: dict[str, dict[str, list[str]]] = {
        split: {attribute_id: [] for attribute_id in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS}
        for split in split_names
    }
    for record in conditional_contrast_records:
        reference_id = _identifier_text(record.get("item_ID", ""))
        if reference_id not in id_to_row:
            raise ValueError(f"条件对照引用的图片不在当前集合：{reference_id}")
        row_split = _canonical_split(split_by_item_id[reference_id])
        record_split = _canonical_split(record.get("safe_split", ""))
        if row_split not in conditional_by_split or record_split != row_split:
            raise ValueError(f"条件对照划分与正式划分不一致：{reference_id}")
        reference_row = id_to_row[reference_id]
        source_id = _identifier_text(record.get("source_positive", ""))
        if source_id not in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS:
            raise ValueError(f"条件袖长 source_positive 超出已核验三类范围：{source_id}")
        source_index = schema.attribute_ids.index(source_id)
        if (
            not reliable[reference_row, source_index]
            or targets[reference_row, source_index] < 0.5
        ):
            raise ValueError(f"条件袖长 source_positive 未被该图可靠正例支持：{reference_id}")
        alternatives = record.get("reliable_contrast_classes", [])
        if isinstance(alternatives, str):
            alternatives = json.loads(alternatives)
        if (
            not isinstance(alternatives, list)
            or len(alternatives) != 2
            or set(alternatives) != set(CONDITIONAL_SLEEVE_ATTRIBUTE_IDS) - {source_id}
        ):
            raise ValueError("每条条件袖长记录必须含两个可靠对照类别")
        if str(record.get("scope", "")) != CONDITIONAL_SLEEVE_SCOPE:
            raise ValueError(f"条件袖长 scope 与已核验规则不一致：{reference_id}")
        for target_id in alternatives:
            conditional_by_split[row_split][target_id].append(reference_id)

    def balanced_conditional_operations(
        target_rows: Mapping[str, list[str]],
    ) -> list[tuple[str, str, str]]:
        """按目标袖长状态轮转，尽量平衡限额内的三类 Modify 查询。"""
        buckets = {target: list(target_rows.get(target, ())) for target in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS}
        for bucket in buckets.values():
            rng.shuffle(bucket)
        selected: list[tuple[str, str, str]] = []
        while any(buckets.values()):
            for target_id in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS:
                if buckets[target_id]:
                    selected.append((buckets[target_id].pop(), target_id, "modify"))
        return selected

    def append_query(
        reference_id: str,
        target_id: str,
        operation: str,
        split: str,
        *,
        keep_ids: Sequence[str] = (),
        provenance: str = "real_or_deterministic_derived",
        audit_target_id: str = "",
    ) -> None:
        nonlocal global_query_index
        dimension = schema.attribute_dimensions[schema.attribute_ids.index(target_id)] if target_id else ""
        dimension_text = DIMENSION_TEXT.get(dimension, dimension.replace("_", " "))
        template = rng.choice(TEMPLATES[operation])
        output.append(
            {
                "query_id": f"sim-{split}-{global_query_index:08d}",
                "reference_item_ID": reference_id,
                "target_item_ID_for_audit_only": audit_target_id,
                "caption1": template.format(
                    value=schema.values[schema.attribute_ids.index(target_id)],
                    dimension=dimension_text,
                )
                if target_id
                else template,
                "caption2": "",
                "split": split,
                "dimension": dimension,
                "operation": operation,
                "target_attribute_ids": (
                    json.dumps([target_id], ensure_ascii=False)
                    if operation in {"modify", "add", "remove"}
                    else "[]"
                ),
                "keep_attribute_ids": json.dumps(list(keep_ids), ensure_ascii=False),
                "label_provenance": provenance,
            }
        )
        global_query_index += 1

    for split, indices in by_split.items():
        limit = query_limits[split]
        pair_budget = pair_limits[split]
        if not indices:
            continue

        # 第一轮可只消费条件袖长 Modify；通用查询路径保留给后续扩展。
        queues: dict[tuple[str, str], list[tuple[int, int | None, int, str]]] = {}
        conditional_rows = balanced_conditional_operations(conditional_by_split[split])
        if conditional_rows:
            # Priority queues are consumed from the end; reverse to keep the balanced prefix.
            conditional_rows.reverse()
            queues[("sleeve_length", "modify")] = [
                (id_to_row[reference_id], None, schema.attribute_ids.index(target_id), "derived_conditional_contrast")
                for reference_id, target_id, _ in conditional_rows
            ]

        supported_indices = [
            index for dimension in supported_dimensions
            for index in schema.head_indices[schema.dimensions.index(dimension)]
        ]
        per_attribute_trials = max(1, min(32, pair_budget // max(1, 4 * len(supported_indices))))
        trials_used = 0

        def sample_pairs(
            reference_rows: Sequence[int], target_rows: Sequence[int],
            attribute_index: int, operation: str,
        ) -> list[tuple[int, int, int, str]]:
            nonlocal trials_used
            if not reference_rows or not target_rows or trials_used >= pair_budget:
                return []
            selected: list[tuple[int, int, int, str]] = []
            seen: set[tuple[int, int]] = set()
            attempts = min(per_attribute_trials * 4, pair_budget - trials_used)
            for _ in range(attempts):
                trials_used += 1
                reference_row = rng.choice(reference_rows)
                target_row = rng.choice(target_rows)
                if reference_row == target_row or (reference_row, target_row) in seen:
                    continue
                seen.add((reference_row, target_row))
                if not shared_category(reference_row, target_row):
                    continue
                selected.append((reference_row, target_row, attribute_index, "real_or_deterministic_derived"))
                if len(selected) >= per_attribute_trials:
                    break
            # 从有限候选中保留同类别且其余已观察属性更相似的图像对。
            selected.sort(
                key=lambda pair: similarity(pair[0], pair[1], schema.attribute_dimensions[attribute_index]),
            )
            return selected

        for dimension in (() if conditional_contrast_only else supported_dimensions):
            head_index = schema.dimensions.index(dimension)
            head = np.asarray(schema.head_indices[head_index], dtype=np.int64)
            split_rows = np.asarray(indices, dtype=np.int64)
            for class_index in head.tolist():
                positive_rows = [
                    int(row) for row in split_rows
                    if reliable[row, class_index] and targets[row, class_index] >= 0.5
                ]
                negative_rows = [
                    int(row) for row in split_rows
                    if reliable[row, class_index] and targets[row, class_index] < 0.5
                ]
                attr_id = schema.attribute_ids[class_index]
                if positive_rows:
                    queues.setdefault((dimension, "keep"), []).extend(
                        sample_pairs(positive_rows, positive_rows, class_index, "keep")
                    )
                if positive_rows and negative_rows:
                    queues.setdefault((dimension, "add"), []).extend(
                        sample_pairs(negative_rows, positive_rows, class_index, "add")
                    )
                    queues.setdefault((dimension, "remove"), []).extend(
                        sample_pairs(positive_rows, negative_rows, class_index, "remove")
                    )

            # 普通 Modify 仅接受该头逐类别完整已知且恰有一个正状态的真实/派生样本。
            complete_rows = [
                int(row) for row in split_rows
                if reliable[row, head].all()
                and int(np.count_nonzero(targets[row, head] >= 0.5)) == 1
            ]
            state_rows: dict[int, list[int]] = {int(index): [] for index in head.tolist()}
            for row in complete_rows:
                active = np.flatnonzero(targets[row, head] >= 0.5)
                state_rows[int(head[int(active[0])])].append(row)
            for source_index in head.tolist():
                for target_index in head.tolist():
                    if source_index == target_index:
                        continue
                    queues.setdefault((dimension, "modify"), []).extend(
                        sample_pairs(
                            state_rows[int(source_index)], state_rows[int(target_index)],
                            int(target_index), "modify",
                        )
                    )

        # 先消费目标状态平衡后的条件袖长修改，再轮转填充其他明确监督。
        ordered_keys = sorted(queues)
        priority = ("sleeve_length", "modify")
        if priority in queues:
            ordered_keys.remove(priority)
            ordered_keys.insert(0, priority)
        seen_queries: set[tuple[str, str, str, str]] = set()
        selected_rows: list[tuple[str, str | None, int, str, str, str]] = []
        # 有可靠条件对照时先保留真实可比排序监督，避免普通 Keep 文本占满训练配额。
        if priority in queues:
            while len(selected_rows) < limit and queues[priority]:
                reference_row, _, attribute_index, provenance = queues[priority].pop()
                reference_id = _identifier_text(item_ids[reference_row])
                attribute_id = schema.attribute_ids[attribute_index]
                dedupe_key = (reference_id, "modify", attribute_id, "")
                if dedupe_key in seen_queries:
                    continue
                seen_queries.add(dedupe_key)
                selected_rows.append(
                    (reference_id, None, attribute_index, priority[0], "modify", provenance)
                )
        while not conditional_contrast_only and len(selected_rows) < limit and ordered_keys:
            remaining_keys: list[tuple[str, str]] = []
            for key in ordered_keys:
                queue = queues[key]
                if not queue:
                    continue
                reference_row, target_row, attribute_index, provenance = queue.pop()
                reference_id = _identifier_text(item_ids[reference_row])
                target_id = _identifier_text(item_ids[target_row]) if target_row is not None else ""
                operation = key[1]
                attribute_id = schema.attribute_ids[attribute_index]
                dedupe_key = (reference_id, operation, attribute_id, target_id)
                if dedupe_key in seen_queries:
                    continue
                seen_queries.add(dedupe_key)
                selected_rows.append((reference_id, target_id or None, attribute_index, key[0], operation, provenance))
                if queue:
                    remaining_keys.append(key)
                if len(selected_rows) >= limit:
                    break
            ordered_keys = remaining_keys

        for reference_id, target_id, attribute_index, dimension, operation, provenance in selected_rows:
            attribute_id = schema.attribute_ids[attribute_index]
            append_query(
                reference_id,
                attribute_id,
                operation,
                split,
                keep_ids=[attribute_id] if operation == "keep" else (),
                provenance=provenance,
                audit_target_id=target_id or "",
            )
    if not output:
        raise ValueError("没有由可靠已知标签构成的可用组合查询；不会生成替代监督")
    return output


def write_reference_image_manifest(
    query_rows: Sequence[Mapping[str, str]],
    row_manifest: Sequence[Mapping[str, str]],
    output_path: str | Path,
) -> Path:
    """导出去重参考图清单，保留 item_ID 到历史行号、划分和 query 的对应关系。"""
    manifest_by_id: dict[str, Mapping[str, str]] = {}
    for row in row_manifest:
        item_id = _identifier_text(row.get("item_ID", ""))
        if not item_id or item_id in manifest_by_id:
            raise ValueError(f"row_manifest 的 item_ID 缺失或重复：{item_id!r}")
        manifest_by_id[item_id] = row
    queries_by_reference: dict[str, list[str]] = {}
    split_by_reference: dict[str, str] = {}
    for row in query_rows:
        item_id = _identifier_text(row.get("reference_item_ID", ""))
        query_id = str(row.get("query_id", ""))
        if not item_id or not query_id:
            raise ValueError("模拟 query 必须含 reference_item_ID 和 query_id")
        if item_id not in manifest_by_id:
            raise ValueError(f"参考图 item_ID 不在 row_manifest：{item_id}")
        manifest_row = manifest_by_id[item_id]
        split = str(row.get("split", manifest_row.get("split", "")))
        canonical = {"val": "validation", "valid": "validation", "dev": "validation"}.get(split.lower(), split.lower())
        manifest_split = str(manifest_row.get("split", "")).lower()
        manifest_split = {"val": "validation", "valid": "validation", "dev": "validation"}.get(manifest_split, manifest_split)
        if canonical != manifest_split or canonical == "excluded":
            raise ValueError(f"query {query_id} 的 reference split 映射不一致或已 excluded")
        if item_id in split_by_reference and split_by_reference[item_id] != canonical:
            raise ValueError(f"参考图 item_ID 跨集合重复出现：{item_id}")
        split_by_reference[item_id] = canonical
        queries_by_reference.setdefault(item_id, []).append(query_id)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ("item_ID", "idx", "feature_row", "shard_id", "split", "query_id", "query_ids")
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item_id in sorted(
            queries_by_reference,
            key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
        ):
            source = manifest_by_id[item_id]
            query_ids = sorted(set(queries_by_reference[item_id]))
            writer.writerow(
                {
                    "item_ID": item_id,
                    "idx": source.get("idx", ""),
                    "feature_row": source.get("feature_row", ""),
                    "shard_id": source.get("shard_id", source.get("source_shard", "")),
                    "split": split_by_reference[item_id],
                    "query_id": query_ids[0],
                    "query_ids": json.dumps(query_ids, ensure_ascii=False),
                }
            )
    temporary.replace(destination)
    return destination


def validate_simulated_query_split_isolation(
    query_rows: Sequence[Mapping[str, str]],
    split_by_item_id: Mapping[str, str],
) -> None:
    """確認 query 參考圖與審計目標均屬同一正式集合，並拒絕 excluded 項。"""
    pair_split: dict[frozenset[str], str] = {}
    query_splits: dict[str, str] = {}
    for row in query_rows:
        query_id = str(row.get("query_id", ""))
        reference_id = _identifier_text(row.get("reference_item_ID", ""))
        split = str(row.get("split", "")).lower()
        split = {"val": "validation", "valid": "validation", "dev": "validation"}.get(split, split)
        if not query_id or reference_id not in split_by_item_id:
            raise ValueError("模拟 query 缺少 query_id 或 reference item_ID 不在正式划分")
        if split not in {"train", "validation", "test"} or split_by_item_id[reference_id] != split:
            raise ValueError(f"query {query_id} 的参考图跨集合或属于 excluded")
        if query_id in query_splits and query_splits[query_id] != split:
            raise ValueError(f"同一 query_id 跨集合出现：{query_id}")
        query_splits[query_id] = split
        target_id = _identifier_text(row.get("target_item_ID_for_audit_only", ""))
        if target_id:
            if target_id not in split_by_item_id or split_by_item_id[target_id] != split:
                raise ValueError(f"query {query_id} 的审计目标图不属于同一正式集合")
            pair = frozenset((reference_id, target_id))
            previous_split = pair_split.setdefault(pair, split)
            if previous_split != split:
                raise ValueError(f"同一或反向图像对跨集合泄漏：{reference_id}, {target_id}")


def query_statistics(
    query_rows: Sequence[Mapping[str, str]],
    conditional_contrast_records: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """汇总分集合、操作和属性头的模拟查询覆盖，不推断检索性能。"""
    grouped: dict[str, dict[str, Any]] = {}
    by_target: dict[str, int] = {}
    references: dict[str, set[str]] = {split: set() for split in ("train", "validation", "test")}
    conditional_record_counts = {split: 0 for split in references}
    conditional_source_counts: dict[str, int] = {}
    conditional_query_counts = {split: 0 for split in references}
    conditional_target_counts: dict[str, int] = {}
    for record in conditional_contrast_records:
        split = _canonical_split(record.get("safe_split", ""))
        if split in conditional_record_counts:
            conditional_record_counts[split] += 1
            source_id = _identifier_text(record.get("source_positive", ""))
            key = f"{split}/{source_id}"
            conditional_source_counts[key] = conditional_source_counts.get(key, 0) + 1
    for row in query_rows:
        split = str(row.get("split", ""))
        operation = str(row.get("operation", ""))
        dimension = str(row.get("dimension", ""))
        key = f"{split}/{dimension}/{operation}"
        stats = grouped.setdefault(key, {"split": split, "dimension": dimension, "operation": operation, "queries": 0})
        stats["queries"] += 1
        target_ids = parse_id_list(row.get("target_attribute_ids"))
        for target_id in target_ids:
            target_key = f"{split}/{dimension}/{operation}/{target_id}"
            by_target[target_key] = by_target.get(target_key, 0) + 1
            if row.get("label_provenance") == "derived_conditional_contrast":
                conditional_target_counts[f"{split}/{target_id}"] = (
                    conditional_target_counts.get(f"{split}/{target_id}", 0) + 1
                )
        if row.get("label_provenance") == "derived_conditional_contrast" and split in conditional_query_counts:
            conditional_query_counts[split] += 1
        if split in references:
            references[split].add(_identifier_text(row.get("reference_item_ID", "")))
    return {
        "query_count": len(query_rows),
        "unique_reference_images_by_split": {split: len(ids) for split, ids in references.items()},
        "queries_by_split_dimension_operation": [grouped[key] for key in sorted(grouped)],
        "queries_by_split_dimension_operation_target": [
            {"key": key, "queries": by_target[key]} for key in sorted(by_target)
        ],
        "conditional_sleeve_supervision": {
            "record_count_by_split": conditional_record_counts,
            "source_positive_record_count_by_split": [
                {"key": key, "records": conditional_source_counts[key]}
                for key in sorted(conditional_source_counts)
            ],
            "generated_modify_query_count_by_split": conditional_query_counts,
            "generated_modify_query_count_by_target_state": [
                {"key": key, "queries": conditional_target_counts[key]}
                for key in sorted(conditional_target_counts)
            ],
        },
        "candidate_retrieval_not_run": True,
    }


def generate_from_config(config_path: str | Path) -> Path:
    config_file = resolve_config_path(config_path)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    data = config["data"]
    labels_path = resolve_config_path(data["labels"])
    if not labels_path.is_file():
        raise FileNotFoundError(f"清洗标签尚未交付：{labels_path}")
    manifest = read_csv_rows(resolve_config_path(data["row_manifest"]))
    split_payload = json.loads(resolve_config_path(data["original_split"]).read_text(encoding="utf-8"))
    assignments = split_payload.get("assignments")
    if not isinstance(assignments, Mapping):
        raise ValueError("请先将原划分转换为按 item_ID 对齐的 canonical JSON")
    memberb = config["memberb"]
    _, vocabulary_path, _ = resolve_memberb_package_paths(
        memberb["root"],
        memberb.get("experiment", "B"),
        vocabulary_path=memberb.get("vocabulary_path"),
        inference_file=memberb.get("inference_file"),
        checkpoint_path=memberb.get("checkpoint_paths", {}).get(memberb.get("experiment", "B")),
    )
    vocabulary = AttributeSchema.from_files(vocabulary_path)
    with np.load(labels_path, allow_pickle=False) as archive:
        source_key = "label_source" if "label_source" in archive.files else "source_code"
        for required in ("item_ID", "targets", "known_mask", "attribute_ids", source_key):
            if required not in archive.files:
                raise ValueError(f"标签缓存缺少真实/派生来源字段 {required}")
        item_ids = [_identifier_text(value) for value in archive["item_ID"].tolist()]
        if [_identifier_text(value) for value in archive["attribute_ids"].tolist()] != list(vocabulary.attribute_ids):
            raise ValueError("标签词表顺序与真实 12 头词表不一致")
        targets = np.asarray(archive["targets"], dtype=np.float32)
        known = np.asarray(archive["known_mask"], dtype=bool)
        source = np.asarray(archive[source_key], dtype=np.uint8)
    conditional_records: list[dict[str, Any]] = []
    if data.get("conditional_contrast_supervision"):
        feature_rows = {row["item_ID"]: int(row["feature_row"]) for row in manifest}
        _, conditional_records = load_conditional_contrast_states(
            data["conditional_contrast_supervision"],
            vocabulary,
            item_ids,
            {str(key): str(value) for key, value in assignments.items()},
            feature_rows=feature_rows,
        )
    output_rows = construct_simulated_queries(
        item_ids,
        targets,
        known,
        source,
        {str(key): str(value) for key, value in assignments.items()},
        vocabulary,
        conditional_contrast_records=conditional_records,
        conditional_contrast_only=bool(data.get("conditional_contrast_only", False)),
        supported_dimensions=data.get(
            "simulated_dimensions", ("sleeve_length", "neckline", "color", "pattern")
        ),
        max_queries_per_split=data.get(
            "max_queries_by_split", int(data.get("max_simulated_queries_per_split", 1000))
        ),
        max_pair_samples_per_split=data.get(
            "max_pair_samples_by_split", int(data.get("max_pair_samples_per_split", 10000))
        ),
        seed=int(data.get("simulation_seed", 20261211)),
    )
    validate_simulated_query_split_isolation(output_rows, assignments)
    destination = resolve_config_path(data["query_annotations_output"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    temporary.replace(destination)
    manifest_rows = read_csv_rows(resolve_config_path(data["row_manifest"]))
    reference_output = data.get("reference_manifest_output")
    if reference_output:
        write_reference_image_manifest(
            output_rows, manifest_rows, resolve_config_path(reference_output)
        )
    statistics_output = data.get("query_statistics_output")
    if statistics_output:
        stats_path = resolve_config_path(statistics_output)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(
            json.dumps(
                query_statistics(output_rows, conditional_records),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="外部 JSON 配置路径")
    args = parser.parse_args()
    print(generate_from_config(args.config))


if __name__ == "__main__":
    main()
