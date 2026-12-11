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
    _identifier_text,
    load_conditional_contrast_states,
    read_csv_rows,
    resolve_config_path,
)
from .frozen_runtime import resolve_memberb_package_paths
from .prepare_data import LABEL_SOURCE_CODES
from .schema import AttributeSchema


TEMPLATES = {
    "modify": ("Change it to {value}.", "Make it {value} instead."),
    "add": ("Add {value}.", "Include {value}."),
    "remove": ("Remove {value}.", "Take away {value}."),
    "keep": ("Keep {value}.", "Retain {value}."),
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
    max_queries_per_split: int = 1000,
    seed: int = 20261211,
) -> list[dict[str, str]]:
    """只从已知且来源为真实/确定性派生的标签生成监督，不把未知当负例。"""
    count, classes = len(item_ids), schema.num_classes
    expected = (count, classes)
    if targets.shape != expected or known_mask.shape != expected or label_source.shape != expected:
        raise ValueError("模拟查询标签和来源必须与 item_ID 对齐并具有 [N,258] 形状")
    if max_queries_per_split < 1:
        raise ValueError("max_queries_per_split 必须大于 0")
    missing = [item_id for item_id in item_ids if item_id not in split_by_item_id]
    if missing:
        raise ValueError(f"正式划分缺少 item_ID：{missing[0]}")
    unknown_dimensions = set(supported_dimensions) - set(schema.dimensions)
    if unknown_dimensions:
        raise ValueError(f"不支持的模拟属性头：{sorted(unknown_dimensions)}")
    reliable = known_mask.astype(bool) & np.isin(
        label_source, [LABEL_SOURCE_CODES["real"], LABEL_SOURCE_CODES["deterministic_derived"]]
    )
    if np.any(reliable & ~np.isin(targets, [0, 1])):
        raise ValueError("可靠的已知属性标签必须为 0/1")

    by_split: dict[str, list[int]] = {name: [] for name in ("train", "validation", "test")}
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

    # 袖长三类互斥信息只在其标注的参考图和训练划分内生成 Modify。
    contrast_operations: list[tuple[str, str, str]] = []
    for record in conditional_contrast_records:
        reference_id = _identifier_text(record.get("item_ID", ""))
        if reference_id not in id_to_row or split_by_item_id.get(reference_id) != "train":
            raise ValueError(f"条件对照只允许引用正式训练集图片：{reference_id}")
        if str(record.get("safe_split", "")) != "train":
            raise ValueError("当前交接包的条件袖长对照只能来自 safe_split=train")
        reference_row = id_to_row[reference_id]
        source_id = _identifier_text(record.get("source_positive", ""))
        if source_id not in schema.attribute_ids:
            raise ValueError(f"条件袖长 source_positive 不在真实词表：{source_id}")
        source_index = schema.attribute_ids.index(source_id)
        if (
            schema.attribute_dimensions[source_index] != "sleeve_length"
            or not reliable[reference_row, source_index]
            or targets[reference_row, source_index] < 0.5
        ):
            raise ValueError(f"条件袖长 source_positive 未被该图可靠正例支持：{reference_id}")
        alternatives = record.get("reliable_contrast_classes", [])
        if isinstance(alternatives, str):
            alternatives = json.loads(alternatives)
        if not isinstance(alternatives, list) or len(alternatives) != 2:
            raise ValueError("每条条件袖长记录必须含两个可靠对照类别")
        for alternative in alternatives:
            target_id = _identifier_text(alternative)
            if target_id not in schema.attribute_ids:
                raise ValueError(f"条件袖长目标类别不在真实词表：{target_id}")
            target_index = schema.attribute_ids.index(target_id)
            if schema.attribute_dimensions[target_index] != "sleeve_length" or target_id == source_id:
                raise ValueError("袖长条件目标必须是 source_positive 之外的同头类别")
            contrast_operations.append((reference_id, target_id, "modify"))
    rng.shuffle(contrast_operations)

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
        template = TEMPLATES[operation][global_query_index % len(TEMPLATES[operation])]
        output.append(
            {
                "query_id": f"sim-{split}-{global_query_index:08d}",
                "reference_item_ID": reference_id,
                "target_item_ID_for_audit_only": audit_target_id,
                "caption1": template.format(value=schema.values[schema.attribute_ids.index(target_id)])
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
        split_count = 0
        if split == "train":
            selected_contrasts = [row for row in contrast_operations]
            for reference_id, target_id, operation in selected_contrasts[:max_queries_per_split]:
                append_query(
                    reference_id,
                    target_id,
                    operation,
                    split,
                    provenance="derived_conditional_contrast",
                )
                split_count += 1

        # 随机采样有向图像对，避免对 30k 真实训练图显式构造 O(N^2) 对象。
        pair_count = len(indices) * max(0, len(indices) - 1)
        remaining = max_queries_per_split - split_count
        sample_count = min(pair_count, max(512, remaining * 20)) if remaining > 0 else 0
        sampled_flat = (
            list(range(pair_count))
            if pair_count <= sample_count
            else rng.sample(range(pair_count), sample_count)
        )
        pairs: list[tuple[int, int]] = []
        row_width = max(1, len(indices) - 1)
        for flat in sampled_flat:
            left_pos, right_pos = divmod(flat, row_width)
            if right_pos >= left_pos:
                right_pos += 1
            pairs.append((indices[left_pos], indices[right_pos]))
        for reference_row, target_row in pairs:
            if split_count >= max_queries_per_split:
                break
            reference_id = _identifier_text(item_ids[reference_row])
            target_id = _identifier_text(item_ids[target_row])
            generated: list[tuple[int, str, tuple[int, ...], tuple[int, ...]]] = []
            for dimension in supported_dimensions:
                head_index = schema.dimensions.index(dimension)
                head = np.asarray(schema.head_indices[head_index], dtype=np.int64)
                ref_known = reliable[reference_row, head]
                target_known = reliable[target_row, head]
                ref_positive = targets[reference_row, head] >= 0.5
                target_positive = targets[target_row, head] >= 0.5

                # Modify 只在两侧该头均完整已知且各自恰有一个正状态时生成。
                if ref_known.all() and target_known.all():
                    ref_states = np.flatnonzero(ref_positive)
                    target_states = np.flatnonzero(target_positive)
                    if len(ref_states) == 1 and len(target_states) == 1 and ref_states[0] != target_states[0]:
                        generated.append((head[int(target_states[0])], "modify", (), ()))

                # 可共存属性按单类增删构造，不对同头其他值做互斥竞争。
                for local_index, global_index in enumerate(head.tolist()):
                    if not (ref_known[local_index] and target_known[local_index]):
                        continue
                    if not ref_positive[local_index] and target_positive[local_index]:
                        generated.append((global_index, "add", (), ()))
                    elif ref_positive[local_index] and not target_positive[local_index]:
                        generated.append((global_index, "remove", (), ()))
                    elif ref_positive[local_index] and target_positive[local_index]:
                        generated.append((global_index, "keep", (global_index,), ()))

            # 每个模拟 query 仅表达一个头内操作；同一图像对可生成不同 query，
            # 不把 Add/Remove/Keep 压缩成一个无法解释的复合标签。
            chosen = list({(item[0], item[1]): item for item in generated}.values())
            for global_index, operation, keep_indices, _ in chosen:
                append_query(
                    reference_id,
                    schema.attribute_ids[global_index],
                    operation,
                    split,
                    keep_ids=[schema.attribute_ids[index] for index in keep_indices]
                    if operation == "keep" else (),
                    audit_target_id=target_id,
                )
                split_count += 1
                if split_count >= max_queries_per_split:
                    break
    if not output:
        raise ValueError("没有由可靠已知标签构成的可用组合查询；不会生成替代监督")
    return output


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
        supported_dimensions=data.get(
            "simulated_dimensions", ("sleeve_length", "neckline", "color", "pattern")
        ),
        max_queries_per_split=int(data.get("max_simulated_queries_per_split", 1000)),
        seed=int(data.get("simulation_seed", 20261211)),
    )
    destination = resolve_config_path(data["query_annotations_output"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    temporary.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="外部 JSON 配置路径")
    args = parser.parse_args()
    print(generate_from_config(args.config))


if __name__ == "__main__":
    main()
