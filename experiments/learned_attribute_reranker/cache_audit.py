"""统计真实 Top-K 标签监督覆盖、显式正负候选和可比排序对。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .data_interface import cache_directory, verify_shared_groups, read_csv_rows


def _empty_counts() -> dict[str, Any]:
    return {
        "query_ids": set(),
        "reference_item_ids": set(),
        "valid_candidates": 0,
        "supervised_candidates": 0,
        "satisfied_candidates": 0,
        "violated_candidates": 0,
        "comparable_rank_pairs": 0,
        "queries_with_rank_pairs": 0,
    }


def _finish_counts(stats: dict[str, Any]) -> dict[str, Any]:
    result = dict(stats)
    result["query_count"] = len(result.pop("query_ids"))
    result["reference_image_count"] = len(result.pop("reference_item_ids"))
    result["candidate_supervision_coverage"] = result["supervised_candidates"] / max(1, result["valid_candidates"])
    result["query_rank_coverage"] = result["queries_with_rank_pairs"] / max(1, result["query_count"])
    return result


def summarize_cache_supervision(
    cache_root: str | Path,
    query_annotations: str | Path,
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """只讀模型輸入 mapping 與獨立 supervision，不將標籤併入推理特徵。"""
    root = Path(cache_root).expanduser().resolve()
    verify_shared_groups(root)
    query_rows = read_csv_rows(query_annotations)
    annotation_by_query: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in query_rows:
        annotation_by_query[str(row["query_id"])].append(row)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    dimensions = list(metadata["dimensions"])
    totals: dict[str, Any] = {
        "cache_dir": str(root),
        "dimensions": dimensions,
        "by_split": {},
        "candidate_sources_are_training_supervision_only": True,
        "fashioniq_recall": None,
    }
    input_paths = sorted(cache_directory(root, "model_inputs").glob("part-*.pt"))
    if not input_paths:
        raise FileNotFoundError(f"缓存中没有 model_inputs：{root}")

    split_stats: dict[str, dict[str, Any]] = {}
    by_dimension: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_operation: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for input_path in input_paths:
        mapping_path = cache_directory(root, "mapping") / input_path.name
        supervision_path = root / "supervision" / input_path.name
        inputs = torch.load(input_path, map_location="cpu", weights_only=False)
        mapping = torch.load(mapping_path, map_location="cpu", weights_only=False)
        supervision = torch.load(supervision_path, map_location="cpu", weights_only=False)
        valid = inputs["candidate_valid_mask"].bool()
        candidate_known = supervision["candidate_supervision_mask"].bool() & valid
        satisfied = candidate_known & (supervision["candidate_satisfied"] == 1)
        violated = candidate_known & (supervision["candidate_satisfied"] == 0)
        pair_mask = supervision["candidate_pair_mask"].bool()
        attr_mask = supervision["attribute_satisfaction_mask"].bool()
        attr_targets = supervision["attribute_satisfaction_targets"]
        for row_index, query_id_value in enumerate(mapping["query_ids"]):
            query_id = str(query_id_value)
            split = str(mapping["query_split"][row_index])
            reference_id = str(mapping["reference_item_ids"][row_index])
            candidate_count = int(valid[row_index].sum().item())
            known_count = int(candidate_known[row_index].sum().item())
            positive_count = int(satisfied[row_index].sum().item())
            negative_count = int(violated[row_index].sum().item())
            rank_pair_count = int(pair_mask[row_index].sum().item())
            current = split_stats.setdefault(split, _empty_counts())
            current["query_ids"].add(query_id)
            current["reference_item_ids"].add(reference_id)
            current["valid_candidates"] += candidate_count
            current["supervised_candidates"] += known_count
            current["satisfied_candidates"] += positive_count
            current["violated_candidates"] += negative_count
            current["comparable_rank_pairs"] += rank_pair_count
            current["queries_with_rank_pairs"] += int(rank_pair_count > 0)

            annotations = annotation_by_query.get(query_id, [])
            if not annotations:
                raise ValueError(f"Top-K mapping 的 query_id 不在 query annotations：{query_id}")
            for annotation in annotations:
                dimension = str(annotation.get("dimension", ""))
                operation = str(annotation.get("operation", ""))
                if dimension not in dimensions:
                    raise ValueError(f"query {query_id} 的 dimension 不在 cache metadata：{dimension}")
                for bucket, key in (
                    (by_dimension, dimension),
                    (by_operation, operation),
                    (by_pair, f"{dimension}/{operation}"),
                ):
                    stats = bucket[split].setdefault(key, _empty_counts())
                    stats["query_ids"].add(query_id)
                    stats["reference_item_ids"].add(reference_id)
                    stats["valid_candidates"] += candidate_count
                    if dimension in dimensions:
                        dim_index = dimensions.index(dimension)
                        dim_known = attr_mask[row_index, :, dim_index] & valid[row_index]
                        dim_positive = dim_known & (attr_targets[row_index, :, dim_index] == 1)
                        dim_negative = dim_known & (attr_targets[row_index, :, dim_index] == 0)
                        stats["supervised_candidates"] += int(dim_known.sum().item())
                        stats["satisfied_candidates"] += int(dim_positive.sum().item())
                        stats["violated_candidates"] += int(dim_negative.sum().item())
                        stats["comparable_rank_pairs"] += rank_pair_count
                    else:
                        stats["supervised_candidates"] += known_count
                        stats["satisfied_candidates"] += positive_count
                        stats["violated_candidates"] += negative_count
                        stats["comparable_rank_pairs"] += rank_pair_count
                    stats["queries_with_rank_pairs"] += int(rank_pair_count > 0)

    totals["by_split"] = {
        split: {
            **_finish_counts(stats),
            "by_dimension": {
                key: _finish_counts(value)
                for key, value in sorted(by_dimension[split].items())
            },
            "by_operation": {
                key: _finish_counts(value)
                for key, value in sorted(by_operation[split].items())
            },
            "by_dimension_operation": {
                key: _finish_counts(value)
                for key, value in sorted(by_pair[split].items())
            },
        }
        for split, stats in sorted(split_stats.items())
    }
    if output_path:
        destination = Path(output_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(totals, ensure_ascii=False, indent=2), encoding="utf-8")
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    print(json.dumps(summarize_cache_supervision(args.cache, args.queries, output_path=args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
