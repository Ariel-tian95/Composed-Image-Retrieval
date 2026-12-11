"""从旧缓存和显式查询标注迁移文本监督，不执行冻结模型、不改写 V0。"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from .data_interface import (TEXT_SUPERVISION_VERSION, apply_core_text_supervision,
                             read_csv_rows, sha256_file)
from .training import CachedQueryDataset, schema_from_cache


def _migrate_text_supervision(source: str | Path, destination: str | Path, queries: str | Path) -> Path:
    source, destination, queries = Path(source).resolve(), Path(destination).resolve(), Path(queries)
    if destination.exists() or source in destination.parents or destination in source.parents:
        raise FileExistsError("迁移需要源缓存以外的全新独立目录，保留旧版缓存")
    final_destination = destination
    destination = destination.with_name(destination.name + ".migrating")
    if destination.exists():
        raise FileExistsError(f"存在未完成迁移，请先检查：{destination}")
    for split in ("train", "validation", "test"):
        CachedQueryDataset(source, split)  # 仅检查缓存/划分契约，不计算 test 指标。
    schema = schema_from_cache(source)
    rows = read_csv_rows(queries)
    row_by_query = {}
    for row in rows:
        row_by_query.setdefault(str(row["query_id"]), []).append(row)
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    query_digest = sha256_file(queries)
    if metadata.get("query_annotations_sha256") not in (None, query_digest):
        raise ValueError("查询文件哈希与旧缓存不一致；拒绝在另一套查询上迁移")
    source_hashes = {str(path.relative_to(source)).replace("\\", "/"): sha256_file(path)
                     for path in source.rglob("*") if path.is_file()}
    # 已导入缓存的归档 envelope 只证明旧版本完整性，不能复制为新版的有效清单。
    shutil.copytree(source, destination, ignore=lambda directory, names:
                    ["resource_manifest.json"] if Path(directory).resolve() == source else [])
    changed = 0
    for path in sorted((source / "mapping").glob("part-*.pt")):
        mapping = torch.load(path, map_location="cpu", weights_only=False)
        for qi, qid in enumerate(mapping["query_ids"]):
            annotations = row_by_query.get(str(qid), [])
            if not annotations:
                raise ValueError(f"缺少查询标注：{qid}；不默认为空监督")
            for row in annotations:
                if row["reference_item_ID"] != str(mapping["reference_item_ids"][qi]) or row["split"] != mapping["query_split"][qi]:
                    raise ValueError(f"查询参考图/集合不匹配：{qid}")
        old = torch.load(source / "supervision" / path.name, map_location="cpu", weights_only=False)
        supervision = {key: value.clone() for key, value in old.items()}
        apply_core_text_supervision(rows, mapping["query_ids"], supervision["value_targets"],
                                    supervision["value_mask"], schema,
                                    torch.tensor(metadata["trained_class_mask"]), metadata["enabled_heads"])
        changed += int((old["value_mask"] != supervision["value_mask"]).sum())
        torch.save(supervision, destination / "supervision" / path.name)
    # 对不应变化的全部文件逐字节核验，包括 gallery、mapping 和 model_inputs。
    for relative, digest in source_hashes.items():
        if not relative.startswith("supervision/") and relative not in {"metadata.json", "resource_manifest.json"}:
            if sha256_file(destination / relative) != digest:
                raise RuntimeError(f"迁移意外改变推理资源：{relative}")
    metadata.update({"cache_format_version": 2, "text_supervision_version": TEXT_SUPERVISION_VERSION,
                     "migration": {"source": str(source), "source_metadata_sha256": source_hashes["metadata.json"],
                                   "source_files_sha256": source_hashes, "queries_sha256": query_digest,
                                   "new_mask_positions": changed}})
    (destination / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(queries, destination / "source_queries.csv")
    destination.replace(final_destination)
    return final_destination


def migrate_text_supervision(source: str | Path, destination: str | Path, queries: str | Path) -> Path:
    from .resources import ensure_disk_space, cleanup_owned_temporary
    source, destination = Path(source).resolve(), Path(destination).resolve()
    staging = destination.with_name(destination.name + ".migrating")
    if destination.exists() or staging.exists():
        raise FileExistsError("目标或旧临时迁移目录已存在；不覆盖或清理历史数据")
    if not source.is_dir():
        raise FileNotFoundError(source)
    ensure_disk_space(destination.parent, sum(p.stat().st_size for p in source.rglob("*") if p.is_file()), operation="监督缓存迁移")
    try:
        return _migrate_text_supervision(source, destination, queries)
    except BaseException:
        cleanup_owned_temporary(staging, staging)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--queries", required=True)
    args = parser.parse_args()
    print(migrate_text_supervision(args.source, args.destination, args.queries))


if __name__ == "__main__":
    main()
