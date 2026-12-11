"""按 item_ID 立即恢复原图：Viewer 快速路径和显式启用的原始流备用路径。"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image
from .data_interface import read_csv_rows, resolve_config_path, sha256_file


def _atomic_image_write(content: bytes, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(content)
    try:
        with Image.open(temporary) as image:
            image.verify()
    except Exception:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"item_ID 图片内容不是有效图像：{destination.name}")
    temporary.replace(destination)


def restore_reference_images(
    reference_manifest: str | Path, output_dir: str | Path, *,
    dataset: str = "Marqo/iMaterialist", config: str = "default", split: str = "data",
    api_base: str = "https://datasets-server.huggingface.co", batch_size: int = 20,
    timeout_seconds: int = 60, retry_count: int = 3, session: Any | None = None,
    streaming_fallback: bool = False, stream_factory: Any | None = None,
    max_scan_rows: int | None = None, use_viewer: bool = True,
) -> dict[str, Any]:
    """仅保存所需 ID，不将整个流缓存到磁盘；字节保留原编码，不做 JPEG 重压缩。

    streaming_fallback 默认关闭，避免重启 Notebook 后静默启动大规模网络扫描。
    失败或中断时已匹配原图、缺失 ID 和来源仍落盘；下次验证已有图后跳过。
    """
    if not 1 <= batch_size <= 100 or retry_count < 0:
        raise ValueError("batch_size 必须为 1..100，retry_count 不得为负")
    if max_scan_rows is not None and max_scan_rows < 1:
        raise ValueError("max_scan_rows 必须为正数")
    started = time.perf_counter()
    rows = read_csv_rows(resolve_config_path(reference_manifest))
    item_rows = {}
    for row in rows:
        item_id = int(row["item_ID"])
        if item_id in item_rows:
            raise ValueError(f"reference manifest 的 item_ID 重复：{item_id}")
        item_rows[item_id] = row
    if not item_rows:
        raise ValueError("reference manifest 为空")
    destination = resolve_config_path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_out = destination / "restored_reference_images.csv"
    previous = {int(row["item_ID"]): row for row in read_csv_rows(manifest_out)} if manifest_out.exists() else {}
    saved, missing, errors = {}, set(item_rows), []
    downloaded = reused = scanned = 0
    partial_index = False
    if session is None:
        import requests
        session = requests.Session()
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    def record(item_id, source, source_row="", source_url=""):
        target = destination / f"{item_id}.jpg"
        saved[item_id] = {**{key: item_rows[item_id].get(key, "") for key in ("idx", "feature_row", "split")},
                          "item_ID": str(item_id), "query_ids": item_rows[item_id].get("query_ids", item_rows[item_id].get("query_id", "")),
                          "source_row_idx": str(source_row), "image_path": target.name,
                          "source": source, "source_url": source_url, "sha256": sha256_file(target)}
        missing.discard(item_id)

    def flush():
        fields = ("item_ID", "idx", "feature_row", "split", "query_ids", "source_row_idx", "image_path", "source", "source_url", "sha256")
        temporary = manifest_out.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(saved[key] for key in sorted(saved))
        temporary.replace(manifest_out)
        summary = {"dataset": dataset, "config": config, "split": split,
                   "requested_item_count": len(item_rows), "downloaded_count": downloaded,
                   "reused_count": reused, "recovered_count": len(saved), "missing_item_ids": sorted(missing),
                   "partial_viewer_index": partial_index, "scanned_rows": scanned,
                   "elapsed_seconds": time.perf_counter() - started, "errors": errors,
                   "image_dir": str(destination), "manifest": str(manifest_out),
                   "source_rows": [row["source_row_idx"] for row in saved.values()]}
        (destination / "restore_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        (destination / "missing_item_ids.json").write_text(json.dumps(sorted(missing)), encoding="utf-8")
        return summary

    try:
        for item_id in sorted(item_rows):
            target = destination / f"{item_id}.jpg"
            if target.is_file():
                try:
                    with Image.open(target) as image:
                        image.verify()
                    old = previous.get(item_id, {})
                    if old.get("sha256") and old["sha256"] != sha256_file(target):
                        raise ValueError("已有图片哈希不匹配")
                    record(item_id, old.get("source", "existing_verified"), old.get("source_row_idx", ""), old.get("source_url", ""))
                    reused += 1
                except (ValueError, OSError) as exc:
                    errors.append(f"{item_id}: {exc}; 将从原始来源重新恢复")
        flush()
        ids = sorted(missing)
        if use_viewer:
            for start in range(0, len(ids), batch_size):
                chunk = ids[start:start + batch_size]
                params = {"dataset": dataset, "config": config, "split": split,
                          "where": " OR ".join(f'"item_ID"={item_id}' for item_id in chunk),
                          "offset": 0, "length": len(chunk)}
                payload = None
                for attempt in range(retry_count + 1):
                    try:
                        response = session.get(f"{api_base.rstrip('/')}/filter", params=params, headers=headers, timeout=timeout_seconds)
                        response.raise_for_status()
                        payload = response.json()
                        break
                    except Exception as exc:
                        if attempt == retry_count:
                            errors.append(f"Viewer: {type(exc).__name__}: {exc}")
                        else:
                            time.sleep(min(2**attempt, 8))
                if payload is None:
                    continue
                partial_index |= bool(payload.get("partial", False))
                for result in payload.get("rows", []):
                    row = result.get("row", {})
                    item_id = int(row.get("item_ID", -1))
                    if item_id not in missing:
                        continue
                    try:
                        url = str(row.get("image", {}).get("src", ""))
                        parsed = urlparse(url)
                        if parsed.scheme != "https" or parsed.hostname not in {"datasets-server.huggingface.co", "huggingface.co"}:
                            raise ValueError("不接受非 Hugging Face HTTPS 图片地址")
                        response = session.get(url, headers=headers, timeout=timeout_seconds)
                        response.raise_for_status()
                        _atomic_image_write(response.content, destination / f"{item_id}.jpg")
                        downloaded += 1
                        record(item_id, "dataset_viewer", result.get("row_idx", ""), url)
                        flush()  # 部分索引未命中不阻塞已找到图片。
                    except Exception as exc:
                        errors.append(f"Viewer image {item_id}: {exc}")
        if missing and streaming_fallback:
            if stream_factory is None:
                from datasets import Image as HFImage, load_dataset
                stream = load_dataset(dataset, split=split, streaming=True)
                stream = stream.select_columns(["item_ID", "image"])
                stream = stream.cast_column("image", HFImage(decode=False))
            else:
                stream = stream_factory()
            for row in stream:
                scanned += 1
                item_id = int(row["item_ID"])
                if item_id in missing:
                    image = row["image"]
                    content = image.get("bytes")
                    if content is None and image.get("path") and Path(image["path"]).is_file():
                        content = Path(image["path"]).read_bytes()
                    if content is None:
                        errors.append(f"stream {item_id}: 无原始字节；不以重编码替代")
                    else:
                        _atomic_image_write(content, destination / f"{item_id}.jpg")
                        downloaded += 1
                        record(item_id, "hf_original_stream", scanned - 1)
                        flush()
                if not missing or (max_scan_rows is not None and scanned >= max_scan_rows):
                    break
    finally:
        summary = flush()
    if missing:
        raise RuntimeError(f"原图缺少 {len(missing)}/{len(item_rows)} 个 item_ID；已保存命中图片和恢复清单。"
                           f"Viewer 可能只有部分索引；可显式开启 streaming_fallback。缺失示例：{sorted(missing)[:10]}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", default="Marqo/iMaterialist")
    parser.add_argument("--config", default="default")
    parser.add_argument("--split", default="data")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--streaming-fallback", action="store_true")
    parser.add_argument("--skip-viewer", action="store_true")
    parser.add_argument("--max-scan-rows", type=int)
    args = parser.parse_args()
    print(json.dumps(restore_reference_images(args.manifest, args.output_dir, dataset=args.dataset,
                     config=args.config, split=args.split, batch_size=args.batch_size,
                     streaming_fallback=args.streaming_fallback, use_viewer=not args.skip_viewer,
                     max_scan_rows=args.max_scan_rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
