"""只恢复已选参考图：使用 Hugging Face Dataset Viewer 按 item_ID 查询。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from PIL import Image

from .data_interface import read_csv_rows, resolve_config_path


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
    reference_manifest: str | Path,
    output_dir: str | Path,
    *,
    dataset: str = "Marqo/iMaterialist",
    config: str = "default",
    split: str = "data",
    api_base: str = "https://datasets-server.huggingface.co",
    batch_size: int = 20,
    timeout_seconds: int = 60,
    retry_count: int = 3,
    session: Any | None = None,
) -> dict[str, Any]:
    """按有限 ID 批次查询和下载图片，不扫描或缓存整个 iMaterialist 数据集。

    Dataset Viewer 对超大 Parquet 导出可能只索引部分数据；未命中 ID 会明示失败，
    不会用相似图片或其他 item_ID 替代。
    """
    if batch_size < 1 or retry_count < 0:
        raise ValueError("batch_size 必须为正数，retry_count 不得为负")
    manifest_path = resolve_config_path(reference_manifest)
    rows = read_csv_rows(manifest_path)
    if not rows:
        raise ValueError("reference manifest 为空")
    item_rows: dict[int, dict[str, str]] = {}
    for row in rows:
        item_id = str(row.get("item_ID", "")).strip()
        if not item_id:
            raise ValueError("reference manifest 缺少 item_ID")
        try:
            numeric_id = int(item_id)
        except ValueError as exc:
            raise ValueError(f"Marqo/iMaterialist item_ID 必须是整数：{item_id}") from exc
        if numeric_id in item_rows:
            raise ValueError(f"reference manifest 的 item_ID 重复：{item_id}")
        item_rows[numeric_id] = row

    if session is None:
        import requests

        session = requests.Session()
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    destination = resolve_config_path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    by_id: dict[int, Mapping[str, Any]] = {}
    ids = sorted(item_rows)
    partial_index = False
    for start in range(0, len(ids), batch_size):
        chunk = ids[start : start + batch_size]
        predicate = " OR ".join(f'"item_ID"={item_id}' for item_id in chunk)
        params = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "where": predicate,
            "offset": 0,
            "length": min(100, len(chunk)),
        }
        last_error: Exception | None = None
        payload: Mapping[str, Any] | None = None
        for attempt in range(retry_count + 1):
            try:
                response = session.get(
                    f"{api_base.rstrip('/')}/filter",
                    params=params,
                    headers=headers,
                    timeout=timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                break
            except Exception as exc:  # 网络与服务端短暂错误允许有限重试。
                last_error = exc
                if attempt < retry_count:
                    time.sleep(min(2**attempt, 8))
        if payload is None:
            raise RuntimeError(f"Hugging Face filter API 请求失败：{last_error}") from last_error
        partial_index = partial_index or bool(payload.get("partial", False))
        for result in payload.get("rows", []):
            record = result.get("row", {})
            try:
                found_id = int(record["item_ID"])
            except (KeyError, TypeError, ValueError):
                continue
            if found_id in item_rows:
                if found_id in by_id:
                    raise ValueError(f"Dataset Viewer 返回重复 item_ID：{found_id}")
                by_id[found_id] = result

    missing = sorted(set(item_rows) - set(by_id))
    if missing:
        raise RuntimeError(
            "Dataset Viewer 未返回全部请求图片。"
            + ("该响应标记为部分索引。" if partial_index else "")
            + "该端点对超大 Parquet 数据可能只索引部分内容；"
            f"缺少 {len(missing)}/{len(item_rows)} 个 item_ID，示例：{missing[:10]}。"
            "请从原始图片源补齐这些 ID 后再继续。"
        )

    download_rows: list[dict[str, str]] = []
    downloaded = reused = 0
    for numeric_id in ids:
        result = by_id[numeric_id]
        record = result["row"]
        image_field = record.get("image")
        image_url = image_field.get("src") if isinstance(image_field, Mapping) else None
        if not image_url:
            raise ValueError(f"Dataset Viewer 结果缺少 image.src：item_ID={numeric_id}")
        parsed = urlparse(str(image_url))
        if parsed.scheme != "https" or parsed.hostname not in {
            "datasets-server.huggingface.co",
            "huggingface.co",
        }:
            raise ValueError(f"不接受非 Hugging Face HTTPS 图片地址：{image_url!r}")
        target = destination / f"{numeric_id}.jpg"
        if target.is_file():
            with Image.open(target) as image:
                image.verify()
            reused += 1
        else:
            response = session.get(str(image_url), headers=headers, timeout=timeout_seconds)
            response.raise_for_status()
            _atomic_image_write(response.content, target)
            downloaded += 1
        source_row = str(result.get("row_idx", ""))
        reference = item_rows[numeric_id]
        download_rows.append(
            {
                "item_ID": str(numeric_id),
                "idx": reference.get("idx", ""),
                "feature_row": reference.get("feature_row", ""),
                "split": reference.get("split", ""),
                "query_ids": reference.get("query_ids", reference.get("query_id", "")),
                "source_row_idx": source_row,
                "image_path": target.name,
            }
        )

    manifest_out = destination / "restored_reference_images.csv"
    fields = ("item_ID", "idx", "feature_row", "split", "query_ids", "source_row_idx", "image_path")
    temporary = manifest_out.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(download_rows)
    temporary.replace(manifest_out)
    summary = {
        "dataset": dataset,
        "config": config,
        "split": split,
        "requested_item_count": len(item_rows),
        "downloaded_count": downloaded,
        "reused_count": reused,
        "image_dir": str(destination),
        "manifest": str(manifest_out),
        "source_rows": [row["source_row_idx"] for row in download_rows],
    }
    (destination / "restore_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="去重的 reference_image_manifest.csv")
    parser.add_argument("--output-dir", required=True, help="仅存放所需参考图的目录")
    parser.add_argument("--dataset", default="Marqo/iMaterialist")
    parser.add_argument("--config", default="default")
    parser.add_argument("--split", default="data")
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()
    print(
        json.dumps(
            restore_reference_images(
                args.manifest,
                args.output_dir,
                dataset=args.dataset,
                config=args.config,
                split=args.split,
                batch_size=args.batch_size,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
