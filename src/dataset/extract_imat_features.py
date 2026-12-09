#!/usr/bin/env python3
"""从 iMaterialist Fashion Attribute 流式抽样并提取 CLIP 特征。

做什么
------
1. 从 HuggingFace `Marqo/iMaterialist` **流式**读取（不下载 71 GB 全量）
2. 按「每个属性取值最多保留 quota 张」抽样，保证冷门类别也有样本
3. 用官方 Context-I2W 检查点里的 CLIP ViT-L/14 编码，输出 768 维特征
4. 分片落盘，中断不丢已完成的部分

产物
----
    out/
      feats_00000.npy      (N, 768) float32，已 L2 归一化
      labels_00000.jsonl   每行一条：{"idx":…, "item_ID":…, "labels":{…}}
      meta.json            抽样参数、各取值计数、失败统计、耗时
      DONE                 全部完成标记

为什么用这个 CLIP
-----------------
和检索用的是同一个编码器（`epoch_30.pt` 里的 `state_dict`），
预处理也直接用官方的 `model.clip._transform`，特征空间与检索一致。

用法
----
本地小规模验证：
    python extract_imat_features.py --repo ../.tmp/repo_min \
        --checkpoint ../../checkpoints/context_i2w/epoch_30.pt \
        --out ../../.tmp/imat_test --limit 6 --batch-size 2 --device cpu

只验证抽样逻辑（不加载模型）：
    python extract_imat_features.py --no-model --out ../../.tmp/imat_test --limit 20

Kaggle 全量：
    python extract_imat_features.py --repo /kaggle/input/.../repo \
        --checkpoint /kaggle/input/.../epoch_30.pt \
        --out /kaggle/working/imat_out --quota 200 --max-images 40000
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

GROUPS = ("category", "color", "material", "sleeve", "pattern", "neckline")
DATASET = "Marqo/iMaterialist"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=None, help="官方仓库根目录（含 model/ 与 third_party/）")
    p.add_argument("--checkpoint", default=None, help="epoch_30.pt")
    p.add_argument("--out", required=True, help="输出目录")
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--quota", type=int, default=200, help="每个属性取值最多保留多少张")
    p.add_argument("--max-images", type=int, default=40000, help="总量上限")
    p.add_argument("--shard-size", type=int, default=2000, help="每片多少张")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0, help="只读前 N 行，用于冒烟测试")
    p.add_argument("--max-scan", type=int, default=0, help="扫描到 N 行就停（0=不限）")
    p.add_argument("--max-seconds", type=int, default=0, help="运行超过 N 秒就收尾（0=不限）")
    p.add_argument("--no-model", action="store_true", help="只抽样不编码（验证流式与抽样逻辑）")
    return p.parse_args()


def as_list(v) -> list[str]:
    """标签字段可能是 None / str / list，统一成 list[str]。"""
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x]
    s = str(v).strip()
    return [s] if s else []


def prepare_repo(repo: str) -> str:
    """Kaggle 会把数据集里的 .gz 自动解压，导致官方分词器找不到词表文件。

    输入目录只读，所以必要时把 repo 复制到可写临时目录，并把 .txt 重新压回 .gz。
    """
    repo_path = Path(repo).resolve()
    bpe_gz = repo_path / "third_party" / "open_clip" / "bpe_simple_vocab_16e6.txt.gz"
    if bpe_gz.is_file():
        return str(repo_path)
    bpe_txt = bpe_gz.with_suffix("")          # 去掉 .gz，剩 .txt
    if not bpe_txt.is_file():
        raise FileNotFoundError(f"既没有 {bpe_gz.name} 也没有 {bpe_txt.name}，repo 路径可能不对")
    dst = Path(tempfile.mkdtemp(prefix="repo_")) / "repo"
    shutil.copytree(repo_path, dst)
    with bpe_txt.open("rb") as fin, gzip.open(dst / "third_party" / "open_clip" / bpe_gz.name, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    print(f"  词表被 Kaggle 解压过，已复制 repo 到 {dst} 并重新压成 .gz", flush=True)
    return str(dst)


def load_clip(repo: str, checkpoint: str, device: str):
    try:
        import einops  # noqa: F401
        import einops_exts  # noqa: F401
        import ftfy  # noqa: F401   # 官方 simple_tokenizer 依赖
        import regex  # noqa: F401  # 同上
    except ImportError:
        import subprocess
        print("  安装 einops / einops_exts / ftfy / regex …", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "einops", "einops_exts", "ftfy", "regex"], check=True)
    repo = prepare_repo(repo)
    sys.path.insert(0, str(Path(repo).resolve()))
    # 官方 third_party/open_clip/clip.py 依赖 pkg_resources.packaging，
    # 新版 setuptools 已移除该属性，这里补一句（与复现脚本里的补丁一致）
    try:
        from pkg_resources import packaging  # noqa: F401
        import packaging.version  # noqa: F401
    except Exception:  # noqa: BLE001
        pass

    import torch
    from model.model import build_model
    from model.clip import _transform

    print(f"加载检查点 {checkpoint}", flush=True)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
    model = build_model(sd).float().to(device).eval()
    transform = _transform(model.visual.input_resolution, is_train=False)
    n = sum(p.numel() for p in model.parameters())
    print(f"CLIP 就绪：{n / 1e6:.1f} M 参数，分辨率 {model.visual.input_resolution}", flush=True)
    return model, transform


def main() -> int:
    args = parse_args()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    if not args.no_model and not (args.repo and args.checkpoint):
        root = Path("/kaggle/input")
        if root.is_dir():
            reps = sorted(root.glob("**/repo/model/model.py"))
            cks = sorted(root.glob("**/epoch_30.pt"))
            if reps:
                args.repo = str(reps[0].parents[1])
            if cks:
                args.checkpoint = str(cks[0])
            print(f"  自动探测  repo={args.repo}  checkpoint={args.checkpoint}", flush=True)
    if not args.no_model and not (args.repo and args.checkpoint):
        print("[错误] 需要 --repo 和 --checkpoint，或者加 --no-model", file=sys.stderr)
        return 2

    print("=" * 70)
    print(f"数据集 {args.dataset}   quota={args.quota}   上限={args.max_images}")
    try:
        from datasets import load_dataset
    except ImportError:
        import subprocess
        print("  安装 datasets …", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
        from datasets import load_dataset

    ds = load_dataset(args.dataset, split="data", streaming=True)
    print("流式数据集已连接", flush=True)

    model = transform = device = None
    if not args.no_model:
        import torch
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            print("  [警告] CUDA 不可用，退回 CPU")
            device = "cpu"
        model, transform = load_clip(args.repo, args.checkpoint, device)

    counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    distinct: dict[str, set] = defaultdict(set)

    buf_feats: list[np.ndarray] = []   # 每项 (768,)
    buf_labels: list[dict] = []
    batch_tensors: list = []
    batch_labels: list[dict] = []

    shard = 0
    saved = scanned = failures = skipped_empty = skipped_quota = 0
    t0 = time.time()

    def flush_shard() -> None:
        nonlocal shard, saved, buf_feats, buf_labels
        if not buf_labels:
            return
        if buf_feats:
            np.save(out / f"feats_{shard:05d}.npy", np.stack(buf_feats).astype(np.float32))
        with (out / f"labels_{shard:05d}.jsonl").open("w", encoding="utf-8") as fh:
            for row in buf_labels:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  [分片 {shard:05d}] {len(buf_labels)} 张落盘（累计 {saved + len(buf_labels)}）", flush=True)
        saved += len(buf_labels)
        buf_feats, buf_labels = [], []
        shard += 1

    def encode_pending() -> None:
        nonlocal batch_tensors, batch_labels, buf_feats, buf_labels
        if not batch_tensors:
            return
        import torch
        with torch.no_grad():
            batch = torch.stack(batch_tensors).to(device)
            feats = model.encode_image(batch)
            feats = torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy()
        buf_feats.extend(list(feats))
        buf_labels.extend(batch_labels)
        batch_tensors, batch_labels = [], []
        if len(buf_labels) >= args.shard_size:
            flush_shard()

    for row in ds:
        scanned += 1
        if args.limit and scanned > args.limit:
            break

        labels = {g: as_list(row.get(g)) for g in GROUPS}
        if not any(labels.values()):
            skipped_empty += 1
            continue

        keys = [(g, v) for g in GROUPS for v in labels[g]]
        # 只要还有任一取值没满配额，就保留这张图
        if not any(counts[k] < args.quota for k in keys):
            skipped_quota += 1
            continue

        try:
            image = row["image"]
            if image.mode != "RGB":
                image = image.convert("RGB")
            tensor = transform(image) if transform is not None else None
        except Exception as exc:  # noqa: BLE001
            failures += 1
            if failures <= 5:
                print(f"  [跳过] item_ID={row.get('item_ID')} {type(exc).__name__}: {exc}", flush=True)
            continue

        label_row = {"idx": saved + len(buf_labels) + len(batch_labels),
                     "item_ID": row.get("item_ID"), "labels": labels}
        for g, v in keys:
            counts[(g, v)] += 1
            distinct[g].add(v)

        if tensor is not None:
            batch_tensors.append(tensor)
            batch_labels.append(label_row)
            if len(batch_tensors) >= args.batch_size:
                encode_pending()
        else:
            buf_labels.append(label_row)
            if len(buf_labels) >= args.shard_size:
                flush_shard()

        total = saved + len(buf_labels) + len(batch_labels)
        if scanned % 500 == 0:
            el = time.time() - t0
            print(f"  扫描 {scanned}  保留 {total}  {scanned / max(el, 1e-6):.1f} 行/s  "
                  f"失败 {failures}", flush=True)

        if total >= args.max_images:
            print(f"  达到上限 {args.max_images}，停止抽取", flush=True)
            break
        if args.max_scan and scanned >= args.max_scan:
            print(f"  达到扫描上限 {args.max_scan} 行，停止抽取", flush=True)
            break
        if args.max_seconds and time.time() - t0 >= args.max_seconds:
            print(f"  达到时间预算 {args.max_seconds}s，停止抽取", flush=True)
            break

    # 收尾
    if model is not None:
        encode_pending()
    flush_shard()

    report = {
        "dataset": args.dataset,
        "quota": args.quota,
        "max_images": args.max_images,
        "rows_scanned": scanned,
        "images_saved": saved,
        "image_failures": failures,
        "skipped_no_label": skipped_empty,
        "skipped_quota_full": skipped_quota,
        "counts_per_value": {f"{g}|{v}": c for (g, v), c in sorted(counts.items())},
        "distinct_values": {g: len(v) for g, v in distinct.items()},
        "seconds": round(time.time() - t_start, 1),
        "no_model": args.no_model,
    }
    (out / "meta.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "DONE").write_text("ok\n", encoding="utf-8")

    print("=" * 70)
    print(f"扫描 {scanned} 行，保留 {saved} 张，失败 {failures}，"
          f"无标签跳过 {skipped_empty}，配额已满跳过 {skipped_quota}")
    print("各属性不同取值数：", dict(report["distinct_values"]))
    print(f"耗时 {report['seconds']}s，结果写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
