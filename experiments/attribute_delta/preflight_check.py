"""Run identity and non-mutating input verification."""

import importlib.metadata
import platform
import shutil
import subprocess
import sys

import numpy as np
import torch

from .core import CATS, CHECKPOINT, HERE, REPO, check, digest, read, save, signature
from .prepare_features import files, load_heads, load_imat, metadata, staged


def git(*args):
    p = subprocess.run(
        ["git", "-C", str(REPO), *args],
        capture_output=True,
        check=False,
        text=True,
        errors="replace",
    )
    return p.stdout.strip() if p.returncode == 0 else None


def versions(device):
    packages = {}
    for p in (
        "torch",
        "numpy",
        "torchvision",
        "ftfy",
        "regex",
        "einops",
        "einops-exts",
        "Pillow",
        "setuptools",
        "psutil",
    ):
        try:
            packages[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            packages[p] = None
    out = {
        "python": sys.version,
        "os": platform.platform(),
        "device": device,
        "packages": packages,
        "cuda": torch.version.cuda,
        "commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "changes": git("status", "--porcelain", "--untracked-files=normal"),
    }
    if device == "cuda":
        check(torch.cuda.is_available(), "CUDA requested but unavailable")
        out.update(
            gpu=torch.cuda.get_device_name(0),
            available_total_bytes=torch.cuda.mem_get_info(),
        )
        torch.ones(1, device=device).cpu()
    return out


def lock(s, args):
    cfg = s.cfg
    check(
        len(set(cfg["random_seeds"])) == len(cfg["random_seeds"]) == 3
        and cfg["g2_candidate_cap"] > 0
        and cfg["minimum_reference_clusters_per_category"] >= 2
        and 0 < cfg["minimum_supported_fraction"] <= 1
        and len(cfg["templates"]) >= 2
        and cfg["bootstrap"] > 0,
        "invalid protocol",
    )
    out = s.out.resolve()
    check(
        not any(
            out.is_relative_to(p.resolve())
            for p in [args.fashion, args.imat, args.heads]
            if p
        ),
        "output inside input directory",
    )
    env = versions(s.device)
    source = {
        str(p.relative_to(REPO)): digest(p)
        for d in (HERE, REPO / "model", REPO / "third_party/open_clip")
        for p in sorted(d.glob("*.py"))
    }
    source["vocab"] = digest(
        REPO / "third_party/open_clip/bpe_simple_vocab_16e6.txt.gz"
    )
    resources = {}
    for name, p in [
        ("fashion", args.fashion),
        ("imat", args.imat),
        ("heads", args.heads),
        ("checkpoint", args.checkpoint),
    ]:
        if not p or not p.exists():
            resources[name] = None
            continue
        if p.is_file():
            resources[name] = digest(p)
            continue
        hashes = {
            str(f.relative_to(p)): digest(f)
            for f in sorted(p.rglob("*"))
            if f.is_file()
            and f.suffix.lower()
            in {
                ".json",
                ".jsonl",
                ".npy",
                ".npz",
                ".jpg",
                ".jpeg",
                ".png",
                ".webp",
                ".py",
                ".pt",
            }
        }
        resources[name] = {"files": len(hashes), "sha256": signature(hashes)}
    info = {
        "config": cfg,
        "space": s.space,
        "resources": resources,
        "source": source,
        "mode": "smoke" if args.stage == "smoke" else "formal",
        "device": s.device,
        "packages": env["packages"],
        "commit": env["commit"],
    }
    p = s.out / "protocol.json"
    if p.exists():
        check(read(p) == info, "run identity changed; choose a fresh --out")
    else:
        save(p, info)
    env.update(disk_free_bytes=shutil.disk_usage(s.out).free)
    save(s.out / "environment.json", env)
    return resources


def verify_common(res):
    check(res["checkpoint"] == CHECKPOINT, "epoch_30.pt missing or wrong SHA256")
    from third_party.open_clip.clip import tokenize

    check(int(tokenize(["<|replace|>"])[0, 1]) == 49405, "unexpected tokenizer")


def verify_fashion(s, root, cat):
    from PIL import Image

    ids, rows, targets = metadata(root, cat, s.cfg)
    if (root / "visual" / cat / "meta.json").exists():
        z = staged(root, cat, ids, rows, targets, s.space)
        if z["visual"] is not None:
            v = z["visual"]
            return (
                v.shape == (len(rows), len(ids))
                and np.isfinite(v).all()
                and np.abs(v).max() <= 1.001
            )
    for path in files(root, ids):
        with Image.open(path) as image:
            image.verify()
    return True


def verify_imat(s, root):
    if (root / "provenance.json").exists():
        load_imat(root, s, None)
        return
    import json

    from PIL import Image

    shards = sorted(root.glob("labels_*.jsonl")) or [root / "labels.jsonl"]
    ids = []
    for p in shards:
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            check(
                r.get("idx", len(ids)) == len(ids) and isinstance(r["labels"], dict),
                "invalid iMat row",
            )
            ids.append(str(r["item_ID"]))
    check(
        len(ids) > 1 and len(set(ids)) == len(ids) and not {"None", ""} & set(ids),
        "invalid iMat IDs",
    )
    for path in files(root, ids):
        with Image.open(path) as image:
            image.verify()


def inspect(s, args, res):
    """Recheck on each invocation, including direct --stage all."""
    verify_common(res)
    plan = {
        "imat": False,
        "fashion": False,
        "heads": False,
        "e6": False,
        "warnings": [],
    }
    if args.stage in ("all", "preflight", "geometry", "prepare"):
        if (
            not res["imat"]
            or not (args.imat / "labels.jsonl").exists()
            and not any(args.imat.glob("labels_*.jsonl"))
        ):
            plan["warnings"].append(
                "缺少 iMaterialist，跳过 G2、G3，G1 和 FashionIQ 独立执行。"
            )
        else:
            s.job("verify_imat", lambda: verify_imat(s, args.imat))
            plan["imat"] = "verify_imat" not in s.errors
    if args.stage not in ("geometry", "deltas"):
        if args.heads and res["heads"]:
            try:
                load_heads(args.heads, s)
                plan["heads"] = True
            except (
                OSError,
                ValueError,
                RuntimeError,
                KeyError,
                ImportError,
                TypeError,
            ) as exc:
                plan["warnings"].append(f"属性头校验失败，禁用该输入。{exc}")
        if not plan["heads"]:
            plan["warnings"].append(
                "未使用可选属性识别头，仅依赖明确的新旧属性文本。覆盖率可能为零。"
            )
        checks = [
            s.job("verify_" + c, lambda c=c: verify_fashion(s, args.fashion, c))
            for c in CATS
        ]
        plan["fashion"] = all(x is not None for x in checks)
        plan["e6"] = all(bool(x) for x in checks)
        if plan["fashion"] and not plan["e6"]:
            plan["warnings"].append("E6 缓存无效，禁止启动 C 路线。")
    for msg in plan["warnings"]:
        print(msg)
    save(s.out / "preflight.json", plan)
    return plan
