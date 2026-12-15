"""Run identity and non-mutating input verification."""

import importlib.metadata
import platform
import shutil
import subprocess
import sys

import numpy as np
import torch

from .core import CATS, CHECKPOINT, HERE, REPO, check, digest, read, save, signature
from .prepare_features import files, load_heads, metadata, staged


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
        len(set(cfg["random_seeds"])) >= 2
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


def inspect(s, args, res):
    from third_party.open_clip.clip import tokenize

    check(int(tokenize(["<|replace|>"])[0, 1]) == 49405, "unexpected tokenizer")
    s.job(
        "checkpoint",
        lambda: check(
            res["checkpoint"] == CHECKPOINT, "epoch_30.pt missing or wrong SHA256"
        ),
    )
    if args.heads:
        s.job("reference_tool", lambda: load_heads(args.heads, s))
    for cat in CATS:

        def verify(cat=cat):
            ids, rows, targets = metadata(args.fashion, cat, s.cfg)
            if (args.fashion / "visual" / cat / "meta.json").exists():
                z = staged(args.fashion, cat, ids, rows, targets, s.space)
                check(
                    z["visual"] is not None
                    and z["visual"].shape == (len(rows), len(ids))
                    and np.isfinite(z["visual"]).all(),
                    "invalid E6",
                )
            else:
                from PIL import Image

                for path in files(args.fashion, ids):
                    with Image.open(path) as image:
                        image.verify()

        s.job("verify_" + cat, verify)
    check(res["imat"], "missing iMaterialist")
    if args.heads:
        check(res["heads"], "missing reference tool")
