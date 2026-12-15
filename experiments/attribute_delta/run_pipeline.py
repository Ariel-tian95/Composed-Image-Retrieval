"""Run with python -m experiments.attribute_delta.run_pipeline."""

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import preflight_check, stage1_geometry, stage2_retrieval, stage3_report
from .build_text_deltas import build
from .core import CATS, HERE, SPACE, Store, check, matmul, read, residual, save
from .prepare_features import Frozen, fashion, load_imat


def smoke(s, data, ds):
    results = {}
    for c, z in data.items():
        x, supported, delta = stage2_retrieval.inputs(z, ds, np.arange(len(z["rows"])))
        d = delta(False)
        if not supported.any():
            # A numerical check on a real text direction, never used for a retrieval metric.
            d = np.broadcast_to(next(iter(ds.values())).mean(0), x.shape)
        check(
            np.array_equal(residual(x, d, 0), x)
            and np.array_equal(residual(z["q"], d, 0), z["q"]),
            "lambda zero",
        )
        residual(x, d, 1)
        residual(z["q"], d, 0.1)
        results[c] = {}
        for name, w in [
            ("Image-only", 0),
            ("A0", 0),
            ("A1", 0.5),
            ("A2", 1),
            ("A3", 1),
            ("B0", 0),
            ("B1", 0.1),
        ]:
            v = stage2_retrieval.transform(
                name, x, z["t"], z["q"], delta(name == "A2"), supported, w, 0
            )
            rr = stage2_retrieval.ranks(matmul(v, z["g"], s.device), z["targets"])
            results[c][name] = {
                "ranks": rr,
                "recall": stage2_retrieval.hits(rr).mean(0),
                "supported": int(supported.sum()),
            }
    save(s.out / "smoke_only.json", results)


def pipeline(s, args, encoder, plan):
    from .coverage_audit import coverage

    stage = args.stage
    imat = None
    if stage in ("all", "prepare", "geometry") and plan["imat"]:
        imat = s.job("imat", lambda: load_imat(args.imat, s, encoder))
    ds = s.job("deltas", lambda: build(s, encoder)) if stage != "prepare" else None
    if stage in ("geometry", "all") and ds:
        s.job("geometry", lambda: stage1_geometry.geometry(s, ds, imat))
    if stage in ("smoke", "baseline", "prepare", "retrieval", "all"):
        if not plan["fashion"]:
            return
        data = {
            c: s.job(
                "features_" + c,
                lambda c=c: fashion(
                    args.fashion,
                    c,
                    s,
                    encoder,
                    args.heads if plan["heads"] else None,
                    stage == "smoke",
                ),
            )
            for c in CATS
        }
        if all(data.values()):
            coverage(
                [r for c in CATS for r in data[c]["rows"]], s.cfg, s.out, plan["heads"]
            )
        if stage == "prepare":
            return
        check(all(data.values()) and ds, "three categories and directions required")
        if stage == "baseline":
            stage2_retrieval.Retrieval(
                s, data, ds, args.fashion, encoder
            ).baseline_check()
        elif stage == "smoke":
            smoke(s, data, ds)
        else:
            stage2_retrieval.Retrieval(s, data, ds, args.fashion, encoder).run(
                plan["e6"]
            )


def usage(s, start):
    out = {"elapsed_seconds": time.perf_counter() - start}
    if s.device == "cuda" and torch.cuda.is_available():
        out["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    if os.name == "nt":
        try:
            import psutil

            out["peak_rss_bytes"] = psutil.Process().memory_info().peak_wset
        except ImportError:
            out["peak_rss_bytes"] = None
    else:
        import resource

        out["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    out["output_bytes"] = sum(p.stat().st_size for p in s.out.rglob("*") if p.is_file())
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=[
            "preflight",
            "prepare",
            "deltas",
            "geometry",
            "retrieval",
            "smoke",
            "baseline",
            "all",
            "report",
        ],
        required=True,
    )
    p.add_argument("--config", type=Path, default=HERE / "configs/protocol.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--fashion", type=Path, default=Path("data/fashion-iq"))
    p.add_argument("--imat", type=Path, default=Path("data/imat"))
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/epoch_30.pt"))
    p.add_argument("--heads", type=Path)
    args = p.parse_args(argv)
    if args.stage == "report":
        stage3_report.generate(args.out)
        return 0
    start = time.perf_counter()
    s = Store(args.out, {}, SPACE, args.device)
    try:
        s.cfg = read(args.config)
        seed = s.cfg["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        resources = preflight_check.lock(s, args)
        plan = s.job("preflight", lambda: preflight_check.inspect(s, args, resources))
        if plan is not None and args.stage != "preflight":
            s.job(
                args.stage + "_pipeline",
                lambda: pipeline(s, args, Frozen(s, args.checkpoint), plan),
            )
    except Exception as exc:  # noqa: BLE001 - report initialization failures as well
        problem = str(exc)

        def fail():
            raise RuntimeError(problem)

        s.job("initialization", fail)
    finally:
        save(s.out / ("usage_" + args.stage + ".json"), usage(s, start))
        stage3_report.generate(s.out)
    return int(bool(s.errors))


if __name__ == "__main__":
    raise SystemExit(main())
