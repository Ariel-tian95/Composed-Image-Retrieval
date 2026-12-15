"""All arithmetic here receives checked, final shared-space features only."""

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHECKPOINT = "155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4"
SPACE = {
    "projection": "CLIP-final-shared",
    "backbone": "ViT-L/14",
    "checkpoint": CHECKPOINT,
    "dim": 768,
    "preprocess": "official-center-crop",
    "context": "c524d5b",
    "schema": 1,
}
CATS = ("dress", "shirt", "toptee")


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def signature(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def atomic(p, writer):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("wb") as f:
        writer(f)
    tmp.replace(p)


def save(p, data):
    atomic(
        p,
        lambda f: f.write(
            json.dumps(
                data,
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
                default=lambda a: a.tolist() if isinstance(a, np.ndarray) else a.item(),
            ).encode()
        ),
    )


def table(p, rows):
    import io

    f = io.StringIO()
    cols = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow(
            {
                k: json.dumps(v, ensure_ascii=False)
                if isinstance(v, (list, dict, tuple))
                else v
                for k, v in r.items()
            }
        )
    atomic(p, lambda out: out.write(f.getvalue().encode("utf-8-sig")))


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    check(np.isfinite(n).all() and (n > 1e-8).all(), "non-finite or zero vector")
    return x / n


def validate(x, shape, space, expected=SPACE, normalized=True):
    check(
        space == expected and space["projection"] == "CLIP-final-shared",
        "incompatible feature space",
    )
    check(
        x.shape == shape and x.shape[-1] == expected["dim"] and np.isfinite(x).all(),
        "dimension or NaN/Inf",
    )
    if normalized:
        check(
            np.allclose(np.linalg.norm(x, axis=-1), 1, atol=2e-4),
            "expected normalized features",
        )
    return x.astype(np.float32, copy=False)


def residual(x, d, w):
    check(x.shape == d.shape, "residual shape mismatch")
    return x.copy() if w == 0 else unit(x + w * d)


def equal_random(d, seed):
    return unit(np.random.default_rng(seed).normal(size=d.shape)) * np.linalg.norm(
        d, axis=-1, keepdims=True
    )


def slerp(v, t, a):
    check(
        v.shape == t.shape and v.shape[-1] >= 2 and 0 <= a <= 1, "invalid Slerp input"
    )
    x, y = unit(v).astype(float), unit(t).astype(float)
    if a == 0:
        return x.astype("f")
    if a == 1:
        return y.astype("f")
    # Orthogonal tangent form of the sine-weighted interpolation.
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    y /= np.linalg.norm(y, axis=-1, keepdims=True)
    dot = np.clip((x * y).sum(-1, keepdims=True), -1, 1)
    z = y - dot * x
    n = np.linalg.norm(z, axis=-1, keepdims=True)
    axis = np.zeros_like(x)
    np.put_along_axis(axis, np.abs(x).argmin(-1, keepdims=True), 1, axis=-1)
    tangent = np.where(
        n > 1e-10,
        z / np.maximum(n, 1e-10),
        unit(axis - (axis * x).sum(-1, keepdims=True) * x),
    )
    theta = np.arccos(dot)
    return unit(
        np.where(
            dot > 1 - 1e-7,
            (1 - a) * x + a * y,
            x * np.cos(a * theta) + tangent * np.sin(a * theta),
        )
    )


def describe(x):
    x = np.asarray(x)
    return (
        {
            "n": x.size,
            "mean": float(x.mean()),
            "median": float(np.median(x)),
            "std": float(x.std()),
            "min": float(x.min()),
            "max": float(x.max()),
        }
        if x.size
        else {"n": 0}
    )


def paired(parts, seed, reps):
    """One array [independent units, metrics] per stratum. Reuse indices across columns."""
    rng = np.random.default_rng(seed)
    samples = []
    for arr in parts:
        arr = np.asarray(arr, float)
        n = len(arr)
        check(n > 0, "empty stratum")
        samples.append(
            np.concatenate(
                [
                    arr[rng.integers(n, size=(min(64, reps - i), n))].mean(1)
                    for i in range(0, reps, 64)
                ]
            )
        )
    return np.percentile(np.mean(samples, axis=0), [2.5, 97.5], axis=0).T.tolist()


def matmul(x, y, device):
    if device == "cpu":
        return x @ y.T
    import torch

    return (
        (torch.as_tensor(x, device=device) @ torch.as_tensor(y, device=device).T)
        .cpu()
        .numpy()
    )


class Store:
    def __init__(self, out, cfg, space, device):
        self.out, self.cfg, self.space, self.device = out, cfg, space, device
        self.state_path = out / "state.json"
        self.state = read(self.state_path) if self.state_path.exists() else {}
        self.errors = []

    def job(self, name, fn):
        start = time.perf_counter()

        def log(status, detail=None):
            self.state[name] = {
                "status": status,
                "detail": detail,
                "seconds": time.perf_counter() - start,
            }
            save(self.state_path, self.state)

        log("RUNNING")
        try:
            result = fn()
            log("DONE")
            return result
        except Exception as exc:  # noqa: BLE001 - isolate failed experiments, preserve the traceback
            import traceback

            msg = f"{type(exc).__name__}: {exc}"
            self.errors.append(name)
            log("FAILED", msg)
            save(
                self.out / "failures" / f"{name}-{time.time_ns()}.json",
                {"error": msg, "trace": traceback.format_exc()},
            )
            print(name, msg, flush=True)

    def cache(self, key, identity, make, shapes):
        p = self.out / "cache" / f"{key}.npz"
        meta = p.with_suffix(".json")
        if meta.exists():
            m = read(meta)
            check(
                m["identity"] == signature(identity)
                and m["space"] == self.space
                and digest(p) == m["sha256"],
                f"{key}: stale or corrupt cache",
            )
            with np.load(p, allow_pickle=False) as z:
                data = {k: z[k] for k in shapes}
        else:
            data = make()
        for k, shape in shapes.items():
            data[k] = validate(
                data[k], shape, self.space, self.space, not k.startswith("delta")
            )
        if not meta.exists():
            atomic(p, lambda f: np.savez(f, **data))
            save(
                meta,
                {
                    "space": self.space,
                    "identity": signature(identity),
                    "sha256": digest(p),
                    "keys": list(shapes),
                },
            )
        return data
