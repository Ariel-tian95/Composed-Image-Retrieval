"""Full-gallery E6 (I2W-LLM c17af8a, staging version f627a42)."""

import numpy as np
import torch

from .core import atomic, check, digest, matmul, read, save
from .prepare_features import files


def assist(original, d, g, w, device):
    check(
        original.shape == (len(d), len(g)) and d.shape[1:] == g.shape[1:],
        "E6 alignment",
    )
    aux = matmul(d, g, device)
    return original + w * aux, aux


def fusion(q, g, local_ref, local, crops, prompt):
    n = len(g)
    global_scores = q @ g.T
    stripe = torch.einsum("qkd,nld->qknl", local_ref, local).amax((1, 3))
    c = crops.flatten(0, 1)
    crop = torch.maximum(global_scores, (q @ c.T).reshape(len(q), n, 3).amax(2))
    attr = (prompt.flatten(0, 1) @ c.T).reshape(len(q), 3, n, 3).amax((1, 3))
    return 0.65 * (0.75 * global_scores + 0.25 * stripe) + 0.25 * crop + 0.10 * attr


def scores(s, root, cat, data, enc):
    path = s.out / "cache" / f"{cat}_e6.npy"
    meta = path.with_suffix(".json")
    rows = data["rows"]
    n = len(data["ids"])
    if meta.exists():
        check(digest(path) == read(meta)["sha256"], "E6 cache checksum")
        value = np.load(path, allow_pickle=False)
    elif data["visual"] is not None:
        value = data["visual"]
    else:
        local, crops = enc.regions(files(root, data["ids"]))
        word = "top" if cat == "toptee" else cat
        texts = []
        for r in rows:
            a, b = (x.strip() for x in r["captions"])
            texts.extend([f"a photo of a {word}, {p}" for p in [f"{a} and {b}", a, b]])
        prompt = enc.text(texts).reshape(len(rows), 3, -1)
        g, q, local, crops, prompt = [
            torch.as_tensor(x, device=s.device)
            for x in [data["g"], data["q"], local, crops, prompt]
        ]
        parts = []
        for i in range(0, len(q), 32):
            ix = [r["index"] for r in rows[i : i + 32]]
            parts.append(
                fusion(q[i : i + 32], g, local[ix], local, crops, prompt[i : i + 32])
                .cpu()
                .numpy()
            )
        value = np.concatenate(parts)
    check(
        value.shape == (len(rows), n)
        and np.isfinite(value).all()
        and np.abs(value).max() <= 1.001,
        "E6 shape or scale",
    )
    if not meta.exists():
        atomic(path, lambda f: np.save(f, value))
        save(
            meta,
            {"sha256": digest(path), "mode": "full_gallery", "candidate_ceiling": 1.0},
        )
    return value
