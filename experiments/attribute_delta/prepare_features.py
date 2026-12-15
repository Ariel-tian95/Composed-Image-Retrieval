"""Read-only inference. Ported from archived run_staged.py and official evaluate_fashion."""

import hashlib
import importlib.util
import json
import os

import numpy as np
import torch
from PIL import Image

from .build_text_deltas import canonical, parse_detail
from .core import CHECKPOINT, check, digest, read, save, signature, validate


class Frozen:
    def __init__(self, store, checkpoint):
        self.s = store
        self.ck = checkpoint
        self.m = None

    def load(self):
        if self.m is not None:
            return
        from model.clip import _transform
        from model.model import IM2TEXT_OWM_Attn, build_model
        from third_party.open_clip.clip import tokenize

        check(digest(self.ck) == CHECKPOINT, "unexpected epoch_30.pt")
        ck = torch.load(self.ck, map_location="cpu", weights_only=False)

        def strip(name):
            return {k.removeprefix("module."): v for k, v in ck.pop(name).items()}

        m = build_model(strip("state_dict")).float()
        ad = IM2TEXT_OWM_Attn(
            transformer_width=m.transformer_width,
            vision_width=m.vision_width,
            embed_dim=m.embed_dim,
            middle_dim=512,
            output_dim=m.token_embedding.weight.shape[1],
            n_layer=2,
        )
        ad.load_state_dict(strip("state_dict_img2text"), strict=True)
        check(
            m.embed_dim == 768 and m.visual.input_resolution == 224,
            "unexpected CLIP model",
        )
        self.prep = _transform(224, False)
        self.tokenize = tokenize
        self.ad = ad.to(self.s.device).eval().requires_grad_(False)
        self.m = m.to(self.s.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, items, fn):
        self.load()
        b = self.s.cfg["batch"]
        return np.concatenate(
            [
                torch.nn.functional.normalize(fn(items[i : i + b]).float(), dim=-1)
                .cpu()
                .numpy()
                for i in range(0, len(items), b)
            ]
        )

    def text(self, strings):
        return self.encode(
            strings, lambda z: self.m.encode_text(self.tokenize(z).to(self.s.device))
        )

    def pixels(self, paths, crops=False):
        batch = []
        for path in paths:
            with Image.open(path) as im:
                im = im.convert("RGB")
                w, h = im.size
                y = max(1, h // 3)
                z = max(y + 1, 2 * h // 3)
                regions = (
                    [im.crop((0, a, w, b)) for a, b in [(0, y), (y, z), (z, h)]]
                    if crops
                    else [im]
                )
                batch.extend(map(self.prep, regions))
        return torch.stack(batch).to(self.s.device)

    def gallery(self, paths):
        return self.encode(paths, lambda z: self.m.encode_image(self.pixels(z)))

    def context(self, items):
        def forward(batch):
            paths, caps = zip(*batch)
            ids = self.tokenize(
                [
                    f"a photo of <|replace|> , {b.strip()} and {a.strip()}"
                    for a, b in caps
                ]
            ).to(self.s.device)
            split = int(self.tokenize(["<|replace|>"])[0, 1])
            tokens = self.m.encode_image_tokens(self.pixels(paths))
            pseudo = self.ad(self.m.encode_text(ids), tokens)
            return self.m.encode_text_img_retrieval(
                ids, pseudo, split_ind=split, repeat=False
            )

        return self.encode(items, forward)

    def regions(self, paths):
        def stripes(batch):
            x = self.m.encode_image_tokens(self.pixels(batch))[:, 1:]
            p = torch.nn.functional.adaptive_avg_pool2d(
                x.transpose(1, 2).reshape(len(x), 1024, 16, 16), (3, 1)
            )
            return (
                self.ad.ln_post_local(p.flatten(2).transpose(1, 2)) @ self.ad.proj_local
            )

        local = self.encode(paths, stripes)
        crop = self.encode(
            paths, lambda z: self.m.encode_image(self.pixels(z, True))
        ).reshape(len(paths), 3, -1)
        return local, crop


def files(root, ids):
    result = {}
    for p in (root / "images").rglob("*"):
        if p.suffix.lower() in {".jpg", ".png", ".jpeg", ".webp"}:
            check(p.stem not in result, "ambiguous image ID " + p.stem)
            result[p.stem] = p
    return [result[k] for k in ids]


def load_imat(root, store, encoder):
    rows = []
    parts = []
    manifest = root / "provenance.json"
    shards = sorted(root.glob("labels_*.jsonl")) or [root / "labels.jsonl"]
    meta = read(manifest) if manifest.exists() else None
    if meta:
        check(
            meta["space"] == store.space
            and meta["labels"] == "iMaterialist-ground-truth",
            "untrusted iMat provenance",
        )
    for f in shards:
        block = [
            json.loads(s)
            for s in f.read_text(encoding="utf-8-sig").splitlines()
            if s.strip()
        ]
        if meta:
            v = f.with_name(f.stem.replace("labels", "feats") + ".npy")
            for p in [v, f]:
                check(digest(p) == meta["sha256"][p.name], "iMat checksum " + p.name)
            arr = np.load(v, allow_pickle=False)
            parts.append(
                validate(
                    arr, (len(block), store.space["dim"]), meta["space"], store.space
                )
            )
        for row in block:
            check(row.get("idx", len(rows)) == len(rows), "shard order")
            rows.append(row)
    ids = [str(r["item_ID"]) for r in rows]
    check(
        len(ids) > 1 and len(set(ids)) == len(ids) and not {"None", ""} & set(ids),
        "bad iMat IDs",
    )
    if meta:
        check(meta["count"] == len(ids), "iMat sample count")
    labels = []
    for r in rows:
        attrs = {}
        for k, v in r["labels"].items():
            a = {"sleeve_length": "sleeve"}.get(k, k)
            values = {
                canonical(a, t, store.cfg) for t in (v if isinstance(v, list) else [v])
            }
            values.discard(None)
            if values:
                attrs[a] = tuple(sorted(values))
        labels.append(attrs)

    def make():
        return {
            "gallery": np.concatenate(parts)
            if parts
            else encoder.gallery(files(root, ids))
        }

    g = store.cache(
        "imat", [ids, meta], make, {"gallery": (len(ids), store.space["dim"])}
    )["gallery"]
    return ids, labels, g


def split_rows(rows, cfg):
    # Same reference always maps to the same split, even across categories.
    for r in rows:
        key = signature([cfg["seed"], r["ref"]])
        r["split"] = (
            "select"
            if int(key[:12], 16) / 16**12 < cfg["selection_fraction"]
            else "eval"
        )
    check(
        {r["split"] for r in rows} == {"select", "eval"},
        "empty selection/evaluation split",
    )


def metadata(root, cat, cfg):
    ids = read(root / "image_splits" / f"split.{cat}.val.json")
    folder = (
        "captions" if (root / "captions" / f"cap.{cat}.val.json").exists() else "json"
    )
    caps = read(root / folder / f"cap.{cat}.val.json")
    check(
        [len(caps), len(ids)] == cfg["counts"][cat] and len(set(ids)) == len(ids),
        "FashionIQ counts or duplicate gallery IDs",
    )
    lookup = {v: i for i, v in enumerate(ids)}
    rows = []
    targets = []
    for i, c in enumerate(caps):
        a, b = c["candidate"], c["target"]
        texts = c["captions"]
        check(
            a != b
            and a in lookup
            and b in lookup
            and isinstance(texts, list)
            and len(texts) == 2
            and all(isinstance(t, str) and t.strip() for t in texts),
            "invalid FashionIQ row",
        )
        rows.append(
            {
                "id": f"{cat}-{i}",
                "cat": cat,
                "ref": a,
                "index": lookup[a],
                "captions": texts,
            }
        )
        targets.append(lookup[b])
    split_rows(rows, cfg)
    return ids, rows, np.array(targets)


def staged(root, cat, ids, rows, targets, space):
    # Only the recorded staged_team_v1 exporter has this G/Q/visual schema.
    p = root / "visual" / cat
    m = read(p / "meta.json")
    check(
        m["version"] == "staged_team_v1"
        and m["clip_commit"] == "a81192007981bf547b5966e06c1d95e79628af1f"
        and m["team_commit"] == "c17af8ab538b634efe5a9c7f48cad6b0c645f6f6"
        and m["checkpoint_sha"] == space["checkpoint"],
        "staged version mismatch",
    )
    check(
        m["category"] == cat
        and m["ids"] == ids
        and m["caps"]
        == [
            {"candidate": r["ref"], "captions": r["captions"], "target": ids[t]}
            for r, t in zip(rows, targets)
        ],
        "staged ID/caption alignment",
    )
    f = p / "features.npz"
    check(digest(f) == m["feature_sha"], "visual checksum")
    with np.load(f, allow_pickle=False) as z:
        g = validate(z["G"], (len(ids), space["dim"]), space, space)
        q = validate(z["Q"], (len(rows), space["dim"]), space, space)
        scores = z.get("visual", None)
        return {"G": g, "Q": q, "visual": scores}


def load_heads(path, store):
    def blob(p):
        b = p.read_bytes().replace(b"\r\n", b"\n")
        return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()

    src = path / "predict.py"
    check(
        blob(path / "frozen_heads.json") == "a56e52faefaf53f5a1dead8f769687117097941c",
        "step5b head manifest mismatch",
    )
    check(
        blob(src) == "74da135a7bc93a14c05e931d57939d4488e3792c",
        "unrecognized step5b code",
    )
    os.environ["FASHION_ATTR_DEVICE"] = store.device
    spec = importlib.util.spec_from_file_location("step5b", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    check(
        module.CHECKPOINT_SHA256 == store.space["checkpoint"], "head encoder mismatch"
    )
    module.initialize(include_encoder=False)
    return module


def head_labels(path, g, refs, store):
    module = load_heads(path, store)
    result = {}
    for i in sorted(refs):
        evidence = {}
        for key, p in module.predict_from_features(g[i]).items():
            a = "sleeve" if key == "sleeve_length" else key
            if a not in store.cfg["states"]:
                continue
            val = p["value"]
            if isinstance(val, list):
                val = val[0] if len(val) == 1 else None
            top = sorted(p["probabilities"].items(), key=lambda x: -x[1])
            evidence[a] = {
                "source": "step5b",
                "label": canonical(a, top[0][0], store.cfg),
                "confidence": float(top[0][1]),
                "margin": float(top[0][1] - top[1][1]),
                "reliable": val == top[0][0],
            }
        result[i] = evidence
    return result


def fashion(root, cat, s, enc, heads=None, smoke=False):
    ids, rows, targets = metadata(root, cat, s.cfg)
    staged_path = root / "visual" / cat / "meta.json"
    imported = (
        s.job(cat + "_import", lambda: staged(root, cat, ids, rows, targets, s.space))
        if staged_path.exists()
        else None
    )
    if smoke:
        keep = sorted(
            {r["index"] for r in rows[:12]}
            | set(range(min(100, len(ids))))
            | set(targets[:12])
        )
        remap = {j: i for i, j in enumerate(keep)}
        ids = [ids[i] for i in keep]
        rows = rows[:12]
        targets = np.array([remap[t] for t in targets[:12]])
        for r in rows:
            r["index"] = remap[r["index"]]
        if imported:
            imported = {
                "G": imported["G"][keep],
                "Q": imported["Q"][:12],
                "visual": None,
            }
    n, d = len(rows), s.space["dim"]

    def gallery():
        return {"G": imported["G"] if imported else enc.gallery(files(root, ids))}

    g = s.cache(cat + "_G", ids, gallery, {"G": (len(ids), d)})["G"]

    def context():
        if imported:
            return {"Q": imported["Q"]}
        paths = files(root, ids)
        return {"Q": enc.context([(paths[r["index"]], r["captions"]) for r in rows])}

    q = s.job(
        cat + "_Q", lambda: s.cache(cat + "_Q", rows, context, {"Q": (n, d)})["Q"]
    )
    texts = [" and ".join(r["captions"][::-1]) for r in rows]
    t = s.job(
        cat + "_text",
        lambda: s.cache(
            cat + "_text", texts, lambda: {"T": enc.text(texts)}, {"T": (n, d)}
        )["T"],
    )
    annotate(rows, s, g, heads)
    path = s.out / (cat + "_queries.json")
    if path.exists():
        check(
            signature(read(path)) == signature(rows),
            "query parser output changed on resume",
        )
    else:
        save(path, rows)
    return {
        "ids": ids,
        "rows": rows,
        "targets": targets,
        "g": g,
        "q": q,
        "t": t,
        "visual": None if not imported else imported["visual"],
    }


def annotate(rows, s, g=None, heads=None):
    evidence = {}
    if heads:
        evidence = head_labels(heads, g, {r["index"] for r in rows}, s)
    for r in rows:
        r["reference_labels"] = evidence.get(r["index"], {})
        r.update(parse_detail(r["captions"], r["reference_labels"], s.cfg))
