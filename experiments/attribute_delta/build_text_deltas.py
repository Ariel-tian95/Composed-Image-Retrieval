"""Text-only differences. The parser accepts reference evidence and captions only."""

import itertools
import re

import numpy as np

from .core import check, save, unit


def clean(s):
    return re.sub(r"[-\s]+", " ", str(s).lower()).strip()


def canonical(a, v, cfg):
    v = clean(v)
    if v in ("none", "unknown", "unspecified", "n/a", ""):
        return None
    for k, aliases in cfg["states"].get(a, {}).items():
        if v in [clean(k), *aliases]:
            return k
    return v


def parse(captions, reference, cfg):
    text = clean(" ; ".join(captions))
    if re.search(
        r"\b(green|pink|purple|orange|yellow|brown|grey|gray|gold|silver|navy|beige|maroon|multi|multicolor|dark|light|stripes?|floral|pockets?|writing|letters?|graphic|lace|three quarter|3/4|puff|bell|cap sleeves?)\b",
        text,
    ):
        return None
    if re.search(
        r"\b(no|not|without|same|keep|except|never|unchanged|less|more|shorter|longer|darker|lighter|brighter|striped|polka|trim|logo|print|pattern|buttons?|dots?)\b",
        text,
    ):
        return None
    changes = []
    for a, states in cfg["states"].items():
        aliases = {clean(v): k for k, vs in states.items() for v in [k, *vs]}
        pattern = (
            r"\b("
            + "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
            + r")\b"
        )
        hits = {aliases[m] for m in re.findall(pattern, text)}
        if not hits:
            continue
        old = reference.get(a)
        pairs = set()
        for rx, rev in [
            (r"\bfrom " + pattern + r" to " + pattern, False),
            (pattern + r" instead of " + pattern, True),
        ]:
            for x, y in re.findall(rx, text):
                pair = (aliases[x], aliases[y])
                pairs.add(pair[::-1] if rev else pair)
        if len(pairs) == 1:
            before, new = pairs.pop()
            if hits != {before, new} or (old and before != old):
                return None
            old = before
        elif (
            len(hits) == 1
            and old in states
            and "instead of" not in text
            and "from " not in text
        ):
            new = hits.pop()
        else:
            return None
        if old == new:
            return None
        changes.append((a, old, new))
    return changes[0] if len(changes) == 1 else None


def differences(old, new):
    check(old.shape == new.shape and old.ndim == 2, "template mismatch")
    d = unit(new) - unit(old)
    check(
        np.all(np.linalg.norm(d, axis=1) > 1e-8) and np.linalg.norm(d.mean(0)) > 1e-8,
        "zero difference",
    )
    return d


def build(store, encoder):
    cfg = store.cfg
    prompts = {
        (v, i): t.format(state=v)
        for states in cfg["states"].values()
        for v in states
        for i, t in enumerate(cfg["templates"])
    }
    strings = list(dict.fromkeys(prompts.values()))
    mat = store.cache(
        "templates",
        strings,
        lambda: {"text": encoder.text(strings)},
        {"text": (len(strings), store.space["dim"])},
    )["text"]
    lut = dict(zip(strings, mat))

    def features(v):
        return np.stack([lut[prompts[v, i]] for i in range(len(cfg["templates"]))])

    keys = [
        (a, x, y)
        for a, states in cfg["states"].items()
        for x, y in itertools.permutations(states, 2)
    ]

    def compute():
        d = np.stack([differences(features(x), features(y)) for _, x, y in keys])
        return {"delta_templates": d, "delta_mean": d.mean(1)}

    bank = store.cache(
        "directions",
        [keys, strings],
        compute,
        {
            "delta_templates": (len(keys), len(cfg["templates"]), store.space["dim"]),
            "delta_mean": (len(keys), store.space["dim"]),
        },
    )
    ds = dict(zip(keys, bank["delta_templates"]))
    save(
        store.out / "directions.json",
        [
            {
                "key": k,
                "template_norms": np.linalg.norm(d, axis=1),
                "mean_norm": float(np.linalg.norm(d.mean(0))),
            }
            for k, d in ds.items()
        ],
    )
    return ds
