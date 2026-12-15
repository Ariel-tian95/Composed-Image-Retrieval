"""Independent image units within each reported G2 contrast."""

from collections import defaultdict

import numpy as np

from .core import describe, equal_random, matmul, paired, residual, save, table, unit


def stability(d):
    u = unit(d)
    cos = (u @ u.T)[np.triu_indices(len(d), 1)]
    return {
        "valid": len(d),
        "pairwise": describe(cos),
        "distribution": cos.tolist(),
        "norms": np.linalg.norm(d, axis=1).tolist(),
        "single_norm": float(np.linalg.norm(d[0])),
        "multi_norm": float(np.linalg.norm(d.mean(0))),
        "single_multi_cos": float(u[0] @ unit(d.mean(0))),
    }


def matched(labels, key):
    a, old, new = key
    right = defaultdict(set)
    for j, r in enumerate(labels):
        if r.get(a) == (new,) and r.get("category"):
            right[r["category"]].add(j)
    for i, source in enumerate(labels):
        if source.get(a) != (old,) or not source.get("category"):
            continue
        pool = right[source["category"]]

        def quality(j, source=source):
            fields = (source.keys() & labels[j].keys()) - {a}
            same = sum(source[k] == labels[j][k] for k in fields)
            return same / len(fields), same, -j

        if pool:
            j = max(pool, key=quality)
            fraction, same, _ = quality(j)
            pool.remove(j)
            yield i, j, fraction, same


def alignment(ids, labels, g, key, d, other, s):
    pairs = list(matched(labels, key))
    pairs = [p for p in pairs if np.linalg.norm(g[p[1]] - g[p[0]]) > 1e-8]
    if not pairs:
        return {"n": 0, "reason": "无同品类、目标属性明确且图像差非零的配对"}, []
    i, j, agreement, matching = zip(*pairs)
    delta = unit(g[list(j)] - g[list(i)])
    rnd = equal_random(d, s.cfg["seed"])
    controls = {"forward": d, "reverse": -d, "random": rnd, "other": other}
    vals = np.stack([delta @ unit(x) for x in controls.values()], axis=1)
    diffs = vals[:, 0:1] - vals[:, 1:]
    ci = (
        paired([diffs], s.cfg["seed"], s.cfg["bootstrap"])
        if len(i) >= 2
        else [None] * 3
    )
    summary = {
        "n": len(i),
        "agreement": describe(agreement),
        "matching_fields": describe(matching),
        "match_rule": "品类相同，目标属性均为单一已知值，优先共同已知字段一致比例，其次相同字段数，不放回",
        "cosines": {k: describe(col) for k, col in zip(controls, vals.T)},
        "contrasts": {
            k: {"mean": float(col.mean()), "ci95": interval}
            for k, col, interval in zip(list(controls)[1:], diffs.T, ci)
        },
    }
    rows = [
        dict(
            key=key,
            source=ids[x],
            target=ids[y],
            agreement=r,
            matching_fields=m,
            **dict(zip(controls, v.tolist())),
        )
        for (x, y, r, m), v in zip(pairs, vals)
    ]
    return summary, rows


def assess(source, hit, a, new):
    # Unknown evidence is censored. A known contradiction remains a failure.
    target = None if a not in hit else new in hit[a]
    keep = [
        hit[k] == v if k in hit else None
        for k, v in source.items()
        if k not in (a, "category")
    ]
    preserve = False if False in keep else (None if not keep or None in keep else True)
    both = (
        False
        if False in (target, preserve)
        else (None if None in (target, preserve) else True)
    )
    return target, preserve, both


def rates(rows):
    out = {}
    for i, k in enumerate(["target", "preserve", "both"]):
        known = [r[i] for r in rows if r[i] is not None]
        out[k] = {
            "known": len(known),
            "unknown": len(rows) - len(known),
            "rate": float(np.mean(known)) if known else None,
        }
    return out


def modification(labels, g, key, d, s):
    a, old, new = key
    groups = defaultdict(list)
    for i, r in enumerate(labels):
        if r.get("category") and r.keys() - {"category"}:
            groups[r["category"]].append(i)
    before, after = [], []
    for pool in groups.values():
        if not any(new in labels[j].get(a, ()) for j in pool):
            continue
        refs = [j for j in pool if labels[j].get(a) == (old,)]
        pos = {j: i for i, j in enumerate(pool)}
        for start in range(0, len(refs), 128):
            ix = refs[start : start + 128]
            x = g[ix]
            for q, record in [
                (x, before),
                (
                    residual(x, np.broadcast_to(d, x.shape), s.cfg["geometry_lambda"]),
                    after,
                ),
            ]:
                scores = matmul(q, g[pool], s.device)
                scores[np.arange(len(ix)), [pos[i] for i in ix]] = -np.inf
                record.extend(
                    assess(labels[i], labels[pool[j]], a, new)
                    for i, j in zip(ix, scores.argmax(1))
                )
    return {"n": len(before), "before": rates(before), "after": rates(after)}


def geometry(s, ds, imat):
    g1 = {}
    g2 = {}
    g3 = {}
    records = []
    for key, d in ds.items():
        name = "/".join(key)
        g1[name] = stability(d)
    g1p = s.out / "G1.json"
    save(g1p, g1)
    if imat is None:
        return
    ids, labels, g = imat

    def run_pairs():
        for key, d in ds.items():
            other = next(k for k in ds if k[0] != key[0])
            name = "/".join(key)
            row, raw = alignment(ids, labels, g, key, d.mean(0), ds[other].mean(0), s)
            g2[name] = dict(**row, other_direction=other)
            records.extend(raw)
        table(s.out / "G2_pairs.csv", records)
        save(s.out / "G2.json", g2)

    def run_modification():
        for key, d in ds.items():
            g3["/".join(key)] = modification(labels, g, key, d.mean(0), s)
        save(s.out / "G3.json", g3)

    for name, fn in [("G2", run_pairs), ("G3", run_modification)]:
        if not (s.out / (name + ".json")).exists():
            s.job(name, fn)
