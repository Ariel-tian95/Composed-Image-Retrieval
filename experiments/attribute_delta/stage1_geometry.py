"""Independent image units within each reported G2 contrast."""

import csv
import random
from collections import defaultdict

import numpy as np

from .core import describe, equal_random, matmul, paired, residual, save, unit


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


class CandidatePool:
    """Index and remove an image in O(1), sample without copying large pools."""

    def __init__(self):
        self.items = []
        self.loc = {}

    def add(self, j):
        self.loc[j] = len(self.items)
        self.items.append(j)

    def remove(self, j):
        idx = self.loc.pop(j)
        last = self.items.pop()
        if last != j:
            self.items[idx] = last
            self.loc[last] = idx

    def sample(self, rng, cap):
        return self.items if len(self.items) <= cap else rng.sample(self.items, cap)


def matched(labels, key, strict=False, cap=128, seed=20261215):
    a, old, new = key
    rng = random.Random(seed)
    pools = defaultdict(CandidatePool)

    def buckets(row):
        cat = row["category"]
        if not strict:
            yield cat
        else:
            for k in sorted(row.keys() - {"category", a}):
                yield cat, k, row[k]

    for j, r in enumerate(labels):
        if r.get(a) == (new,) and r.get("category"):
            for b in buckets(r):
                pools[b].add(j)
    for i, source in enumerate(labels):
        if source.get(a) != (old,) or not source.get("category"):
            continue
        # Strict candidates must agree on at least one non-category field.
        candidates = set()
        for b in buckets(source):
            if b in pools:
                candidates.update(pools[b].sample(rng, cap))
        best = None
        for j in candidates:
            fields = (source.keys() & labels[j].keys()) - {a, "category"}
            same = sum(source[k] == labels[j][k] for k in fields)
            if strict and (not fields or same != len(fields)):
                continue
            # Preserve original loose ordering, including the category match.
            quality = ((1 + same) / (1 + len(fields)), same, -j)
            if best is None or quality > best:
                best = quality
        if best is not None:
            fraction, same, neg_j = best
            j = -neg_j
            for b in buckets(labels[j]):
                pools[b].remove(j)
            yield i, j, fraction, same


def alignment(ids, labels, g, key, d, other, s, strict=False):
    cap = s.cfg["g2_candidate_cap"]
    pairs = [
        p
        for p in matched(labels, key, strict, cap, s.cfg["seed"])
        if np.linalg.norm(g[p[1]] - g[p[0]]) > 1e-8
    ]
    summary = {
        "n": len(pairs),
        "match_rule": "同品类，单一旧值和新值，不放回"
        + (
            "，至少一个其他共同已知字段且全部一致"
            if strict
            else "，优先一致比例及匹配数"
        ),
        "cap_per_bucket": cap,
        "seeds": s.cfg["random_seeds"],
    }
    if not pairs:
        return {**summary, "reason": "无合格且差非零的配对", "contrasts": {}}, []
    i, j, agreement, matching = zip(*pairs)
    common = [
        len((labels[x].keys() & labels[y].keys()) - {key[0], "category"})
        for x, y in zip(i, j)
    ]
    controls = {"forward": d, "reverse": -d, "other": other}
    for seed in s.cfg["random_seeds"]:
        controls[f"random_{seed}"] = equal_random(d, seed)
    directions = np.stack([unit(v) for v in controls.values()])
    vals = np.empty((len(pairs), len(controls) + 1), dtype="f")
    for start in range(0, len(pairs), 512):
        sl = slice(start, start + 512)
        vals[sl, :-1] = unit(g[list(j[sl])] - g[list(i[sl])]) @ directions.T
    vals[:, -1] = vals[:, 3:-1].mean(1)
    names = [*controls, "random_mean"]
    diffs = vals[:, 0:1] - vals[:, 1:]
    intervals = (
        paired([np.column_stack((vals, diffs))], s.cfg["seed"], s.cfg["bootstrap"])
        if len(i) >= 2
        else [None] * (len(names) * 2 - 1)
    )
    means, ci = intervals[: len(names)], intervals[len(names) :]
    summary.update(
        agreement_including_category=describe(agreement),
        matching_non_target=describe(matching),
        common_non_target=describe(common),
        agreement_non_target=describe([m / c for m, c in zip(matching, common) if c]),
        without_common=sum(c == 0 for c in common),
        cosines={
            k: {**describe(col), "ci95": interval}
            for k, col, interval in zip(names, vals.T, means)
        },
        contrasts={
            k: {"mean": float(col.mean()), "ci95": interval}
            for k, col, interval in zip(names[1:], diffs.T, ci)
        },
    )
    rows = [
        {
            "group": "strict" if strict else "loose",
            "key": "/".join(key),
            "source": ids[x],
            "target": ids[y],
            "agreement_including_category": r,
            "matching_non_target": m,
            "common_non_target": c,
            **dict(zip(names, v.tolist())),
        }
        for (x, y, r, m), c, v in zip(pairs, common, vals)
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


MEASURES = ("target", "preserve", "both")


def rates(rows):
    out = {}
    for i, k in enumerate(MEASURES):
        known = [r[i] for r in rows if r[i] is not None]
        out[k] = {
            "known": len(known),
            "satisfied": sum(known),
            "unknown": len(rows) - len(known),
            "unknown_fraction": 1 - len(known) / len(rows) if rows else None,
            "rate": float(np.mean(known)) if known else None,
        }
    return out


def common_changes(records):
    """Compare all arms on identical reference IDs separately for each endpoint."""
    out = {}
    for i, k in enumerate(MEASURES):
        common = [
            j
            for j, values in enumerate(zip(*records.values(), strict=True))
            if all(v[i] is not None for v in values)
        ]
        groups = {}
        for name, rows in records.items():
            if not common:
                continue
            v = np.array([rows[j][i] for j in common], dtype=float)
            diff = v - np.array([records["before"][j][i] for j in common], dtype=float)
            groups[name] = {
                "rate": float(v.mean()),
                "gain_pp": float(diff.mean() * 100),
                "improved": int((diff > 0).sum()),
                "worse": int((diff < 0).sum()),
                "unchanged": int((diff == 0).sum()),
            }
        out[k] = {"n": len(common), "groups": groups}
    return out


def modification(ids, labels, g, key, d, s, writer):
    a, old, new = key
    groups = defaultdict(list)
    for i, r in enumerate(labels):
        if r.get("category") and r.keys() - {"category"}:
            groups[r["category"]].append(i)
    arms = {"before": None, "forward": d, "reverse": -d}
    for seed in s.cfg["random_seeds"]:
        arms[f"random_{seed}"] = equal_random(d, seed)
    records = {k: [] for k in arms}
    for pool in groups.values():
        if not any(new in labels[j].get(a, ()) for j in pool):
            continue
        refs = [j for j in pool if labels[j].get(a) == (old,)]
        if not refs:
            continue
        pos = {j: i for i, j in enumerate(pool)}
        for start in range(0, len(refs), 64):
            ix = refs[start : start + 64]
            x = g[ix]
            queries = np.vstack(
                [
                    x
                    if v is None
                    else residual(
                        x, np.broadcast_to(v, x.shape), s.cfg["geometry_lambda"]
                    )
                    for v in arms.values()
                ]
            )
            # Stream exact Top-1 over gallery blocks. Ties retain earlier gallery ID.
            best = np.full(len(queries), -np.inf)
            indices = np.full(len(queries), -1)
            row = np.arange(len(queries))
            exclude = np.tile([pos[i] for i in ix], len(arms))
            for offset in range(0, len(pool), 2048):
                batch = pool[offset : offset + 2048]
                scores = matmul(queries, g[batch], s.device)
                mask = (exclude >= offset) & (exclude < offset + len(batch))
                scores[row[mask], exclude[mask] - offset] = -np.inf
                j = scores.argmax(1)
                val = scores[row, j]
                update = val > best
                best[update] = val[update]
                indices[update] = j[update] + offset
            for name, chosen in zip(arms, indices.reshape(len(arms), -1)):
                for i, p in zip(ix, chosen):
                    j = pool[p]
                    values = assess(labels[i], labels[j], a, new)
                    records[name].append(values)
                    writer.writerow(
                        [
                            "/".join(key),
                            ids[i],
                            name,
                            ids[j],
                            *["unknown" if v is None else int(v) for v in values],
                        ]
                    )
    return {
        "n": len(records["before"]),
        "groups": {k: rates(v) for k, v in records.items()},
        "common": common_changes(records),
    }


def geometry(s, ds, imat):
    g1 = {}
    g2 = {}
    g3 = {}
    for key, d in ds.items():
        name = "/".join(key)
        g1[name] = stability(d)
    g1p = s.out / "G1.json"
    save(g1p, g1)
    if imat is None:
        return
    ids, labels, g = imat

    def run_pairs():
        tmp = s.out / "G2_pairs.csv.tmp"
        with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = None
            for key, d in ds.items():
                other = next(k for k in ds if k[0] != key[0])
                entry = {"other_direction": other}
                for group in ("loose", "strict"):
                    summary, raw = alignment(
                        ids,
                        labels,
                        g,
                        key,
                        d.mean(0),
                        ds[other].mean(0),
                        s,
                        group == "strict",
                    )
                    entry[group] = summary
                    if raw:
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(raw[0]))
                            writer.writeheader()
                        writer.writerows(raw)
                g2["/".join(key)] = entry
        tmp.replace(s.out / "G2_pairs.csv")
        save(s.out / "G2.json", g2)

    def run_modification():
        tmp = s.out / "G3_references.csv.tmp"
        with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["direction", "reference", "group", "hit", *MEASURES])
            for key, d in ds.items():
                g3["/".join(key)] = modification(
                    ids, labels, g, key, d.mean(0), s, writer
                )
        tmp.replace(s.out / "G3_references.csv")
        save(s.out / "G3.json", g3)

    for name, fn in [("G2", run_pairs), ("G3", run_modification)]:
        if not (s.out / (name + ".json")).exists():
            s.job(name, fn)
