"""Paired differences are computed per query before stratified resampling."""

import numpy as np

from .core import CATS, check, paired


def hits(ranks):
    r = np.asarray(ranks)
    check(
        r.ndim in (1, 2) and np.all(r >= 1) and np.isfinite(r).all(),
        "invalid 1-based ranks",
    )
    return (r.reshape(len(r), -1, 1) <= np.array([10, 50])).mean(1) * 100


def macro(parts):
    return np.mean([hits(parts[c]).mean(0) for c in CATS], axis=0)


def subset_stats(parts, base, rows, cfg):
    attrs = sorted(
        {r["change"][0] for group in rows.values() for r in group if r["change"]}
    )
    output = {}
    for subset in ["all", "supported", *attrs]:
        values = []
        deltas = []
        changes = []
        cats = {}
        for c in CATS:
            mask = np.array(
                [
                    subset == "all"
                    or bool(r["change"] and subset in ("supported", r["change"][0]))
                    for r in rows[c]
                ]
            )
            if not mask.any():
                continue
            ranks = np.asarray(parts[c])[mask]
            ref = np.asarray(base[c])[mask]
            v = hits(ranks)
            delta = v - hits(ref)
            rank_change = ref.reshape(len(ref), -1).mean(1) - ranks.reshape(
                len(ranks), -1
            ).mean(1)
            cats[c] = {
                "n": len(v),
                "recall": v.mean(0).tolist(),
                "gain": delta.mean(0).tolist(),
            }
            values.append(v.mean(0))
            deltas.append(delta)
            changes.extend(rank_change)
        if not values:
            output[subset] = {"n": 0, "reason": "无支持查询"}
            continue
        x = np.array(changes)
        output[subset] = {
            "n": len(changes),
            "categories": cats,
            "three_categories": len(cats) == 3,
            "recall": np.mean(values, axis=0).tolist(),
            "gain": np.mean([d.mean(0) for d in deltas], axis=0).tolist(),
            "ci95": paired(deltas, cfg["seed"], cfg["bootstrap"]),
            "improved": int((x > 0).sum()),
            "worse": int((x < 0).sum()),
            "unchanged": int((x == 0).sum()),
            "mean_rank_gain": float(x.mean()),
        }
    return output


def gate(metrics, floor):
    b = metrics["B1"]["all"]
    gain = b["gain"]
    conditions = {
        "positive": gain[0] > 0,
        "better_random": gain[0] > metrics["B2"]["all"]["gain"][0],
        "better_reverse": gain[0] > metrics["B3"]["all"]["gain"][0],
        "r50_ok": gain[1] >= floor,
    }
    return conditions


def pick(grid):
    return max(grid, key=lambda r: (r["recall"][0], r["recall"][1], -r["weight"]))


def freeze(route, search, cfg):
    base = search[route + "0"][0]["recall"][0]
    names = {"A": ["A2", "A3"], "B": ["B1"], "C": ["C1"]}[route]
    stop = route != "C" and not any(
        row["recall"][0] > base
        for name in names
        for row in search[name]
        if route == "A" or row["weight"] != 0
    )
    frozen = {k: pick(search[k])["weight"] for k in names}
    if stop:
        frozen = {k: cfg["fallback"][k] for k in names}
    if route == "A":
        frozen["A1"] = pick(search["A1"])["weight"]
    if route == "B":
        frozen["B2"] = frozen["B3"] = frozen["B1"]
    return {
        "weights": frozen,
        "early_stop": stop,
        "reason": (
            "选择集 A2、A3 均未超过 A0"
            if route == "A"
            else "选择集 B1 非零强度均未超过 B0"
        )
        if stop
        else None,
    }
