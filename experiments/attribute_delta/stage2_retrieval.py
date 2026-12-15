"""Tune on selection only, seal decisions on disk, then evaluate."""

import time

import numpy as np

from . import e6
from .core import (
    CATS,
    check,
    describe,
    equal_random,
    matmul,
    read,
    residual,
    save,
    signature,
    slerp,
    table,
    unit,
)
from .statistics_eval import freeze, gate, hits, macro, subset_stats


def ranks(scores, target):
    target = np.asarray(target)
    check(
        scores.ndim == 2
        and target.shape == (len(scores),)
        and np.issubdtype(target.dtype, np.integer)
        and np.all((target >= 0) & (target < scores.shape[1])),
        "invalid target indices",
    )
    check(np.isfinite(scores).all() and len(target) == len(scores), "invalid scores")
    # Stable descending cosine. The official FashionIQ protocol includes the reference.
    y = scores[np.arange(len(target)), target, None]
    return (
        1
        + (scores > y).sum(1)
        + ((scores == y) & (np.arange(scores.shape[1]) < target[:, None])).sum(1)
    )


def transform(name, x, t, q, d, supported, w, seed):
    if name == "Image-only":
        return x
    if name[0] == "A":
        if name == "A1":
            return slerp(x, t, w)
        base = unit(x + t)
        if name == "A0":
            return base
        return np.where(supported[:, None], residual(x, d, w), base)
    if name == "B0":
        return q
    if name == "B2":
        d = equal_random(d, seed)
    if name == "B3":
        d = -d
    return np.where(supported[:, None], residual(q, d, w), q)


def inputs(data, ds, ix):
    rows = [data["rows"][i] for i in ix]
    x = data["g"][[r["index"] for r in rows]]
    changes = [r["change"] for r in rows]
    supported = np.array([k is not None for k in changes])

    def delta(single):
        return np.stack(
            [
                (ds[k][0] if single else ds[k].mean(0))
                if k
                else np.zeros(x.shape[1], dtype="f")
                for k in changes
            ]
        )

    return x, supported, delta


class Retrieval:
    def __init__(self, s, data, ds, root, encoder):
        self.s, self.data, self.ds, self.root, self.enc = s, data, ds, root, encoder
        self.cfg = s.cfg
        self.search = {}
        self.metrics = {}
        self.evaluated = {}
        self.seeds = {}
        self.events = {}
        self.timings = {}
        self.rows = {
            c: [r for r in data[c]["rows"] if r["split"] == "eval"] for c in CATS
        }
        self.e6 = {}
        self.scales = {}
        self.coverage = {}
        for split in ("select", "eval"):
            counts = {}
            for c in CATS:
                rows = [r for r in data[c]["rows"] if r["split"] == split]
                n = sum(r["change"] is not None for r in rows)
                counts[c] = {
                    "total": len(rows),
                    "supported": n,
                    "coverage": n / len(rows),
                }
            total = sum(v["total"] for v in counts.values())
            supported = sum(v["supported"] for v in counts.values())
            counts["overall"] = {
                "total": total,
                "supported": supported,
                "coverage": supported / total,
            }
            self.coverage[split] = counts
        # Save only after the first completed trial, preserving the previous report on interruption.

    def flush(self):
        save(
            self.s.out / "retrieval.json",
            {
                "search": self.search,
                "metrics": self.metrics,
                "events": self.events,
                "coverage": self.coverage,
                "seconds": self.timings,
                "score_distributions": self.scales,
            },
        )

    def trial(self, name, split, w=0, seed=0):
        label = f"{split}_{name}_{w}_{seed}"
        dest = self.s.out / "trials" / (label + ".json")
        if dest.exists():
            result = read(dest)
            check(
                result["signature"] == signature(result["ranks"]),
                "damaged trial " + label,
            )
        else:
            start = time.perf_counter()
            parts = {}
            scales = {}
            for c in CATS:
                data = self.data[c]
                ix = np.array(
                    [i for i, r in enumerate(data["rows"]) if r["split"] == split]
                )
                x, supported, delta = inputs(data, self.ds, ix)
                d = (
                    delta(name == "A2")
                    if name not in ("Image-only", "A0", "A1", "B0", "C0")
                    else np.zeros_like(x)
                )
                g = data["g"]
                if name.startswith("C"):
                    original = self.e6[c][ix]
                    scores, aux = e6.assist(original, d, g, w, self.s.device)
                    scales[c] = {
                        "raw": describe(original),
                        "aux": describe(aux),
                        "weighted": describe(w * aux),
                        "supported_aux": describe(aux[supported]),
                        "mode": "full_gallery",
                        "candidate_ceiling": 1.0,
                    }
                else:
                    t = data["t"][ix] if name.startswith("A") else None
                    q = data["q"][ix] if name.startswith("B") else None
                    vector = transform(
                        name, x, t, q, d, supported, w, seed + CATS.index(c)
                    )
                    scores = matmul(vector, g, self.s.device)
                parts[c] = ranks(scores, data["targets"][ix]).tolist()
            result = {
                "ranks": parts,
                "signature": signature(parts),
                "seconds": time.perf_counter() - start,
                "scales": scales,
            }
            save(dest, result)
        self.timings[label] = result["seconds"]
        if result["scales"]:
            self.scales[label] = result["scales"]
        return {c: np.array(result["ranks"][c]) for c in CATS}

    def select(self, route):
        methods = {
            "A": ["A0", "Image-only", "A1", "A2", "A3"],
            "B": ["B0", "B1"],
            "C": ["C0", "C1"],
        }[route]
        for name in methods:
            self.search[name] = []
            for w in self.cfg["grid"].get(name, [0]):
                parts = self.trial(name, "select", w)
                if name in ("A2", "A3") and w == 0:
                    image = self.trial("Image-only", "select")
                    fallback = self.trial("A0", "select")
                    for c in CATS:
                        supported = [
                            r["change"] is not None
                            for r in self.data[c]["rows"]
                            if r["split"] == "select"
                        ]
                        check(
                            np.array_equal(
                                parts[c], np.where(supported, image[c], fallback[c])
                            ),
                            "zero weight image or fallback discrepancy",
                        )
                if name in ("B1", "C1") and w == 0:
                    ref = self.trial(route + "0", "select")
                    check(
                        all(np.array_equal(parts[c], ref[c]) for c in CATS),
                        "zero weight baseline discrepancy",
                    )
                by_support = {}
                for c in CATS:
                    mask = np.array(
                        [
                            r["change"] is not None
                            for r in self.data[c]["rows"]
                            if r["split"] == "select"
                        ]
                    )
                    if mask.any():
                        by_support[c] = hits(parts[c][mask]).mean(0).tolist()
                self.search[name].append(
                    {
                        "weight": w,
                        "supported_by_category": by_support,
                        "supported_recall": np.mean(
                            list(by_support.values()), axis=0
                        ).tolist()
                        if by_support
                        else None,
                        "recall": macro(parts).tolist(),
                        "categories": {
                            c: hits(parts[c]).mean(0).tolist() for c in CATS
                        },
                    }
                )
                self.flush()
        decision = freeze(route, self.search, self.cfg)
        lock = self.s.out / f"frozen_{route}.json"
        if lock.exists():
            check(read(lock) == decision, "locked weights changed")
        else:
            save(lock, decision)
        self.events[route] = decision
        self.flush()
        return decision

    def evaluate(self, route, decision):
        weights = decision["weights"]
        for name in [
            route + "0",
            *(["Image-only"] if route == "A" else []),
            *sorted(weights),
        ]:
            w = weights.get(name, 0)
            if name == "B2":
                self.seeds = {
                    str(seed): self.trial(name, "eval", w, seed)
                    for seed in self.cfg["random_seeds"]
                }
                parts = {
                    c: np.stack([p[c] for p in self.seeds.values()], axis=1)
                    for c in CATS
                }
            else:
                parts = self.trial(name, "eval", w)
            self.evaluated[name] = parts
            base = self.evaluated[route + "0"]
            self.metrics[name] = subset_stats(parts, base, self.rows, self.cfg)
            if name in ("A2", "A3"):
                for comparator in ("Image-only", "A1"):
                    self.metrics[name + "_vs_" + comparator] = subset_stats(
                        parts, self.evaluated[comparator], self.rows, self.cfg
                    )
            if name == "B2":
                for seed, rr in self.seeds.items():
                    self.metrics["B2_seed_" + seed] = subset_stats(
                        rr, base, self.rows, self.cfg
                    )
            if name in ["B2", "B3"]:
                self.metrics["B1_vs_" + name] = subset_stats(
                    self.evaluated["B1"], parts, self.rows, self.cfg
                )
            self.flush()
            self.export()

    def export(self):
        results = []
        for c in CATS:
            eval_ix = [
                i for i, r in enumerate(self.data[c]["rows"]) if r["split"] == "eval"
            ]
            for i, r in enumerate(self.rows[c]):
                data = self.data[c]
                out = {
                    "id": r["id"],
                    "category": c,
                    "reference": r["ref"],
                    "target": data["ids"][data["targets"][eval_ix[i]]],
                    "change": r["change"] or "unsupported",
                }
                for name, p in self.evaluated.items():
                    rank = float(np.mean(p[c][i]))
                    out[name + "_rank"] = rank
                    out[name + "_rank_gain"] = (
                        float(
                            self.evaluated[
                                "A0" if name == "Image-only" else name[0] + "0"
                            ][c][i]
                        )
                        - rank
                    )
                    if name in ("A2", "A3"):
                        for comp in ("Image-only", "A1"):
                            out[name + "_vs_" + comp + "_rank_gain"] = (
                                float(self.evaluated[comp][c][i]) - rank
                            )
                    if name == "B2":
                        for key, z in self.seeds.items():
                            out["B2_seed_" + key] = int(z[c][i])
                results.append(out)
        table(self.s.out / "queries.csv", results)

    def baseline_check(self):
        info = {}
        for c in CATS:
            data = self.data[c]
            check(data["q"] is not None, "missing Context-I2W query")
            actual = hits(
                ranks(matmul(data["q"], data["g"], self.s.device), data["targets"])
            ).mean(0)
            expected = self.cfg["historical_B0"][c]
            info[c] = {
                "actual": actual.tolist(),
                "historical": expected,
                "gap_pp": float(max(abs(actual - expected))),
            }
        save(self.s.out / "baseline_audit.json", info)
        check(
            all(
                v["gap_pp"] <= self.cfg["baseline_tolerance_pp"] for v in info.values()
            ),
            "historical B0 discrepancy",
        )

    def run(self, e6_ready=True):
        s = self.s
        decisions = {}
        for route in ("A", "B"):

            def choose(route=route):
                if route == "B":
                    self.baseline_check()
                return self.select(route)

            decisions[route] = s.job("select_" + route, choose)
        for route, decision in decisions.items():
            if decision:
                s.job(
                    "eval_" + route,
                    lambda route=route, decision=decision: self.evaluate(
                        route, decision
                    ),
                )
        if all(k in self.metrics for k in ("B1", "B2", "B3")):
            flags = gate(self.metrics, self.cfg["r50_floor_pp"])
        else:
            flags = {"B_evaluation_complete": False}
        self.events["C1_gate"] = flags
        self.flush()
        if all(flags.values()) and not e6_ready:
            self.events["C_skip"] = "E6 预检失败，已阻止 C0/C1"
        elif all(flags.values()):

            def extension():
                for c in CATS:
                    self.e6[c] = e6.scores(s, self.root, c, self.data[c], self.enc)
                self.evaluate("C", self.select("C"))

            s.job("route_C", extension)
        else:
            self.events["C_skip"] = (
                "未满足 "
                + ", ".join(k for k, v in flags.items() if not v)
                + "。成本控制，不能推断 C1 无效。"
            )
        self.flush()
