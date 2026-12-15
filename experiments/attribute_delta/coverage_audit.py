"""CPU caption audit with no gallery ranking or target access."""

import argparse
from collections import Counter
from pathlib import Path

from .build_text_deltas import parse_detail
from .core import CATS, HERE, check, digest, read, save, table
from .prepare_features import split_rows


def coverage(rows, cfg, out, has_heads):
    records = []
    counts = Counter()
    for row in rows:
        result = {
            k: row[k]
            for k in (
                "id",
                "cat",
                "split",
                "ref",
                "attribute",
                "modification_type",
                "reference_source",
                "reference_confidence",
                "reference_state",
                "supported",
                "change",
                "skip_reason",
            )
        }
        records.append(result)
        for split in ("all", row["split"]):
            for key in ("cat", "attribute", "modification_type", "skip_reason"):
                counts[split, key, row[key] or "supported", row["supported"]] += 1
    summary = []
    totals = Counter(r["split"] for r in rows)
    totals["all"] = len(rows)
    for split, field, value in sorted({k[:3] for k in counts}):
        n = counts[split, field, value, True]
        total = n + counts[split, field, value, False]
        summary.append(
            {
                "split": split,
                "field": field,
                "value": value,
                "n": total,
                "supported": n,
                "coverage": n / total,
                "fraction_of_split": total / totals[split],
            }
        )
    by_category = {}
    warnings = []
    if not has_heads:
        warnings.append(
            "未使用可选属性识别头，仅明确写出新旧属性的文本可用，回退结果不能证明方法无效。"
        )
    for cat in CATS:
        group = [r for r in rows if r["cat"] == cat and r["split"] == "eval"]
        supported = [r for r in group if r["supported"]]
        refs = len({r["ref"] for r in supported})
        fraction = len(supported) / len(group) if group else 0
        ok = (
            refs >= cfg["minimum_reference_clusters_per_category"]
            and fraction >= cfg["minimum_supported_fraction"]
        )
        by_category[cat] = {
            "n": len(group),
            "supported": len(supported),
            "supported_refs": refs,
            "fraction": fraction,
            "sufficient": ok,
        }
        if not ok:
            warnings.append(
                f"{cat} 留出集支持样本或覆盖率不足，不能给出属性路线总体结论。"
            )
    report = {
        "n": len(rows),
        "supported": sum(r["supported"] for r in rows),
        "reference_tool": has_heads,
        "evaluation": by_category,
        "warnings": warnings,
        "sufficient": all(v["sufficient"] for v in by_category.values()),
        "breakdown": summary,
    }
    save(out / "coverage.json", report)
    table(out / "coverage.csv", summary)
    table(out / "parsing.csv", records)
    for w in warnings:
        print(w)
    return report


def audit(root, out, cfg):
    rows = []
    hashes = {}
    for cat in CATS:
        name = f"cap.{cat}.val.json"
        path = root / "captions" / name
        if not path.exists():
            path = root / "json" / name
        caps = read(path)
        hashes[name] = digest(path)
        check(len(caps) == cfg["counts"][cat][0], "caption count")
        for i, cap in enumerate(caps):
            result = parse_detail(cap["captions"], {}, cfg)
            rows.append(
                {"id": f"{cat}-{i}", "ref": cap["candidate"], "cat": cat, **result}
            )
    split_rows(rows, cfg)
    save(
        out / "audit_source.json",
        {"mode": "caption_only", "sha256": hashes, "config": cfg},
    )
    return coverage(rows, cfg, out, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fashion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = audit(args.fashion, args.out, read(HERE / "configs/protocol.json"))
    print(summary["supported"], "/", summary["n"])
