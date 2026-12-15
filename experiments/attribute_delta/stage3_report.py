"""Report even when a stage failed or was skipped. No extrapolation."""

import json

from .core import atomic, read, save, table


def classify(m, proxy):
    if m["gain"][0] <= 0:
        return "PROXY_ONLY" if proxy else "NO_GAIN"
    return "POSITIVE" if m["ci95"][0][0] > 0 else "INCONCLUSIVE"


def generate(out):
    def get(name):
        return read(out / (name + ".json")) if (out / (name + ".json")).exists() else {}

    r = get("retrieval")
    state = get("state")
    events = r.get("events", {})
    metrics = r.get("metrics", {})
    g1, g2, g3 = map(get, ["G1", "G2", "G3"])
    protocol = get("protocol")
    failed = {k: v["detail"] for k, v in state.items() if v["status"] == "FAILED"}
    proxy_rows = [
        v
        for v in g3.values()
        if v["n"]
        and v["before"]["both"]["rate"] is not None
        and v["after"]["both"]["rate"] is not None
    ]
    proxy = bool(
        proxy_rows
        and sum(
            v["after"]["both"]["rate"] - v["before"]["both"]["rate"] for v in proxy_rows
        )
        > 0
    )
    arms = {}
    for k in [
        "G1",
        "G2",
        "G3",
        "A0",
        "A1",
        "A2",
        "A3",
        "B0",
        "B1",
        "B2",
        "B3",
        "C0",
        "C1",
    ]:
        geo = {"G1": g1, "G2": g2, "G3": g3}.get(k)
        if k in metrics or (geo and (k == "G1" or any(v["n"] for v in geo.values()))):
            arms[k] = "DONE"
        elif k.startswith("C") and "C_skip" in events:
            arms[k] = events["C_skip"]
        elif geo:
            arms[k] = "没有符合匹配或检索条件的样本"
        else:
            causes = [
                v
                for name, v in failed.items()
                if name.startswith(
                    (
                        k,
                        "select_" + k[0],
                        "eval_" + k[0],
                        "route_" + k[0],
                        "deltas",
                        "initialization",
                        "geometry" if geo is not None else "features_",
                        "imat" if geo is not None else "retrieval_pipeline",
                        "all_pipeline",
                    )
                )
            ]
            arms[k] = (
                "FAILED: " + " | ".join(causes)
                if causes
                else "NOT_EVALUATED 本阶段未请求或前置结果缺失"
            )
    conclusions = {}
    for name in ("A1", "A2", "A3", "B1", "C1"):
        m = metrics.get(name, {}).get("all")
        if not m or (name == "B1" and not {"B2", "B3"} <= metrics.keys()):
            status = (
                "FAILED"
                if arms[name].startswith("FAILED")
                or (name == "B1" and "eval_B" in failed)
                else "NOT_EVALUATED"
            )
            conclusions[name] = {"status": status, "at_least_1pp": None}
        elif name != "A1" and not metrics[name]["supported"]["n"]:
            conclusions[name] = {
                "status": "NOT_EVALUATED",
                "at_least_1pp": None,
                "reason": "留出集支持数为零，仅有回退结果",
            }
        else:
            conclusions[name] = {
                "status": classify(m, proxy and name in ("A2", "A3")),
                "at_least_1pp": m["gain"][0] >= 1,
            }
    limitations = [
        "FashionIQ val 曾用于基线复现、参数探索及团队融合。本轮按参考图隔离，不能视作从未使用的独立最终测试。",
        "置信区间按类别分层，对同一查询上的差值配对重采样。未校正多重比较。1 个百分点是幅度参考。",
        "G2 仅在各方向内部使用不重复图像。G3 为同类子图库 Top-1，未知单列。代理表现不能证明实际检索收益。",
        "留出集支持数为零时仅报告回退指标，不评价属性方向的效果。正向证据标记以全体查询相对基线的 R@10 为准。",
        "未执行的路线不能据此判定无效。缺少类别的子集仅平均有样本的类别。",
    ]
    mode = protocol.get("mode", "未完成初始化")
    report = {
        "mode": mode,
        "protocol": protocol,
        "environment": get("environment"),
        "usage": {p.stem: read(p) for p in out.glob("usage_*.json")},
        "state": state,
        "failures": failed,
        "experiments": arms,
        "G1": g1,
        "G2": g2,
        "G3": g3,
        "baseline_audit": get("baseline_audit"),
        "retrieval": r,
        "conclusions": conclusions,
        "limitations": limitations,
        "smoke_only": get("smoke_only"),
    }
    save(out / "report.json", report)
    table(
        out / "status.csv",
        [
            dict(experiment=k, execution=v, **conclusions.get(k, {}))
            for k, v in arms.items()
        ],
    )
    table(
        out / "geometry.csv",
        [
            dict(stage=k, direction=key, **v)
            for k, g in [("G1", g1), ("G2", g2), ("G3", g3)]
            for key, v in g.items()
        ],
    )
    table(
        out / "search.csv",
        [dict(method=k, **v) for k, grid in r.get("search", {}).items() for v in grid],
    )
    table(
        out / "metrics.csv",
        [
            dict(method=k, subset=sub, **v)
            for k, groups in metrics.items()
            for sub, v in groups.items()
        ],
    )
    lines = [
        f"# 文本属性差分实验 · {mode}",
        "",
        *limitations,
        "",
        "## 执行与结论",
        "",
        "|组别|执行或缺失原因|证据标记|R@10 增益 ≥ 1 pp|",
        "|---|---|---|---|",
    ]
    for name, status in arms.items():
        desc = conclusions.get(name, {})
        lines.append(
            f"|{name}|{status.replace('|', '/')}|{desc.get('status', '—')}|{desc.get('at_least_1pp', '—')}|"
        )
    lines += [
        "",
        "## 检索与配对差异",
        "",
        "Recall 为百分数，增益和区间为百分点。A、B、C 分别与同系列 0 组配对。B2 按查询平均固定种子的命中。",
        "|组别|范围|查询数|R@10|R@50|Δ10 [95% CI]|Δ50 [95% CI]|改善/退化/不变|",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for k, groups in metrics.items():
        for sub, v in groups.items():
            if not v["n"]:
                continue
            score = "|".join(f"{x:.3f}" for x in v["recall"])
            gains = "|".join(
                f"{x:+.3f} [{l:.3f}, {h:.3f}]"
                for x, (l, h) in zip(v["gain"], v["ci95"])
            )
            lines.append(
                f"|{k}|{sub}|{v['n']}|{score}|{gains}|{v['improved']}/{v['worse']}/{v['unchanged']}|"
            )
    lines += [
        "",
        "## 几何检验",
        "",
        "G1 为模板两两余弦均值，G2 为同品类配对的正向余弦均值，G3 为修改与保持同时满足率。完整分布、区间、未知数见 report.json 和 geometry.csv。",
        "|方向|G1|G2 对数|G2|G3 前|G3 后|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, v in g1.items():
        b = g2.get(key, {})
        c = g3.get(key, {})
        vals = [
            v["pairwise"].get("mean"),
            b.get("n"),
            b.get("cosines", {}).get("forward", {}).get("mean"),
            *[c.get(t, {}).get("both", {}).get("rate") for t in ("before", "after")],
        ]
        lines.append(
            "|"
            + key
            + "|"
            + "|".join("—" if x is None else f"{x:.4g}" for x in vals)
            + "|"
        )
    for heading, obj in [
        ("查询覆盖率", r.get("coverage")),
        ("冻结参数、提前终止和扩展条件", events),
        ("失败", failed),
        ("基线核验", report["baseline_audit"]),
        ("环境与资源", [report["environment"], report["usage"]]),
        ("运行协议", protocol),
    ]:
        lines += [
            "",
            "## " + heading,
            "",
            "~~~json",
            json.dumps(obj, ensure_ascii=False, indent=2),
            "~~~",
        ]
    atomic(out / "report.md", lambda f: f.write(("\n".join(lines) + "\n").encode()))
