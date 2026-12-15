"""Report even when a stage failed or was skipped. No extrapolation."""

import json

from .core import CATS, atomic, read, save, table


def classify(m, proxy):
    if m["gain"][0] <= 0:
        return "PROXY_ONLY" if proxy else "NO_GAIN"
    return "POSITIVE" if m["ci95"][0][0] > 0 else "INCONCLUSIVE"


def proxy_summary(g3):
    n = total = 0
    for direction in g3.values():
        paired = direction["common"]["both"]
        if paired["n"]:
            n += paired["n"]
            total += paired["n"] * paired["groups"]["forward"]["gain_pp"]
    return {"common_reference_direction_pairs": n, "gain_pp": total / n if n else None}


def evidence(name, metrics, cfg, proxy, failed, scope="all"):
    groups = metrics.get(name, {})
    all_rows = groups.get(scope)
    controls = [
        metrics.get("B1_vs_" + k, {}).get(scope) if name == "B1" else None
        for k in ("B2", "B3")
    ]
    sufficient = None
    if name != "A1" and all_rows and all_rows["n"]:
        supported = groups.get("supported", {}).get("categories", {})
        sufficient = all(
            supported.get(cat, {}).get("reference_clusters", 0)
            >= cfg["minimum_reference_clusters_per_category"]
            and (
                scope == "supported"
                or supported[cat]["n"] / all_rows["categories"][cat]["n"]
                >= cfg["minimum_supported_fraction"]
            )
            for cat in CATS
        )
    result = {
        "status": "FAILED" if failed else "NOT_EVALUATED",
        "coverage_sufficient": sufficient,
        "at_least_1pp": None,
        "r50_preserved": None,
        "beats_random": None,
        "beats_reverse": None,
        "semantic_direction_supported": None,
    }
    if not all_rows or not all_rows["n"]:
        if scope == "supported":
            result["reason"] = "无可评价的支持样本"
        return result
    for i, k in enumerate(("R10", "R50")):
        result[k] = {
            "gain_pp": all_rows["gain"][i],
            "reference_ci95": all_rows["reference_ci95"][i],
            "query_ci95": all_rows["query_ci95"][i],
        }
    result["at_least_1pp"] = all_rows["gain"][0] >= 1
    result["r50_preserved"] = all_rows["gain"][1] >= cfg["r50_floor_pp"]
    for k, comp in zip(("beats_random", "beats_reverse"), controls):
        if comp:
            result[k] = comp["gain"][0] > 0
    if failed or (name == "B1" and not all(controls)):
        result["reason"] = "必要评价或对照未完成"
    elif name == "A1" and any(
        all_rows["categories"][cat]["reference_clusters"]
        < cfg["minimum_reference_clusters_per_category"]
        for cat in CATS
    ):
        result["reason"] = "完整留出集独立参考图数量不足"
    elif sufficient is False:
        result["reason"] = (
            "支持子集独立参考图数量不足"
            if scope == "supported"
            else "留出集覆盖率或独立参考图数量不足"
        )
    else:
        result["status"] = classify(all_rows, proxy and name == "A3")
        if name == "B1":
            result["semantic_direction_supported"] = (
                result["status"] == "POSITIVE"
                and result["r50_preserved"]
                and all(
                    m["reference_ci95"][0][0] > 0 and m["gain"][0] > 0 for m in controls
                )
            )
            if not result["semantic_direction_supported"]:
                result["reason"] = (
                    "未同时满足相对基线与两项对照的聚类区间要求及 R@50 保持要求，不能确认语义机制"
                )
    return result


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
    proxy = proxy_summary(g3)
    preflight = get("preflight")
    coverage = get("coverage")
    arms = {}
    for k in [
        "G1",
        "G2",
        "G3",
        "Image-only",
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
        if k in metrics or (
            geo
            and (
                k == "G1"
                or any(
                    (v["loose"]["n"] or v["strict"]["n"]) if k == "G2" else v["n"]
                    for v in geo.values()
                )
            )
        ):
            arms[k] = "DONE"
        elif k.startswith("C") and "C_skip" in events:
            arms[k] = events["C_skip"]
        elif k in ("G2", "G3") and preflight and not preflight["imat"]:
            arms[k] = "NOT_EVALUATED iMaterialist 缺失或校验未通过"
        elif geo:
            arms[k] = "没有符合匹配或检索条件的样本"
        else:
            dependencies = (
                ("geometry", "imat", "verify_imat")
                if geo is not None
                else (
                    "features_",
                    "retrieval_pipeline",
                    "verify_dress",
                    "verify_shirt",
                    "verify_toptee",
                )
            )
            route = "A" if k == "Image-only" else k[0]
            causes = [
                v
                for name, v in failed.items()
                if name.startswith(
                    (
                        k,
                        "select_" + route,
                        "eval_" + route,
                        "route_" + route,
                        "deltas",
                        "initialization",
                        "preflight",
                        "all_pipeline",
                        *dependencies,
                    )
                )
            ]
            arms[k] = (
                "FAILED: " + " | ".join(causes)
                if causes
                else "NOT_EVALUATED 本阶段未请求或前置结果缺失"
            )
    conclusions = {}
    subset_conclusions = {}
    for name in ("A1", "A2", "A3", "B1", "C1"):
        failure = arms[name].startswith("FAILED") or (
            name == "B1" and "eval_B" in failed
        )
        if name != "A1":
            subset_conclusions[name] = evidence(
                name,
                metrics,
                protocol.get("config", {}),
                (proxy["gain_pp"] or 0) > 0,
                failure,
                "supported",
            )
        conclusions[name] = evidence(
            name,
            metrics,
            protocol.get("config", {}),
            (proxy["gain_pp"] or 0) > 0,
            failure,
        )
    limitations = [
        "FashionIQ val 曾用于基线复现、参数探索及团队融合。本轮按参考图隔离，不能视作从未使用的独立最终测试。",
        "主区间按参考图聚类，按类别成员关系分层并保留配对。另存查询级区间。未校正多重比较。1 个百分点是幅度参考。",
        "A2/A3 与 A0 的比较为主，另与 Image-only、A1 比较。只有 B1 具备检索语义对照，未比较项用 — 表示。",
        *preflight.get("warnings", []),
        *coverage.get("warnings", []),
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
        "supported_only_conclusions": subset_conclusions,
        "preflight": preflight,
        "parsing": coverage,
        "G3_paired_proxy": proxy,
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
        "## 证据范围",
        "",
        "|组别|超过随机|超过反向|R@50 保持|覆盖充分|支持语义方向|说明|",
        "|---|---|---|---|---|---|---|",
    ]
    flags = (
        "beats_random",
        "beats_reverse",
        "r50_preserved",
        "coverage_sufficient",
        "semantic_direction_supported",
    )
    for name, result in conclusions.items():
        cells = [
            "—" if result[x] is None else ("是" if result[x] else "否") for x in flags
        ]
        lines.append("|" + "|".join([name, *cells, result.get("reason", "")]) + "|")
    lines += [
        "",
        "## 仅限支持子集",
        "",
        "每类支持参考图数量达到最低要求后才标记子集证据。结果不能外推至完整查询集。",
        "",
        "|组别|证据标记|支持语义方向|说明|",
        "|---|---|---|---|",
    ]
    for name, v in subset_conclusions.items():
        flag = v["semantic_direction_supported"]
        lines.append(
            "|"
            + "|".join(
                [
                    name,
                    v["status"],
                    "—" if flag is None else ("是" if flag else "否"),
                    v.get("reason", ""),
                ]
            )
            + "|"
        )
    lines += [
        "",
        "## 检索与配对差异",
        "",
        "Recall 为百分数，增益和参考图聚类区间为百分点。未注明对照时，A 和 Image-only 对 A0，B 对 B0，C 对 C0。B2 按查询平均固定种子的命中。",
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
        "G1 为模板两两余弦均值。G2 独立列出宽松及严格配对。G3 前后同时满足率仅使用所有对照共同可评价的样本。各组对照、匹配质量、区间与未知比例见 report.json 和 geometry.csv。",
        "|方向|G1|宽松对数|宽松余弦|严格对数|严格余弦|G3 共同样本|G3 前|G3 后|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, v in g1.items():
        b = g2.get(key, {})
        common = g3.get(key, {}).get("common", {}).get("both", {})
        vals = [v["pairwise"].get("mean")]
        for group in ("loose", "strict"):
            x = b.get(group, {})
            vals.extend(
                [x.get("n"), x.get("cosines", {}).get("forward", {}).get("mean")]
            )
        vals.extend(
            [
                common.get("n"),
                *[
                    common.get("groups", {}).get(t, {}).get("rate")
                    for t in ("before", "forward")
                ],
            ]
        )
        lines.append(
            "|"
            + key
            + "|"
            + "|".join("—" if x is None else f"{x:.4g}" for x in vals)
            + "|"
        )
    for heading, obj in [
        ("查询覆盖率", r.get("coverage")),
        ("各类留出集的支持参考图和覆盖率", coverage.get("evaluation")),
        ("G3 共同可评价样本的同时满足率变化", proxy),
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
