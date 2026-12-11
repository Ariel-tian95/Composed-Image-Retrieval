"""只读取冻结缓存的文本、分类器、Oracle Text 规则、梯度和门控诊断。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn
from .data_interface import (cache_directory, verify_shared_groups, CONDITIONAL_SLEEVE_ATTRIBUTE_IDS as CORE,
                             explicit_core_modify_target, load_conditional_contrast_states,
                             read_csv_rows, sha256_file)
from .losses import compute_reranker_losses
from .model import AttributeTransitionReranker
from .training import (CachedQueryDataset, MODEL_INPUT_KEYS, _batch_metrics,
                       collate_cached_queries, schema_from_cache)

ALPHAS = (0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


def distribution(values):
    values = torch.as_tensor(values).detach().float().flatten().cpu()
    values = values[torch.isfinite(values)]
    if not values.numel():
        return {"count": 0, "mean": None, "std": None, "quantiles_0_25_50_75_100": None}
    return {"count": values.numel(), "mean": values.mean().item(),
            "std": values.std(unbiased=False).item(),
            "quantiles_0_25_50_75_100": torch.quantile(values, torch.tensor([0., .25, .5, .75, 1.])).tolist()}


def parser_diagnostics(value_probs, operation_probs, targets, schema, threshold=.5, effective_attribute_mask=None):
    core = [schema.attribute_ids.index(item) for item in CORE]
    probabilities = value_probs[:, core].detach().cpu()
    targets = torch.as_tensor(targets).cpu()
    selected = probabilities >= threshold
    truth_selected = selected.gather(1, targets[:, None]).squeeze(1)
    wrong = selected.clone()
    wrong.scatter_(1, targets[:, None], False)
    head = schema.dimensions.index("sleeve_length")
    sleeve = list(schema.head_indices[head])
    all_probs = value_probs[:, sleeve].detach().cpu()
    available = (effective_attribute_mask[:, sleeve].detach().cpu().bool()
                 if effective_attribute_mask is not None else torch.tensor(
                     schema.trained_class_mask or [True] * schema.num_classes)[sleeve][None].expand_as(all_probs))
    all_selected = all_probs >= threshold
    # 与 model.py 硬门控完全相同：分母包含达阈值但被屏蔽的类别。
    weights = all_probs * all_selected * available
    weights = weights / (all_probs * all_selected).sum(1, keepdim=True).clamp_min(1e-8)
    full_truth = torch.tensor(core)[targets]
    full_argmax = torch.tensor(sleeve)[all_probs.argmax(1)]
    noncore_positions = [i for i, index in enumerate(sleeve) if index not in core]
    return {"class_order": list(CORE), "query_count": len(targets), "threshold": threshold,
            "metric_scope": "core-three metrics plus full sleeve gate audit; noncore text labels stay unknown",
            "full_sleeve_order": [schema.attribute_ids[i] for i in sleeve],
            "full_sleeve_mean_probability_matrix": [all_probs[targets == i].mean(0).tolist() if (targets == i).any() else None for i in range(3)],
            "full_sleeve_mean_hard_target_weight_matrix": [weights[targets == i].mean(0).tolist() if (targets == i).any() else None for i in range(3)],
            "full_sleeve_target_top1_accuracy": (full_argmax == full_truth).float().mean().item(),
            "any_noncore_supported_activation_rate": (all_selected[:, noncore_positions] & available[:, noncore_positions]).any(1).float().mean().item(),
            "mean_prediction_matrix": [probabilities[targets == i].mean(0).tolist() if (targets == i).any() else None for i in range(3)],
            "target_top1_accuracy": (probabilities.argmax(1) == targets).float().mean().item(),
            "multi_target_activation_rate": (selected.sum(1) > 1).float().mean().item(),
            "correct_target_pass_rate": truth_selected.float().mean().item(),
            "non_target_false_pass_rate": wrong.sum().item() / max(1, 2 * len(targets)),
            "any_non_target_false_pass_query_rate": wrong.any(1).float().mean().item(),
            "no_target_pass_rate": (~selected.any(1)).float().mean().item(),
            "modify_operation_accuracy": (operation_probs[:, head].argmax(-1).cpu() == 0).float().mean().item()}


def rule_scores(original_scores, reference_attributes, candidate_attributes, target_indices,
                alpha, *, reference_aware=False, core_indices=None):
    """Oracle Text 目标索引仅来自查询标注。API 不接受候选真实标签。"""
    if float(alpha) == 0:
        return original_scores.clone()
    targets = torch.as_tensor(target_indices, device=candidate_attributes.device, dtype=torch.long)
    target = candidate_attributes.gather(2, targets[:, None, None].expand(-1, candidate_attributes.shape[1], 1)).squeeze(-1)
    state = target
    if reference_aware:
        ref = reference_attributes.gather(1, targets[:, None]).squeeze(-1)
        core = torch.as_tensor(core_indices, device=targets.device)
        other = core[None, :] != targets[:, None]
        decreases = (reference_attributes[:, None, core] - candidate_attributes[:, :, core]).clamp_min(0)
        removal = (decreases * other[:, None, :]).sum(-1) / other.sum(-1)[:, None].clamp_min(1)
        state = .5 * target + .25 * (target - ref[:, None]).clamp_min(0) + .25 * removal
    return original_scores + float(alpha) * state


def ranking_report(scores, original, supervision, valid):
    m = _batch_metrics(scores, original, supervision, valid)
    pairs, queries = m["pair_count"], m["query_count"]
    return {"micro_pairwise_accuracy": m["pair_correct"] / pairs if pairs else None,
            "macro_pairwise_accuracy": m["macro_pair_sum"] / m["macro_pair_query_count"] if m["macro_pair_query_count"] else None,
            "pair_count": pairs, "pair_query_count": m["macro_pair_query_count"], "query_count": queries,
            "top1_satisfaction_rate": m["top1_satisfied"] / m["top1_known"] if m["top1_known"] else None,
            "top1_coverage": m["top1_known"] / max(1, queries),
            "satisfied_candidates": m["satisfied_candidate_count"],
            "violated_candidates": m["supervised_candidate_count"] - m["satisfied_candidate_count"],
            "unknown_candidates": m["candidate_count"] - m["supervised_candidate_count"]}


def auc_binary(labels, scores):
    """秩统计 AUROC，正负同分按 0.5；缺失任一类返回 None。"""
    labels, scores = np.asarray(labels, dtype=bool), np.asarray(scores, dtype=float)
    npositive, nnegative = labels.sum(), (~labels).sum()
    if not npositive or not nnegative:
        return None
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    _, starts, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    average_ranks = np.repeat(starts + (counts + 1) / 2, counts)
    positive_rank_sum = average_ranks[labels[order]].sum()
    return float((positive_rank_sum - npositive * (npositive + 1) / 2) / (npositive * nnegative))


def classifier_diagnostics(scores, labels):
    scores, labels = torch.as_tensor(scores).cpu(), torch.as_tensor(labels).long().cpu()
    if not torch.isfinite(scores).all():
        raise ValueError("分类器缓存含 NaN/Inf")
    if scores.shape != (len(labels), 3) or not len(labels):
        raise ValueError("需要非空可信三类条件标签及 [N,3] 分数")
    predicted = scores.argmax(1)
    confusion = torch.bincount(labels * 3 + predicted, minlength=9).view(3, 3)
    classes = []
    for index, name in enumerate(CORE):
        positive = labels == index
        tp = int(confusion[index, index])
        fp, fn = int(confusion[:, index].sum()) - tp, int(confusion[index].sum()) - tp
        other = scores[positive].clone()
        if len(other):
            other[:, index] = -torch.inf
        classes.append({"attribute_id": name, "support": int(positive.sum()),
                        "class_accuracy_recall": tp / int(positive.sum()) if positive.any() else None,
                        "one_vs_rest_accuracy": ((predicted == index) == positive).float().mean().item(),
                        "precision": tp / (tp + fp) if tp + fp else 0.,
                        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                        "auroc": auc_binary(positive.numpy(), scores[:, index].numpy()),
                        "positive_scores": distribution(scores[positive, index]),
                        "negative_scores": distribution(scores[~positive, index]),
                        "correct_minus_max_other": distribution(scores[positive, index] - other.max(1).values)})
    return {"class_order": list(CORE), "count": len(labels), "accuracy": (predicted == labels).float().mean().item(),
            "macro_f1": sum(row["f1"] for row in classes) / 3,
            "confusion_matrix_rows_true_columns_predicted": confusion.tolist(), "classes": classes,
            "near_constant_classes": [CORE[i] for i in range(3) if scores[:, i].std(unbiased=False) < 1e-5],
            "mean_score_by_true_class": [scores[labels == i].mean(0).tolist() if (labels == i).any() else None for i in range(3)]}


def gradient_gate_diagnostics(model, inputs, supervision, *, alpha=.2, lambda_text=1., lambda_attr=1., rank_margin=.2):
    """同批特征关闭 dropout，隔离软/硬门控差异并报告三项梯度范数/夹角。"""
    flags = {module: module.training for module in model.modules()}
    model.train()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.eval()
    outputs = model(**inputs, alpha=alpha)
    losses = compute_reranker_losses(outputs, supervision, model.schema,
                                     lambda_text=lambda_text, lambda_attr=lambda_attr, rank_margin=rank_margin)
    params = [p for p in model.parameters() if p.requires_grad]
    gradients = {}
    for name, weight in (("rank_loss", 1.), ("text_loss", lambda_text), ("attribute_loss", lambda_attr)):
        grads = torch.autograd.grad(losses[name] * weight, params, retain_graph=True, allow_unused=True)
        gradients[name] = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for p, g in zip(params, grads)]).detach()
    norms = {key: vector.norm().item() for key, vector in gradients.items()}
    cosines = {}
    names = list(gradients)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            denom = norms[left] * norms[right]
            cosines[f"{left}__{right}"] = (torch.dot(gradients[left], gradients[right]).item() / denom if denom > 0 else None)
    soft = outputs["scores"].detach()
    model.eval()
    with torch.no_grad():
        hard = model(**inputs, alpha=alpha)
    labels = supervision["candidate_satisfied"]
    known = supervision["candidate_supervision_mask"].bool() & inputs["candidate_valid_mask"]
    head = model.schema.dimensions.index("sleeve_length")
    state = hard["attribute_state_logits"][..., head]
    pair_mask = supervision["candidate_pair_mask"].bool()
    original = inputs["original_scores"]
    result = {"losses": {key: float(losses[key].detach()) for key in ("loss", *names, "operation_loss", "value_loss")},
              "loss_weights": {"lambda_text": lambda_text, "lambda_attr": lambda_attr, "rank_margin": rank_margin},
              "weighted_gradient_norms": norms, "weighted_gradient_cosines": cosines,
              "soft_hard_score_difference": distribution(soft - hard["scores"]),
              "soft_hard_top1_disagreement_rate": (soft.argmax(1) != hard["scores"].argmax(1)).float().mean().item(),
              "soft_ranking": ranking_report(soft, original, supervision, inputs["candidate_valid_mask"]),
              "hard_ranking": ranking_report(hard["scores"], original, supervision, inputs["candidate_valid_mask"]),
              "modify_state_satisfied": distribution(state[known & (labels == 1)]),
              "modify_state_violated": distribution(state[known & (labels == 0)]),
              "original_positive_negative_gaps": distribution((original[:, :, None] - original[:, None, :])[pair_mask]),
              "original_adjacent_sorted_gaps": distribution((original.sort(1, descending=True).values[:, :-1] - original.sort(1, descending=True).values[:, 1:])[inputs["candidate_valid_mask"][:, :-1] & inputs["candidate_valid_mask"][:, 1:]]),
              "residual": distribution(hard["scores"] - original),
              "delta": distribution(hard["delta_scores"]),
              "operation_scales": model.operation_scales.detach().cpu().tolist(),
              "operation_biases": model.operation_biases.detach().cpu().tolist()}
    result["modify_state_note"] = "state logits include predicted operation mixtures; confident Modify only should be checked alongside parser accuracy"
    for module, flag in flags.items():
        module.training = flag
    return result


def load_gallery(cache_root):
    root = Path(cache_root)
    verify_shared_groups(root)
    mapping = json.loads((root / "row_mapping.json").read_text(encoding="utf-8"))
    ids, scores, masks, offset = [], {}, {}, 0
    parts = sorted(cache_directory(root, "gallery").glob("part-*.pt"))
    if not parts:
        raise FileNotFoundError("缺少 gallery A/B 缓存；不会重新执行冻结模型")
    for path in parts:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["cache_row"].tolist() != list(range(offset, offset + len(payload["item_ID"]))):
            raise ValueError("gallery cache_row 顺序不一致")
        ids.extend(str(item) for item in payload["item_ID"])
        offset = len(ids)
        for experiment in ("A", "B"):
            if experiment not in payload["attribute_scores"]:
                raise ValueError(f"gallery 缺少 {experiment}；不将缺失结果默认为空")
            scores.setdefault(experiment, []).append(payload["attribute_scores"][experiment])
            mask = payload["trained_class_mask"][experiment].bool()
            if mask.shape != (scores[experiment][-1].shape[-1],):
                raise ValueError("gallery trained_class_mask 维度错误")
            if scores[experiment][-1].ndim != 2 or len(scores[experiment][-1]) != len(payload["item_ID"]):
                raise ValueError("gallery 属性分数与 item_ID 行不对齐")
            if experiment in masks and not torch.equal(masks[experiment], mask):
                raise ValueError("gallery 分片训练类 mask 不一致")
            masks[experiment] = mask
    if ids != mapping["item_ID"]:
        raise ValueError("gallery item_ID 顺序与 row_mapping 不一致")
    return {key: torch.cat(value) for key, value in scores.items()}, masks, mapping


def diagnose_cache(cache_root, queries, output_dir, *, checkpoint=None, model_config=None,
                   contrast_path=None, split="validation", device="cpu", alphas=ALPHAS,
                   evaluate_test=False, max_queries=None):
    if split == "test" and not evaluate_test:
        raise ValueError("测试评价默认关闭；开发只使用 train/validation")
    if split == "test" and len(alphas) != 1:
        raise ValueError("测试评价只接受一个已在 validation 预先固定的 alpha，不在 test 扫描权重")
    root, out = Path(cache_root), Path(output_dir)
    if max_queries is not None and max_queries < 1:
        raise ValueError("max_queries 必须为正数")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("诊断输出目录必须为空，避免覆盖实验")
    schema = schema_from_cache(root)
    core = [schema.attribute_ids.index(item) for item in CORE]
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("query_annotations_sha256") not in (None, sha256_file(queries)):
        raise ValueError("查询标注哈希与缓存不一致")
    rows = read_csv_rows(queries)
    annotations = {}
    for row in rows:
        annotations.setdefault(row["query_id"], []).append(row)
    dataset = CachedQueryDataset(root, split)
    selected_rows, targets = [], []
    for i in range(min(len(dataset), max_queries) if max_queries else len(dataset)):
        row = dataset[i]
        ann = annotations.get(row["query_id"], [])
        if len(ann) != 1 or explicit_core_modify_target(ann[0]) is None:
            raise ValueError("本轮诊断只接受显式三类袖长单目标 Modify 查询")
        targets.append(CORE.index(explicit_core_modify_target(ann[0])))
        selected_rows.append(row)
    batch = collate_cached_queries(selected_rows)
    # 映射来自 Top-K 缓存；不根据候选标签筛选或修改候选。
    mapping_by_query = {}
    for path in sorted(cache_directory(root, "mapping").glob("part-*.pt")):
        mapping = torch.load(path, map_location="cpu", weights_only=False)
        for i, qid in enumerate(mapping["query_ids"]):
            mapping_by_query[str(qid)] = (str(mapping["reference_item_ids"][i]), [str(x) for x in mapping["candidate_item_ids"][i]])
    gallery, masks, row_mapping = load_gallery(root)
    item_index = {item: i for i, item in enumerate(row_mapping["item_ID"])}
    refs = torch.tensor([item_index[mapping_by_query[qid][0]] for qid in batch["query_ids"]])
    candidates = torch.tensor([[item_index[item] for item in mapping_by_query[qid][1]] for qid in batch["query_ids"]])
    for qid in batch["query_ids"]:
        ann = annotations[qid][0]
        if ann["reference_item_ID"] != mapping_by_query[qid][0] or ann["split"] != split:
            raise ValueError(f"查询参考图或划分与缓存不一致：{qid}")
    for experiment in ("A", "B"):
        if not bool(masks[experiment][core].all()):
            raise ValueError(f"{experiment} 未训练全部三类核心袖长，无法进行该对照")
    original, supervision = batch["inputs"]["original_scores"], batch["supervision"]
    selected_experiment = metadata.get("memberb_selected_experiment", "B")
    if not torch.equal(batch["inputs"]["candidate_attributes"], gallery[selected_experiment][candidates]):
        raise ValueError("候选属性分数与 selected classifier 的 gallery 不一致；检查词表/类别/候选索引")
    if not torch.equal(batch["inputs"]["reference_attributes"], gallery[selected_experiment][refs]):
        raise ValueError("参考图属性分数与 gallery 不一致")
    if not torch.isfinite(original).all():
        raise ValueError("原始分数含 NaN/Inf")
    valid = batch["inputs"]["candidate_valid_mask"]
    target_indices = torch.tensor([core[i] for i in targets])
    methods = {"Baseline": [(0., original.clone())]}
    for name, experiment, aware in (("Oracle-Text Rule-A", "A", False), ("Oracle-Text Rule-B", "B", False),
                                     ("Oracle-Text Reference-aware Rule-B", "B", True)):
        methods[name] = [(float(alpha), rule_scores(original, gallery[experiment][refs], gallery[experiment][candidates],
                                                   target_indices, alpha, reference_aware=aware, core_indices=core)) for alpha in alphas]
    result = {"split": split, "selection_allowed": split == "validation", "test_previously_viewed_in_v0": True,
              "oracle_text_notice": "Oracle methods use known query targets; candidate ground truth is used only for evaluation.",
              "attribute_index_audit": {name: core[i] for i, name in enumerate(CORE)},
              "model_status": "checkpoint unavailable; no parser/learned predictions fabricated",
              "classifier_status": "conditional labels not provided", "query_count": len(selected_rows)}
    if checkpoint:
        effective_config = {"enabled_heads": metadata["enabled_heads"], **(model_config or {})}
        model = AttributeTransitionReranker(schema, **effective_config).to(device)
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        if model.enabled_head_mask.cpu().tolist() != [name in metadata["enabled_heads"] for name in schema.dimensions]:
            raise ValueError("checkpoint enabled_heads 与缓存不一致")
        if model.trained_class_mask.cpu().tolist() != metadata["trained_class_mask"]:
            raise ValueError("checkpoint trained_class_mask 与缓存不一致")
        model.eval()
        inputs_device = {key: value.to(device) for key, value in batch["inputs"].items()}
        sup_device = {key: value.to(device) for key, value in supervision.items()}
        with torch.no_grad():
            outputs = model(**inputs_device)
        result["model_status"] = str(checkpoint)
        result["parser"] = parser_diagnostics(outputs["value_probs"], outputs["operation_probs"], targets, schema,
                                              model.target_threshold, outputs["effective_attribute_mask"])
        # 同一 checkpoint 在不同 alpha 下只缩放残差，不重训。
        methods["Learned Reranker"] = [(float(a), original.clone() if float(a) == 0 else original + float(a) * outputs["delta_scores"].cpu()) for a in alphas]
        # V3 自动解析固定规则：只选择一个核心目标，且必须满足操作/目标置信门槛。
        probs = outputs["value_probs"][:, core].cpu()
        chosen = probs.argmax(1)
        predicted_indices = torch.tensor(core)[chosen]
        op = outputs["operation_probs"][:, schema.dimensions.index("sleeve_length")].cpu()
        active = (op.argmax(1) == 0) & (op.max(1).values >= model.operation_threshold) & (probs.max(1).values >= model.target_threshold)
        methods["Parsed-Text Fixed Rule-B (V3)"] = []
        for a in alphas:
            scored = rule_scores(original, gallery["B"][refs], gallery["B"][candidates], predicted_indices, a)
            methods["Parsed-Text Fixed Rule-B (V3)"].append((float(a), torch.where(active[:, None], scored, original)))
        # 小批诊断，不在全部查询上创建高内存梯度图。
        limit = min(8, len(selected_rows))
        loss_config = payload.get("config", {})
        result["gradient_gate_diagnostics"] = gradient_gate_diagnostics(model,
            {k: v[:limit] for k, v in inputs_device.items()}, {k: v[:limit] for k, v in sup_device.items()},
            alpha=float((model_config or {}).get("alpha", .2)),
            lambda_text=float(loss_config.get("lambda_text", 1.)),
            lambda_attr=float(loss_config.get("lambda_attr", 1.)),
            rank_margin=float(loss_config.get("rank_margin", .2)))
    if contrast_path:
        feature_rows = dict(zip(row_mapping["item_ID"], map(int, row_mapping["feature_row"])))
        states, _ = load_conditional_contrast_states(contrast_path, schema, row_mapping["item_ID"],
                          row_mapping["split_by_item_id"], feature_rows=feature_rows)
        indices = [i for i, item in enumerate(row_mapping["item_ID"]) if row_mapping["split_by_item_id"][item] == split and item in states]
        truth = {i: next(j for j, name in enumerate(CORE) if states[row_mapping["item_ID"][i]][name]) for i in indices}
        pool = sorted(set(candidates[valid].flatten().tolist()).intersection(indices))
        result["classifier_status"] = "trusted conditional labels within selected official split; three-class scope only"
        result["classifiers"] = {}
        for experiment in ("A", "B"):
            result["classifiers"][experiment] = {"full_split_conditional": classifier_diagnostics(gallery[experiment][indices][:, core], [truth[i] for i in indices]),
                "full_split_total_count": sum(value == split for value in row_mapping["split_by_item_id"].values()),
                "full_split_labelled_count": len(indices),
                "topk_pool_unique_conditional": classifier_diagnostics(gallery[experiment][pool][:, core], [truth[i] for i in pool]) if pool else None,
                "pool_unique_labelled_count": len(pool), "pool_unique_total_count": len(set(candidates[valid].flatten().tolist()))}
    result["methods"], result["validation_selected"] = {}, {}
    target_tensor = torch.tensor(targets)
    for method, scores_by_alpha in methods.items():
        records = []
        for alpha, scores in scores_by_alpha:
            if alpha == 0 and not torch.equal(scores, original):
                raise AssertionError("alpha=0 未严格恢复原始分数")
            record = {"alpha": alpha, **ranking_report(scores, original, supervision, valid),
                      "residual": distribution((scores - original)[valid]), "by_target": {}}
            for i, target in enumerate(CORE):
                selected = target_tensor == i
                if selected.any():
                    record["by_target"][target] = ranking_report(scores[selected], original[selected],
                        {key: value[selected] for key, value in supervision.items()}, valid[selected])
            records.append(record)
        result["methods"][method] = records
        if split == "validation":
            eligible = [record for record in records if record["micro_pairwise_accuracy"] is not None]
            if eligible:
                best = max(eligible, key=lambda record: (record["micro_pairwise_accuracy"], -record["alpha"]))
                result["validation_selected"][method] = {"alpha": best["alpha"], "metric": "micro_pairwise_accuracy", "value": best["micro_pairwise_accuracy"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnosis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--model-config", help="JSON 中的 reranker 参数；checkpoint 结构必须一致")
    parser.add_argument("--contrast")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    args = parser.parse_args()
    cfg = json.loads(Path(args.model_config).read_text(encoding="utf-8")) if args.model_config else {}
    allowed = {"text_dim", "hidden_dim", "alpha", "dropout", "enabled_heads", "operation_threshold", "target_threshold", "soft_gate_temperature"}
    model_config = {key: value for key, value in cfg.get("reranker", {}).items() if key in allowed}
    if "enabled_heads" not in model_config:
        model_config["enabled_heads"] = json.loads((Path(args.cache) / "metadata.json").read_text(encoding="utf-8"))["enabled_heads"]
    result = diagnose_cache(args.cache, args.queries, args.output, checkpoint=args.checkpoint,
                           model_config=model_config, contrast_path=args.contrast, device=args.device,
                           split=args.split, evaluate_test=args.evaluate_test, max_queries=args.max_queries, alphas=args.alphas)
    print(json.dumps({"output": args.output, "model_status": result["model_status"], "validation_selected": result["validation_selected"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
