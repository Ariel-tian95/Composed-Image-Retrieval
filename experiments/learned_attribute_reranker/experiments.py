"""生成 V0/V1/V2/V3 独立配置；只有 --run 才训练，默认不评价 test。"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
from .data_interface import TEXT_SUPERVISION_VERSION
from .training import train_from_config


def make_experiment_configs(base, old_cache, corrected_cache, output_root, *, selection_metric="val_loss"):
    if base.get("experiment", {}).get("variant") in {"V1", "V2", "V3"}:
        raise ValueError("消融基准必须来自原始配置，不把某个 V1/V2/V3 配置再当作 V0 基础")
    metadata = json.loads((Path(corrected_cache) / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("text_supervision_version") != TEXT_SUPERVISION_VERSION:
        raise ValueError("V1/V2/V3 必须使用已修正且有版本记录的文本监督缓存")
    if old_cache is not None and Path(old_cache).resolve() == Path(corrected_cache).resolve():
        raise ValueError("V0 与修正缓存必须隔离")
    configs = {}
    for name in ("V0", "V1", "V2", "V3"):
        cfg = copy.deepcopy(base)
        cfg["training_cache_dir"] = (str(old_cache) if old_cache is not None else None) if name == "V0" else str(corrected_cache)
        cfg["training_output_dir"] = str(Path(output_root) / f"{name}_{selection_metric}")
        training = cfg.setdefault("training", {})
        training.update({"evaluate_test": False, "selection_metric": selection_metric, "text_only": False})
        # V1 只变更文本监督。其他参数均继承 base；V2 仅在 V1 上关闭 attr。
        if name == "V2":
            training["lambda_attr"] = 0.
        if name == "V3":
            training.update({"text_only": True, "lambda_attr": 0., "selection_metric": "val_text_loss"})
        cfg["experiment"] = {"variant": name, "v0_preserved_as_record": name == "V0",
                             "history_only": name == "V0", "cache_available": old_cache is not None if name == "V0" else True,
                             "inference": "parsed_text_fixed_rule_B" if name == "V3" else "learned_reranker"}
        configs[name] = cfg
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--old-cache", help="仅有真实 v1 时指定；v2-only/新构建流程留空，V0 仍为历史记录")
    parser.add_argument("--corrected-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--selection-metric", default="val_loss", choices=("val_loss", "pairwise_accuracy", "macro_pairwise_accuracy"))
    parser.add_argument("--run", nargs="*", choices=("V1", "V2", "V3"), help="显式启用指定训练；V0 历史失败记录不重跑")
    args = parser.parse_args()
    configs = make_experiment_configs(json.loads(Path(args.config).read_text(encoding="utf-8")), args.old_cache,
                                      args.corrected_cache, args.output, selection_metric=args.selection_metric)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name, cfg in configs.items():
        path = out / f"{name}_{args.selection_metric}.json"
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in args.run or []:
        result = train_from_config(configs[name])
        # V3 的正式排名来自解析器+固定规则，而非未训练的 transition 参数。
        if name == "V3":
            from .diagnosis import diagnose_cache
            keys = {"text_dim", "hidden_dim", "alpha", "dropout", "enabled_heads", "operation_threshold", "target_threshold", "soft_gate_temperature"}
            diagnose_cache(args.corrected_cache, configs[name]["data"]["query_annotations"],
                           Path(configs[name]["training_output_dir"]) / "fixed_rule_validation",
                           checkpoint=result["best_checkpoint"], model_config={k: v for k, v in configs[name].get("reranker", {}).items() if k in keys},
                           contrast_path=configs[name]["data"].get("conditional_contrast_supervision"),
                           device=configs[name]["training"].get("device", "cpu"))
    print("已生成独立配置；未指定 --run 时不训练。V0 保留历史记录。")


if __name__ == "__main__":
    main()
