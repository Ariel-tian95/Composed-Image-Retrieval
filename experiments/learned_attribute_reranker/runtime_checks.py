"""Kaggle 最小依赖、数据路径、冻结模型和一条真实查询的运行检查。"""
from __future__ import annotations
import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SUPPLEMENTAL = {"einops_exts": "einops-exts", "einops": "einops", "ftfy": "ftfy", "regex": "regex",
                "braceexpand": "braceexpand", "wandb": "wandb", "tensorboard": "tensorboard", "pyarrow": "pyarrow",
                "pandas": "pandas", "datasets": "datasets", "requests": "requests", "tqdm": "tqdm", "PIL": "Pillow"}


def check_dependencies(*, install_missing=False, profile="frozen"):
    import torch
    import numpy
    if profile not in {"frozen", "cache"}:raise ValueError("profile 必须是 frozen 或 cache")
    if profile == "frozen":
        import torchvision
    supplemental = SUPPLEMENTAL if profile == "frozen" else {}
    protected = {}
    for name in ("torch", "torchvision", "torchaudio"):
        try:
            protected[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    before_cuda = torch.version.cuda
    missing = [package for module, package in supplemental.items() if importlib.util.find_spec(module) is None]
    if missing and install_missing:
        with tempfile.TemporaryDirectory() as directory:
            constraints = Path(directory) / "preserve_torch.txt"
            constraints.write_text("\n".join(f"{name}=={version}" for name, version in protected.items()), encoding="utf-8")
            subprocess.run([sys.executable, "-m", "pip", "install", "--constraint", str(constraints), *missing], check=True)
        importlib.invalidate_caches()
    remaining = [package for module, package in supplemental.items() if importlib.util.find_spec(module) is None]
    for name, version in protected.items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError(f"依赖安装意外改变 {name}")
    if torch.version.cuda != before_cuda:
        raise RuntimeError("CUDA 环境意外变化")
    result = {"profile": profile, "python": sys.version, "protected_packages": protected, "cuda": before_cuda,
              "gpu_available": torch.cuda.is_available(), "missing": remaining,
              "install_command_packages": missing}
    if remaining:
        raise ModuleNotFoundError(f"缺少最小依赖：{remaining}；显式传入 install_missing=True 或 --install-missing。禁止安装旧 requirements.txt。")
    # find_spec 不足以发现 Python 3.13 二进制/依赖兼容性问题；实际导入一次。
    for module in supplemental:
        importlib.import_module(module)
    return result


def preflight(config):
    from .data_interface import (load_imaterialist_bundle, read_csv_rows, resolve_config_path,
                                 sha256_file, CONDITIONAL_SLEEVE_ATTRIBUTE_IDS)
    from .kaggle_cache import _load_schema_from_memberb, _query_groups, _image_path
    from .frozen_runtime import resolve_memberb_package_paths
    schema = _load_schema_from_memberb(config)
    bundle = load_imaterialist_bundle(config, schema, include_labels=False)
    data = config["data"]
    prepared_metadata = resolve_config_path(data["row_manifest"]).parent / "bundle_metadata.json"
    if prepared_metadata.is_file():
        expected = json.loads(prepared_metadata.read_text(encoding="utf-8")).get("features_sha256")
        if expected and sha256_file(resolve_config_path(data["features"])) != expected:
            raise ValueError("选定特征与 prepared 行映射的源特征 SHA 不一致")
    for key in ("labels", "query_annotations", "conditional_contrast_supervision"):
        if data.get(key) and not resolve_config_path(data[key]).is_file():
            raise FileNotFoundError(f"缺少 {key}: {data[key]}")
    context = config["context_i2w"]
    for path in (resolve_config_path(context["checkpoint_path"]), resolve_config_path(context["root"]) / "src/eval_retrieval.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    from .memberb_adapter import MemberBAttributeAdapter
    classifier_resources = {}
    for experiment in ("A", "B"):
        paths = resolve_memberb_package_paths(config["memberb"]["root"], experiment,
                     vocabulary_path=config["memberb"].get("vocabulary_path"), inference_file=config["memberb"].get("inference_file"),
                     checkpoint_path=config["memberb"].get("checkpoint_paths", {}).get(experiment))
        for path in (*paths, paths[0].with_name("model_12_heads.py")):
            if not path.is_file():
                raise FileNotFoundError(path)
        adapter = MemberBAttributeAdapter.from_files(paths[1], paths[2], experiment)
        if adapter.schema.attribute_ids != schema.attribute_ids or adapter.schema.head_indices != schema.head_indices:
            raise ValueError(f"{experiment} 词表/检查点全局顺序不一致")
        core = [schema.attribute_ids.index(item) for item in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS]
        if not adapter.trained_class_mask[core].all():
            raise ValueError(f"{experiment} 未训练全部核心袖长")
        classifier_resources[experiment] = {"checkpoint": str(paths[2]), "sha256": sha256_file(paths[2]),
                                           "trained_count": int(adapter.trained_class_mask.sum())}
    groups = _query_groups(read_csv_rows(data["query_annotations"]), bundle.split_by_item_id)
    by_id = {row["item_ID"]: row for row in bundle.row_manifest}
    if not data.get("reference_token_features"):
        for group in groups:
            _image_path(by_id[group["reference_item_ID"]], config)
    elif not resolve_config_path(data["reference_token_features"]).is_file():
        raise FileNotFoundError(data["reference_token_features"])
    if not groups:
        raise ValueError("没有查询")
    return {"classifiers": classifier_resources,
            "gallery_rows": len(bundle.item_ids), "feature_dim": bundle.features.shape[1], "query_count": len(groups),
            "reference_count": len({g["reference_item_ID"] for g in groups})}


def smoke_real_inference(config, *, samples=3, min_cosine=.98):
    """只对少数参考图重编码并比较历史特征，不生成完整图库缓存。"""
    import torch
    from PIL import Image
    from .data_interface import load_imaterialist_bundle, read_csv_rows
    from .kaggle_cache import _load_schema_from_memberb, _query_groups, _image_path
    from .frozen_runtime import load_external_models
    report = preflight(config)
    schema = _load_schema_from_memberb(config)
    bundle = load_imaterialist_bundle(config, schema, include_labels=False)
    groups = _query_groups(read_csv_rows(config["data"]["query_annotations"]), bundle.split_by_item_id)
    groups = [g for g in groups if g["split"] in {"train", "validation"}][:samples]
    if not groups:
        raise ValueError("冒烟检查需要至少一条 train/validation 查询")
    indices = {item: i for i, item in enumerate(bundle.item_ids)}
    by_id = {row["item_ID"]: row for row in bundle.row_manifest}
    context, classifier = load_external_models(config)  # 显式 root -> context_root 映射
    images = []
    for group in groups:
        with Image.open(_image_path(by_id[group["reference_item_ID"]], config)) as image:
            images.append(context.preprocess(image.convert("RGB")))
    images = torch.stack(images)
    encoded = context.encode_gallery(images).cpu()
    historical = bundle.features[[indices[g["reference_item_ID"]] for g in groups]]
    cosine = torch.nn.functional.cosine_similarity(encoded, historical)
    composed = context.compose_queries(images[:1], [groups[0]["caption1"]], [groups[0]["caption2"]])
    prediction = classifier.predict(historical[:1])
    for name, tensor in {"encoded": encoded, **composed, "attributes": prediction["scores"]}.items():
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"{name} 存在 NaN/Inf")
    if encoded.shape[1] != 768 or composed["composed_features"].shape != (1, 768):
        raise ValueError("官方模型特征维度不匹配")
    context.assert_frozen_eval()
    classifier.assert_frozen()
    report.update({"reencode_cosines": cosine.tolist(), "min_required_cosine": min_cosine,
                   "encoding_consistent": bool((cosine >= min_cosine).all()), "composed_query_shape": list(composed["composed_features"].shape),
                   "frozen": True, "sample_item_ids": [g["reference_item_ID"] for g in groups]})
    if not report["encoding_consistent"]:
        raise ValueError(f"原图编码与历史特征抽样不一致：{report}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-missing", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--real-smoke", action="store_true")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = {"dependencies": check_dependencies(install_missing=args.install_missing)}
    if args.config:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        result["data"] = preflight(config)
        if args.real_smoke:
            result["real_smoke"] = smoke_real_inference(config, samples=args.samples)
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
