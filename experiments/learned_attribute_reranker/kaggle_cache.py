"""Kaggle 训练缓存入口；只生成缓存，不启动训练、调参或 FashionIQ 评价。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from PIL import Image

from .data_interface import (
    ResumableCache,
    build_constraint_supervision,
    build_model_input_shard,
    load_attribute_labels,
    load_imaterialist_bundle,
    load_reference_token_array,
    read_csv_rows,
    resolve_config_path,
    sha256_file,
)
from .frozen_runtime import FrozenContextI2W, FrozenMemberB12Heads, load_external_models
from .schema import AttributeSchema


def _schema_digest(schema: AttributeSchema) -> str:
    value = {
        "dimensions": schema.dimensions,
        "attribute_ids": schema.attribute_ids,
        "values": schema.values,
        "head_indices": schema.head_indices,
        "vocabulary_version": schema.vocabulary_version,
    }
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _source_hashes(root: Path, relative_paths: tuple[str, ...]) -> dict[str, str]:
    result = {}
    for relative in relative_paths:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"版本源码文件不存在：{path}")
        result[relative] = sha256_file(path)
    return result


def _load_schema_from_memberb(config: Mapping[str, Any]) -> AttributeSchema:
    memberb_root = resolve_config_path(config["memberb"]["root"])
    vocabulary = memberb_root / "classification head" / "vocabulary" / "image_attribute_vocabulary.json"
    return AttributeSchema.from_files(vocabulary)


def _open_preprocessed(image_path: str, preprocess: Any) -> torch.Tensor:
    with Image.open(image_path) as image:
        return preprocess(image.convert("RGB"))


def _query_groups(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for row in rows:
        query_id = str(row["query_id"])
        if not row.get("reference_item_ID") or not row.get("caption1"):
            raise ValueError(
                f"query_annotations 每行需包含 reference_item_ID 和 caption1，query_id={query_id}"
            )
        if query_id not in groups:
            groups[query_id] = {
                "query_id": query_id,
                "reference_item_ID": row["reference_item_ID"],
                "caption1": row["caption1"],
                "caption2": row.get("caption2") or "",
                "split": row.get("split") or "",
            }
        else:
            group = groups[query_id]
            for key in ("reference_item_ID", "caption1"):
                if group[key] != row[key]:
                    raise ValueError(f"同一 query_id 的 {key} 值不一致：{query_id}")
            if group["caption2"] != (row.get("caption2") or ""):
                raise ValueError(f"同一 query_id 的 caption2 值不一致：{query_id}")
            if group["split"] != (row.get("split") or ""):
                raise ValueError(f"同一 query_id 的 split 值不一致：{query_id}")
    return list(groups.values())


def _image_path(row: Mapping[str, str], config: Mapping[str, Any]) -> str:
    image_column = config["data"].get("image_path_column", "image_path")
    image = Path(row[image_column]).expanduser()
    if not image.is_absolute():
        root = resolve_config_path(config["data"]["image_root"])
        image = root / image
    if not image.is_file():
        raise FileNotFoundError(f"参考图像不存在：{image}")
    return str(image.resolve())


def generate_training_cache(config: Mapping[str, Any]) -> Path:
    """提取冻结特征并分别保存推理输入与真实标签监督。"""
    schema = _load_schema_from_memberb(config)
    # 第一遍只读特征/清单；先完成 Top-K 和 model_inputs，再打开真实标签。
    bundle = load_imaterialist_bundle(config, schema, include_labels=False)
    context, selected_classifier = load_external_models(config)
    experiments = [str(value) for value in config["memberb"].get("experiments", ["A", "B"])]
    if not experiments or any(value not in {"A", "B"} for value in experiments):
        raise ValueError("memberb.experiments 只能包含 A/B")
    classifiers = {selected_classifier.adapter.experiment: selected_classifier}
    for experiment in experiments:
        if experiment not in classifiers:
            classifiers[experiment] = FrozenMemberB12Heads.load(
                config["memberb"]["root"], experiment, device=str(config.get("device", "cpu"))
            )
    selected_experiment = str(config["memberb"]["experiment"])
    if selected_experiment not in classifiers:
        raise ValueError("selected memberb.experiment 必须包含在 memberb.experiments 中")
    selected = classifiers[selected_experiment]
    if bundle.features.shape[1] != context.model.embed_dim or bundle.features.shape[1] != 768:
        raise ValueError("图库特征必须是与官方 Context-I2W/ViT-L/14 一致的 768 维特征")

    data_cfg = config["data"]
    cache_root = resolve_config_path(config["cache_dir"])
    context_checkpoint = resolve_config_path(config["context_i2w"]["checkpoint_path"])
    labels_path = resolve_config_path(data_cfg["labels"])
    manifest_path = resolve_config_path(data_cfg["row_manifest"])
    split_path = resolve_config_path(data_cfg["original_split"])
    queries_path = resolve_config_path(data_cfg["query_annotations"])
    query_rows = read_csv_rows(queries_path)
    query_groups = _query_groups(query_rows)
    if not query_groups:
        raise ValueError("query_annotations 为空；不生成空训练缓存")
    metadata = {
        "experiment_code_sha256": {
            "reranker_model.py": sha256_file(Path(__file__).parent / "model.py"),
            "losses.py": sha256_file(Path(__file__).parent / "losses.py"),
            "memberb_adapter.py": sha256_file(Path(__file__).parent / "memberb_adapter.py"),
            "data_interface.py": sha256_file(Path(__file__).parent / "data_interface.py"),
            "frozen_runtime.py": sha256_file(Path(__file__).parent / "frozen_runtime.py"),
        },
        "schema_sha256": _schema_digest(schema),
        "attribute_ids": list(schema.attribute_ids),
        "dimensions": list(schema.dimensions),
        "head_indices": [list(value) for value in schema.head_indices],
        "feature_encoder": str(data_cfg["feature_encoder"]),
        "context_model": config["context_i2w"].get("model_name", "ViT-L/14"),
        "context_source_sha256": _source_hashes(
            resolve_config_path(config["context_i2w"]["root"]),
            (
                "src/eval_retrieval.py",
                "src/eval_utils.py",
                "model/model.py",
                "model/clip.py",
                "third_party/open_clip/clip.py",
            ),
        ),
        "context_clip_weights_sha256": (
            sha256_file(resolve_config_path(config["context_i2w"]["clip_model_path"]))
            if config["context_i2w"].get("clip_model_path")
            else None
        ),
        "context_i2w_checkpoint_sha256": sha256_file(context_checkpoint),
        "memberb_experiments": experiments,
        "memberb_selected_experiment": selected_experiment,
        "memberb_source_sha256": _source_hashes(
            resolve_config_path(config["memberb"]["root"]),
            (
                "classification head/inference/inference_12_heads.py",
                "classification head/inference/model_12_heads.py",
                "classification head/vocabulary/image_attribute_vocabulary.json",
            ),
        ),
        "memberb_checkpoint_sha256": {
            experiment: sha256_file(
                resolve_config_path(config["memberb"]["root"])
                / "classification head"
                / "checkpoints"
                / f"attribute_heads_{experiment}.pt"
            )
            for experiment in experiments
        },
        "feature_sha256": sha256_file(resolve_config_path(data_cfg["features"])),
        "reference_token_sha256": (
            sha256_file(resolve_config_path(data_cfg["reference_token_features"]))
            if data_cfg.get("reference_token_features")
            else None
        ),
        "manifest_sha256": sha256_file(manifest_path),
        "labels_sha256": sha256_file(labels_path),
        "original_split_sha256": sha256_file(split_path),
        "query_annotations_sha256": sha256_file(queries_path),
        "excluded_shards": list(data_cfg.get("excluded_shard_ids", ["00012"])),
        "excluded_item_count": len(bundle.excluded_item_ids),
        "effective_rows": len(bundle.item_ids),
        "top_k": int(config.get("top_k", 100)),
        "gallery_batch_size": int(config.get("gallery_batch_size", 256)),
        "query_batch_size": int(config.get("query_batch_size", 32)),
        "enabled_heads": list(config.get("reranker", {}).get("enabled_heads", [])),
        "composition_template": "official FashionIQ replacement token; single or two caption path",
        "original_split_loaded": True,
    }
    cache = ResumableCache(cache_root, metadata, reuse=bool(config.get("reuse_cache", True)))
    split_copy = cache_root / f"source_original_split{split_path.suffix}"
    if not split_copy.exists():
        temporary_split = split_copy.with_suffix(".json.tmp")
        temporary_split.write_bytes(split_path.read_bytes())
        temporary_split.replace(split_copy)
    gallery_features = torch.nn.functional.normalize(bundle.features.float(), dim=-1)
    gallery_scores: dict[str, torch.Tensor] = {}
    trained_masks: dict[str, torch.Tensor] = {}
    gallery_batch = int(config.get("gallery_batch_size", 256))
    if gallery_batch < 1:
        raise ValueError("gallery_batch_size 必须大于 0")
    for start in range(0, len(bundle.item_ids), gallery_batch):
        shard_index = start // gallery_batch
        stop = min(start + gallery_batch, len(bundle.item_ids))
        if cache.is_complete("gallery", shard_index):
            shard = torch.load(cache.shard_path("gallery", shard_index), map_location="cpu", weights_only=False)
        else:
            scores = {}
            masks = {}
            for experiment in experiments:
                prediction = classifiers[experiment].predict(bundle.features[start:stop])
                scores[experiment] = prediction["scores"].cpu()
                masks[experiment] = prediction["trained_class_mask"].cpu()
            shard = {
                "cache_row": torch.arange(start, stop),
                "idx": tuple(row["idx"] for row in bundle.row_manifest[start:stop]),
                "item_ID": tuple(bundle.item_ids[start:stop]),
                "original_feature_row": torch.tensor(
                    [int(row["feature_row"]) for row in bundle.row_manifest[start:stop]]
                ),
                "features": gallery_features[start:stop].cpu(),
                "attribute_scores": scores,
                "trained_class_mask": masks,
            }
            cache.save("gallery", shard_index, shard)
        for experiment in experiments:
            gallery_scores.setdefault(experiment, []).append(shard["attribute_scores"][experiment])
            trained_masks[experiment] = shard["trained_class_mask"][experiment]
        context.assert_frozen_eval()
        for classifier in classifiers.values():
            classifier.assert_frozen()
    gallery_scores = {key: torch.cat(parts) for key, parts in gallery_scores.items()}
    gallery_ids = bundle.item_ids
    gallery_index = {item_id: index for index, item_id in enumerate(gallery_ids)}
    row_by_id = {row["item_ID"]: row for row in bundle.row_manifest}
    token_array = None
    if data_cfg.get("reference_token_features"):
        token_array = load_reference_token_array(
            data_cfg["reference_token_features"], data_cfg.get("reference_token_key", "image_tokens")
        )
        if token_array.shape[0] <= max(int(row["feature_row"]) for row in bundle.row_manifest):
            raise ValueError("VTE token feature_row 超出 token 缓存范围")
        if token_array.shape[-1] != int(context.model.vision_width):
            raise ValueError("VTE token 宽度与加载的 Context-I2W vision_width 不匹配")
    gallery_batch_size = int(config.get("query_batch_size", 32))
    top_k = int(config.get("top_k", 100))
    if gallery_batch_size < 1 or top_k < 1:
        raise ValueError("query_batch_size 和 top_k 必须大于 0")
    for start in range(0, len(query_groups), gallery_batch_size):
        shard_index = start // gallery_batch_size
        if cache.is_complete("model_inputs", shard_index) and cache.is_complete("mapping", shard_index):
            continue
        groups = query_groups[start : start + gallery_batch_size]
        for group in groups:
            if group["reference_item_ID"] not in row_by_id:
                raise ValueError(f"query 參考 item_ID 不在排除後图库中：{group['reference_item_ID']}")
        if token_array is None:
            images = torch.stack(
                [
                    _open_preprocessed(
                        _image_path(row_by_id[group["reference_item_ID"]], config),
                        context.preprocess,
                    )
                    for group in groups
                ]
            )
            reference_image_tokens = None
        else:
            images = None
            token_rows = [
                int(row_by_id[group["reference_item_ID"]]["feature_row"])
                for group in groups
            ]
            reference_image_tokens = torch.from_numpy(
                np.asarray(token_array[token_rows], dtype=np.float32)
            )
        encoded = context.compose_queries(
            images,
            [group["caption1"] for group in groups],
            [group["caption2"] for group in groups],
            reference_image_tokens=reference_image_tokens,
        )
        top_scores, top_indices = context.topk(
            encoded["composed_features"].cpu(), gallery_features, top_k
        )
        reference_indices = torch.tensor(
            [gallery_index[group["reference_item_ID"]] for group in groups], dtype=torch.long
        )
        input_payload, mapping = build_model_input_shard(
            [group["query_id"] for group in groups],
            encoded["text_features"].cpu(),
            gallery_scores[selected_experiment][reference_indices],
            top_indices,
            top_scores,
            gallery_scores[selected_experiment],
            trained_masks[selected_experiment],
            gallery_ids,
        )
        mapping["reference_item_ids"] = tuple(group["reference_item_ID"] for group in groups)
        mapping["query_split"] = tuple(group["split"] for group in groups)
        cache.save("model_inputs", shard_index, input_payload)
        cache.save("mapping", shard_index, mapping)
        context.assert_frozen_eval()
        for classifier in classifiers.values():
            classifier.assert_frozen()

    # 标签在 model_inputs 和 Top-K 均落盘后才被加载，只进入独立监督缓存。
    labels, label_known_mask, label_source_rows = load_attribute_labels(
        labels_path, schema, gallery_ids
    )
    labels_by_id = {item_id: labels[i] for i, item_id in enumerate(gallery_ids)}
    known_by_id = {item_id: label_known_mask[i] for i, item_id in enumerate(gallery_ids)}
    for start in range(0, len(query_groups), gallery_batch_size):
        shard_index = start // gallery_batch_size
        if cache.is_complete("supervision", shard_index):
            continue
        groups = query_groups[start : start + gallery_batch_size]
        mapping = torch.load(
            cache.shard_path("mapping", shard_index), map_location="cpu", weights_only=False
        )
        supervision = build_constraint_supervision(
            query_rows,
            [group["query_id"] for group in groups],
            mapping["candidate_item_ids"],
            labels_by_id,
            known_by_id,
            schema,
        )
        cache.save("supervision", shard_index, supervision)
    row_mapping = {
        "cache_row": list(range(len(bundle.item_ids))),
        "idx": [row["idx"] for row in bundle.row_manifest],
        "item_ID": list(bundle.item_ids),
        "feature_row": [row["feature_row"] for row in bundle.row_manifest],
        "label_row": [label_source_rows.get(row["item_ID"], "") for row in bundle.row_manifest],
        "source_split": [row.get(data_cfg.get("split_column", "split"), "") for row in bundle.row_manifest],
        "excluded_rows": [
            {**row, "label_row": label_source_rows.get(row["item_ID"], "")}
            for row in bundle.excluded_row_manifest
        ],
    }
    mapping_path = cache_root / "row_mapping.json"
    temporary = mapping_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(row_mapping, ensure_ascii=False), encoding="utf-8")
    temporary.replace(mapping_path)
    context.assert_frozen_eval()
    for classifier in classifiers.values():
        classifier.assert_frozen()
    return cache_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="外部 JSON 配置路径")
    args = parser.parse_args()
    config_path = resolve_config_path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    result = generate_training_cache(config)
    print(f"缓存已生成/复用：{result}")


if __name__ == "__main__":
    main()
