"""冻结输入缓存上的可复现重排序训练、验证和检查点管理。"""

from __future__ import annotations

import json
import random
import time
from collections import OrderedDict, defaultdict
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data_interface import cache_directory, verify_shared_groups, resolve_config_path
from .frozen_runtime import resolve_memberb_package_paths
from .losses import compute_reranker_losses
from .memberb_adapter import MemberBAttributeAdapter
from .model import AttributeTransitionReranker
from .schema import AttributeSchema


MODEL_INPUT_KEYS = (
    "text_features",
    "reference_attributes",
    "candidate_attributes",
    "original_scores",
    "attribute_valid_mask",
    "candidate_valid_mask",
)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """固定 Python/NumPy/PyTorch 随机源。"""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = bool(deterministic)
        torch.backends.cudnn.benchmark = not bool(deterministic)


def _split_map_from_row_mapping(payload: Mapping[str, Any]) -> dict[str, str]:
    if isinstance(payload.get("split_by_item_id"), Mapping):
        return {str(key): str(value) for key, value in payload["split_by_item_id"].items()}
    ids = [str(value) for value in payload.get("item_ID", [])]
    splits = [str(value) for value in payload.get("source_split", [])]
    if len(ids) != len(splits):
        raise ValueError("row_mapping.json 缺少与 item_ID 对齐的正式划分")
    return dict(zip(ids, splits))


class CachedQueryDataset(Dataset):
    """惰性读取缓存分片，并拒绝查询或 Top-K 候选跨正式集合。"""

    def __init__(self, cache_root: str | Path, split: str):
        if split not in {"train", "validation", "test"}:
            raise ValueError("split 只能是 train/validation/test")
        self.root = Path(cache_root)
        verify_shared_groups(self.root)
        metadata_path = self.root / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"缓存缺少版本/划分 metadata.json：{metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("cache_format_version", 1) not in (1, 2):
            raise ValueError("不支持的缓存版本；请使用匹配代码或显式迁移")
        if metadata.get("cache_format_version", 1) == 2 and metadata.get("text_supervision_version") != "core_sleeve_single_modify_v2":
            raise ValueError("v2 缓存缺少受支持的文本监督版本")
        if metadata.get("original_split_loaded") is not True:
            raise ValueError("训练缓存没有经过正式数据划分约束")
        if int(metadata.get("cross_split_duplicate_feature_count", -1)) != 0:
            raise ValueError("训练缓存未通过跨集合完全重复特征检查")
        mapping_path = self.root / "row_mapping.json"
        if not mapping_path.is_file():
            raise FileNotFoundError(f"缓存缺少正式 row_mapping.json：{mapping_path}")
        row_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        self.split_by_item_id = _split_map_from_row_mapping(row_mapping)
        ids = [str(value) for value in row_mapping.get("item_ID", [])]
        idx = [str(value) for value in row_mapping.get("idx", [])]
        feature_rows = [str(value) for value in row_mapping.get("feature_row", [])]
        cache_rows = [int(value) for value in row_mapping.get("cache_row", [])]
        if not ids or not (len(ids) == len(idx) == len(feature_rows) == len(cache_rows)):
            raise ValueError("row_mapping 的 item_ID/idx/feature_row/cache_row 长度不一致")
        if len(set(ids)) != len(ids) or len(set(idx)) != len(idx) or len(set(feature_rows)) != len(feature_rows):
            raise ValueError("row_mapping 中 item_ID、idx 和 feature_row 必须唯一")
        if set(ids) != set(self.split_by_item_id):
            raise ValueError("row_mapping 的正式划分必须逐一覆盖 item_ID，且不能包含未知项")
        if cache_rows != list(range(len(cache_rows))):
            raise ValueError("row_mapping cache_row 必须连续并与缓存顺序一致")
        self.item_ids = ids
        self.split = split

        model_parts = sorted(cache_directory(self.root, "model_inputs").glob("part-*.pt"))
        if not model_parts:
            raise FileNotFoundError(f"缓存没有 model_inputs 分片：{self.root}")
        entries: list[tuple[Path, int]] = []
        self.query_ids: list[str] = []
        seen_query_ids: set[str] = set()
        for input_path in model_parts:
            shard_index = int(input_path.stem.split("-")[-1])
            mapping_file = cache_directory(self.root, "mapping") / input_path.name
            supervision_file = self.root / "supervision" / input_path.name
            if not mapping_file.is_file() or not supervision_file.is_file():
                raise FileNotFoundError(f"缓存分片缺少 mapping/supervision：{input_path.name}")
            inputs = torch.load(input_path, map_location="cpu", weights_only=False)
            mapping = torch.load(mapping_file, map_location="cpu", weights_only=False)
            if any(key not in inputs for key in MODEL_INPUT_KEYS):
                raise ValueError(f"model_inputs/{input_path.name} 缺少必要推理输入")
            query_ids = [str(value) for value in mapping.get("query_ids", ())]
            query_splits = [str(value) for value in mapping.get("query_split", ())]
            references = [str(value) for value in mapping.get("reference_item_ids", ())]
            candidate_ids = mapping.get("candidate_item_ids", ())
            batch = len(query_ids)
            if not batch or len(query_splits) != batch or len(references) != batch or len(candidate_ids) != batch:
                raise ValueError(f"mapping/{input_path.name} 查询元数据长度不匹配")
            if inputs["text_features"].shape[0] != batch:
                raise ValueError(f"model_inputs/{input_path.name} batch 维度不匹配")
            input_query_ids = [str(value) for value in inputs.get("query_ids", ())]
            if input_query_ids != query_ids:
                raise ValueError(f"model_inputs/mapping 的 query_id 顺序不一致：{input_path.name}")
            topk_indices = inputs.get("topk_indices")
            if topk_indices is None or topk_indices.shape != inputs["original_scores"].shape:
                raise ValueError(f"model_inputs/{input_path.name} 缺少对齐的 topk_indices")
            if inputs["candidate_attributes"].shape[:2] != inputs["original_scores"].shape:
                raise ValueError(f"model_inputs/{input_path.name} candidate_attributes 与分数维度不一致")
            if split is None or split in query_splits:
                supervision = torch.load(supervision_file, map_location="cpu", weights_only=False)
                if supervision["candidate_satisfied"].shape != inputs["original_scores"].shape:
                    raise ValueError(f"supervision/{input_path.name} 与模型输入候选维度不匹配")
            for row, query_id in enumerate(query_ids):
                if query_id in seen_query_ids:
                    raise ValueError(f"缓存 query_id 重复：{query_id}")
                seen_query_ids.add(query_id)
                query_split = query_splits[row]
                reference_id = references[row]
                if query_split not in {"train", "validation", "test"}:
                    raise ValueError(f"mapping 中存在未知 query split：{query_split}")
                if self.split_by_item_id.get(reference_id) != query_split:
                    raise ValueError(f"查询参考图跨集合：query={query_id}, reference={reference_id}")
                if len(candidate_ids[row]) != inputs["original_scores"].shape[1]:
                    raise ValueError(f"候选 ID 与 Top-K 张量维度不一致：query={query_id}")
                for column, candidate_id in enumerate(candidate_ids[row]):
                    cache_row = int(topk_indices[row, column].item())
                    if cache_row < 0 or cache_row >= len(ids) or ids[cache_row] != str(candidate_id):
                        raise ValueError(
                            f"候选 item_ID 与全局 cache_row 映射不一致：query={query_id}, candidate={candidate_id}"
                        )
                    if self.split_by_item_id.get(str(candidate_id)) != query_split:
                        raise ValueError(
                            f"Top-K 候选跨集合或不在 row_mapping：query={query_id}, candidate={candidate_id}"
                        )
                if query_split != self.split:
                    continue
                entries.append((input_path, row))
                self.query_ids.append(query_id)
        self.entries = entries
        self._loaded_payloads: OrderedDict[
            str, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]
        ] = OrderedDict()
        if not self.entries:
            raise ValueError(f"{split} 划分没有缓存 query；拒绝使用其他集合替代")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path, row = self.entries[index]
        key = str(path)
        if key not in self._loaded_payloads:
            supervision_path = self.root / "supervision" / path.name
            self._loaded_payloads[key] = (
                torch.load(path, map_location="cpu", weights_only=False),
                torch.load(supervision_path, map_location="cpu", weights_only=False),
            )
            if len(self._loaded_payloads) > 8:
                self._loaded_payloads.popitem(last=False)
        else:
            self._loaded_payloads.move_to_end(key)
        inputs, supervision = self._loaded_payloads[key]
        result: dict[str, Any] = {
            "inputs": {key: inputs[key][row] for key in MODEL_INPUT_KEYS},
            "supervision": {key: value[row] for key, value in supervision.items()},
        }
        result["query_id"] = self.query_ids[index]
        result["inputs"]["candidate_valid_mask"] = inputs["candidate_valid_mask"][row]
        return result


def _pad_tensor(value: torch.Tensor, shape: Sequence[int] | int, fill: float | int | bool) -> torch.Tensor:
    shape_tuple = (shape,) if isinstance(shape, int) else tuple(shape)
    output = torch.full(shape_tuple, fill, dtype=value.dtype)
    slices = tuple(slice(0, length) for length in value.shape)
    output[slices] = value
    return output


def collate_cached_queries(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("不能 collate 空 batch")
    max_candidates = max(int(row["inputs"]["original_scores"].shape[0]) for row in rows)
    batch_inputs: dict[str, torch.Tensor] = {}
    candidate_fields = {
        "candidate_attributes": (
            (max_candidates, rows[0]["inputs"]["candidate_attributes"].shape[-1]), 0.0
        ),
        "original_scores": (max_candidates, 0.0),
        "candidate_valid_mask": (max_candidates, False),
    }
    for key in MODEL_INPUT_KEYS:
        values = [row["inputs"][key] for row in rows]
        if key in candidate_fields:
            shape_tail, fill = candidate_fields[key]
            values = [_pad_tensor(value, shape_tail, fill) for value in values]
        batch_inputs[key] = torch.stack(values)

    batch_supervision: dict[str, torch.Tensor] = {}
    candidate_supervision_fields = {
        "candidate_satisfied": (max_candidates, -1.0),
        "candidate_supervision_mask": (max_candidates, False),
        "candidate_valid_mask": (max_candidates, False),
        "attribute_satisfaction_targets": (
            (max_candidates, rows[0]["supervision"]["attribute_satisfaction_targets"].shape[-1]),
            -1.0,
        ),
        "attribute_satisfaction_mask": (
            (max_candidates, rows[0]["supervision"]["attribute_satisfaction_mask"].shape[-1]),
            False,
        ),
    }
    for key in rows[0]["supervision"]:
        values = [row["supervision"][key] for row in rows]
        if key == "candidate_pair_mask":
            values = [
                _pad_tensor(value, (max_candidates, max_candidates), False)
                for value in values
            ]
        elif key in candidate_supervision_fields:
            shape_tail, fill = candidate_supervision_fields[key]
            values = [_pad_tensor(value, shape_tail, fill) for value in values]
        batch_supervision[key] = torch.stack(values)
    batch_supervision["candidate_valid_mask"] = batch_inputs["candidate_valid_mask"]
    return {"inputs": batch_inputs, "supervision": batch_supervision,
            "query_ids": [row.get("query_id", "") for row in rows]}


def _to_device(batch: Mapping[str, Any], device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    inputs = {key: batch["inputs"][key].to(device) for key in MODEL_INPUT_KEYS}
    supervision = {key: value.to(device) for key, value in batch["supervision"].items()}
    return inputs, supervision


def _supervision_count(losses: Mapping[str, torch.Tensor]) -> int:
    return sum(
        int(losses[key].detach().item())
        for key in (
            "rank_pair_count",
            "operation_supervision_count",
            "value_supervision_count",
            "attribute_supervision_count",
        )
    )


def _seed_worker(worker_id: int, *, base_seed: int, deterministic: bool) -> None:
    seed_everything(base_seed + worker_id, deterministic)


def assert_optimizer_only_reranker(
    model: AttributeTransitionReranker, optimizer: torch.optim.Optimizer
) -> None:
    expected = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    observed = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    if observed != expected:
        raise ValueError("优化器参数必须恰好是新增重排序模块的全部可训练参数")


def train_one_epoch(
    model: AttributeTransitionReranker,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    device: str | torch.device = "cpu",
    alpha: float | None = None,
    lambda_text: float = 1.0,
    lambda_attr: float = 1.0,
    rank_margin: float = 0.2,
    text_only: bool = False,
) -> dict[str, float | int]:
    model.train()
    device_obj = torch.device(device)
    assert_optimizer_only_reranker(model, optimizer)
    meters: dict[str, float] = defaultdict(float)
    batch_count = skipped_count = updated = 0
    for batch in loader:
        inputs, supervision = _to_device(batch, device_obj)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(**inputs, alpha=alpha)
        losses = compute_reranker_losses(
            outputs,
            supervision,
            model.schema,
            lambda_text=lambda_text,
            lambda_attr=lambda_attr,
            rank_margin=rank_margin,
        )
        batch_count += 1
        for name in (
            "rank_pair_count",
            "operation_supervision_count",
            "value_supervision_count",
            "attribute_supervision_count",
        ):
            meters[name] += int(losses[name].detach().item())
        candidate_labels = supervision["candidate_satisfied"]
        candidate_known = (
            supervision["candidate_supervision_mask"].bool()
            & supervision["candidate_valid_mask"].bool()
        )
        meters["positive_candidate_count"] += int((candidate_known & (candidate_labels == 1)).sum().item())
        meters["negative_candidate_count"] += int((candidate_known & (candidate_labels == 0)).sum().item())
        meters["unknown_candidate_count"] += int((supervision["candidate_valid_mask"].bool() & ~candidate_known).sum().item())
        if _supervision_count(losses) == 0:
            skipped_count += 1
            continue
        for name in ("loss", "rank_loss", "text_loss", "operation_loss", "value_loss", "attribute_loss"):
            meters[name] += float(losses[name].detach().item())
        if not torch.isfinite(losses["loss"]):
            raise FloatingPointError("训练损失出现 NaN/Inf")
        objective = losses["text_loss"] * lambda_text if text_only else losses["loss"]
        meters["objective_loss"] += float(objective.detach())
        objective.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"重排序参数梯度出现 NaN/Inf：{name}")
        optimizer.step()
        updated += 1
    if batch_count == 0:
        raise RuntimeError("训练 DataLoader 没有 batch")
    if updated == 0:
        raise RuntimeError(
            f"本 epoch 的 {skipped_count} 个 batch 均没有有效监督；不将零监督记录为成功训练。"
        )
    for key in ("loss", "rank_loss", "text_loss", "operation_loss", "value_loss", "attribute_loss", "objective_loss"):
        meters[key] /= updated
    meters.update({"batch_count": batch_count, "updated_batch_count": updated, "zero_supervision_batch_count": skipped_count})
    return dict(meters)


def _batch_metrics(
    scores: torch.Tensor,
    original_scores: torch.Tensor,
    supervision: Mapping[str, torch.Tensor],
    candidate_valid: torch.Tensor,
) -> dict[str, float | int]:
    labels = supervision["candidate_satisfied"]
    known = supervision["candidate_supervision_mask"].bool() & candidate_valid.bool()
    pair_mask = supervision.get("candidate_pair_mask")
    positive = known & (labels == 1)
    negative = known & (labels == 0)
    if pair_mask is None:
        pair_mask = positive.unsqueeze(-1) & negative.unsqueeze(-2)
    else:
        pair_mask = pair_mask.bool() & positive.unsqueeze(-1) & negative.unsqueeze(-2)
    learned_gaps = scores[:, :, None] - scores[:, None, :]
    baseline_gaps = original_scores[:, :, None] - original_scores[:, None, :]
    pair_count = int(pair_mask.sum().item())
    learned_acc = float(((learned_gaps > 0).to(torch.float32) + 0.5 * (learned_gaps == 0)).masked_select(pair_mask).sum().item())
    baseline_acc = float(((baseline_gaps > 0).to(torch.float32) + 0.5 * (baseline_gaps == 0)).masked_select(pair_mask).sum().item())
    per_query_pairs = pair_mask.sum(dim=(1, 2))
    eligible = per_query_pairs > 0
    correct = ((learned_gaps > 0).float() + 0.5 * (learned_gaps == 0)) * pair_mask
    base_correct = ((baseline_gaps > 0).float() + 0.5 * (baseline_gaps == 0)) * pair_mask
    valid_count = candidate_valid.bool().sum().clamp_min(1)
    candidate_count = int(known.sum().item())
    pool_positive_count = int(((labels == 1) & known).sum().item())
    batch_size = scores.shape[0]
    baseline_top1_sat = baseline_top1_known = learned_top1_sat = learned_top1_known = 0
    for row in range(batch_size):
        valid_indices = torch.nonzero(candidate_valid[row], as_tuple=False).flatten()
        if valid_indices.numel() == 0:
            continue
        base_index = valid_indices[original_scores[row, valid_indices].argmax()]
        learned_index = valid_indices[scores[row, valid_indices].argmax()]
        if known[row, base_index]:
            baseline_top1_known += 1
            baseline_top1_sat += int(labels[row, base_index].item() == 1)
        if known[row, learned_index]:
            learned_top1_known += 1
            learned_top1_sat += int(labels[row, learned_index].item() == 1)
    return {
        "pair_count": pair_count,
        "macro_pair_sum": float((correct.sum((1, 2))[eligible] / per_query_pairs[eligible]).sum()),
        "baseline_macro_pair_sum": float((base_correct.sum((1, 2))[eligible] / per_query_pairs[eligible]).sum()),
        "macro_pair_query_count": int(eligible.sum()),
        "pair_correct": learned_acc,
        "baseline_pair_correct": baseline_acc,
        "candidate_count": int(candidate_valid.sum().item()),
        "supervised_candidate_count": candidate_count,
        "satisfied_candidate_count": pool_positive_count,
        "query_count": batch_size,
        "top1_satisfied": learned_top1_sat,
        "top1_known": learned_top1_known,
        "baseline_top1_satisfied": baseline_top1_sat,
        "baseline_top1_known": baseline_top1_known,
        "candidate_denominator": int(valid_count.item()),
    }


@torch.no_grad()
def evaluate_cache(
    model: AttributeTransitionReranker,
    loader: DataLoader,
    *,
    device: str | torch.device = "cpu",
    alpha: float | None = None,
    lambda_text: float = 1.0,
    lambda_attr: float = 1.0,
    rank_margin: float = 0.2,
) -> dict[str, Any]:
    model.eval()
    device_obj = torch.device(device)
    accum: dict[str, float] = defaultdict(float)
    target_metrics = defaultdict(lambda: defaultdict(float))
    residual_values, gap_values = [], []
    count_batches = 0
    for batch in loader:
        inputs, supervision = _to_device(batch, device_obj)
        outputs = model(**inputs, alpha=alpha)
        losses = compute_reranker_losses(
            outputs, supervision, model.schema,
            lambda_text=lambda_text, lambda_attr=lambda_attr, rank_margin=rank_margin,
        )
        metrics = _batch_metrics(
            outputs["scores"], inputs["original_scores"], supervision, inputs["candidate_valid_mask"]
        )
        residual_values.append((outputs["scores"] - inputs["original_scores"])[inputs["candidate_valid_mask"]].cpu())
        known_pairs = supervision["candidate_pair_mask"].bool()
        raw = inputs["original_scores"]
        gap_values.append((raw[:, :, None] - raw[:, None, :])[known_pairs].cpu())
        from .data_interface import CONDITIONAL_SLEEVE_ATTRIBUTE_IDS
        if set(CONDITIONAL_SLEEVE_ATTRIBUTE_IDS).issubset(model.schema.attribute_ids):
            core = [model.schema.attribute_ids.index(item) for item in CONDITIONAL_SLEEVE_ATTRIBUTE_IDS]
            head = model.schema.dimensions.index("sleeve_length")
            text_target = supervision["value_targets"][:, core]
            for position, name in enumerate(CONDITIONAL_SLEEVE_ATTRIBUTE_IDS):
                selected = ((text_target[:, position] == 1) & (text_target.sum(1) == 1)
                            & supervision["operation_mask"][:, head].bool()
                            & (supervision["operation_targets"][:, head] == 0))
                if selected.any():
                    group = _batch_metrics(outputs["scores"][selected], raw[selected],
                         {k: v[selected] for k, v in supervision.items()}, inputs["candidate_valid_mask"][selected])
                    for key, value in group.items():
                        target_metrics[name][key] += value
        for name, value in metrics.items():
            accum[name] += float(value)
        if _supervision_count(losses) == 0:
            continue
        count_batches += 1
        for name in ("loss", "rank_loss", "text_loss", "operation_loss", "value_loss", "attribute_loss"):
            accum[f"val_{name}"] += float(losses[name].item())
    if count_batches == 0:
        raise RuntimeError("验证集没有有效监督；不能进行早停或模型选择")
    result = {name: accum[name] / count_batches for name in ("val_loss", "val_rank_loss", "val_text_loss", "val_operation_loss", "val_value_loss", "val_attribute_loss")}
    pair_count = int(accum["pair_count"])
    baseline_pair_count = pair_count
    result.update(
        {
            "pair_count": pair_count,
            "pairwise_accuracy": accum["pair_correct"] / pair_count if pair_count else None,
            "macro_pairwise_accuracy": accum["macro_pair_sum"] / accum["macro_pair_query_count"] if accum["macro_pair_query_count"] else None,
            "baseline_macro_pairwise_accuracy": accum["baseline_macro_pair_sum"] / accum["macro_pair_query_count"] if accum["macro_pair_query_count"] else None,
            "baseline_pairwise_accuracy": accum["baseline_pair_correct"] / baseline_pair_count if baseline_pair_count else None,
            "candidate_supervision_coverage": accum["supervised_candidate_count"] / max(1.0, accum["candidate_count"]),
            "candidate_satisfaction_rate": accum["satisfied_candidate_count"] / max(1.0, accum["supervised_candidate_count"]),
            "top1_satisfaction_rate": accum["top1_satisfied"] / max(1.0, accum["top1_known"]),
            "top1_coverage": accum["top1_known"] / max(1.0, accum["query_count"]),
            "baseline_top1_satisfaction_rate": accum["baseline_top1_satisfied"] / max(1.0, accum["baseline_top1_known"]),
            "baseline_top1_coverage": accum["baseline_top1_known"] / max(1.0, accum["query_count"]),
            "query_count": int(accum["query_count"]),
            "supervised_candidate_count": int(accum["supervised_candidate_count"]),
            "satisfied_candidate_count": int(accum["satisfied_candidate_count"]),
            "violated_candidate_count": int(accum["supervised_candidate_count"] - accum["satisfied_candidate_count"]),
            "unknown_candidate_count": int(accum["candidate_count"] - accum["supervised_candidate_count"]),
        }
    )
    from .diagnosis import distribution
    result["original_positive_negative_gaps"] = distribution(torch.cat(gap_values))
    result["residual_amplitude"] = distribution(torch.cat(residual_values))
    result["by_target"] = {}
    for name, m in target_metrics.items():
        result["by_target"][name] = {
            "micro_pairwise_accuracy": m["pair_correct"] / m["pair_count"] if m["pair_count"] else None,
            "macro_pairwise_accuracy": m["macro_pair_sum"] / m["macro_pair_query_count"] if m["macro_pair_query_count"] else None,
            "top1_satisfaction_rate": m["top1_satisfied"] / m["top1_known"] if m["top1_known"] else None,
            "top1_coverage": m["top1_known"] / m["query_count"],
            "query_count": int(m["query_count"]), "pair_count": int(m["pair_count"]),
            "satisfied_candidates": int(m["satisfied_candidate_count"]),
            "violated_candidates": int(m["supervised_candidate_count"] - m["satisfied_candidate_count"]),
            "unknown_candidates": int(m["candidate_count"] - m["supervised_candidate_count"])}
    return result


def _capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: str | Path, payload: Mapping[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(destination)
    return destination


def load_checkpoint(
    path: str | Path,
    model: AttributeTransitionReranker,
    optimizer: torch.optim.Optimizer,
    *,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if payload.get("rng_state"):
        _restore_rng_state(payload["rng_state"])
    return payload


def _loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    generator: torch.Generator,
    deterministic: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_cached_queries,
        generator=generator,
        worker_init_fn=partial(_seed_worker, base_seed=seed, deterministic=deterministic),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def train_from_cache(
    model: AttributeTransitionReranker,
    cache_root: str | Path,
    training_config: Mapping[str, Any],
    output_dir: str | Path,
    *,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """从已缓存真实/模拟监督训练；不访问冻结模型，也不把其加入优化器。"""
    seed = int(training_config.get("seed", 20261211))
    deterministic = bool(training_config.get("deterministic", True))
    seed_everything(seed, deterministic)
    device = torch.device(training_config.get("device", "cpu"))
    model.to(device)
    metadata = json.loads((Path(cache_root) / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("attribute_ids") != list(model.schema.attribute_ids):
        raise ValueError("缓存 attribute_ids 顺序与当前重排序模型词表不一致")
    if metadata.get("head_indices") != [list(indices) for indices in model.schema.head_indices]:
        raise ValueError("缓存 12 头边界与当前重排序模型词表不一致")
    if metadata.get("trained_class_mask") != model.trained_class_mask.detach().cpu().tolist():
        raise ValueError("缓存训练类 mask 与当前 A/B 属性头检查点不一致")
    model_enabled_heads = [
        name for name, enabled in zip(model.schema.dimensions, model.enabled_head_mask.tolist())
        if enabled
    ]
    if metadata.get("enabled_heads") != model_enabled_heads:
        raise ValueError("缓存 enabled_heads 与当前重排序模型配置不一致")
    batch_size = int(training_config.get("batch_size", 8))
    num_workers = int(training_config.get("num_workers", 0))
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size 必須為正數，num_workers 不得為負")
    train_data = CachedQueryDataset(cache_root, "train")
    validation_data = CachedQueryDataset(cache_root, "validation")
    rank_pair_counts = {
        "train": _count_dataset_rank_pairs(train_data),
        "validation": _count_dataset_rank_pairs(validation_data),
    }
    if bool(training_config.get("require_ranking_supervision", True)) and any(
        count == 0 for count in rank_pair_counts.values()
    ):
        raise RuntimeError(
            "拒绝启动重排序训练：训练集与验证集都必须有真实标签构造的可比正负候选对；"
            f"当前 pair counts={rank_pair_counts}。只有文本解析损失不足以验收重排序训练。"
        )
    train_generator = torch.Generator().manual_seed(seed)
    train_loader = _loader(train_data, batch_size, True, seed, num_workers, train_generator, deterministic)
    validation_loader = _loader(
        validation_data, batch_size, False, seed + 1, num_workers, torch.Generator().manual_seed(seed + 1), deterministic
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(training_config.get("learning_rate", 1e-3)),
        weight_decay=float(training_config.get("weight_decay", 1e-4)),
    )
    assert_optimizer_only_reranker(model, optimizer)
    epochs = int(training_config.get("epochs", 20))
    patience = int(training_config.get("patience", 4))
    min_delta = float(training_config.get("min_delta", 0.0))
    alpha = float(training_config.get("alpha", model.alpha))
    lambda_text = float(training_config.get("lambda_text", 1.0))
    lambda_attr = float(training_config.get("lambda_attr", 1.0))
    rank_margin = float(training_config.get("rank_margin", 0.2))
    selection_metric = str(training_config.get("selection_metric", "val_loss"))
    allowed_selection = {"val_loss", "val_text_loss", "pairwise_accuracy", "macro_pairwise_accuracy", "top1_satisfaction_rate"}
    if selection_metric not in allowed_selection:
        raise ValueError(f"selection_metric 必须是 {sorted(allowed_selection)}")
    maximize = not selection_metric.startswith("val_")
    best_selection_score = -float("inf") if maximize else float("inf")
    text_only = bool(training_config.get("text_only", False))
    if epochs < 1 or patience < 1:
        raise ValueError("epochs 和 patience 必须为正数")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if not resume_from and any((destination / name).exists() for name in ("last.pt", "best.pt", "training.jsonl")):
        raise FileExistsError("输出目录已有实验；请使用独立目录或显式 resume，禁止覆盖 V0")
    (destination / "training_config.json").write_text(json.dumps(dict(training_config), indent=2), encoding="utf-8")
    import subprocess
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parents[2], text=True).strip()
    (destination / "provenance.json").write_text(json.dumps({"code_commit": commit, "cache_metadata": metadata}, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path = destination / "training.jsonl"
    start_epoch = 0
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    last_path = Path(resume_from) if resume_from else destination / "last.pt"
    if resume_from:
        if not last_path.is_file():
            raise FileNotFoundError(f"断点检查点不存在：{last_path}")
        payload = load_checkpoint(last_path, model, optimizer, device=device)
        if payload.get("config", {}).get("selection_metric", "val_loss") != selection_metric:
            raise ValueError("resume 不允许更换检查点选择指标")
        start_epoch = int(payload["epoch"]) + 1
        best_validation_loss = float(payload["best_validation_loss"])
        best_selection_score = float(payload.get("best_selection_score", best_validation_loss))
        epochs_without_improvement = int(payload["epochs_without_improvement"])
        if payload.get("train_generator_state") is not None:
            train_generator.set_state(payload["train_generator_state"])
    best_path = destination / "best.pt"
    completed_epochs = start_epoch
    for epoch in range(start_epoch, epochs):
        epoch_start = time.perf_counter()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device=device, alpha=alpha,
            lambda_text=lambda_text, lambda_attr=lambda_attr, rank_margin=rank_margin, text_only=text_only,
        )
        validation_metrics = evaluate_cache(
            model, validation_loader, device=device, alpha=alpha,
            lambda_text=lambda_text, lambda_attr=lambda_attr, rank_margin=rank_margin,
        )
        validation_loss = float(validation_metrics["val_loss"])
        raw_selection = validation_metrics[selection_metric]
        if raw_selection is None or not np.isfinite(raw_selection):
            raise RuntimeError("验证选择指标没有有效值")
        selection_score = float(raw_selection)
        improved = (selection_score > best_selection_score + min_delta if maximize
                    else selection_score < best_selection_score - min_delta)
        best_validation_loss = min(best_validation_loss, validation_loss)
        if improved:
            best_selection_score = selection_score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        record = {
            "elapsed_seconds": time.perf_counter() - epoch_start,
            "selection_metric": selection_metric,
            "selection_score": selection_score,
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "best_validation_loss": best_validation_loss,
            "zero_supervision_batches": train_metrics["zero_supervision_batch_count"],
        }
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        payload = {
            "best_selection_score": best_selection_score,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_validation_loss": best_validation_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "train_generator_state": train_generator.get_state(),
            "rng_state": _capture_rng_state(),
            "config": dict(training_config),
            "validation_metrics": validation_metrics,
        }
        save_checkpoint(destination / "last.pt", payload)
        if improved:
            save_checkpoint(best_path, payload)
        completed_epochs = epoch + 1
        if epochs_without_improvement >= patience:
            break

    if not best_path.is_file():
        raise RuntimeError("训练结束但没有产生最佳验证检查点")
    best_payload = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_payload["model_state_dict"], strict=True)
    # 默认不创建测试集 Dataset 或计算测试指标；正式评价必须显式开启。
    test_metrics = None
    if bool(training_config.get("evaluate_test", False)):
        test_data = CachedQueryDataset(cache_root, "test")
        test_loader = _loader(test_data, batch_size, False, seed + 2, num_workers,
                              torch.Generator().manual_seed(seed + 2), deterministic)
        test_metrics = evaluate_cache(model, test_loader, device=device, alpha=alpha,
                                     lambda_text=lambda_text, lambda_attr=lambda_attr, rank_margin=rank_margin)
    result = {
        "best_epoch": int(best_payload["epoch"]),
        "selection_metric": selection_metric,
        "best_selection_score": best_payload.get("best_selection_score", best_payload["best_validation_loss"]),
        "test_previously_viewed_in_v0": True,
        "text_only": text_only,
        "ranking_interpretation": "V3 ranking must use Parsed-Text Fixed Rule-B diagnosis" if text_only else "learned reranker",
        "completed_epochs": completed_epochs,
        "best_validation_loss": float(best_payload["best_validation_loss"]),
        "ranking_pair_counts_before_training": rank_pair_counts,
        "test_metrics_after_selection": test_metrics,
        "best_checkpoint": str(best_path.resolve()),
        "last_checkpoint": str((destination / "last.pt").resolve()),
    }
    (destination / "evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


def _count_dataset_rank_pairs(dataset: CachedQueryDataset) -> int:
    """在训练前只统计已经由外部标签构造的可比候选对。"""
    pair_count = 0
    for index in range(len(dataset)):
        supervision = dataset[index]["supervision"]
        pair_count += int(supervision["candidate_pair_mask"].bool().sum().item())
    return pair_count


def schema_from_config(config: Mapping[str, Any]) -> AttributeSchema:
    cache_root = config.get("training_cache_dir", config.get("cache_dir"))
    if cache_root and (resolve_config_path(cache_root) / "metadata.json").is_file():
        return schema_from_cache(cache_root)
    memberb = config["memberb"]
    experiment = str(memberb.get("experiment", "B"))
    inference, vocabulary, checkpoint = resolve_memberb_package_paths(
        memberb["root"],
        experiment,
        vocabulary_path=memberb.get("vocabulary_path"),
        inference_file=memberb.get("inference_file"),
        checkpoint_path=memberb.get("checkpoint_paths", {}).get(experiment),
    )
    adapter = MemberBAttributeAdapter.from_files(vocabulary, checkpoint, experiment)
    return adapter.schema


def schema_from_cache(cache_root: str | Path) -> AttributeSchema:
    metadata = json.loads((Path(cache_root) / "metadata.json").read_text(encoding="utf-8"))
    ids = tuple(metadata["attribute_ids"])
    dimensions = tuple(metadata["dimensions"])
    head_indices = tuple(tuple(indices) for indices in metadata["head_indices"])
    attr_dimensions = [""] * len(ids)
    for dimension, indices in zip(dimensions, head_indices):
        for index in indices:
            attr_dimensions[index] = dimension
    return AttributeSchema(dimensions, ids, tuple(item.split("::", 1)[-1] for item in ids),
                           tuple(attr_dimensions), head_indices, tuple(metadata["trained_class_mask"]))


def train_from_config(config: Mapping[str, Any], *, resume_from: str | Path | None = None) -> dict[str, Any]:
    if config.get("experiment", {}).get("history_only", False):
        raise ValueError("V0 配置仅历史记录，不通过当前消融入口重训或伪造结果")
    training = dict(config.get("training", {}))
    training.setdefault("device", config.get("device", "cpu"))
    seed_everything(int(training.get("seed", 20261211)), bool(training.get("deterministic", True)))
    schema = schema_from_config(config)
    reranker_cfg = dict(config.get("reranker", {}))
    model_keys = {
        "text_dim", "hidden_dim", "alpha", "dropout", "enabled_heads",
        "operation_threshold", "target_threshold", "soft_gate_temperature",
    }
    model = AttributeTransitionReranker(
        schema,
        **{key: value for key, value in reranker_cfg.items() if key in model_keys},
    )
    training.setdefault("alpha", float(reranker_cfg.get("alpha", model.alpha)))
    return train_from_cache(
        model,
        resolve_config_path(config.get("training_cache_dir", config.get("cache_dir"))),
        training,
        resolve_config_path(config.get("training_output_dir", "./reranker-training-output")),
        resume_from=resume_from,
    )


def train_from_config_path(config_path: str | Path, *, resume_from: str | Path | None = None) -> dict[str, Any]:
    config_file = resolve_config_path(config_path)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    return train_from_config(config, resume_from=resume_from)
