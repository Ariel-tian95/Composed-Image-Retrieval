"""外部真值监督的三项可配置损失及严格掩码处理。"""

from __future__ import annotations

from typing import Mapping

import torch
from torch.nn import functional as F

from .model import OPERATION_NAMES
from .schema import AttributeSchema


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """空掩码或未知位置返回可反向传播的零，且 NaN 不会乘零泄漏。"""
    valid = mask.bool()
    weights = valid.to(values.dtype)
    safe_values = torch.where(valid, values, torch.zeros_like(values))
    return safe_values.sum() / weights.sum().clamp_min(1.0)


def pairwise_ranking_loss(
    scores: torch.Tensor,
    satisfied: torch.Tensor,
    supervision_mask: torch.Tensor,
    candidate_valid_mask: torch.Tensor | None = None,
    margin: float = 0.2,
    candidate_pair_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """只比较同一查询的正负候选；pair mask 形状为 [B,K正,K负]。"""
    if scores.ndim != 2 or satisfied.shape != scores.shape or supervision_mask.shape != scores.shape:
        raise ValueError("排序输入均应为 [B,K]")
    known = supervision_mask.bool() & ((satisfied == 0) | (satisfied == 1))
    known = known & torch.isfinite(scores)
    if candidate_valid_mask is not None:
        known = known & candidate_valid_mask.bool()
    positive = known & (satisfied == 1)
    negative = known & (satisfied == 0)
    pair_mask = positive.unsqueeze(-1) & negative.unsqueeze(-2)
    if candidate_pair_mask is not None:
        if candidate_pair_mask.shape != pair_mask.shape:
            raise ValueError("candidate_pair_mask 应为 [B,K,K]")
        pair_mask = pair_mask & candidate_pair_mask.bool()
    safe_scores = torch.where(known, scores, torch.zeros_like(scores))
    gaps = safe_scores.unsqueeze(-1) - safe_scores.unsqueeze(-2)
    pair_losses = F.softplus(float(margin) - gaps)
    return _masked_mean(pair_losses, pair_mask), pair_mask.sum()


def compute_reranker_losses(
    outputs: Mapping[str, torch.Tensor],
    supervision: Mapping[str, torch.Tensor],
    schema: AttributeSchema,
    *,
    lambda_text: float = 1.0,
    lambda_attr: float = 1.0,
    rank_margin: float = 0.2,
) -> dict[str, torch.Tensor]:
    """标签只在此处参与损失；该函数不原地修改任何调用方张量。"""
    candidate_valid = supervision.get("candidate_valid_mask", outputs.get("candidate_valid_mask"))
    if candidate_valid is None:
        candidate_valid = torch.ones_like(outputs["scores"], dtype=torch.bool)
    pair_mask = supervision.get("candidate_pair_mask")
    rank, pair_count = pairwise_ranking_loss(
        outputs["scores"],
        supervision["candidate_satisfied"],
        supervision["candidate_supervision_mask"],
        candidate_valid,
        rank_margin,
        pair_mask,
    )

    trained_heads = outputs["trained_head_mask"].bool()
    enabled_heads = outputs["enabled_head_mask"].bool()
    operation_targets = supervision["operation_targets"].long()
    operation_mask = (
        supervision["operation_mask"].bool()
        & trained_heads.unsqueeze(0)
        & enabled_heads.unsqueeze(0)
        & (operation_targets >= 0)
        & (operation_targets < len(OPERATION_NAMES))
    )
    safe_operation_targets = torch.where(
        operation_mask, operation_targets, torch.zeros_like(operation_targets)
    )
    operation_per_item = F.cross_entropy(
        outputs["operation_logits"].reshape(-1, len(OPERATION_NAMES)),
        safe_operation_targets.reshape(-1),
        reduction="none",
    ).view_as(operation_targets)
    operation_loss = _masked_mean(operation_per_item, operation_mask)

    value_targets = supervision["value_targets"].to(outputs["value_logits"].dtype)
    value_mask = (
        supervision["value_mask"].bool()
        & outputs["effective_attribute_mask"].bool()
        & torch.isfinite(value_targets)
        & ((value_targets == 0) | (value_targets == 1))
    )
    safe_value_targets = torch.where(value_mask, value_targets, torch.zeros_like(value_targets))
    value_per_item = F.binary_cross_entropy_with_logits(
        outputs["value_logits"], safe_value_targets, reduction="none"
    )
    value_loss = _masked_mean(value_per_item, value_mask)
    text_loss = operation_loss + value_loss

    attr_targets = supervision["attribute_satisfaction_targets"].to(
        outputs["attribute_state_logits"].dtype
    )
    attr_mask = (
        supervision["attribute_satisfaction_mask"].bool()
        & outputs["head_valid_mask"].bool()
        & candidate_valid[:, :, None].bool()
        & torch.isfinite(attr_targets)
        & ((attr_targets == 0) | (attr_targets == 1))
    )
    safe_attr_targets = torch.where(attr_mask, attr_targets, torch.zeros_like(attr_targets))
    attr_per_item = F.binary_cross_entropy_with_logits(
        outputs["attribute_state_logits"], safe_attr_targets, reduction="none"
    )
    attr_loss = _masked_mean(attr_per_item, attr_mask)

    total = rank + float(lambda_text) * text_loss + float(lambda_attr) * attr_loss
    return {
        "loss": total,
        "rank_loss": rank,
        "text_loss": text_loss,
        "operation_loss": operation_loss,
        "value_loss": value_loss,
        "attribute_loss": attr_loss,
        "rank_pair_count": pair_count,
        "operation_supervision_count": operation_mask.sum(),
        "value_supervision_count": value_mask.sum(),
        "attribute_supervision_count": attr_mask.sum(),
    }
