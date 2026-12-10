"""带显式监督掩码的排序、文本解析和属性状态损失。"""

from __future__ import annotations

from typing import Mapping

import torch
from torch.nn import functional as F

from .model import OPERATION_NAMES
from .schema import AttributeSchema


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool()
    weights = mask.to(values.dtype)
    count = weights.sum()
    return (values * weights).sum() / count.clamp_min(1.0)


def pairwise_ranking_loss(
    scores: torch.Tensor,
    satisfied: torch.Tensor,
    supervision_mask: torch.Tensor,
    candidate_valid_mask: torch.Tensor | None = None,
    margin: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """只用外部真实标签构造同查询内满足/违反候选对。"""
    if scores.ndim != 2 or satisfied.shape != scores.shape or supervision_mask.shape != scores.shape:
        raise ValueError("排序输入均应为 [B,K]")
    known = supervision_mask.bool() & ((satisfied == 0) | (satisfied == 1))
    if candidate_valid_mask is not None:
        known = known & candidate_valid_mask.bool()
    positive = known & (satisfied == 1)
    negative = known & (satisfied == 0)
    pair_mask = positive.unsqueeze(-1) & negative.unsqueeze(-2)
    gaps = scores.unsqueeze(-1) - scores.unsqueeze(-2)
    losses = F.softplus(float(margin) - gaps)
    return _masked_mean(losses, pair_mask), pair_mask.sum()


def compute_reranker_losses(
    outputs: Mapping[str, torch.Tensor],
    supervision: Mapping[str, torch.Tensor],
    schema: AttributeSchema,
    *,
    lambda_text: float = 1.0,
    lambda_attr: float = 1.0,
    rank_margin: float = 0.2,
) -> dict[str, torch.Tensor]:
    """监督只从此函数进入；被掩码的未知标签不会当作负例。"""
    candidate_valid = supervision.get("candidate_valid_mask")
    if candidate_valid is None:
        candidate_valid = torch.ones_like(outputs["scores"], dtype=torch.bool)
    rank, pair_count = pairwise_ranking_loss(
        outputs["scores"],
        supervision["candidate_satisfied"],
        supervision["candidate_supervision_mask"],
        candidate_valid,
        rank_margin,
    )

    enabled = outputs["enabled_head_mask"].bool()
    operation_target = supervision["operation_targets"].long()
    operation_mask = supervision["operation_mask"].bool() & enabled.unsqueeze(0)
    operation_mask &= (operation_target >= 0) & (operation_target < len(OPERATION_NAMES))
    operation_per_item = F.cross_entropy(
        outputs["operation_logits"].reshape(-1, len(OPERATION_NAMES)),
        operation_target.clamp(0, len(OPERATION_NAMES) - 1).reshape(-1),
        reduction="none",
    ).view_as(operation_target)
    operation_loss = _masked_mean(operation_per_item, operation_mask)

    value_parts = []
    value_head_masks = []
    for index, head in enumerate(schema.heads):
        count = len(head.classes)
        if head.kind == "single":
            target = supervision["single_value_targets"][:, index].long()
            mask = supervision["single_value_mask"][:, index].bool() & enabled[index]
            mask &= (target >= 0) & (target < count)
            per_item = F.cross_entropy(
                outputs["value_logits"][:, index, :count],
                target.clamp(0, count - 1),
                reduction="none",
            )
            value_parts.append(_masked_mean(per_item, mask))
            value_head_masks.append(mask.any())
        else:
            target = supervision["multi_value_targets"][:, index, :count].to(
                outputs["value_logits"].dtype
            )
            mask = supervision["multi_value_mask"][:, index, :count].bool()
            mask &= enabled[index]
            valid_label = (target == 0) | (target == 1)
            mask &= valid_label
            per_item = F.binary_cross_entropy_with_logits(
                outputs["value_logits"][:, index, :count],
                target.clamp(0, 1),
                reduction="none",
            )
            value_parts.append(_masked_mean(per_item, mask))
            value_head_masks.append(mask.any())
    value_loss = _masked_mean(torch.stack(value_parts), torch.stack(value_head_masks))
    text_loss = operation_loss + value_loss

    attr_targets = supervision["attribute_satisfaction_targets"].to(
        outputs["attribute_state_logits"].dtype
    )
    attr_mask = supervision["attribute_satisfaction_mask"].bool()
    if attr_targets.shape != outputs["attribute_state_logits"].shape or attr_mask.shape != attr_targets.shape:
        raise ValueError("属性满足监督应为 [B,K,属性头数]")
    attr_mask &= outputs["head_valid_mask"]
    attr_mask &= candidate_valid[:, :, None].bool()
    attr_mask &= ((attr_targets == 0) | (attr_targets == 1))
    attr_per_item = F.binary_cross_entropy_with_logits(
        outputs["attribute_state_logits"], attr_targets.clamp(0, 1), reduction="none"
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
        "attribute_supervision_count": attr_mask.sum(),
    }
