"""轻量文本解析与属性状态转移重排序网络。"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from .schema import AttributeSchema


OPERATION_NAMES = ("modify", "add", "remove", "keep", "unspecified")
UNSPECIFIED_INDEX = OPERATION_NAMES.index("unspecified")


class TextOperationParser(nn.Module):
    """从冻结 CLIP 向量软预测操作类型及每个属性头的目标值。"""

    def __init__(self, text_dim: int, hidden_dim: int, schema: AttributeSchema, dropout: float):
        super().__init__()
        self.schema = schema
        self.trunk = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.operation_head = nn.Linear(hidden_dim, schema.num_heads * len(OPERATION_NAMES))
        self.value_head = nn.Linear(hidden_dim, schema.num_heads * schema.max_classes_per_head)
        with torch.no_grad():
            self.operation_head.bias.zero_()
            self.operation_head.bias.view(schema.num_heads, -1)[:, UNSPECIFIED_INDEX] = 1.5

    def forward(self, text_features: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = text_features.shape[0]
        hidden = self.trunk(text_features)
        operation_logits = self.operation_head(hidden).view(batch, self.schema.num_heads, -1)
        value_logits = self.value_head(hidden).view(
            batch, self.schema.num_heads, self.schema.max_classes_per_head
        )
        operation_probs = operation_logits.softmax(dim=-1)
        value_probs = torch.zeros_like(value_logits)
        for index, head in enumerate(self.schema.heads):
            count = len(head.classes)
            logits = value_logits[:, index, :count]
            if head.kind == "single":
                value_probs[:, index, :count] = logits.softmax(dim=-1)
            else:
                value_probs[:, index, :count] = logits.sigmoid()
        return {
            "operation_logits": operation_logits,
            "operation_probs": operation_probs,
            "value_logits": value_logits,
            "value_probs": value_probs,
        }


class AttributeTransitionReranker(nn.Module):
    """对初始检索分数施加有界属性级残差；真实标签只交给损失函数。"""

    def __init__(
        self,
        schema: AttributeSchema,
        text_dim: int = 768,
        hidden_dim: int = 128,
        alpha: float = 0.2,
        dropout: float = 0.1,
        enabled_heads: Iterable[str] | None = None,
        operation_threshold: float = 0.45,
    ) -> None:
        super().__init__()
        if not 0.0 <= operation_threshold <= 1.0:
            raise ValueError("operation_threshold 必须位于 [0, 1]")
        self.schema = schema
        self.text_dim = text_dim
        self.alpha = float(alpha)
        self.operation_threshold = float(operation_threshold)
        enabled = set(enabled_heads) if enabled_heads is not None else {head.name for head in schema.heads}
        unknown = enabled - {head.name for head in schema.heads}
        if unknown:
            raise ValueError(f"启用了词表中不存在的属性头：{sorted(unknown)}")
        self.register_buffer(
            "enabled_head_mask",
            torch.tensor([head.name in enabled for head in schema.heads], dtype=torch.bool),
        )
        self.text_parser = TextOperationParser(text_dim, hidden_dim, schema, dropout)
        # 输入包含参考/候选目标分数、目标相对间隔、状态变化、保持相似度和操作 one-hot。
        self.transition_scorer = nn.Sequential(
            nn.Linear(10, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.register_buffer("operation_one_hot", torch.eye(len(OPERATION_NAMES)))

    @property
    def num_trainable_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def _expand_attribute_mask(self, mask: torch.Tensor, batch: int) -> torch.Tensor:
        if mask.shape == (batch, self.schema.num_classes):
            flat = mask.bool()
        elif mask.shape == (batch, self.schema.num_heads):
            pieces = [
                mask[:, index : index + 1].bool().expand(-1, len(head.classes))
                for index, head in enumerate(self.schema.heads)
            ]
            flat = torch.cat(pieces, dim=-1)
        else:
            raise ValueError(
                "attribute_valid_mask 形状必须是 [B,类别总数] 或 [B,属性头数]"
            )
        enabled = torch.cat(
            [
                self.enabled_head_mask[index].expand(len(head.classes))
                for index, head in enumerate(self.schema.heads)
            ]
        ).to(device=flat.device)
        return flat & enabled.unsqueeze(0)

    def forward(
        self,
        text_features: torch.Tensor,
        reference_attributes: torch.Tensor,
        candidate_attributes: torch.Tensor,
        original_scores: torch.Tensor,
        attribute_valid_mask: torch.Tensor,
        candidate_valid_mask: torch.Tensor | None = None,
        alpha: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """只接收推理特征；不接收任何真实标签或候选监督。"""
        if text_features.ndim != 2 or text_features.shape[-1] != self.text_dim:
            raise ValueError(f"text_features 应为 [B,{self.text_dim}]")
        batch = text_features.shape[0]
        if reference_attributes.shape != (batch, self.schema.num_classes):
            raise ValueError("reference_attributes 与词表类别总数不匹配")
        if candidate_attributes.ndim != 3 or candidate_attributes.shape[0] != batch:
            raise ValueError("candidate_attributes 应为 [B,K,C]")
        if candidate_attributes.shape[-1] != self.schema.num_classes:
            raise ValueError("candidate_attributes 与词表类别总数不匹配")
        if original_scores.shape != candidate_attributes.shape[:2]:
            raise ValueError("original_scores 应为 [B,K]")
        if candidate_valid_mask is None:
            candidate_valid_mask = torch.ones_like(original_scores, dtype=torch.bool)
        if candidate_valid_mask.shape != original_scores.shape:
            raise ValueError("candidate_valid_mask 应为 [B,K]")

        class_valid = self._expand_attribute_mask(attribute_valid_mask, batch)
        parsed = self.text_parser(text_features)
        batch_index, candidate_count = original_scores.shape
        reference = reference_attributes[:, None, :].expand(-1, candidate_count, -1)
        class_mask = class_valid[:, None, :].expand(-1, candidate_count, -1)
        enabled = self.enabled_head_mask.to(device=text_features.device)
        op_probs = parsed["operation_probs"]

        if self.training:
            # 训练时保留软路径，让排序梯度回传到文本解析器。
            effective_op_probs = op_probs
            support_gate = torch.ones(
                (batch_index, self.schema.num_heads), dtype=op_probs.dtype, device=op_probs.device
            )
        else:
            confidence, predicted = op_probs.max(dim=-1)
            supported = (predicted != UNSPECIFIED_INDEX) & (confidence >= self.operation_threshold)
            support_gate = supported.to(op_probs.dtype)
            effective_op_probs = op_probs

        per_head_logits = []
        per_head_valid = []
        for index, (head, class_slice) in enumerate(zip(self.schema.heads, self.schema.head_slices)):
            valid = class_mask[..., class_slice]
            ref = reference[..., class_slice]
            cand = candidate_attributes[..., class_slice]
            value = parsed["value_probs"][:, index, : len(head.classes)][:, None, :].expand(
                -1, candidate_count, -1
            )
            weighted_target = value * valid.to(value.dtype)
            target_mass = weighted_target.sum(dim=-1, keepdim=True)
            target_weights = weighted_target / target_mass.clamp_min(1e-8)
            non_target = (1.0 - value).clamp_min(0.0) * valid.to(value.dtype)
            non_target_mass = non_target.sum(dim=-1, keepdim=True)
            non_target_weights = non_target / non_target_mass.clamp_min(1e-8)
            valid_float = valid.to(ref.dtype)
            valid_count = valid_float.sum(dim=-1).clamp_min(1.0)

            ref_target = (ref * target_weights).sum(dim=-1)
            cand_target = (cand * target_weights).sum(dim=-1)
            cand_non_target = (cand * non_target_weights).sum(dim=-1)
            target_margin = cand_target - cand_non_target
            target_change = cand_target - ref_target
            preserve = -((cand - ref).abs() * valid_float).sum(dim=-1) / valid_count
            features = torch.stack(
                [ref_target, cand_target, target_margin, target_change, preserve], dim=-1
            )
            op_eye = self.operation_one_hot.to(device=features.device, dtype=features.dtype)
            features = torch.cat(
                [
                    features.unsqueeze(-2).expand(-1, -1, len(OPERATION_NAMES), -1),
                    op_eye.view(1, 1, len(OPERATION_NAMES), len(OPERATION_NAMES)).expand(
                        batch_index, candidate_count, -1, -1
                    ),
                ],
                dim=-1,
            )
            op_state_logits = self.transition_scorer(features).squeeze(-1)
            op_weights = effective_op_probs[:, index, :].to(features.dtype)
            if not self.training:
                op_weights = op_weights * support_gate[:, index : index + 1]
            # Unspecified 明确贡献零约束，不默认沿用参考图属性。
            specified_mask = torch.ones_like(op_weights)
            specified_mask[:, UNSPECIFIED_INDEX] = 0.0
            op_weights = op_weights * specified_mask
            state_logits = (op_weights[:, None, :] * op_state_logits).sum(dim=-1)
            has_target = target_mass.squeeze(-1) > 1e-8
            head_is_valid = valid.any(dim=-1) & has_target & enabled[index]
            state_logits = state_logits * head_is_valid.to(state_logits.dtype)
            per_head_logits.append(state_logits)
            per_head_valid.append(head_is_valid)

        attribute_state_logits = torch.stack(per_head_logits, dim=-1)
        head_valid_mask = torch.stack(per_head_valid, dim=-1)
        active_mass = (op_probs[..., :UNSPECIFIED_INDEX].sum(dim=-1) * support_gate).to(
            attribute_state_logits.dtype
        )
        head_weights = head_valid_mask.to(attribute_state_logits.dtype) * active_mass[:, None, :]
        denominator = head_valid_mask.to(attribute_state_logits.dtype).sum(dim=-1).clamp_min(1.0)
        delta = torch.tanh(
            (torch.tanh(attribute_state_logits) * head_weights).sum(dim=-1) / denominator
        )
        delta = delta * candidate_valid_mask.to(delta.dtype)
        scale = self.alpha if alpha is None else float(alpha)
        final_scores = original_scores + scale * delta
        return {
            "scores": final_scores,
            "delta_scores": delta,
            "attribute_state_logits": attribute_state_logits,
            "attribute_satisfaction": torch.tanh(attribute_state_logits),
            "head_valid_mask": head_valid_mask,
            "enabled_head_mask": enabled,
            **parsed,
        }
