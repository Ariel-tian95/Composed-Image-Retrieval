"""12 头文本操作解析与属性状态转移重排序模型。"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from .schema import AttributeSchema


OPERATION_NAMES = ("modify", "add", "remove", "keep", "unspecified")
UNSPECIFIED_INDEX = OPERATION_NAMES.index("unspecified")
KEEP_INDEX = OPERATION_NAMES.index("keep")


class TextOperationParser(nn.Module):
    """从冻结 CLIP 文本特征预测每头单一操作及全局 258 类目标值。"""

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
        # 直接预测全局有序类别，避免按 12 个头的最大宽度补齐无效参数。
        self.value_head = nn.Linear(hidden_dim, schema.num_classes)
        with torch.no_grad():
            self.operation_head.bias.zero_()

    def forward(self, text_features: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = text_features.shape[0]
        hidden = self.trunk(text_features)
        operation_logits = self.operation_head(hidden).view(
            batch, self.schema.num_heads, len(OPERATION_NAMES)
        )
        value_logits = self.value_head(hidden)
        return {
            "operation_logits": operation_logits,
            "operation_probs": operation_logits.softmax(dim=-1),
            "value_logits": value_logits,
            # 12 个输出头的值均为可共存标签，不对属性类别做 softmax。
            "value_probs": value_logits.sigmoid(),
        }


class AttributeTransitionReranker(nn.Module):
    """基于未校准属性分数进行操作相关比较，并输出有界残差。"""

    def __init__(
        self,
        schema: AttributeSchema,
        text_dim: int = 768,
        hidden_dim: int = 128,
        alpha: float = 0.2,
        dropout: float = 0.1,
        enabled_heads: Iterable[str] | None = None,
        operation_threshold: float = 0.45,
        target_threshold: float = 0.5,
        soft_gate_temperature: float = 0.1,
    ) -> None:
        super().__init__()
        if not 0.0 <= operation_threshold <= 1.0 or not 0.0 <= target_threshold <= 1.0:
            raise ValueError("操作和目标类别置信阈值必须位于 [0,1]")
        if soft_gate_temperature <= 0:
            raise ValueError("soft_gate_temperature 必须大于 0")
        self.schema = schema
        self.text_dim = text_dim
        self.alpha = float(alpha)
        self.operation_threshold = float(operation_threshold)
        self.target_threshold = float(target_threshold)
        self.soft_gate_temperature = float(soft_gate_temperature)
        enabled = set(enabled_heads) if enabled_heads is not None else set(schema.dimensions)
        unknown = enabled - set(schema.dimensions)
        if unknown:
            raise ValueError(f"启用了词表中不存在的属性头：{sorted(unknown)}")
        self.register_buffer(
            "enabled_head_mask",
            torch.tensor([name in enabled for name in schema.dimensions], dtype=torch.bool),
        )
        trained = schema.trained_class_mask or tuple(True for _ in range(schema.num_classes))
        self.register_buffer("trained_class_mask", torch.tensor(trained, dtype=torch.bool))
        self.text_parser = TextOperationParser(text_dim, hidden_dim, schema, dropout)
        # 操作专属缩放/偏置保留简单可解释状态特征，同时可以从排序监督中学习校正幅度。
        self.operation_scales = nn.Parameter(torch.ones(4))
        self.operation_biases = nn.Parameter(torch.zeros(4))
        self._head_index_tensors = tuple(
            torch.tensor(indices, dtype=torch.long) for indices in schema.head_indices
        )

    @property
    def num_trainable_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def _expand_attribute_mask(self, mask: torch.Tensor, batch: int) -> torch.Tensor:
        if mask.shape == (batch, self.schema.num_classes):
            flat = mask.bool()
        elif mask.shape == (batch, self.schema.num_heads):
            flat = torch.zeros(
                batch, self.schema.num_classes, dtype=torch.bool, device=mask.device
            )
            for index, class_indices in enumerate(self._head_index_tensors):
                flat[:, class_indices.to(mask.device)] = mask[:, index : index + 1].bool()
        else:
            raise ValueError("attribute_valid_mask 应为 [B,258] 或 [B,12]")
        return flat & self.trained_class_mask.to(flat.device).unsqueeze(0)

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
        """仅接收推理特征；真实属性/操作/候选标签只交给损失函数。"""
        if text_features.ndim != 2 or text_features.shape[-1] != self.text_dim:
            raise ValueError(f"text_features 应为 [B,{self.text_dim}]")
        batch = text_features.shape[0]
        if reference_attributes.shape != (batch, self.schema.num_classes):
            raise ValueError("reference_attributes 与 258 类词表不匹配")
        if candidate_attributes.ndim != 3 or candidate_attributes.shape[0] != batch:
            raise ValueError("candidate_attributes 应为 [B,K,258]")
        if candidate_attributes.shape[-1] != self.schema.num_classes:
            raise ValueError("candidate_attributes 与 258 类词表不匹配")
        if original_scores.shape != candidate_attributes.shape[:2]:
            raise ValueError("original_scores 应为 [B,K]")
        if candidate_valid_mask is None:
            candidate_valid_mask = torch.ones_like(original_scores, dtype=torch.bool)
        if candidate_valid_mask.shape != original_scores.shape:
            raise ValueError("candidate_valid_mask 应为 [B,K]")

        class_valid = self._expand_attribute_mask(attribute_valid_mask, batch)
        parsed = self.text_parser(text_features)
        batch_size, candidate_count = original_scores.shape
        reference = reference_attributes[:, None, :].expand(-1, candidate_count, -1)
        operation_probs = parsed["operation_probs"]
        confidence, predicted_operation = operation_probs.max(dim=-1)
        known_operation_probs = operation_probs[..., :UNSPECIFIED_INDEX]
        operation_confident = (
            (predicted_operation != UNSPECIFIED_INDEX)
            & (confidence >= self.operation_threshold)
        )
        enabled = self.enabled_head_mask.to(text_features.device)

        per_head_logits = []
        per_head_valid = []
        for head_index, (head, class_indices) in enumerate(
            zip(self.schema.heads, self._head_index_tensors)
        ):
            class_indices = class_indices.to(text_features.device)
            valid = class_valid.index_select(1, class_indices)
            ref = reference.index_select(2, class_indices)
            cand = candidate_attributes.index_select(2, class_indices)
            target_probs = parsed["value_probs"].index_select(1, class_indices)

            if self.training:
                # 软目标权重的分母包含所有预测类别，屏蔽目标的质量不会转给其他类别。
                target_weights = target_probs * valid.to(target_probs.dtype)
                target_mass = target_probs.sum(dim=-1, keepdim=True)
                normalized_target = target_weights / target_mass.clamp_min(1e-8)
                supported_target_confidence = target_weights.max(dim=-1).values
                target_confidence = torch.sigmoid(
                    (supported_target_confidence - self.target_threshold)
                    / self.soft_gate_temperature
                )
                has_target = valid.any(dim=-1)
            else:
                # 推理保留硬置信门控，分母包含达到阈值但被屏蔽的类，避免权重重分配。
                selected_all_targets = target_probs >= self.target_threshold
                selected_targets = selected_all_targets & valid
                target_weights = target_probs * selected_targets.to(target_probs.dtype)
                selected_mass = (
                    target_probs * selected_all_targets.to(target_probs.dtype)
                ).sum(dim=-1, keepdim=True)
                normalized_target = target_weights / selected_mass.clamp_min(1e-8)
                target_confidence = target_weights.max(dim=-1).values
                has_target = selected_targets.any(dim=-1)
            ref_target = (ref * normalized_target[:, None, :]).sum(dim=-1)
            cand_target = (cand * normalized_target[:, None, :]).sum(dim=-1)
            target_change = cand_target - ref_target

            # 四类操作使用不同的状态量。Add/Modify/Remove 只读取目标类，
            # 不比较颜色/图案头中未指定的其他类，避免把合法共现误作负例。
            # Modify 只奖励目标类候选分数和朝目标方向的正向变化。
            modify_state = (
                0.5 * cand_target + 0.5 * target_change.clamp_min(0.0)
            ) * target_confidence[:, None]
            add_state = target_change.clamp_min(0.0) * target_confidence[:, None]
            remove_state = (-target_change).clamp_min(0.0) * target_confidence[:, None]
            valid_float = valid[:, None, :].to(cand.dtype)
            valid_count = valid_float.sum(dim=-1).clamp_min(1.0)
            keep_similarity = 1.0 - (
                (cand - ref).abs() * valid_float
            ).sum(dim=-1) / valid_count
            operation_states = torch.stack(
                [modify_state, add_state, remove_state, keep_similarity], dim=-1
            )
            operation_states = (
                operation_states * self.operation_scales
                + self.operation_biases
            )
            operation_states = torch.tanh(operation_states)

            predicted_keep = predicted_operation[:, head_index] == KEEP_INDEX
            target_required = ~predicted_keep
            head_available = valid.any(dim=-1) & enabled[head_index]
            # Keep 的分数不依赖显式目标值；其他操作需要至少一个受支持目标类。
            operation_available = torch.stack(
                [has_target, has_target, has_target, torch.ones_like(has_target)], dim=-1
            )
            effective_operation_probs = (
                operation_probs[:, head_index, :4]
                * operation_available.to(operation_probs.dtype)
            )
            state_logits = (
                operation_states
                * effective_operation_probs[:, None, :]
            ).sum(dim=-1)
            if self.training:
                # 训练中按已知操作概率做条件混合，再用软操作置信度门控。
                known_mass = known_operation_probs[:, head_index].sum(dim=-1, keepdim=True)
                conditional_ops = known_operation_probs[:, head_index] / known_mass.clamp_min(1e-8)
                conditional_ops = conditional_ops * operation_available.to(conditional_ops.dtype)
                state_logits = (
                    operation_states * conditional_ops[:, None, :]
                ).sum(dim=-1)
                operation_gate = known_operation_probs[:, head_index].max(dim=-1).values
                state_logits = state_logits * head_available[:, None].to(state_logits.dtype)
                target_operation_mass = conditional_ops[:, :3].sum(dim=-1)
                keep_operation_mass = conditional_ops[:, KEEP_INDEX]
                support_relevance = (
                    target_operation_mass * target_confidence + keep_operation_mass
                ).clamp(max=1.0)
                soft_head_weight = (
                    operation_gate
                    * support_relevance
                    * head_available.to(operation_gate.dtype)
                )
                per_head_valid.append(soft_head_weight[:, None].expand(-1, candidate_count))
            else:
                head_supported = (
                    head_available
                    & operation_confident[:, head_index]
                    & (~target_required | has_target)
                )
                state_logits = state_logits * confidence[:, head_index, None]
                state_logits = state_logits * head_supported[:, None].to(state_logits.dtype)
                per_head_valid.append(head_supported[:, None].expand(-1, candidate_count))
            per_head_logits.append(state_logits)

        attribute_state_logits = torch.stack(per_head_logits, dim=-1)
        head_valid_mask = torch.stack(per_head_valid, dim=-1)
        if self.training:
            active_weight = head_valid_mask * candidate_valid_mask.to(
                head_valid_mask.dtype
            ).unsqueeze(-1)
            # 分母只累计软支持权重，低置信度总量小于 1 时仍抑制修正。
            denominator = active_weight.sum(dim=-1).clamp_min(1.0)
            delta = torch.tanh(
                (attribute_state_logits * active_weight).sum(dim=-1) / denominator
            )
        else:
            active = head_valid_mask.bool() & candidate_valid_mask.bool().unsqueeze(-1)
            denominator = active.to(attribute_state_logits.dtype).sum(dim=-1).clamp_min(1.0)
            delta = torch.tanh(
                (attribute_state_logits * active.to(attribute_state_logits.dtype)).sum(dim=-1)
                / denominator
            )
        scale = self.alpha if alpha is None else float(alpha)
        return {
            "scores": original_scores + scale * delta,
            "delta_scores": delta,
            "attribute_state_logits": attribute_state_logits,
            "attribute_satisfaction": torch.sigmoid(attribute_state_logits),
            "head_valid_mask": head_valid_mask.bool() if not self.training else head_valid_mask,
            "enabled_head_mask": enabled,
            "trained_head_mask": torch.tensor(
                [bool(self.trained_class_mask[list(indices)].any()) for indices in self.schema.head_indices],
                dtype=torch.bool,
                device=text_features.device,
            ),
            "effective_attribute_mask": class_valid,
            "trained_class_mask": self.trained_class_mask.to(text_features.device),
            "candidate_valid_mask": candidate_valid_mask.bool(),
            **parsed,
        }
