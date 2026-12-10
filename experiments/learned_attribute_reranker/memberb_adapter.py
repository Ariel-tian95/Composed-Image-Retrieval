"""兼容 memberb 分支 12 头检查点和 inference_12_heads.Predictor 输出。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import torch

from .schema import AttributeSchema


class MemberBAttributeAdapter:
    """校验真实词表/A-B 检查点并按全局 attribute_id 顺序拼接分数。"""

    def __init__(
        self,
        schema: AttributeSchema,
        trained_class_mask: tuple[bool, ...],
        experiment: str,
    ) -> None:
        self.schema = schema
        self.trained_class_mask = torch.tensor(trained_class_mask, dtype=torch.bool)
        self.experiment = experiment

    @classmethod
    def from_files(
        cls,
        vocabulary_path: str | Path,
        checkpoint_path: str | Path,
        expected_experiment: str | None = None,
    ) -> "MemberBAttributeAdapter":
        vocabulary = json.loads(Path(vocabulary_path).read_text(encoding="utf-8"))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        return cls.from_checkpoint(vocabulary, checkpoint, expected_experiment)

    @classmethod
    def from_checkpoint(
        cls,
        vocabulary: Mapping[str, Any],
        checkpoint: Mapping[str, Any],
        expected_experiment: str | None = None,
    ) -> "MemberBAttributeAdapter":
        experiment = checkpoint.get("experiment")
        if experiment not in {"A", "B"}:
            raise ValueError("只接受 memberb 的 A/B 冻结检查点")
        if expected_experiment is not None and experiment != expected_experiment:
            raise ValueError(f"期望模型 {expected_experiment}，实际为 {experiment}")
        checkpoint_schema = checkpoint.get("schema")
        if not isinstance(checkpoint_schema, Mapping):
            raise ValueError("检查点缺少 schema")
        trained = checkpoint.get("trained_class_mask")
        if not isinstance(trained, (list, tuple)) or not all(isinstance(x, bool) for x in trained):
            raise ValueError("检查点 trained_class_mask 必须是布尔列表")

        schema = AttributeSchema.from_memberb_vocabulary(
            vocabulary,
            checkpoint_schema=checkpoint_schema,
            trained_class_mask=trained,
        )
        expected_trained_count = {"A": 206, "B": 256}[experiment]
        if sum(trained) != expected_trained_count:
            raise ValueError(
                f"检查点 {experiment} 训练类别数不符：{sum(trained)} != {expected_trained_count}"
            )
        feature_encoder = str(checkpoint.get("feature_encoder", ""))
        if "768" not in feature_encoder or "ViT-L/14" not in feature_encoder:
            raise ValueError("检查点特征接口不是冻结的 ViT-L/14 768 维特征")

        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, Mapping):
            raise ValueError("检查点缺少 state_dict")
        expected_shapes: dict[str, tuple[int, ...]] = {}
        for head in schema.heads:
            width = len(head.indices)
            expected_shapes.update(
                {
                    f"heads.{head.name}.0.weight": (256, 768),
                    f"heads.{head.name}.0.bias": (256,),
                    f"heads.{head.name}.3.weight": (width, 256),
                    f"heads.{head.name}.3.bias": (width,),
                }
            )
        if set(state_dict) != set(expected_shapes):
            raise ValueError("检查点 state_dict 参数名与 12 头推理模型不兼容")
        for name, shape in expected_shapes.items():
            tensor = state_dict[name]
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
                raise ValueError(f"检查点参数形状不兼容：{name}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"检查点参数包含 NaN/Inf：{name}")
        return cls(schema, tuple(trained), experiment)

    @classmethod
    def from_predictor(cls, vocabulary: Mapping[str, Any], predictor: Any) -> "MemberBAttributeAdapter":
        """适配官方推理模块已加载的 Predictor，不复制或更新其权重。"""
        schema_data = getattr(predictor, "schema", None)
        trained = getattr(predictor, "trained", None)
        experiment = getattr(predictor, "experiment", None)
        if not isinstance(schema_data, Mapping) or trained is None:
            raise ValueError("Predictor 缺少 schema/trained 元数据")
        if isinstance(trained, torch.Tensor):
            trained = trained.detach().cpu().tolist()
        return cls.from_checkpoint(
            vocabulary,
            {
                "schema": schema_data,
                "trained_class_mask": trained,
                "experiment": experiment,
                "feature_encoder": "official Context-I2W CLIP ViT-L/14, 768D normalized features",
                "state_dict": predictor.model.state_dict(),
            },
            expected_experiment=experiment,
        )

    def flatten_prediction(self, per_head: Mapping[str, Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        """将官方分头分数映射回词表 attribute_ids 次序。"""
        if list(per_head) != list(self.schema.dimensions):
            raise ValueError("推理输出属性头顺序与检查点 dimensions 不一致")
        batch_size: int | None = None
        flat: torch.Tensor | None = None
        for head in self.schema.heads:
            result = per_head[head.name]
            if result.get("scores_are_calibrated_probabilities") is not False:
                raise ValueError("memberb 分数未校准，必须按未校准分数处理")
            if list(result.get("attribute_ids", [])) != list(head.attribute_ids):
                raise ValueError(f"{head.name} 的 attribute_ids 顺序不匹配")
            if list(result.get("attribute_names", [])) != list(head.values):
                raise ValueError(f"{head.name} 的 attribute_names 顺序不匹配")
            local_trained = result.get("trained_class_mask")
            expected_local = self.trained_class_mask[list(head.indices)].tolist()
            if list(local_trained or []) != expected_local:
                raise ValueError(f"{head.name} 的 trained_class_mask 与检查点不一致")
            scores = torch.as_tensor(result.get("scores"), dtype=torch.float32)
            if scores.ndim != 2 or scores.shape[1] != len(head.indices):
                raise ValueError(f"{head.name} 分数形状不符合 [B,{len(head.indices)}]")
            if not torch.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                raise ValueError(f"{head.name} sigmoid 分数超出有限 [0,1] 范围")
            if batch_size is None:
                batch_size = scores.shape[0]
                flat = torch.zeros(batch_size, self.schema.num_classes, dtype=torch.float32)
            elif scores.shape[0] != batch_size:
                raise ValueError("各属性头的 batch 维度不一致")
            indices = torch.tensor(head.indices, dtype=torch.long)
            flat[:, indices] = scores

        assert flat is not None and batch_size is not None
        class_mask = self.trained_class_mask.unsqueeze(0).expand(batch_size, -1).clone()
        return {
            "scores": flat,
            "trained_class_mask": self.trained_class_mask.clone(),
            "attribute_valid_mask": class_mask,
            "scores_are_calibrated_probabilities": torch.tensor(False),
        }
