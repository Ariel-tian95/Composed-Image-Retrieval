"""FashionIQ 12 头词表解析及检查点顺序校验。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class AttributeHead:
    """一个可多标签共存的属性维度；indices 指向全局 258 类张量。"""

    name: str
    indices: tuple[int, ...]
    attribute_ids: tuple[str, ...]
    values: tuple[str, ...]
    semantics: str


@dataclass(frozen=True)
class AttributeSchema:
    """保留全局词表顺序和每个头在扁平输出中的真实索引。"""

    dimensions: tuple[str, ...]
    attribute_ids: tuple[str, ...]
    values: tuple[str, ...]
    attribute_dimensions: tuple[str, ...]
    head_indices: tuple[tuple[int, ...], ...]
    trained_class_mask: tuple[bool, ...] | None = None
    vocabulary_version: str = ""

    def __post_init__(self) -> None:
        count = len(self.attribute_ids)
        if not self.dimensions or count == 0:
            raise ValueError("属性词表不能为空")
        if len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError("属性头名称必须唯一")
        if len(self.values) != count or len(self.attribute_dimensions) != count:
            raise ValueError("attribute_ids、values 与 dimension 数量必须一致")
        if len(set(self.attribute_ids)) != count:
            raise ValueError("attribute_ids 必须唯一")
        if len(self.head_indices) != len(self.dimensions):
            raise ValueError("head_indices 必须与属性头一一对应")
        flattened = [index for indices in self.head_indices for index in indices]
        if sorted(flattened) != list(range(count)):
            raise ValueError("head_indices 必须无重复且完整覆盖全局类别索引")
        for name, indices in zip(self.dimensions, self.head_indices):
            if not indices or any(self.attribute_dimensions[i] != name for i in indices):
                raise ValueError(f"属性头 {name} 的索引与词表 dimension 不匹配")
        if self.trained_class_mask is not None:
            if len(self.trained_class_mask) != count or not all(
                isinstance(value, bool) for value in self.trained_class_mask
            ):
                raise ValueError("trained_class_mask 必须是与类别数相同的布尔向量")

    @property
    def num_heads(self) -> int:
        return len(self.dimensions)

    @property
    def num_classes(self) -> int:
        return len(self.attribute_ids)

    @property
    def heads(self) -> tuple[AttributeHead, ...]:
        return tuple(
            AttributeHead(
                name=name,
                indices=indices,
                attribute_ids=tuple(self.attribute_ids[i] for i in indices),
                values=tuple(self.values[i] for i in indices),
                semantics="partial_multilabel_hierarchical",
            )
            for name, indices in zip(self.dimensions, self.head_indices)
        )

    @classmethod
    def from_memberb_vocabulary(
        cls,
        vocabulary: Mapping[str, Any],
        checkpoint_schema: Mapping[str, Any] | None = None,
        trained_class_mask: list[bool] | tuple[bool, ...] | None = None,
    ) -> "AttributeSchema":
        dimensions_data = vocabulary.get("dimensions")
        attributes = vocabulary.get("attributes")
        if not isinstance(dimensions_data, list) or not isinstance(attributes, list):
            raise ValueError("memberb 词表须包含 dimensions 和有序 attributes 列表")
        dimensions = tuple(item.get("name") for item in dimensions_data)
        if not all(isinstance(name, str) for name in dimensions):
            raise ValueError("每个 dimension 必须有字符串 name")
        ids, values, attribute_dimensions = [], [], []
        for record in attributes:
            if not isinstance(record, Mapping):
                raise ValueError("attributes 中的每一项必须是对象")
            attribute_id = record.get("attribute_id")
            value = record.get("value")
            dimension = record.get("dimension")
            if not all(isinstance(item, str) and item for item in (attribute_id, value, dimension)):
                raise ValueError("attribute 需要非空 attribute_id、value 和 dimension")
            if dimension not in dimensions:
                raise ValueError(f"词表中出现未知 dimension：{dimension}")
            ids.append(attribute_id)
            values.append(value)
            attribute_dimensions.append(dimension)

        derived_head_indices = {
            dimension: [index for index, item in enumerate(attribute_dimensions) if item == dimension]
            for dimension in dimensions
        }
        for item in dimensions_data:
            dimension = item["name"]
            declared_values = item.get("values")
            actual_values = [values[index] for index in derived_head_indices[dimension]]
            if declared_values is not None and declared_values != actual_values:
                raise ValueError(f"词表 dimensions[{dimension}].values 与 attributes 顺序不一致")

        head_indices = derived_head_indices
        if checkpoint_schema is not None:
            checkpoint_dimensions = checkpoint_schema.get("dimensions")
            checkpoint_attributes = checkpoint_schema.get("attributes")
            checkpoint_keys = checkpoint_schema.get("keys")
            checkpoint_heads = checkpoint_schema.get("head_indices")
            if checkpoint_dimensions != list(dimensions):
                raise ValueError("检查点 dimensions 顺序与词表不一致")
            if not isinstance(checkpoint_attributes, list) or checkpoint_attributes != attributes:
                raise ValueError("检查点 attributes 内容/顺序与真实词表不一致")
            if checkpoint_keys != ids:
                raise ValueError("检查点 keys 顺序与词表 attribute_ids 不一致")
            if not isinstance(checkpoint_heads, Mapping) or list(checkpoint_heads) != list(dimensions):
                raise ValueError("检查点 head_indices 头顺序与词表不一致")
            for dimension in dimensions:
                indices = checkpoint_heads[dimension]
                if indices != derived_head_indices[dimension]:
                    raise ValueError(f"检查点 head_indices[{dimension}] 与真实词表边界不一致")
            head_indices = {name: list(checkpoint_heads[name]) for name in dimensions}

        return cls(
            dimensions=dimensions,
            attribute_ids=tuple(ids),
            values=tuple(values),
            attribute_dimensions=tuple(attribute_dimensions),
            head_indices=tuple(tuple(head_indices[name]) for name in dimensions),
            trained_class_mask=(tuple(trained_class_mask) if trained_class_mask is not None else None),
            vocabulary_version=str(vocabulary.get("version", "")),
        )

    @classmethod
    def from_files(cls, vocabulary_path: str | Path) -> "AttributeSchema":
        payload = json.loads(Path(vocabulary_path).read_text(encoding="utf-8"))
        return cls.from_memberb_vocabulary(payload)
