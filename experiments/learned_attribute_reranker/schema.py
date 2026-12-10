"""从既有词表读取属性头及类别顺序，不在模型代码中复制词表。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class AttributeHead:
    name: str
    classes: tuple[str, ...]
    kind: str

    def __post_init__(self) -> None:
        if not self.name or not self.classes:
            raise ValueError("属性头名称和类别列表不能为空")
        if self.kind not in {"single", "multi"}:
            raise ValueError(f"不支持的属性头类型：{self.kind}")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError(f"属性头 {self.name} 含重复类别")


@dataclass(frozen=True)
class AttributeSchema:
    heads: tuple[AttributeHead, ...]

    def __post_init__(self) -> None:
        if not self.heads:
            raise ValueError("属性词表至少需要一个属性头")
        names = [head.name for head in self.heads]
        if len(names) != len(set(names)):
            raise ValueError("属性头名称必须唯一")

    @property
    def num_heads(self) -> int:
        return len(self.heads)

    @property
    def num_classes(self) -> int:
        return sum(len(head.classes) for head in self.heads)

    @property
    def max_classes_per_head(self) -> int:
        return max(len(head.classes) for head in self.heads)

    @property
    def head_slices(self) -> tuple[slice, ...]:
        offset = 0
        result = []
        for head in self.heads:
            end = offset + len(head.classes)
            result.append(slice(offset, end))
            offset = end
        return tuple(result)

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, Any],
        frozen_heads: Mapping[str, Any] | None = None,
    ) -> "AttributeSchema":
        """按 JSON 对象原顺序解析现有 vocabulary.json 的 attributes。"""
        attributes = payload.get("attributes")
        if not isinstance(attributes, Mapping) or not attributes:
            raise ValueError("词表必须包含非空 attributes 对象")

        declared_order = payload.get("attribute_order")
        if declared_order is not None:
            if (
                not isinstance(declared_order, list)
                or not all(isinstance(name, str) for name in declared_order)
                or len(declared_order) != len(attributes)
                or set(declared_order) != set(attributes)
            ):
                raise ValueError("词表 attribute_order 必须恰好覆盖全部属性头")
            ordered_names = declared_order
        else:
            # 老版本词表没有 attribute_order 时，保留 JSON 对象的原始顺序。
            ordered_names = list(attributes)

        frozen_models = None
        if frozen_heads is not None:
            frozen_models = frozen_heads.get("models")
            if not isinstance(frozen_models, Mapping):
                raise ValueError("冻结头配置必须包含 models 对象")
            if list(frozen_models) != ordered_names:
                raise ValueError("冻结头顺序与词表顺序不一致")

        heads = []
        for name in ordered_names:
            record = attributes[name]
            if not isinstance(record, Mapping):
                raise ValueError(f"属性头 {name} 配置格式错误")
            classes = record.get("classes")
            if not isinstance(classes, list) or not all(isinstance(x, str) for x in classes):
                raise ValueError(f"属性头 {name} 缺少有序 classes 列表")
            kind = record.get("type")
            if frozen_models is not None:
                frozen_kind = frozen_models[name].get("type")
                if kind != frozen_kind:
                    raise ValueError(f"属性头 {name} 的词表类型与冻结配置不一致")
            heads.append(AttributeHead(name, tuple(classes), str(kind)))
        return cls(tuple(heads))

    @classmethod
    def from_files(
        cls,
        vocabulary_path: str | Path,
        frozen_heads_path: str | Path | None = None,
    ) -> "AttributeSchema":
        vocabulary = json.loads(Path(vocabulary_path).read_text(encoding="utf-8"))
        frozen = None
        if frozen_heads_path is not None:
            frozen = json.loads(Path(frozen_heads_path).read_text(encoding="utf-8"))
        return cls.from_mapping(vocabulary, frozen)
