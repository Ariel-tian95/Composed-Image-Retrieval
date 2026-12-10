# 可学习属性状态转移重排序器

本实验在 Context-I2W Top-K 初始排序之后增加轻量 PyTorch 模块。Context-I2W、CLIP 和既有属性分类器保持冻结；模型只消费 CLIP 文本向量、参考图/候选图的冻结属性分数、初始相似度及有效掩码。真实标签只流入 `losses.py`，不进入前向接口。

## 架构

1. `TextOperationParser` 用小型 MLP 将冻结文本向量映射为每个属性头的五类软操作分布，以及按词表头类型生成的目标值分布/多标签值。
2. `AttributeTransitionReranker` 比较参考/候选属性原始分数、目标类相对间隔和状态变化，经共享轻量状态打分器产生每头约束分数，并做有界残差：`S_final = S_original + alpha * delta_S`，其中 `delta_S ∈ [-1,1]`。
3. `losses.py` 提供带严格掩码的 pairwise ranking、操作/目标值损失和属性满足状态损失。单标签头用交叉熵，多标签头用 BCE；全掩码时返回可反向传播的零损失。

未指定操作不默认保持参考属性。推理时低置信度或预测为 `Unspecified` 的头不修正排序；属性类别无效、头被禁用或候选无效时也不修正对应分数。所有有效类别与头边界均从调用方提供的既有词表读取。

## 维度和配置

- 文本向量默认为 768 维，对应仓库默认 `ViT-L/14` 的 CLIP 投影输出；其他模型按实际检查点维度设置 `text_dim`。
- 属性类别数由词表自动推导；目标接口为 12 头、258 类。Top-K 维度 K 不固定。
- 默认隐藏层 128、`alpha=0.2`、dropout 0.1；alpha 需留待外部验证集校准。
- `enabled_heads` 可以只开启有可靠监督的头。完整字段见 `config.example.json` 和 `DATA_INTERFACE.md`。

工作区当前可见的冻结头清单只有 6 头/167 类，且不在主仓库中。实现没有把这份词表冒充为 12 头/258 类；接入训练前需提供正确的词表、头配置和 iMaterialist 数据适配器。

## 运行最小模拟测试

在含 PyTorch 的 Python 环境中，从本目录的父目录运行：

```bash
python -m unittest discover -s experiments/learned_attribute_reranker/tests -v
```

测试使用固定种子和合成词表/分数，仅验证张量、损失、梯度及一个确定性约束案例，不表示真实检索性能提升。真实训练入口和外部数据读取不属于阶段一。
