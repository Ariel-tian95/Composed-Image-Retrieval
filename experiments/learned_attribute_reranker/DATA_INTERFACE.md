# 数据接口约定

## 推理输入

| 字段 | 形状 | 说明 |
| --- | --- | --- |
| `text_features` | `[B, 768]` | 冻结 CLIP 对修改文本的特征；运行配置必须与 CLIP 检查点的 `text_projection` 输出维度一致。仓库默认 `ViT-L/14`，输出维度 768；其他 CLIP 型号需按检查点设置。 |
| `reference_attributes` | `[B, C]` | 冻结属性头按词表顺序拼接的原始分数。当前需求目标为 `C=258`。 |
| `candidate_attributes` | `[B, K, C]` | Top-K 候选的同序属性分数；K 可变，默认 100。 |
| `original_scores` | `[B, K]` | Context-I2W 原始相似度。 |
| `attribute_valid_mask` | `[B, C]` 或 `[B, H]` | 属性类别或整头是否有可靠分数；无效项不参与状态计算。 |
| `candidate_valid_mask` | `[B, K]` | 候选是否有效；无效候选保持原始分数。 |

`AttributeSchema.from_files()` 优先按词表声明的 `attribute_order` 读取每个头的 `classes` 和 `type`；旧词表没有该字段时保留 JSON `attributes` 原始顺序，形成扁平索引区间。若提供 `frozen_heads.json`，还会校验头顺序及 single/multi 类型。分类器现有预测 API 为按属性名分组的类别分数映射，数据适配器需按此顺序拼接为张量。分类头输出只作为未校准分数使用；模型不将属性分数解释为真实概率，也不硬过滤候选。

仓库当前可定位到的冻结接口与任务描述不一致：在 `context-i2w-guidance/attribute_recognition/` 下找到的清单包含 6 个头、167 类（category 82、color 20、sleeve_length 3、neckline 8、pattern 20、material_texture 34），而主仓库没有该分类器配置。故生产运行应传入确切的 12 头、258 类词表及冻结头配置；示例配置不会伪造该映射。模型实现按任意头数及类别数构造，测试使用合成的 12 头、258 类布局。

## 训练监督（仅传给损失）

训练 batch 除推理输入外，另由外部 iMaterialist 真实标签适配器构造监督字典。真实标签、文本操作标签和候选满足状态**不得传入** `AttributeTransitionReranker.forward()`。

- `candidate_satisfied [B,K]`、`candidate_supervision_mask [B,K]`：只用明确的外部真实标注构造满足/违反候选对；未知候选 mask 为 false。
- `operation_targets [B,H]`、`operation_mask [B,H]`：操作类别索引及监督掩码；操作顺序为 `Modify, Add, Remove, Keep, Unspecified`。
- `single_value_targets [B,H]`、`single_value_mask [B,H]`：互斥单标签头的类别索引及掩码。
- `multi_value_targets [B,H,Cmax]`、`multi_value_mask [B,H,Cmax]`：多标签头的 0/1 目标及逐类掩码；未知类必须 mask 掉。
- `attribute_satisfaction_targets [B,K,H]`、`attribute_satisfaction_mask [B,K,H]`：候选满足/违反状态及掩码；只有可由外部标签可靠判断的项目参与损失。
- `candidate_valid_mask [B,K]`：可选，与推理候选 mask 对齐。

## 输出

`scores [B,K]` 为 `original_scores + alpha * delta_scores`，`delta_scores` 限制于 `[-1,1]`。文本解析输出 `operation_logits/probs [B,H,5]`、`value_logits/probs [B,H,Cmax]`；损失函数单独接收真实监督。配置的 `alpha` 需在后续外部验证集确定。
