# 数据接口

## 冻结分类器适配

外部资源路径来自 `memberb` 分支：

- `classification head/vocabulary/image_attribute_vocabulary.json`
- `classification head/checkpoints/attribute_heads_A.pt` 或 `attribute_heads_B.pt`
- `classification head/inference/inference_12_heads.py`

用词表和所选 A/B 检查点构造 `MemberBAttributeAdapter`。它会严格核验 12 个 dimension、258 个有序 `attribute_id`、`keys`、逐头 `head_indices`、`trained_class_mask` 和线性层参数形状。推理侧调用官方 `Predictor.predict_from_features()`，再将结果传给 `adapter.flatten_prediction()`。

分类器特征输入为归一化 CLIP ViT-L/14 `[N,768]`。每个头返回 `attribute_names`、`attribute_ids`、`scores [N,头类别数]`、`trained_class_mask` 和未校准标记。所有类别是独立 sigmoid 分数，可共存；不进行头内 softmax。B 的 258 类中有 256 类受过训练，静态 mask 必须广播到参考图和所有候选图。

`head_indices` 将分头输出映射回全局词表位置。例如 dimension 顺序是 category、color、sleeve_length、sleeve_style、strap_style、neckline、pattern、material、texture、decorative_details、fit、garment_length；全局词表顺序则不是这个头顺序。缓存时保存 adapter 输出的 `[N,258]`，不要自行按头拼接。

## 重排序器推理输入

| 字段 | 形状 | 说明 |
| --- | --- | --- |
| `text_features` | `[B,768]` | 冻结 CLIP 的修改文本特征。 |
| `reference_attributes` | `[B,258]` | adapter 展平的参考图分数。 |
| `candidate_attributes` | `[B,K,258]` | 同词表顺序的 Top-K 候选分数，K 可变。 |
| `original_scores` | `[B,K]` | Context-I2W 原始相似度。 |
| `attribute_valid_mask` | `[B,258]` 或 `[B,12]` | 样本有效性 mask；模型再与所选 A/B 检查点的训练类别 mask 相交。 |
| `candidate_valid_mask` | `[B,K]` | 候选有效 mask。 |

memberb 分类分数不校准为真实概率；本模块直接将其作为未校准相对状态特征。`alpha=0` 时原样恢复初始分数。训练缓存建议同时记录词表版本/哈希、A 或 B 检查点标识、Top-K 候选 ID、冻结文本/属性分数和有效掩码。

## 仅供损失函数使用的监督

监督由外部 iMaterialist 适配器提供，只传给 `compute_reranker_losses()`，不可放入前向输入或特征缓存：

- `candidate_satisfied [B,K]` 与 `candidate_supervision_mask [B,K]`：明确满足/违反标注；未知位置 mask 为 false。
- 可选 `candidate_pair_mask [B,K,K]`：只允许比较的有序正候选/负候选对。
- `operation_targets [B,12]`、`operation_mask [B,12]`：每头一个操作标签和掩码，顺序为 Modify、Add、Remove、Keep、Unspecified。
- `value_targets [B,258]`、`value_mask [B,258]`：逐类多标签 0/1 目标及掩码；训练和推理都会屏蔽未训练类。
- `attribute_satisfaction_targets [B,K,12]`、`attribute_satisfaction_mask [B,K,12]`：只有可由外部真实标签判定的候选状态参与 Attribute Loss。
- 可选 `candidate_valid_mask [B,K]`：与前向候选 mask 对齐。

真实属性来源的缺失值、非穷尽标签和无法可靠判定状态必须 mask 掉，不按负例处理。当前真实词表没有声明互斥类别组，因此属性值损失使用逐类 BCE；只有未来监督源明确给出互斥子集时，才能另加单标签 CE。
