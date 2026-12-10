# 可学习属性状态转移重排序器

阶段二交付可复用的冻结模型特征接口与训练缓存生成器；本目录不训练重排序器、不搜索超参数，也不运行 FashionIQ 评价。

## 结构与约束

- `model.py`：轻量文本解析器输出 `[B,12,5]` 操作 logits 和按真实词表顺序排列的 `[B,258]` 多标签值 logits。训练使用可微的操作/目标软门控；推理使用操作和目标置信阈值。Modify 只奖励目标状态及朝目标方向的正向变化；Add、Remove、Keep 分别使用增加、消失、一致性特征。
- `frozen_runtime.py`：从配置指定的官方 Context-I2W checkout 调用 `encode_image_tokens`、VTE 映射和 `encode_text_img_retrieval` 伪词回填；调用 memberb 官方 A/B `Predictor` 和现有有序适配器。原模型固定 `eval()`、关闭梯度，运行后检查冻结状态。
- `data_interface.py`：读入原始行映射、特征、显式属性 `known_mask` 和原始划分；构造分片缓存，并将推理输入、监督和 ID 映射写入不同目录。
- `kaggle_cache.py`：Kaggle 可执行缓存入口，只做特征/标签接口适配和缓存生成。

12 头词表快照来源于 `memberb` commit `55509218fa665979e2fe6e378e1b44c1325f884c`；A/B 测试从该分支读取官方检查点和推理实现。训练参数量为 157,510。

重排序输入维度为文本 `[B,768]`、参考属性 `[B,258]`、Top-K 候选属性 `[B,K,258]`、Context-I2W 相似度 `[B,K]`、静态分类头有效 mask `[B,258]` 和候选 mask `[B,K]`。K 可配置。`alpha=0` 原样返回初始得分。未校准 sigmoid 分数仅作为相对状态特征。

同一属性头每个查询目前只监督一个主操作；一个头内同时要求多个不同操作时缓存生成会报错，数据准备端应先标未知/排除。颜色、图案等共存属性不做非目标类别竞争。Keep 使用明确标注的 `keep_attribute_ids`，不需要目标值。

## Kaggle 配置与运行

把 [config.example.json](config.example.json) 中的 `${...}` 环境变量指向 Kaggle 输入挂载、`cir-model-weights` 中的 CLIP 初始权重、独立官方 epoch 30 检查点、`memberb` checkout 和可写缓存目录。配置记录的来源为 `monica123444/imaterialist-features`、`monica123444/cir-model-weights` 和独立 epoch 30 数据集；本地路径不写入代码。

```shell
python -m experiments.learned_attribute_reranker.kaggle_cache --config /path/to/config.json
```

入口要求原始 12 头划分文件和显式 query 操作标注。缺任一文件时停止，不生成随机或替代正式划分；原始划分 JSON 原样复制到缓存，query 的可选 `split` 也保存在 mapping 中。缓存可按 batch 续跑；模型、检查点、词表、数据、划分或 query 标注哈希不匹配时拒绝复用。

## 测试

在仓库根目录运行：

```shell
python -m unittest discover -s experiments/learned_attribute_reranker/tests -v
```

测试覆盖真实 memberb A/B 检查点接口、真实词表顺序、软门控梯度、官方 Context-I2W 方法调用约定、冻结状态、标签未知掩码和缓存行映射。模拟特征只验证接口及代码逻辑，不代表真实图像准确率或检索性能。

详细文件格式和隔离规则见 [DATA_INTERFACE.md](DATA_INTERFACE.md)。
