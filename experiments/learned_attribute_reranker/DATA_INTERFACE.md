# 数据与缓存接口

本说明定义真实数据进入重排序器的最小边界。正式划分和清洗标签未交付前，禁止训练入口生成替代监督或随机正式划分。

## 1. 词表与冻结模型

属性顺序只从 memberb 真实 `image_attribute_vocabulary.json` 读取。适配器核验 12 个维度顺序、全部 258 个 `attribute_id`、每头 `head_indices`、A/B 检查点中的 `schema` 和 `trained_class_mask`，并保留 12 个独立 sigmoid 输出。未训练类别同时在训练损失和推理有效掩码中屏蔽。

`memberb.root` 可指向包含 `inference/`、`vocabulary/`、`checkpoints/` 的分类头目录，也可指向含 `classification head/` 的 checkout 根目录。Kaggle 包布局不同，可用 `vocabulary_path`、`inference_file`、`checkpoint_paths.A/B` 显式指定，不要求挂载整个 Git 仓库。

Context-I2W 的官方 epoch_30 文件按 `src/eval_retrieval.py::load_model` 的结构加载：需包含 CLIP `state_dict` 和 `state_dict_img2text`。实现从该检查点重建 CLIP；`cir-model-weights` 仅指 memberb A/B 分类头包，不作为 CLIP 初始化文件。查询组成仍调用官方 `encode_image_tokens`、VTE/伪词映射和 `encode_text_img_retrieval`。参考图输入必须是图像，或与配置模型版本匹配的官方 VTE token 缓存；图库特征必须是匹配的 ViT-L/14 768 维特征。

## 2. 特征分片转换

`prepare_data.py` 可读取 `prepare_config.example.json` 所示配置。推荐 `shards_manifest` CSV 列：

| 列 | 含义 |
| --- | --- |
| `shard_id` | 原始分片号；配对排除 `00012` |
| `features` | `.npy`、`.npz` 或 `.pt` 特征文件 |
| `row_manifest` | 对应逐行索引 CSV |
| `feature_key` | 可选；默认 `features` |

每个分片索引 CSV 必须含 `idx,item_ID,feature_row`，可选 `image_path`。转换按清单顺序流式写入统一 `features.npy`，并输出 `row_manifest.csv`：

- `feature_row`：统一矩阵中的连续行号，从 0 开始。
- `source_feature_row`、`source_shard_row`、`shard_id`：来源映射。
- `idx` 与 `item_ID`：保留原始值；有效样本 ID 不得重复。
- `image_path`：如可用则保留，供真实 Context-I2W 查询编码。

默认要求恰好 19 个有效分片、排除 `00012` 后 37,952 行。测试或小规模接口验证可以显式覆盖期望值；正式配置不得下调。

## 3. 正式划分与行映射

原始划分可为 NPZ、JSON 或 CSV，并由 `split_index_field` 明确指定 `item_ID`、`idx` 或 `feature_row`。支持的常见形式：

- CSV：索引列 + `split` 或 `set` 列；如果含 `item_ID`、`idx`、`feature_row` 多列，会相互核验。
- JSON：`{"train": [...], "validation": [...], "test": [...]}`、逐行对象列表，或 canonical `{"format":"item_id_split_v1","assignments":{"item_ID":"train"}}`。
- NPZ：每个集合一个索引数组，或 `assignments` 与指定索引数组；同名索引字段长度须一致。

`convert_original_split` 将划分映射到 `item_ID`。映射要求与排除后的 row manifest 完全覆盖、互斥、无未知 ID；`idx`/`feature_row` 不唯一或映射字段矛盾时失败。若 `feature_row` 指每分片的原始行号且跨分片重复，应改用 `item_ID` 或全局唯一的 `idx`，不得猜测。缓存加载会再次核验 `cache_row`、`idx`、`item_ID`、`feature_row` 和候选 Top-K 索引。

特征以逐行精确哈希检查是否跨 train/validation/test 完全重复；发现重复时停止。该检查不尝试近似重复图像识别。

缓存生成把每条 query 的参考图和 Context-I2W Top-K gallery 限制在该 query 的正式集合中。标签不参与检索或候选预筛选。`CachedQueryDataset` 加载时再次检查参考图、Top-K 候选、`topk_indices` 和 row mapping 全部属于对应 split。

## 4. 12 头标签及来源

每个标签源必须声明 `source_type`：`real`、`deterministic_derived` 或 `clip_pseudo`。全局 NPZ 格式为：

- `item_ID [N]`
- `targets [N,258]`：已知项严格为 0/1
- `known_mask [N,258]`：显式布尔或 0/1
- `attribute_ids [258]`：必须与真实词表逐项同序

也支持原有逐头 NPZ：`item_ID` 加 `head_target_keys` 映射到各头 `[N,head_width]` 数组；通过 `head_attribute_ids_keys` 或配置中的 `head_attribute_ids` 显式声明每个数组的类别顺序；`head_known_mask_keys` 可逐头提供已知掩码。没有逐头掩码时必须显式声明 `positive_only`、`negative_labels_complete` 或 `unknown_value` 语义。缺少的属性头保留全未知，绝不默认当负例。

输出 `attribute_labels.npz` 含统一词表顺序的 `targets`、`known_mask`、`attribute_ids` 和逐类别 `label_source`：0 未知、1 真实、2 确定性派生、3 CLIP 伪标签。冲突合并优先级为真实 > 确定性派生 > 伪标签；同优先级冲突时报错。未出现的图像/类别维持未知。

缓存监督默认只使用真实与确定性派生标签：

```json
"supervision": {"label_source_types": ["real", "deterministic_derived"]}
```

如需弱伪标签，须显式配置加入 `clip_pseudo`。模拟操作查询只接受真实/确定性派生来源。

## 5. 模拟组合查询

`simulate_queries.py` 从同一正式集合内的图像对以及可靠已知标签构造 `Modify/Add/Remove/Keep` 文本和操作监督，优先处理袖长、领口、颜色与图案。属性状态没有可靠比较时排除该操作；不会把未知当负例。Modify 仅在两侧同头标签完整已知且均恰有一个正状态时由样本状态变化生成；颜色、图案等可共存属性不做互斥竞争。一个查询每个头只描述一个操作；未提及头不生成 Keep。

输出 CSV 每个 query 一行，至少含：

`query_id,reference_item_ID,caption1,caption2,split,dimension,operation,target_attribute_ids,keep_attribute_ids`

`target_item_ID_for_audit_only` 只用于审计，不被模型输入、检索候选或监督构造读取。Keep 可没有显式目标值；`keep_attribute_ids` 表示需保持的已知状态。相对描述若不能由可靠标签构造，不生成该查询。

## 6. 冻结特征缓存分组

`kaggle_cache.py` 生成可复用分片：

- `gallery/`：连续 `cache_row`、`idx`、`item_ID`、特征、A/B 属性分数和训练类 mask。
- `model_inputs/`：`text_features [B,768]`、`reference_attributes [B,258]`、`candidate_attributes [B,K,258]`、`original_scores [B,K]`、属性有效 mask、候选有效 mask 和全局 `topk_indices [B,K]`。不含真实标签、操作目标或候选满足标签。
- `mapping/`：query/ref/candidate IDs、query split；用于校验候选索引映射。
- `supervision/`：真实标签构造的操作和值监督、候选属性状态、候选满足状态与可比候选对 mask。
- `row_mapping.json`：连续 `cache_row`、原始 `idx`、item_ID、连续和来源 feature row、正式 split 映射。
- `metadata.json`：模型/词表/代码/特征/标签/划分/query 版本哈希、类别顺序和检索配置。

`model_inputs` 生成并落盘后才读取标签数组；监督写入独立目录。输入构造函数不接受任何标签参数。训练标签不得进入模型的有效类别 mask、检索排序或候选筛选。

## 7. 训练、选择与指标

`train.py` 只训练 `AttributeTransitionReranker`，优化器参数集合须与该模块全部可训练参数完全相同。配置支持 seed、CPU/CUDA、batch size、epoch、AdamW 学习率/weight decay、`alpha`、`lambda_text`、`lambda_attr`、早停和断点恢复。每 epoch 记录总损失、排序/文本/属性子损失、正负候选数量、有效排序对和各监督计数。零监督 batch 跳过并记数；整轮无监督时失败。

验证集上同时记录原始分数 (`alpha=0`) 和重排序结果：

- Top-1 属性满足率与其标签可判定覆盖率。
- 满足/违反候选成对排序准确率与候选对数量。
- Top-K 候选监督覆盖率及候选池满足率。

验证损失负责早停和最佳 checkpoint 选择；测试缓存只在选好最佳模型后评估一次。模拟特征上的这些属性监督指标不等于 FashionIQ Recall，也不代表真实图像性能。
