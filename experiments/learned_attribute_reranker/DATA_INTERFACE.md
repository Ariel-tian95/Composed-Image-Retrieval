# 数据与缓存接口

本说明定义真实数据进入重排序器的最小边界。正式划分和清洗标签未交付前，禁止训练入口生成替代监督或随机正式划分。

## 1. 词表与冻结模型

属性顺序只从 memberb 真实 `image_attribute_vocabulary.json` 读取。适配器核验 12 个维度顺序、全部 258 个 `attribute_id`、每头 `head_indices`、A/B 检查点中的 `schema` 和 `trained_class_mask`，并保留 12 个独立 sigmoid 输出。未训练类别同时在训练损失和推理有效掩码中屏蔽。

本次资源核验中，`attribute_labels.npz.attribute_ids` 与 memberb 分支词表逐项相同。模型实际头顺序及全局类别区间如下；头顺序不能由类别区间排序代替：

| 头名 | 类别数 | 全局索引 |
| --- | ---: | ---: |
| category | 106 | 0–105 |
| color | 29 | 106–134 |
| sleeve_length | 6 | 232–237 |
| sleeve_style | 3 | 238–240 |
| strap_style | 6 | 241–246 |
| neckline | 12 | 190–201 |
| pattern | 30 | 202–231 |
| material | 29 | 161–189 |
| texture | 11 | 247–257 |
| decorative_details | 19 | 135–153 |
| fit | 3 | 154–156 |
| garment_length | 4 | 157–160 |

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

### 已整理资源包

交接包已经包含合并后的 `resources/step1/valid_features.npy [37952,768] float32`，以及根目录的 `original_split.csv` 和 `attribute_labels.npz`。可在 `prepare_config.example.json` 中配置 `data.resource_bundle`，直接调用 `import_prepared_handoff_bundle`；此路径不重新拼分片或重新编码特征，输出 manifest、canonical split、来源标准化标签和输入哈希 metadata。

`original_split.csv` 字段为 `item_ID,idx,feature_row,split,source_shard,source_row`。`feature_row` 是 `valid_features.npy` 的连续零起始行号，`idx` 是保留的历史采样索引：因分片 `00012` 的 2,048 行为空，`idx=24576..26623` 缺失；`feature_row>=24576` 时 `idx=feature_row+2048`。两个索引不能互换。正式划分为 train 30,334、val 3,784、test 3,783、excluded 51；`excluded` 记录保留映射和标签审计，但从查询和三个候选图库中排除。

`resources/step3a/safe_split_indices.npz` 中的 `train/val/test/excluded` 数组也按 `feature_row` 索引；导入器逐集合核验它与 CSV 完全一致，并要求无交叠且覆盖全部 37,952 行。不得将这些数组当作历史 `idx` 使用。

交接包报告 `excluded` 的 51 行来自 16 个跨集合完全重复组；过滤这些记录后剩余跨集合完全相同特征对为 0。近重复风险仍存在：审计曾在跨集合特征对中发现余弦相似度不低于 0.98 的候选，现有接口只做完全相同向量检查，不据此自动移除近重复。

## 3. 正式划分与行映射

原始划分可为 NPZ、JSON 或 CSV，并由 `split_index_field` 明确指定 `item_ID`、`idx` 或 `feature_row`。支持的常见形式：

- CSV：索引列 + `split` 或 `set` 列；如果含 `item_ID`、`idx`、`feature_row` 多列，会相互核验。
- JSON：`{"train": [...], "validation": [...], "test": [...]}`、逐行对象列表，或 canonical `{"format":"item_id_split_v1","assignments":{"item_ID":"train"}}`。
- NPZ：每个集合一个索引数组，或 `assignments` 与指定索引数组；同名索引字段长度须一致。

`convert_original_split` 将划分映射到 `item_ID`。映射要求与 row manifest 完全覆盖、互斥、无未知 ID；train/val/test 为 canonical 集合，`excluded` 只用于保留交接映射。`idx`/`feature_row` 不唯一或映射字段矛盾时失败。若 `feature_row` 指每分片的原始行号且跨分片重复，应改用 `item_ID` 或全局唯一的 `idx`，不得猜测。缓存加载会再次核验 `cache_row`、`idx`、`item_ID`、`feature_row` 和候选 Top-K 索引。`excluded` 不得作为 query reference，也不进入任一 split 的 Top-K gallery。

特征以逐行精确哈希检查是否跨 train/validation/test 完全重复；发现重复时停止。已标注 `excluded` 的行不参与图库和重复拒绝判断，但仍留在来源清单。该检查不尝试近似重复图像识别。

缓存生成把每条 query 的参考图和 Context-I2W Top-K gallery 限制在该 query 的正式集合中。标签不参与检索或候选预筛选。`CachedQueryDataset` 加载时再次检查参考图、Top-K 候选、`topk_indices` 和 row mapping 全部属于对应 split。

## 4. 12 头标签及来源

每个标签源必须声明 `source_type`：`real`、`deterministic_derived` 或 `clip_pseudo`。全局 NPZ 格式为：

- `item_ID [N]`
- `targets [N,258]`：已知项严格为 0/1
- `known_mask [N,258]`：显式布尔或 0/1
- `attribute_ids [258]`：必须与真实词表逐项同序

也支持原有逐头 NPZ：`item_ID` 加 `head_target_keys` 映射到各头 `[N,head_width]` 数组；通过 `head_attribute_ids_keys` 或配置中的 `head_attribute_ids` 显式声明每个数组的类别顺序；`head_known_mask_keys` 可逐头提供已知掩码。没有逐头掩码时必须显式声明 `positive_only`、`negative_labels_complete` 或 `unknown_value` 语义。缺少的属性头保留全未知，绝不默认当负例。

输出 `attribute_labels.npz` 含统一词表顺序的 `targets`、`known_mask`、`attribute_ids` 和逐类别 `label_source`：0 未知、1 真实、2 确定性派生、3 CLIP 伪标签。交接包原字段 `source_code` 使用同一编码；导入器验证后同时保留 `source_code` 并标准化为 `label_source`。冲突合并优先级为真实 > 确定性派生 > 伪标签；同优先级冲突时报错。未出现的图像/类别维持未知。

交接包 `known_mask` 只有 198,596 个已知位置，且全为正标签；剩余 9,593,020 个位置未知，不能把其中的零值视为负例。来源计数为直接真实 195,590、确定性语义派生 3,006、CLIP 伪标签 0。`active_class_mask` 保留全部 258 个词表位置，其中 `category::Maternity` 与 `color::Clear` inactive；模型 A/B 的 `trained_class_mask` 仍以对应真实检查点为准，不能用标签包的 active mask 替代。

| 划分 | 行数 | source_code=1 直接 | source_code=2 派生 | 已知正标签位置 |
| --- | ---: | ---: | ---: | ---: |
| train | 30,334 | 156,438 | 2,418 | 158,856 |
| val | 3,784 | 19,369 | 278 | 19,647 |
| test | 3,783 | 19,478 | 310 | 19,788 |
| excluded | 51 | 305 | 0 | 305 |

缓存监督默认只使用真实与确定性派生标签：

```json
"supervision": {"label_source_types": ["real", "deterministic_derived"]}
```

如需弱伪标签，须显式配置加入 `clip_pseudo`。模拟操作查询只接受真实/确定性派生来源。

## 5. 模拟组合查询

`simulate_queries.py` 保留由可靠标签构造 `Modify/Add/Remove/Keep` 的通用接口，并使用固定随机种子和有界采样。首轮配置使用 `conditional_contrast_only=true` 与 `simulated_dimensions=["sleeve_length"]`，只生成条件袖长 `Modify`；按目标状态轮转，使各 split 限额内的三个目标状态计数之差不超过 1。该配置不会移除 neckline、color、pattern 的通用接口，后续可改配置扩展。

生成器输出的 `query_statistics.json` 包含每集合条件记录数、来源袖长状态数、实际生成的 Modify 数与目标袖长状态分布。本地真实查询产物保存在 `results/conditional_sleeve_modify_20261211/`，其中 CSV 查询不含目标图或分类器预测作为真值。

交接包另有 `derived_contrast_supervision.parquet`，字段为 `feature_index,item_ID,source_positive,reliable_contrast_classes,scope,source_weight,loss,safe_split`，原始 18,976 行全部属于 train。原 `train_12_heads.py::core_targets(y, core)` 在 `core=[Sleeveless, Short Sleeves, Long Sleeved]` 上仅保留 `sum(y[:, core]) == 1` 的行，零个或多个正类返回 `-1`；`gt_train/gt_val` 由真实/确定性派生正例组成。准备阶段根据这个规则重建 train 记录，并逐项比较其 `feature_index/item_ID/source_positive/对照类/scope/split` 与 parquet，必须得到 18,976 条完全相同的记录。随后在原 `training_arrays.val` 和 `safe_split_indices.test` 中独立应用同一唯一正类条件；test 正类只从 `attribute_labels.npz` 的真实/确定性派生来源读取。结果为 train 18,976、validation 2,333、test 2,347 条条件监督记录。任何记录都只覆盖三个声明袖长状态，不表示袖长其他状态、颜色、图案或领口为负类；未跨集合借记录、未重分集合、未使用分类器预测。每个合格参考状态可构造两个目标态 `Modify`，原训练集合计最多 37,952 条。

交接包原始逐图标签中的已知状态仍只有正例，普通标签路径不能因此把未知项当作负例。验证和测试袖长条件记录由三类范围内的唯一可信正类独立构造；这些局部对照只为同一 split 的袖长 `Modify` 监督使用。查询生成的实际记录与分布见 `query_statistics.json`，候选池里的有效满足/违反状态及排序对数量需等 Context-I2W Top-K 缓存生成后再统计。

输出 CSV 每个 query 一行，至少含：

`query_id,reference_item_ID,caption1,caption2,split,dimension,operation,target_attribute_ids,keep_attribute_ids`

`target_item_ID_for_audit_only` 只用于审计，不被模型输入、检索候选或监督构造读取。Keep 可没有显式目标值；`keep_attribute_ids` 表示需保持的已知状态。相对描述若不能由可靠标签构造，不生成该查询。

查询构造使用按 split、attribute_id 及可靠状态分组的有界采样，不生成 `N×N` 全量有序图片对。配置支持每个 split 独立的 `max_queries_by_split` 和 `max_pair_samples_by_split`，并使用固定种子；配对时优先要求两侧都已观察到类别时类别相同，再按其他已观察支持属性的 Jaccard 重合度排序。查询参考图与 `target_item_ID_for_audit_only` 必须在同一正式 split，反向图像对校验不会跨集合。审计目标图仅辅助构造/复核，任何目标图均不被缓存逻辑当成唯一正确检索结果。

在当前真实标签中 `known_mask=true` 的全部位置都是正例，已知负例数为 0。因而通用 Add/Remove 必须等具体属性出现可依赖的已知 0 后才能生成；图片没有该属性标注仍为未知。通用 Modify 仍要求该头完整可靠已知、且仅一个状态为正。袖长三类条件监督走独立路径，只对自身记录内的三个类别添加局部状态，不将这种互斥关系推广到另外三个袖长类别、颜色、图案或领口。

`reference_manifest_output` 可选地写出去重参考图清单：

`item_ID,idx,feature_row,shard_id,split,query_id,query_ids`

每个 item_ID 一行；`query_ids` 为该参考图的 JSON 数组，`query_id` 保存排序后第一个关联查询以兼容逐行工具。`restore_reference_images.py` 读取此清单，按 ID 分批调用 Hugging Face Dataset Viewer `/filter` 获取 `image.src`，只下载请求的参考图片至 `{item_ID}.jpg`，并为每个下载记录来源行号和原始索引。请求 ID 若未完整命中则失败，不替换样本。可用 Hugging Face token 环境变量 `HF_TOKEN` 访问需要凭据的数据集；公开 Marqo 数据集无需 token。大 Parquet 的 Viewer 可能返回部分索引，所以恢复前应检查脚本报告和缺失列表。

Context-I2W 检索对每条 query 使用其 split 的完整合法图库；Top-K 排序后会排除 query reference 本身。对同一 split 中其他不同 item_ID 的重复向量，不因特征相似而认定为相同图片；已有安全划分排除了跨集合完全重复向量组，但集合内完全同向量及近重复外观仍需可靠身份映射后再排除。缓存 `supervision_coverage.json` 按 split、属性头和操作统计参考图数、有效候选状态、满足/违反候选数、可比正负排序对和监督覆盖率；该文件不代表 FashionIQ 检索 Recall。

真实资源审计入口：

```shell
python -m experiments.learned_attribute_reranker.audit_training_resources \
  --resource-dir /path/to/extracted/classification_head_training_resources \
  --vocabulary /path/to/cir-model-weights/vocabulary/image_attribute_vocabulary.json \
  --checkpoint-a /path/to/cir-model-weights/checkpoints/attribute_heads_A.pt \
  --checkpoint-b /path/to/cir-model-weights/checkpoints/attribute_heads_B.pt \
  --output /path/to/resource_audit.json
```

该入口只读核验 `file_inventory.csv` 的每项大小和 SHA256、`verification_summary.json` 汇总、`training_arrays.npz` 与安全划分、AB 原始正例与 B CLIP 伪正例 Parquet、类别顺序和特征映射。提供 A/B 权重时还会逐项核对模型哈希。它不会把伪正例合并进真实监督，也不会重新划分数据。交付的 [kaggle_stage3.ipynb](kaggle_stage3.ipynb) 与 [kaggle_stage3.example.json](kaggle_stage3.example.json) 展示 Kaggle 输入挂载、原始袖长规则核验、三集合 query/图片恢复、候选缓存和训练前排序检查。每个代码单元开头有 Cell 编号及中文用途注释；默认不启动训练。

训练前会默认要求 train 和 validation 均有非零、由可靠真值构造的比较排序对。validation/test 的袖长条件记录在各自原集合内生成，候选监督也只使用同 split 的记录。是否形成有效排序对仍以 Top-K 缓存的 `supervision_coverage.json` 为准；任一必需集合为零时训练入口会拒绝启动。test 不参与该检查、早停或参数选择，只在完成选择后评估一次；不得只用操作解析或文本损失选择重排序模型。

## 6. 冻结特征缓存分组

`kaggle_cache.py` 生成可复用分片：

- `gallery/`：连续 `cache_row`、`idx`、`item_ID`、特征、A/B 属性分数和训练类 mask。
- `model_inputs/`：`text_features [B,768]`、`reference_attributes [B,258]`、`candidate_attributes [B,K,258]`、`original_scores [B,K]`、属性有效 mask、候选有效 mask 和全局 `topk_indices [B,K]`。不含真实标签、操作目标或候选满足标签。
- `mapping/`：query/ref/candidate IDs、query split；用于校验候选索引映射。
- `supervision/`：真实标签及同 split 袖长条件记录构造的操作和值监督、候选属性状态、候选满足状态与可比候选对 mask。条件 overlay 只作用于独立监督目录，不进入 `model_inputs`、查询检索或 Top-K 筛选。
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
