# 数据与缓存接口

本说明定义真实数据和冻结缓存进入重排序器的边界。真实首轮训练已在 Kaggle 完成，结果见 README 与 results/first_real_run_v0/metrics.json。本轮只修复代码及增加诊断；缓存可能丢失，缺失时禁止生成空监督、替代数据或随机正式划分。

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
- `image_path`：可选；如可用则保留。图库行不要求该列，候选只复用现有 768 维特征。仅查询参考图在编码前解析 image_path 或合法 image_filename_template，并逐条核验文件存在；不得为其他候选伪造路径。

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

每个 item_ID 一行；`query_ids` 为该参考图的 JSON 数组，`query_id` 保存排序后第一个关联查询以兼容逐行工具。`restore_reference_images.py` 读取此清单，按 ID 分批调用 Hugging Face Dataset Viewer `/filter` 获取 `image.src`，只下载请求的参考图片至 `{item_ID}.jpg`，并为每个下载记录来源行号和原始索引。每个命中图片立即验证并保存，未命中不会阻塞命中记录的下载。显式开启 streaming_fallback 后使用 load_dataset("Marqo/iMaterialist", split="data", streaming=True)，select_columns(["item_ID","image"])，cast_column("image", HFImage(decode=False))，仅匹配缺失 ID 并保留原始 bytes；全部找到即停止。流扫描默认关闭。耗尽或中断时保留已匹配图片、来源清单和缺失 ID，不替换样本。已有图片验证及哈希检查通过后跳过；来源包含 dataset_viewer/hf_original_stream。可用 Hugging Face token 环境变量 `HF_TOKEN` 访问需要凭据的数据集；公开 Marqo 数据集无需 token。大 Parquet 的 Viewer 可能返回部分索引，所以恢复前应检查脚本报告和缺失列表。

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

训练前会默认要求 train 和 validation 均有非零、由可靠真值构造的比较排序对。validation/test 的袖长条件记录在各自原集合内生成，候选监督也只使用同 split 的记录。是否形成有效排序对仍以 Top-K 缓存的 `supervision_coverage.json` 为准；任一必需集合为零时训练入口会拒绝启动。test 不参与该检查、早停或参数选择，默认完全不计算 test 指标；仅在显式 evaluate_test=true 时完成选择后评价。V1/V2 仍要求 train/validation 排序监督；V3 的文本预训练是显式 text_only 对照，其正式排序来自固定规则。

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

检查点选择由 training.selection_metric 指定，默认 val_loss（保留原模式），也支持 pairwise_accuracy、macro_pairwise_accuracy、top1_satisfaction_rate，以及 V3 的 val_text_loss。val_* 最小化，排序指标最大化；不允许 resume 时更换选择指标。所有权重/alpha 只用 validation；training.evaluate_test 默认 false。V0 test 已查看一次，正式报告必须披露。模拟特征上的属性指标不等于 FashionIQ Recall，也不代表真实图像性能。


## 8. 文本选择监督 v2 与旧缓存迁移

`text_supervision_version=core_sleeve_single_modify_v2`，`cache_format_version=2`。仅当整条 query 恰好一条显式结构化约束、dimension=sleeve_length、operation=modify、唯一 target_attribute_id 属于以下三类且 keep_attribute_ids 为空时，构造核心文本选择监督：

| 显式文本目标 | Sleeveless | Short Sleeves | Long Sleeved | 三位置 mask |
| --- | ---: | ---: | ---: | --- |
| Sleeveless | 1 | 0 | 0 | true/true/true |
| Short Sleeves | 0 | 1 | 0 | true/true/true |
| Long Sleeved | 0 | 0 | 1 | true/true/true |

索引从真实 attribute_ids 查找，不硬编码列号；目标类未训练时不产生该头监督，其他未训练类仍屏蔽。非核心袖长、其他头、Add/Remove、多目标或复杂查询、没有显式 target 的开放文本不套用三类互斥规则。文本 value head 继续使用独立 sigmoid + masked BCE，以维持其他多标签头语义。三类单目标的“未选择=0”仅属于文本解析器，与图像属性的“未知”不同。

`migrate_supervision` 要求源缓存、原查询标注和全新目标目录。它核验 query_id/参考图/split，以及可用的 query 文件哈希；只修改 supervision 下的 value_targets/value_mask，保留 candidate_satisfied、候选对 mask 和属性满足标签。全部 model_inputs、mapping、gallery 等文件与源逐字节 SHA256 一致；旧缓存不改写；导入归档的旧 resource_manifest envelope 不作为新版完整性清单复制。迁移先做磁盘预检并写 .migrating，成功才重命名，失败清理本次创建的临时目录，不留下貌似有效的目标缓存；预先存在的临时目录拒绝复用且不清理。metadata.migration 保存源根、旧 metadata 哈希、全部源文件哈希、queries 哈希及新增 mask 数。迁移不运行 Context-I2W/分类器，也不重新选择 Top-K。已有原生 v2 可直接加载，无需 v1 或 migration 字段；完全无缓存时显式新构建 v2 后直接诊断。V0 只保留真实历史记录，不默认为空或补造旧缓存。

新构建缓存还保存 source_queries.csv、experiment_config.json、code_commit.txt 和可用的 query statistics/参考清单。旧缓存 metadata 未带 cache_format_version 时按 v1 读取，保留 V0。v1 与 v2 用独立目录；已有缓存的代码哈希不同会被 ResumableCache 拒绝，需直接加载旧缓存或显式迁移，不强制伪装为相同版本。

## 9. 诊断输入与指标契约

`diagnosis.py` 读取选定 train/validation 的缓存和原结构化查询；test 需同时显式 split=test 和 evaluate_test，且只接受一个已在 validation 固定的 alpha（CLI --alphas），禁止在 test 扫描权重。labels 不参与推理模型或规则函数，唯一可供 Oracle Text 使用的真值是查询已指定的文本目标。Rule-A/B 采用原始分数 + alpha×目标属性分数；Reference-aware Rule-B 使用 `0.5*candidate_target + 0.25*max(candidate_target-reference_target,0) + 0.25*mean(max(reference_other-candidate_other,0))`（other 仅两个其他核心袖长）。没有候选真实标签参数。alpha=0 返回原分数精确副本，argmax/稳定排序保持一致。

A/B 分类诊断使用独立条件标签文件，经原 split、item_ID、feature_row、scope 核验。仅在恰好一个可信核心正类的样本内，计算三分类 accuracy/各类 recall、Macro-F1、混淆矩阵，逐类 one-vs-rest accuracy/AUROC、正负分数分位数以及正确类减最强其他类的差。AUROC 同分计 0.5，缺任一类返回 null。分别报告 full_split_conditional 和 topk_pool_unique_conditional；后者按当前查询池的唯一图片计数，并输出可信标签覆盖数量。三类条件子集表现不能解释为原 12 头整个 validation 的整体准确率，也不能用原验证集整体表现代替 Top-K 池区分能力。

文本矩阵行是真实显式目标、列为该三类的平均预测概率，固定顺序与上述表一致。non_target_false_pass_rate 以 2×query_count 为分母，另报任一非目标通过的 query 比例；multi-target/no-target 按 query 计数。另报完整 sleeve head（含非核心状态）的概率矩阵、硬门控目标权重矩阵、非核心激活率和全头 Top-1，以识别核心外概率对实际排序权重的影响；仅诊断，不增加非核心负监督。阈值来自模型配置。checkpoint 不存在则不生成解析/learned 输出；不能用随机模型代替丢失 V0 预测。

训练和诊断记录 Micro（按有效候选对计权）、Macro（有有效候选对的查询等权）、Top-1 满足率（只在选中候选有可信标签时计算）、Top-1 coverage（有标签 Top-1/query 总数）、满足/违反/未知候选数及分目标状态结果。诊断无已知 Top-1 时满足率为 null；历史 training 字段在分母为零时保留 0，必须结合 coverage 阅读。原始相似度正负差、残差幅度以及训练耗时用于判断干预量级。各项 epoch loss 保留原有“有效 batch 的均值”口径，Micro/Macro 排序准确率则全局累积计数，不可混淆。

梯度诊断在最多 8 条查询的同批输入上，关闭 dropout 后分别报告 rank、lambda_text×text、lambda_attr×attribute 的参数梯度范数和余弦；零梯度的夹角为 null。门控对比使用同参数/输入的 train 软门控与 eval 硬门控，记录分数差、Top-1 分歧和指标；不把差异自动归因为真实退化。诊断不更新权重。

## 10. 资源导出、恢复与路径重定位

`resources export/import/verify/relocate` 支持 images/prepared/cache/training/experiment 独立归档。export 写 resource_manifest.json（每文件相对路径、大小、SHA256、格式版本、原根目录）和 ZIP sidecar SHA256。cache 必须含非空 gallery 及完整三集合缓存契约；training 必须含 best.pt、last.pt、training.jsonl、evaluation.json，同时保存 training_config/provenance。prepared 包含转换后的接口、标签、条件文件和来源 metadata；若 features_path 指向独立挂载，恢复时仍需挂载原特征文件或另外带上它，不隐式下载。

所有归档需来自可信实验输出（PyTorch 缓存/检查点通过 torch.load 读取）。导入到全新目录，先在 .importing 目录核验 manifest、文件大小/哈希、缓存版本和 split 隔离，完成才重命名为目标。异常时清理本次新建的 .importing，不返回貌似有效的空缓存；预先存在的临时目录和目标均不覆盖、不清理。路径穿越/重复归档项/符号链接被拒绝。仅资源目录打包，不将原始 2.36 GiB Context-I2W 权重重复包含进来；大型冻结权重混入会报错。

`relocate_config(config, {旧根:新根})` 只在路径边界替换字符串，生成独立配置，不修改 item_ID/feature_row/idx/split，也不改写已校验缓存文件或 provenance 历史路径。导入后用 metadata 的类别顺序、mask、版本与当前模型核对，缺文件立即失败。迁移来源和外部冻结模型哈希仍保留原记录。

Kaggle working 目录不等于持久化存储。需 Save Version 保留 Notebook 输出，或将图片/缓存/训练 ZIP 和 SHA256 上传为新的 Kaggle Dataset；queries/statistics、config、code_commit 也一并保存。详细挂载和开关在 README 及两个 Notebook。


## 11. 基线失效分析数据契约与跨环境边界

统一入口 baseline_failure_analysis.py；配置字段 vocabulary、seed、bootstrap_repeats、fashioniq、imaterialist、project_audit 均由调用方提供，不在核心函数写 Windows/Kaggle 固定路径。新 Notebook 是 kaggle_baseline_analysis.ipynb，8 个代码单元格以 # Cell N：中文用途 开头。默认 CPU，split 只允许 validation，无训练调用，完整推理默认关闭。

FashionIQ.annotations 为 category→官方 cap.<category>.val.json；每条必须恰好两句 caption，query_id=<category>-val-<原始零起始序号补齐5位>。保留 candidate 为 reference_id、target 为 target_id，caption1/2 和总词数。真实 query 只计一次。vocabulary 支持 memberb 12头 attributes 列表或历史分头 classes；词表/来源哈希随 provenance 保存。

rank_files CSV 接受 query_id、reference_id、target_id（可选但提供时核验）、target_rank，或旧 rank_changes.csv 的 method、baseline_rank。旧文件仅取 method=A（可配置），重复 query 的原始排名必须相同；冲突、错误参考ID、非整数/非1起始排名直接报错。rank_is_exact=false 的截断候选排名不能用于完整 MRR/中位数。不同样本选择机制分别保存 run，不合并成全量。缺 rank 时仅做真实标注规则计数，不伪造 Recall。只拿到部分衣类标注时明确类别覆盖，不能将局部样本宣称为全量 FashionIQ。

feature_resources 每类别须给 gallery_features（N×D npy）与 gallery_ids（N个唯一ID JSON），query_features（Q×D npy）与 query_ids（顺序须与官方对应）。检查维度、有限值、非零向量；归一化余弦打分后稳定全库排序，reference 排除，target ID 仅在最终排名定位。缺 query_features 只能在显式允许推理且提供官方模型和参考原图时组合编码；不重新编码图库。此入口未在完整真实 Kaggle 环境运行。

imaterialist.cache 指向当前会话或持久化 Dataset 的真实 V0 缓存；只创建 validation Dataset。query_id/参考ID/split/目标和可用的原 query SHA 必须匹配。未知 candidate_supervision_mask 不进入负例；K 按实际有效候选数截断，空池报错。contrast 可选，提供时沿用原 scope/item_ID/feature_row/split 检查，从可信参考条件标签确定三类状态转换；缺失时参考组 unknown，不推断不存在。Oracle-Text 还需 gallery A/B、真实词表和 trained mask；gallery 缺失时保留 baseline 与 Oracle-GT，明确跳过分类器对照。

At-K 同时输出已知条件满足率（满足/已知）、已知覆盖率（已知/有效TopK）、任一已知满足候选的 query 比例。micro 合并候选计数，macro 对 topK 至少一个已知候选的 query 等权；无已知标签的满足率为 null。First Satisfied Rank 是原排序中首个已知满足位置，没有找到为 null，并另报未找到比例。不同 K 的 macro 可用 query 数不同，必须结合覆盖阅读。

同池随机排序的精确公式：P(TopK 至少一个已知满足)=1-C(N-S,K)/C(N,K)，已知覆盖期望=(S+V)/N，存在已知满足时 first-rank 期望=(N+1)/(S+1)。条件已知精度按 query 为 S/(S+V)。全体 query 的 micro/macro 随机比值用独立随机排列 Monte Carlo 估计，报告数值标准误；不把“比值期望”和“期望之比”混淆，不一律用50%。

Oracle-GT 先核验 metadata.supervision_label_source_types 非空且仅含 real/deterministic_derived；来源缺失或含伪标签时跳过该方法并记录状态，其他分析继续。Oracle-GT 明确使用可信评价标签，满足>未知>违反，同区保持原序；仅作诊断，候选集合保持不变，提升有循环性。Oracle-Text-A/B 只接受 query target 和 classifier scores，不接受候选真标签构造推理分数。所有 alpha 选择使用 validation；真实目标 recall 上限为 baseline R@100，不能用 iMaterialist 模拟标签或预测属性当作 FashionIQ 真目标属性。

Bootstrap 单位为 category+reference_id，同参考查询一起重采样；输出 query/cluster 数。主要属性对比有预先固定的多重比较家族，同时输出点态和 Bonferroni区间。极端全中/全未中经验 bootstrap 会退化：独立参考图采用保守二项 Clopper-Pearson联合界，共享参考图的边界情况输出无信息范围，原始bootstrap值仍保留；不据退化区间宣称显著。类别×总词数固定分箱的调整仅共同支持样本，报告样本覆盖和不足。

输出目录为 results/baseline_failure_analysis/<日期或run_id>/，config/provenance/summary/query_metrics/group_metrics/report/实际figures。manual_review 保留原文、匹配词、规则和待填人审列。轻量 ZIP 含 analysis_manifest.json（每文件大小/SHA）及 ZIP sidecar SHA，禁止混入模型/缓存大文件。Kaggle working 不可从本地直接读取；新会话不继承旧会话资源。可直接用02-cache-generation当前文件，或显式挂载已保存的 Dataset；缺失一种数据不阻塞另一实验。

## 12. 紧凑序列化及空间预检

ResumableCache.save 对所有 tensor 递归 detach→CPU→contiguous clone，切断切片或 expand 的大底层 storage。kaggle_cache.gallery.features 也显式 clone；只调用 .cpu() 或 .contiguous() 对连续视图不保证物理紧凑。保存前按紧凑逻辑字节加安全余量预检磁盘，失败清理本次 .pt.tmp。原 .pt 的字段、dtype、shape、值及索引不变。

resources.compact 可选择 gallery/model_inputs/mapping/supervision/query_features，逐文件 torch.load→clone→临时保存→重新加载逐值验证后替换或写独立目标；in_place 必须显式开启。receipt 保存前后文件大小/哈希、数值校验结果。旧 metadata 不因紧凑存储变化而伪造新推理来源；物理hash变动与语义一致是两回事。旧归档 envelope 物理hash会失效，应保留来源并重新 export 生成当前manifest。

缓存迁移/ZIP存储/恢复先核查预计额外磁盘空间并保留64MiB安全余量。异常只清理当前调用新建的临时文件/目录，路径解析后须仍是预期位置；预先存在的临时文件和历史资源不清理。原文件校验成功前不替换。建议先完成紧凑旧分片，再做整套迁移/归档；不为节省存储重新运行冻结模型。已人工逐值核对的紧凑 V0 缓存可直接由当前 Dataset 与分析入口读取。


## 13. Kaggle 共享冻结缓存与阶段契约（2026-12-12）

Notebook 显式使用 migrate_text_supervision(..., storage_mode="overlay")；CLI/API 默认 copy 保持兼容，CLI 可加 --storage-mode overlay。overlay 中监督、metadata、row_mapping 保持本地；gallery/model_inputs/mapping 经 shared_groups.json 的 frozen_cache_references_v1 只读指向源目录，每个 part 文件保存 SHA256。cache_directory 统一解析位置，verify_shared_groups 核验文件集合和内容；不允许将监督/metadata 引用到外部。训练、诊断、缓存审计及基线分析都使用相同解析函数。冻结源不写入、不硬链接；任何改动使引用失效。导出 cache 时按逻辑相对路径流式展开共享文件，不打包 shared_groups.json，导入后是独立完整缓存。原始来源路径/迁移哈希仍在 metadata 中保存。

kaggle_workflow.discover_resources 扫描 working/input，多个候选拒绝静默选择；两 Notebook 共用 SESSION['selections']。cache_preflight 核验查询字节哈希与单目标范围、schema 全局顺序、A/B trained masks、B候选/参考属性与 gallery 索引、split/候选行序、设备/参数以及三类文本监督和正负 pair masks。仅检查 train/validation 的监督数值；读取 test ID/split 做隔离契约验证，不评价 test 指标。没有历史完整性清单时只声明当前文件快照，不声称验证历史来源。

preflight、smoke、validation、train_V*、evaluate_V*、export 为独立阶段。request 保存输入哈希、配置、可获得的 code commit；completed 保存阶段输出文件哈希和返回结果。只有输入相同且输出完整才复用；变化必须换 run_id。正式消融强制要求同一输入的完整 validation 已完成。训练失败可从 last.pt 续跑，训练完成而后处理失败只重试后处理。prepare/cache_build 也各有完成记录，原缓存分片断点机制保留。V0 配置始终 history_only，训练入口拒绝运行，真实历史 metrics 另附结果包。
