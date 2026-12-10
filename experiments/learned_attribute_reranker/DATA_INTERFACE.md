# 数据接口

所有资源路径从 JSON 配置或环境变量读取。样例来源为 Kaggle `monica123444/imaterialist-features`、`monica123444/cir-model-weights` 和独立官方 epoch 30 检查点数据集。代码不假定任何 Kaggle 挂载路径。

## 输入文件

`data.row_manifest` 是 CSV，至少包含：

| 列 | 含义 |
| --- | --- |
| `idx` | 数据源原始行索引，保留原值 |
| `item_ID` | 稳定图像 ID，唯一 |
| `feature_row` | 特征矩阵中的原始行号，保留原值 |
| `shard_id` | 来源分片 ID，用于成对排除配置分片 `00012` |
| `image_path` | 可选参考图路径；未配置 token 缓存时必需，相对路径相对于 `image_root` |

特征文件支持 `.npy`、`.npz`（默认键 `features`）和 `.pt`，形状为 `[N,768]`。该矩阵必须由与 Context-I2W 配置一致的 ViT-L/14 编码器生成；代码检查维度和有限值，来源版本记入缓存 metadata。通过原始 `feature_row` 取数，再按保留行次序生成连续 `cache_row`。

标签 NPZ 必须含 `item_ID [M]`、`targets [M,258]`、`known_mask [M,258]` 和 `attribute_ids [258]`。`attribute_ids` 必须逐项等于 memberb 真实词表顺序。`known_mask=true` 的标签只能是 0/1；缺失 ID、缺失值或不确定标注都保持未知，不自动填负例。标签按 `item_ID` 对齐，不依赖标签数组与特征数组的偶然行序。

参考图可直接从 `image_path` 读取，或配置 `reference_token_features` 加载官方 Context-I2W `encode_image_tokens` 生成的 `[N,L,vision_width]` `.npy`、`.npz`/`.pt` 特征（`.npz` 默认键 `image_tokens`）。token 行号使用相同原始 `feature_row`。二者都缺失时不允许用全局 768 维特征伪造 VTE 输入。

分片排除先作用于行清单，随后特征和标签都按保留的 `item_ID` 映射。因此来自 `00012` 的图像不会进入连续缓存索引，即使标签源仍包含它。默认要求排除后恰为 37,952 行；不同值会终止并要求核对数据分片。

`original_split` 必须指向已有的 12 头原始数据划分 JSON 或 CSV。文件缺失时入口停止，不生成随机划分。缓存 metadata 保存该文件的 SHA-256，并原样复制源文件；样例不会伪造其内部结构。query 标注应沿用数据源的真实划分。

## Query 标注 CSV

一行表示一个 query 的一个属性头。必需列：

| 列 | 含义 |
| --- | --- |
| `query_id` | query 稳定 ID；多头操作可重复出现 |
| `reference_item_ID` | 清单中的参考图 ID |
| `caption1` | 原始修改文本；单段文本采用官方 `a photo of <|replace|> , {caption}` 模板 |
| `caption2` | 可选第二段文本；提供时采用官方 FashionIQ `{caption2} and {caption1}` 模板 |
| `dimension` | 真实 12 头之一 |
| `operation` | `modify`、`add`、`remove`、`keep` 或显式 `unspecified` |
| `target_attribute_ids` | Modify/Add/Remove 对应的真实 `attribute_id` JSON 数组或分号列表 |
| `keep_attribute_ids` | 可选的 Keep 属性 ID 列表；省略时按该头全部有明确标签的状态比较 |

可选 `split` 列随 query ID 写入 mapping 缓存，需沿用原数据划分名。未提及的头不自动标为 Unspecified。一个 query 的同一头有多个不同操作时入口停止，避免错误压成单标签。首轮可在 `reranker.enabled_heads` 中启用 `sleeve_length`、`neckline`、`color`、`pattern`；图库和缓存仍保留完整 12 头输出。

## 冻结模型与检索

Context-I2W 从配置加载官方源码、`cir-model-weights` 中的 CLIP 初始权重文件和独立 epoch 30 检查点。查询路径依次调用 CLIP 文本编码、参考图 token 编码、图像到文本 token 映射，以及 `encode_text_img_retrieval` 伪词回填。图库特征来自配置指定的官方特征矩阵。归一化组合查询与归一化图库特征计算 cosine Top-K（默认 K=100），保存原始索引和相似度。代码不执行参考图/文本向量相加替代组合查询。

memberb 的官方 `inference/inference_12_heads.py` 从 A/B 检查点预测；现有适配器校验 12 头、258 类、`attribute_ids`、`head_indices` 和 `trained_class_mask`，将预测映射回真实全局词表顺序。图库缓存分别保存 A/B 属性分数。重排序输入默认选配置的一个实验；静态有效 mask 只由分类头训练类别 mask 得到，不由标签、query 候选真值或候选筛选得出。

## 缓存分组与监督隔离

缓存目录分组：

- `gallery/part-*.pt`：连续 `cache_row`、原始 `idx`、`item_ID`、原始 `feature_row`、冻结图库特征及 A/B `[N,258]` 分数和训练类别 mask。
- `model_inputs/part-*.pt`：`text_features [B,768]`、`reference_attributes [B,258]`、`candidate_attributes [B,K,258]`、`original_scores [B,K]`、`topk_indices [B,K]` 及仅来自模型的有效 mask。
- `supervision/part-*.pt`：操作和值目标、候选属性状态、候选满足值、各监督 mask 和正负候选 pair mask，仅由 query 标注、图像标签和显式 `known_mask` 生成。
- `mapping/part-*.pt` 与 `row_mapping.json`：query/gallery ID 对应关系、缓存行号、保留及排除行的原始 `idx`/`item_ID`/`feature_row`。
- `metadata.json`：模型/检查点哈希、词表顺序及哈希、数据、划分、标注哈希、排除分片和有效行数。

Top-K 和 `model_inputs` 先独立于图像标签生成；标签只在后续构造分开的 `supervision` 文件时读取。缺失的候选属性标签不参与排序或属性状态损失；Remove 只有在参考图与候选图的目标属性都明确标注时才可判断。满足/违反 pair mask 只允许同一 query 中明确可比的正负候选配对。

## 未验证项

当前仓库环境没有配置好的 Kaggle 特征/清洗标签/原始 12 头划分/query 标注路径，故尚未实际读取 37,952 行或生成真实缓存。接口测试用模拟特征验证索引与监督隔离；memberb A/B 接口测试读取真实分支检查点。真实 Context-I2W epoch 30 端到端加载、图库特征来源校验、实际 query 标注覆盖和缓存续跑仍需在 Kaggle 配置这些外部文件后验证。本阶段不启动重排序正式训练或 FashionIQ 评价。
