# 可学习属性状态转移重排序器

阶段三提供真实数据转换、分集合缓存、可复现训练和验证入口。已读取陈乙萱交付的资源包，并用实际特征、划分、属性标签和袖长对照文件验证了转换接口；同时从本地 `memberb` 分支临时读取 A/B 检查点，对真实特征各做了 4 行推理接口检查。只做接口核验，不启动正式训练、不下载完整数据或权重，也不报告 FashionIQ 检索指标。

## 结构

- `model.py`：保留阶段一/二的轻量文本操作解析器和有界属性状态残差，默认 157,510 个可训练参数。推理不接收标签。
- `frozen_runtime.py`：调用官方 Context-I2W 的 IVS/VTE、伪词映射与检索编码；从官方 epoch_30 检查点中的 `state_dict` 重建 CLIP，并用 `state_dict_img2text` 恢复映射模块。官方 loader 源码要求这两个键；不需要独立 CLIP 初始权重。memberb 12 头加载器接受完整 checkout、Kaggle 直接挂载目录或显式文件路径。
- `prepare_data.py`：既支持原分片，也直接导入交接包的 `valid_features.npy`、`original_split.csv`、`attribute_labels.npz` 和袖长对照 Parquet。保留 `idx`/`item_ID`/`feature_row`、`excluded` 状态、来源编码和未知状态。
- `simulate_queries.py`：保留 sleeve length、neckline、color、pattern 通用查询接口；首轮配置限定为三类袖长条件 `Modify`，并在各 split 内按目标状态轮转平衡。未知项不作为负例；训练、验证、测试分别使用自身监督记录。
- `kaggle_cache.py`：调用冻结模型生成分集合初始 Top-K 缓存，再单独保存标签监督。查询图库只从相同正式集合检索，Top-K 不由标签筛选。
- `training.py` / `train.py`：PyTorch Dataset、DataLoader、AdamW、训练/验证、早停、断点恢复及一次性测试评估。优化器只含新增重排序器参数。

## Kaggle 运行顺序

准备配置示例：[prepare_config.example.json](prepare_config.example.json)。训练与缓存配置示例：[config.example.json](config.example.json)。所有挂载路径通过配置或环境变量提供。

```shell
python -m experiments.learned_attribute_reranker.audit_training_resources --resource-dir /kaggle/working/cir_training_resources --vocabulary /kaggle/input/datasets/monica123444/cir-model-weights/vocabulary/image_attribute_vocabulary.json --checkpoint-a /kaggle/input/datasets/monica123444/cir-model-weights/checkpoints/attribute_heads_A.pt --checkpoint-b /kaggle/input/datasets/monica123444/cir-model-weights/checkpoints/attribute_heads_B.pt
python -m experiments.learned_attribute_reranker.prepare_data --config /kaggle/working/prepare.json
python -m experiments.learned_attribute_reranker.simulate_queries --config /kaggle/working/reranker.json
python -m experiments.learned_attribute_reranker.restore_reference_images --manifest /kaggle/working/reference_images.csv --output-dir /kaggle/working/reference_images
python -m experiments.learned_attribute_reranker.kaggle_cache --config /kaggle/working/reranker.json
# 仅在 supervision_coverage.json 证明验证集存在真实可比排序对后，再调用 train.py。
python -m experiments.learned_attribute_reranker.train --config /kaggle/working/reranker.json
```

`prepare_data` 可使用 `prepare_config.example.json` 的 `resource_bundle` 直接导入已整理资源；它会逐行核验 `idx`、`item_ID`、`feature_row`、split 与 12 头类别顺序，并将 51 条 `excluded` 留在审计映射内。交接包的 37,952×768 特征已排除空 shard `00012`，无需再拼接或重算。传统分片输入仍要求 19 个有效分片和对应 row manifest。缺少正式划分、标签或词表时会报错，不会生成替代数据。

标签包里的 `known_mask=true` 仅表示已观察正例；`targets=0` 且 `known_mask=false` 表示未知。`source_code` 为 0 未知、1 直接真实标签、2 确定性语义派生；`attribute_labels.npz` 没有 CLIP 伪标签，B 的伪正例单独存于 `B_actual_pseudo_positive_train.parquet`。已按 `train_12_heads.py::core_targets` 核实条件规则：三类袖长状态中恰好一个可信正类才可构造记录，其他袖长状态与属性不推作负例。训练数组导出的 18,976 条 train 记录与原 parquet 逐项一致；同一规则在原 validation/test 内分别得到 2,333/2,347 条记录。

资源包没有原图、VTE 图像 token 缓存、A/B 检查点或 memberb 词表/推理代码；A/B 代码与权重仍从同仓库 `memberb` 分支读取。真实 A/B 检查点对 4 条真实特征均输出 `[4,258]`，词表顺序与标签矩阵一致，A/B 分别启用 206/256 类，模型无梯度且保持冻结。原始 `valid_features.npy` 的来源记录为 Context-I2W 检查点 SHA256 `155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4`，但本包仅附历史兼容性记录，epoch_30 检查点仍需独立挂载。缓存生成还需实际查询参考图或与该检查点兼容的 VTE token 缓存，不能用全局 768 维特征替代图像 token。

`simulate_queries` 的输出只描述查询，不指定检索候选。`kaggle_cache` 用官方 Context-I2W 为每条查询生成同集合候选，再基于分集合独立监督生成排序监督。缓存候选生成和训练尚未运行；训练入口仍要求 train 与 validation 都有有效排序对，test 不参与早停或参数选择。

Kaggle `cir-model-weights` 在此配置中只提供 memberb A/B 12 头交付包。Context-I2W epoch_30 检查点需由独立数据集挂载；若它缺少 `state_dict` 或 `state_dict_img2text`，模型加载会直接失败。

训练日志 `training.jsonl` 记录总损失、各子损失、有效正/负候选及排序对数量、监督覆盖和零监督跳过数。`evaluation.json` 比较原始排序与重排序的候选对准确率、Top-1 属性满足率、监督覆盖率，并在验证集选定最佳 checkpoint 后才运行测试集一次。模拟标签指标不代表 FashionIQ Recall。

缓存接口、正式划分隔离和标签文件约定见 [DATA_INTERFACE.md](DATA_INTERFACE.md)。

## 阶段三补充：真实资源验收和 Kaggle 入口

本次补充新增 `audit_training_resources.py`、有限采样查询生成、参考图清单与 Hugging Face 按 ID 恢复工具，以及 [Kaggle notebook](kaggle_stage3.ipynb) 和 [Kaggle 配置](kaggle_stage3.example.json)。Notebook 依次核验挂载、审计资源、生成最多 500/100/100 条 train/validation/test 查询、恢复所需参考图、生成官方 Context-I2W Top-100 缓存并检查监督覆盖；默认关闭训练。

审计使用真实交接 ZIP 和 memberb 词表完成，结果如下：

- 真实特征 `[37952,768] float32`，L2 范数最小/中位数/最大为 `0.99999982/1/1.00000012`。
- `training_arrays.train/val` 的顺序与安全划分 `feature_row` 完全一致；excluded 为 51 行，未进入查询或候选库。正式保留行跨集合完全重复特征组为 0。
- 交接包 `file_inventory.csv` 的 50 项大小与 SHA256 全部匹配；`verification_summary.json` 的 split/来源计数一致。memberb A/B 检查点 SHA256 分别为 `a53365ea…d9670`、`d9040866…f521`，与 summary 及 `memberb` 提交 `55509218fa665979e2fe6e378e1b44c1325f884c` 对应。
- 属性矩阵共有 198,596 个已知正位置、0 个已知负位置、9,593,020 个未知位置。真实直接来源 195,590，确定性派生 3,006；B 模型另有 132,663 个 CLIP 伪正例，全部仍为标签矩阵中的未知项。
- `derived_contrast_supervision.parquet` 的 18,976 行全部属于 train，只覆盖 `Sleeveless/Short Sleeves/Long Sleeved` 三个有条件对照的袖长状态。可以生成 37,952 条目标状态 Modify 候选文本监督；本次限额采样选取 500 条训练 Modify 查询。
- 按原训练规则独立构造后，条件监督记录数量为 train 18,976、validation 2,333、test 2,347；训练记录与原 parquet 完全一致。
- 真实查询实际生成 train/validation/test 各 500/100/100 条袖长 Modify。目标状态分别为：train 167/167/166、validation 34/33/33、test 34/33/33（顺序为 Sleeveless/Short Sleeves/Long Sleeved）；参考图去重后为 498/100/99 张。查询及统计保存在 [queries.csv](results/conditional_sleeve_modify_20261211/queries.csv)、[query_statistics.json](results/conditional_sleeve_modify_20261211/query_statistics.json) 和 [reference_images.csv](results/conditional_sleeve_modify_20261211/reference_images.csv)。
- 真实 Kaggle 图片恢复接口已按一个实际参考 `item_ID` 完成端到端小测，只保存被请求的 1 张图片。完整 700-query 参考图尚未恢复。

尚未生成 Context-I2W Top-K 候选缓存，因此实际可比候选排序对数量仍未知。本轮未启动正式训练。训练入口保留训练前的有效排序对检查，train 或 validation 任一集合没有有效排序对都会拒绝启动；test 仅在选择完成后评估一次。需在 Kaggle 挂载 epoch_30、A/B 检查点和恢复的参考图后运行 notebook。模拟查询监督覆盖指标不等于 FashionIQ Recall。

图片恢复使用 Hugging Face `Marqo/iMaterialist` Dataset Viewer 过滤接口，仅按所需 `item_ID` 查找/下载图片；该数据集资源规模较大，Viewer 对部分大 Parquet 可能标记 partial，工具会对缺失 ID 报错，不静默替换。[数据集卡](https://huggingface.co/datasets/Marqo/iMaterialist) · [Viewer filter API 文档](https://huggingface.co/docs/dataset-viewer/en/filter)。

## 测试

```shell
python -m unittest discover -s experiments/learned_attribute_reranker/tests -v
```

测试中的随机特征和标签仅验证张量接口、损失、数据隔离及训练循环；不验证真实图像准确率或真实检索效果。
