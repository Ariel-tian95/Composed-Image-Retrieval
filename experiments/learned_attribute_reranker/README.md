# 可学习属性状态转移重排序器

阶段三提供真实数据转换、分集合缓存、可复现训练和验证入口。当前仓库没有收到原始安全划分与清洗标签，因此这里只运行合成接口测试；不启动正式训练、不下载数据或权重，也不报告 FashionIQ 检索指标。

## 结构

- `model.py`：保留阶段一/二的轻量文本操作解析器和有界属性状态残差，默认 157,510 个可训练参数。推理不接收标签。
- `frozen_runtime.py`：调用官方 Context-I2W 的 IVS/VTE、伪词映射与检索编码；从官方 epoch_30 检查点中的 `state_dict` 重建 CLIP，并用 `state_dict_img2text` 恢复映射模块。官方 loader 源码要求这两个键；不需要独立 CLIP 初始权重。memberb 12 头加载器接受完整 checkout、Kaggle 直接挂载目录或显式文件路径。
- `prepare_data.py`：合并特征分片、按真实 `item_ID` 对齐正式划分和逐图 12 头标签。保留真实、确定性派生和 CLIP 伪标签来源及未知状态。
- `simulate_queries.py`：仅由可靠标签构造 sleeve length、neckline、color、pattern 模拟查询；未知项不作为负例，未提及属性不生成 Keep。
- `kaggle_cache.py`：调用冻结模型生成分集合初始 Top-K 缓存，再单独保存标签监督。查询图库只从相同正式集合检索，Top-K 不由标签筛选。
- `training.py` / `train.py`：PyTorch Dataset、DataLoader、AdamW、训练/验证、早停、断点恢复及一次性测试评估。优化器只含新增重排序器参数。

## Kaggle 运行顺序

准备配置示例：[prepare_config.example.json](prepare_config.example.json)。训练与缓存配置示例：[config.example.json](config.example.json)。所有挂载路径通过配置或环境变量提供。

```shell
python -m experiments.learned_attribute_reranker.prepare_data --config /kaggle/working/prepare.json
python -m experiments.learned_attribute_reranker.simulate_queries --config /kaggle/working/reranker.json
python -m experiments.learned_attribute_reranker.kaggle_cache --config /kaggle/working/reranker.json
python -m experiments.learned_attribute_reranker.train --config /kaggle/working/reranker.json
```

`prepare_data` 要求显式提供 19 个有效分片清单、排除 shard `00012` 后共 37,952 行、真实 12 头词表、原始安全划分和清洗标签。缺任一正式输入时会报错，不会随机生成替代划分/标签。`simulate_queries` 的输出是训练监督来源；它不指定检索候选。`kaggle_cache` 用 Context-I2W 为每条查询生成同集合候选，然后再基于标签生成排序监督。

Kaggle `cir-model-weights` 在此配置中只提供 memberb A/B 12 头交付包。Context-I2W epoch_30 检查点需由独立数据集挂载；若它缺少 `state_dict` 或 `state_dict_img2text`，模型加载会直接失败。

训练日志 `training.jsonl` 记录总损失、各子损失、有效正/负候选及排序对数量、监督覆盖和零监督跳过数。`evaluation.json` 比较原始排序与重排序的候选对准确率、Top-1 属性满足率、监督覆盖率，并在验证集选定最佳 checkpoint 后才运行测试集一次。模拟标签指标不代表 FashionIQ Recall。

缓存接口、正式划分隔离和标签文件约定见 [DATA_INTERFACE.md](DATA_INTERFACE.md)。

## 测试

```shell
python -m unittest discover -s experiments/learned_attribute_reranker/tests -v
```

测试中的随机特征和标签仅验证张量接口、损失、数据隔离及训练循环；不验证真实图像准确率或真实检索效果。
