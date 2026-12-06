# 袖长研究代码审查入口

更新：2026-12-06。有效实现为 `1f50f28`，继承 `b97b78d`；本轮同步不回退旧提交。目标是验证袖长属性反馈的价值，相对原始 Context-I2W 增加规则约束、冻结属性识别、固定权重0.02的Top100重排序及置乱反馈对照，**不更新IVS**。

## 核心实现与数据流

`parse_attributes.py` → `feature_cache.py` / `suite_runtime.py` → `suite_protocol.py` → `run_sleeve_suite.py` → `suite_evaluation.py`，均位于 `experiments/pilot_study/scripts/`。历史三组入口 `sleeve_pilot.py`、评分 `score_attributes.py` / `score_memberb.py`、缓存适配 `memberb_adapter.py` 保留。重排序按 `cosine + 0.02 * feedback`，低置信/不支持/无有效约束反馈为0且保留查询；Top100之外不改变召回上限。

历史 A/B/C 分别是原始、四类CLIP反馈、打乱CLIP反馈；新 suite 的 A/B/B4/C/D 是原始、三类CLIP、四类CLIP、成员B、打乱成员B，不能混用方法代号。冻结配置 `configs/sleeve_suite_frozen.json`，原32条清单 `results/sleeve_prepared/sample32.csv`；目标无关的新增64条及排除记录包含于冻结配置。

## 实际结果与验证边界

历史 Kaggle T4 / Torch 2.11.0+cu130 的32条真实结果存于 `evidence/kaggle_20261203/metrics_32.json`，原始含输出Notebook同目录保留：

| 历史方法 | R@10% | R@50% | R@100% | 改善/退化/不变 |
|---|---:|---:|---:|---|
| A 原始 |31.25|46.875|56.25|0/0/32|
| B 四类CLIP反馈 |25|46.875|56.25|8/7/17|
| C 打乱反馈 |31.25|46.875|56.25|8/9/15|

此小样本没有显示R@10改善；排名变化按Top100外截断为101统计。未收齐逐查询完整结果包，不据聚合表补造案例。历史18项测试、新suite12项测试及后来30项历史回归记录见证据/后续阶段 VALIDATION；三条真实历史特征与真实六头CPU联调不等于真实图像前向或分类准确率。新suite真实2/32/64 GPU结果、memberb目标域表现、训练编码器等价性和Notebook视觉验收仍待完成。未运行IVS。

## Kaggle 运行与审查文件

主Notebook `sleeve_comparison_kaggle.ipynb`；历史入口 `sleeve_kaggle.ipynb`。资源生成 `scripts/build_suite_delivery.py`，历史Notebook生成 `scripts/build_sleeve_notebook.py`；命令和输入挂载详见 [SLEEVE_SUITE_DELIVERY.md](SLEEVE_SUITE_DELIVERY.md)、[KAGGLE_SYNC_AND_MEMBERB.md](KAGGLE_SYNC_AND_MEMBERB.md)。测试为 `scripts/test_*.py`，已存测试日志和校验结果位于 `evidence/`。依赖关系和统计定义以冻结配置及实际源码为准。

## 外部资源、依赖与来源

不在 Git 中分发原始图像、大模型、特征缓存、虚拟环境、生成 ZIP 或凭据。保留小型配置、冻结样本、源码与已有证据。所有实现均有独立 Python 文件，Notebook/ZIP 不是唯一源码。

- Context-I2W 架构/预处理：官方 `Pter61/context-i2w@c524d5b`，本仓库 `model/`、`third_party/open_clip/`；论文 arXiv:2309.16137。保留原 LICENSE；原 README 的许可徽章不替代 LICENSE。
- 官方检查点：[下载页](https://drive.google.com/file/d/1yHv9SgY1-2KrAvd2MmFqH40x4P3gLotQ/view)，`epoch_30.pt`，本地 `checkpoints/epoch_30.pt`；2,532,409,369 字节，SHA256 `155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4`。Kaggle 也接受既有 `official_checkpoint.pt`，以哈希核验。
- FashionIQ 元数据：[作者仓库](https://github.com/XiaoxiaoGuo/fashion-iq) 的 `captions/cap.<category>.val.json` 与 `image_splits/split.<category>.val.json`。本地规范路径 `data/fashion-iq/json/`、`image_splits/`、`images/<id>.png`；亦支持既有 Kaggle `data/fashion_iq/captions/` 布局。图像准备参照 `data/README.md`，历史基线第三方整理源为 Hugging Face `royokong/fashioniq_val_imgs`；须核对官方 ID、RGB 预处理和完整图库，不能仅凭图片数量认定同一数据版本。
- 六头来源固定为成员 B `dbb2e55`，不自动切换到最新 memberb。六个文件名称/哈希见 `attribute_recognition/frozen_heads.json` 和 `attribute_recognition/weights/README.md`，从已有组内 step5b 交付包取得，置于 `attribute_recognition/heads/`。Git 保留词表、阈值、接口和校验器，权重仍通过原组内渠道提供。历史训练编码器等价性仍待验证。
- 最小新增依赖见 `experiments/pilot_study/requirements-pilot.txt`、`attribute_recognition/requirements.txt`；交付检查额外使用 `nbformat`，缓存/Notebook 启动器使用 `packaging`。复用 Kaggle 匹配的 torch/torchvision，不安装根目录全部旧版 requirements。具体安装及 tokenizer 的 setuptools 兼容步骤以已有 Notebook 和生成脚本为准。

## 零样本边界及待整合接口

冻结方案不使用当前正确目标调参或筛选高排名样本；目标只供离线评价。六头使用外部监督，不能称整个方法完全 training-free。置信度是未校准模型分数，代理满足度不是人工属性准确率；历史样本与新阶段分开报告。

现有图像接口为 `float32 [N,768]`、L2 归一化的全局 `encode_image` 特征，配套有序 image IDs、检查点/图片/源码/预处理指纹；组合查询为相同检索空间的向量。六头公共 `predict_from_features` 接受单个 `(768,)` NumPy float32 单位向量，返回六属性原生标签、完整逐类分数、value/confidence/status；批处理适配在 `suite_runtime.py:batch_heads` / `memberb_adapter.py`。不能因为新模型同为768维就混用缓存。

根据组内本轮提供的信息，田果已完成 E6 局部匹配与全图库检索，陈乙萱正在研究细粒度属性对齐及12头。本次未核验或整合他们的实现。未来对接需明确 E6 的 query ID、gallery ID 顺序、分数方向/尺度、TopK或完整排序、参考图排除规则、局部特征形状及编码器；12头需提供原生标签映射、单/多标签类型、阈值、特征来源和置信语义。当前只有六头映射，不能直接扩充标签或替换特征。IVS 更新还依赖可微的原 Context-I2W 伪词/文本链路，外部排名不能直接替代损失反传。

## 本轮同步范围（2026-12-06）

只补充审查文档、资源忽略规则及远端同步。未改变算法/冻结参数，未运行新GPU或检索实验。既有验证记录保留原日期；源码和Notebook做静态完整性核对，不把历史测试写成本轮重跑。完整保留历史提交，分别推送研究分支，不合并 main，不修改成员分支。
