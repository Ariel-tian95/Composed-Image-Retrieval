# 属性状态转移与IVS研究代码审查入口

更新：2026-12-06。实际实现 `f897a43`，基于袖长 `1f50f28`，位于独立worktree `商务大数据实验/attribute-transition-ivs`。目标是在原Context-I2W上增加六属性状态转移评价、固定反馈重排序和每查询IVS自适应，并比较A–G；实现完成不等于实验有效性得到验证。

## 核心实现与数据流

本目录 `protocol.py` / `protocol_frozen.json` 固定采样和参数；`constraints.py` 定义Modify/Keep/Add/Remove/unknown/conflict及标签别名；`runtime.py` 复用六头与可验证全局/参考token缓存；`scoring.py:evaluate` 计算参考感知反馈；`adaptation.py:IVSAdapter` 实现KL、查询锚点、相对参数正则、投影/回溯/恢复；`run.py:infer_query` 产生A–G完整图库排名；`evaluation.py` 只在排名落盘后关联正确目标并进行聚类配对统计。

A原始；B参考感知Top100重排；C无参考相对增益双向约束；D属性反馈IVS；E去置信门控；F去查询锚点；G可靠候选反馈置乱。B/C尾部不变；D–G更新后全图库检索。更新原生weight_norm的 `W_R.weight_g/weight_v`，其余编码器/映射/六头冻结，方法与查询间恢复。损失及门控精确定义见 [METHOD.md](METHOD.md)，来源与非复现边界见 [SOURCES.md](SOURCES.md)。

## 已验证与未验证

历史记录 `evidence/unit_tests.txt` 为26项合成逻辑测试通过；`historical_regression.json` 为原袖长worktree的30项回归通过。`checkpoint_smoke.json` 使用真实官方权重和六头，但像素/候选特征是合成输入，只证明梯度、查询变化、缓存复用和参数恢复。`delivery_validation.json` 记录5个代码单元编译、74个归档文件校验及冷解压preflight通过；不等于完整Notebook Run All。

**本阶段没有真实FashionIQ A–G检索成绩**，没有性能改善或显著性结论。继承的袖长32条真实记录仅是历史实验，见 `../pilot_study/evidence/kaggle_20261203/`。三类别GPU smoke/正式64条、真实图像IVS稳定性、六头目标域准确率、人工语义一致性、Notebook视觉验收均待完成；详见 [VALIDATION.md](VALIDATION.md)。

## Kaggle 与交付

`attribute_transition_kaggle.ipynb` 为主Notebook，`build_delivery.py` 为实际独立资源包生成代码，`validate_delivery.py` 为静态/冷解压校验，`prepare_local.py` 为已有资源准备，`test_transition.py` 为测试。运行参数、资源挂载、恢复和输出字段见本目录 [README.md](README.md)。输出完整图库索引排序、逐约束证据、梯度/参数/查询变化、失败/跳过/回退状态；所有协议查询保留在评价分母内。

上层复用 `experiments/pilot_study/scripts/{common,feature_cache,suite_runtime,memberb_adapter,suite_evaluation}.py` 及 `attribute_recognition/`；审查时不能只单独下载本目录。生成资源包读取外部已取得六头和元数据，不会从Git自动取得这些资源，按原README准备即可。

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
