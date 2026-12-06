# AMGM：独立属性操作引导模块

目标：冻结Context-I2W的CLIP、IVS、VTE、伪词映射和原属性头，只优化新增模块。基于研究分支 `5b9393e`，原IVS方案及成员代码原样保留。核心实现及实际结果见 [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)，数学定义见 [METHOD.md](METHOD.md)。这是一版可检验原型，没有新FashionIQ Recall或性能提升结论。

## 源码

| 文件 | 实际职责 |
|---|---|
| operations.py | 规则解析、显式from/to、外部JSON校验、命名语义Token/方向/源掩码 |
| module.py | 单层共享低维Q/K属性交叉注意力、逐操作方向门控、有界残差 |
| optimize.py | 逐查询AdamW、分项损失/梯度审计、异常回退、finally恢复 |
| runtime.py | 冻结真实模型、文本与真实参考Patch缓存及来源检查 |
| run.py / evaluation.py | A/D/E/F/G全图库检索、相同分母、离线标签关联、聚类统计 |
| heads12.py | 成员B十二头A/B可选独立Sigmoid适配；训练掩码、拒用旧阈值 |
| synthetic.py / check_local.py | 已知轴干预实验、真实权重与历史全局特征链路检查 |
| tests/ | 逻辑、缓存、模拟完整检索及断点续跑测试 |
| build_delivery.py | 同版本资源ZIP/Notebook生成，不打包图像或2.5GB编码器 |

## 本地命令

使用已匹配Torch/torchvision且具备einops、einops-exts、ftfy的Python；不重装根旧requirements。以下从仓库根运行：

```bash
python -B -m unittest discover -s experiments/attribute_guidance/tests -v
python -B experiments/attribute_guidance/synthetic.py --output experiments/attribute_guidance/results/synthetic.json
python -B experiments/attribute_guidance/run.py --data /path/fashion-iq --images /path/images --checkpoint /path/epoch_30.pt --package /path/attribute_recognition --output /path/new-analysis --cache /path/shared-cache --device cuda --phases smoke_shirt
```

通过smoke后使用同配置新输出目录执行 `--phases multi_shirt regression32 independent64`，不根据目标名次调参。也可同一命令依次指定smoke和正式阶段。原协议 `experiments/attribute_transition/protocol_frozen.json` 完整继承；不同阶段可能有重复查询，不拼成独立大样本。

恢复：原命令相同 `--output` 加 `--resume`，必须保持源码、配置、协议、图片字节、检查点与六头完全一致。每查询先写诊断、再原子写完整排序；不完整阶段不计算子集Recall。`--operations-json` 接受 query_id -> operation列表；字段见 `configs/manual_operations_example.json`，它是人工接口示例，不是LLM调用结果。默认不调用任何付费API。

## Kaggle

1. 用下列命令生成匹配的Notebook和小资源包；`--data`指向已有三类别官方小标注目录，不是原图：

```bash
python -B experiments/attribute_guidance/build_delivery.py --destination local_assets/amgm_upload --package /path/complete/attribute_recognition --data /path/fashion-iq-metadata
```

2. 导入 `attribute_guidance_kaggle.ipynb`，挂载 `amgm_resources.zip`、已核验官方检查点及解压后的FashionIQ `images/`。复用现有Kaggle Torch，缺小依赖才安装，不下载图库和编码器。挂载展开的旧缓存可供来源校验后复用。
3. Run All先执行合成/逻辑测试、再shirt smoke、multi_shirt、regression32、independent64；不先跑三类别全量。恢复可设置Notebook的 `RESUME_OUTPUT` 并挂载原分析目录，Notebook自动附加 `--resume`。
4. 下载 `amgm-analysis.zip` 和 `amgm-features.zip`，Save Version持久化。正式指标、逐查询全库名次、聚类配对统计、属性证据及注意力在分析包内，缓存单独保存。GPU单元格尚未在本地执行。

## 资源与兼容

原检查点2,532,409,369字节，SHA256 `155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4`，[官方获取页](https://drive.google.com/file/d/1yHv9SgY1-2KrAvd2MmFqH40x4P3gLotQ/view)。六头名称/哈希沿用 `attribute_recognition/frozen_heads.json`，来自组内step5b，目录 `attribute_recognition/heads/`。FashionIQ元数据来自[作者仓库](https://github.com/XiaoxiaoGuo/fashion-iq)，`json`或`captions`和`image_splits`路径均支持。

十二头独立包来自 `memberb@5550921` 的 `classification head/`，用 `Heads12(package,variant='A'或'B',thresholds=...)`；校验SHA256SUMS。它仅提供可选分数接口，未自动替换六头主流程。schema/词表、训练掩码和阈值不可混用；十二头词表使用过FashionIQ train修改文本，这一目标域文本使用必须披露。

本地没有可靠配对的外部图像/区域属性训练标注，没有已验证的真实参考Patch缓存，因此选择协议B（逐查询无标签候选反馈优化）。没有实施协议A的共享外部数据训练。已有真实全局特征不伪装为局部特征。

## E6接口边界

当前memberA仅有基线脚本，没有取得E6实际局部匹配实现；本地限定项目/交付目录中也未发现E6源码，不从描述伪造方法I/J。后续E6须提供 query_id、gallery_ids完整顺序、完整图库分数及方向/尺度、参考图排除规则、编码器/裁剪和局部特征来源。当前AMGM输出归一化768维query、逐操作残差和注意力；不要将E6三带裁剪向量冒充ViT的256个Patch，联合评分需新冻结协议。

## 2026-12-06 真实实验归档

[archive/2026-12-06/README.md](archive/2026-12-06/README.md) 是 AMGM 在 Kaggle 上实际研发与检索实验的归档入口：真实 Shirt 6346 图库、94 条开发查询、64 条独立验证、17 套开发配置，原样保留逐查询名次/注意力证据、自动汇总文件、源码字节快照与 SHA256 校验和。

本目录的 [METHOD.md](METHOD.md)、[EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)、[VALIDATION.md](VALIDATION.md) 是开发阶段记录，其中“尚无真实检索成绩”指当时状态。当前真实 Shirt 实验已完成，但未证明 AMGM 能稳定提升检索；独立 64 条验证未见显著改善，负向结果与失败原因见归档的 `RESULTS.md`。

归档中的组员 E6 报告（`references/team_E6_report.md`）是另一项研究，其成绩不能混为 AMGM 的结果。
