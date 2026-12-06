> 当前研究状态与源码审查入口（2026-12-06）：[RESEARCH_STATUS](RESEARCH_STATUS.md)。历史描述保留原日期，执行状态以该入口及证据文件为准。

# 属性状态转移评价与反馈驱动 IVS 实验

实现阶段三至五，入口为 `run.py`，全部新增内容位于本目录。历史 pilot、袖长结果、原 Notebook 和成员 B 交付保留原样。

## 分支与开发基础

- 分支：`research/attribute-transition-ivs`，独立 worktree 位于 `D:/Projects/CourseProjects/商务大数据实验/attribute-transition-ivs`。
- 开发基础：`research/sleeve-pilot-20261203` 的 `1f50f28`，包含缓存修复 `b97b78d` 和最新六头/袖长实验交付。它比远端 `research/pilot-study` 的 `fefb717` 多两个提交。
- 已 fetch 核验 origin：main `791e4cc`、memberA `8a27345`、memberb `dbb2e55`、基线 `80796c1`、pilot `fefb717`。
- 原基线 worktree 的 `model/model.py` 未提交修改、数据、检查点和实验目录未改动。未合并成员 B 分支或改写旧分支。
- 新分支只在本地提交，不自动推送远端。Git 提交说明为中文。

## Kaggle Run All

1. 将 `delivery/transition_resources.zip` 上传为一个 Kaggle Dataset；将 `delivery/attribute_transition_kaggle.ipynb` 导入 Kaggle。
2. 挂载已有 `epoch_30.pt` 或 `official_checkpoint.pt`，SHA256 必须为 `155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4`。无需重新下载权重。
3. 挂载 FashionIQ shirt、dress、toptee 的原始图片目录 `images/`。可分开挂载，Notebook 通过软链接汇集，不复制或下载图片。只有 shirt 图片的数据集不足以执行三类实验。
4. 可挂载历史特征目录，或 `sleeve_suite_features.zip`、`sleeve-results.zip`、本轮 `attribute_transition_features.zip`。没有完整来源元数据的旧裸图库张量会拒用并记录原因。
5. Settings 选择 GPU，Run All。小依赖缺失时安装 ftfy、regex、einops、einops-exts、packaging 和旧 tokenizer 的 setuptools 兼容包；如需安装则开启 Internet。图片和检查点不会通过 Internet 下载。
6. 下载 `attribute_transition_analysis.zip` 和 `attribute_transition_features.zip`。脚本错误不会阻止导出单元格；最终单元格再报告运行失败。

资源包自带已校验的六个小型属性头、源码、冻结方案和官方小型 validation 标注；不包含原始图片或 2.5GB 编码器。Notebook 与资源包按清单哈希绑定，勿混用不同版本。

## 冻结实验

| 方法 | 操作 | 排名范围 |
|---|---|---|
| A | 冻结 Context-I2W | 全图库 |
| B | 参考图感知状态转移评价 + 0.02 重排序 | 仅初始 Top100，尾部顺序不变 |
| C | 无参考相对增益的双向约束重排序 | 仅初始 Top100，SoFT-inspired，非原文复现 |
| D | 属性反馈驱动 IVS | 更新后全图库重新检索 |
| E | D 去掉属性置信门控 | 更新后全图库重新检索 |
| F | D 去掉查询锚点损失 | 更新后全图库重新检索 |
| G | D 的可靠候选属性分数确定性置乱 | 更新后全图库重新检索 |

协议：每类别固定均匀抽取 64 查询，不依据目标名次筛选；先执行各类 2 查询 smoke，再执行多属性 64 和原袖长 regression32 / independent64。每个阶段的方法使用完全相同的查询，解析失败、反馈不足、跳过和回退均纳入分母。不同阶段可能重叠，不将它们拼成一个独立大样本。

`protocol_frozen.json` 固定输入指纹、图库顺序、样本、解析结果和全部参数。新三类样本为探索性固定评估，不能证明历史未暴露；原 independent64 继承旧协议的排除记录。冻结后不得根据正确目标调参；如另做监督调参，应建立单独方案和结果目录。

## 命令行

从仓库根目录执行（Linux/Kaggle 示例）：

```bash
python experiments/attribute_transition/run.py \
  --data /path/to/fashion-iq --images /path/to/images \
  --checkpoint /path/to/epoch_30.pt \
  --protocol experiments/attribute_transition/protocol_frozen.json \
  --output /path/to/new-analysis --cache /path/to/shared-cache \
  --device cuda --batch-size 4
```

`--preflight-only` 只核验协议和标注。`--phases smoke_shirt` 可限定功能检查。正式 Run All 不应据 smoke 的目标名次改变参数。恢复同一运行时加 `--resume`，必须保持源码、模型来源、协议、输出目录不变；不能与其他版本拼接。分析与缓存目录须分开。

离线评价可重跑：

```bash
python experiments/attribute_transition/evaluation.py --data /path/to/fashion-iq --output /path/to/analysis
python experiments/attribute_transition/test_transition.py
python experiments/attribute_transition/build_delivery.py --destination delivery
```

本机运行实际模型须使用已有 `.venv-pilot/Scripts/python.exe`；系统 Python 缺少 einops。Torch/torchvision 为 CPU 构建。完整模型合成输入检查命令及结果见 `VALIDATION.md`。

## 输出与检查

- `runtime.json` / `protocol.json`：来源、实现指纹和参数；每阶段 `cache_audit.json` 记录缓存来源及拒用原因。
- `attributes.jsonl`：全部六头类别顺序、完整分数、预测、uncertain 状态。分数未经概率校准。
- `queries/<qid>.npz`：各方法的**完整图库索引排序**，统一先排除参考图。不是只存 Top100。
- `queries/<qid>.evidence.json`：原始候选逐属性操作、参考/候选分数、可靠性、综合反馈及覆盖率。
- `queries/<qid>.json`：梯度、参数/有效权重/查询变化、目标 KL、更新状态和计时；每查询增量落盘。
- `proxy_metrics.csv`：最终 Top10 的属性代理评价，包括 IVS 新召回的候选。
- `update_summary.json`：各方法更新、跳过、回退率与均时；A/B/C 标记不适用，不能当成更新失败。
- `metrics.json`：R@10/50/100（%）、MRR@100（0–1）、全图库精确名次改善/退化/不变数量。
- `paired_statistics.csv`：参考图聚类配对 bootstrap 95% CI、sign-flip 检验和同阶段 Holm 校正。
- `evaluation_private/target_rank_changes.csv`、`manual_review.csv`：推理结束后关联的目标名次与人工核验模板。
- `failure.json`：阶段失败堆栈；未完成的阶段不输出缩小分母后的指标。已完成查询仍保留，可续跑。

实现依据和新增设计见 `METHOD.md`、`SOURCES.md`；实际已验证/未验证事项见 `VALIDATION.md`。不将完整方法称为 training-free，不宣称性能提升或创新已被验证。
