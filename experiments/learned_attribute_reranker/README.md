# 可学习属性状态转移重排序器

本轮交付聚焦三类核心袖长 `Sleeveless / Short Sleeves / Long Sleeved` 的显式单目标 `Modify`。冻结官方 Context-I2W 和 memberb 12 头分类器；候选来自同一原始 split 的 Context-I2W Top-100。未知图像标签保留未知。下述候选约束指标不是 FashionIQ Recall。

## 第一轮真实 Kaggle 结果（V0，负向结果保留）

来源：用户提供的实际 Kaggle 输出，代码提交 `34012855e65d40d4167daf78132c020fb04f8540`。完整参数、8 轮日志、A/B 使用方式、候选对数量和操作参数保存在 [metrics.json](results/first_real_run_v0/metrics.json)。这些是已发生的真实实验记录；本轮没有重跑该实验。

| 测试指标 | 原始排序 | Learned Reranker |
| --- | ---: | ---: |
| Micro Pairwise Accuracy | 0.5312564622 | 0.4680301088 |
| Top-1 Satisfaction Rate | 0.5520833333 | 0.4347826087 |
| Top-1 Coverage | 0.96 | 0.92 |

AdamW，lr=0.001，batch=8，最大 20 轮，patience=4，alpha=0.2，lambda_text=lambda_attr=1，margin=0.2。实际 8 轮，best epoch 索引 3（第 4 轮），best validation loss=1.4960423066。测试 rank/text/attribute loss 分别为 0.7988643600 / 0.0000088489 / 0.6941572015；候选监督覆盖 0.8563，100 条测试查询。train/validation/test 可比排序对为 674496 / 144116 / 145074。

真实流程已完成 37,952×768 特征核验、500/100/100 查询、697 张参考图恢复、官方模型推理、A/B 缓存及训练评价。旧 README 中“尚未缓存/尚未训练”的阶段状态已由本记录替代。Kaggle 已重启，缓存和 best.pt 的实际存续未知。**不能据此声称性能提升，也不能重建或伪造丢失的第一轮预测。测试结果已查看过，后续开发仅用 train/validation。**

## 已证实问题与尚待验证原因

| 检查 | 结论与处理 |
| --- | --- |
| 文本目标监督 | 已证实旧 `build_constraint_supervision` 只将指定目标设为 1 并 mask，没有其他两个核心文本目标的 0 监督。三个 sigmoid 同时接近 1 仍可有近零 value loss。现在仅对整条查询唯一的显式核心袖长 Modify 监督三个文本选择位置；其他属性/非核心袖长/开放文本/复杂组合保持原规则。 |
| 图像标签 | 文本目标的 0 表示“文本没有选择该核心目标”，不表示图像中该属性不存在。图像原 positive/unknown 语义及既有条件 overlay 均未改；不将缺失图像标签转换为负例。 |
| 目标索引 | 监督、sigmoid value head、推理门控和属性比较全部使用词表的全局 attribute_id 索引。诊断再次核对候选/参考属性与 selected gallery 分数完全一致，并核验 A/B mask、checkpoint mask、gallery 行序。 |
| 总损失与排序背离 | 日志中 train text loss 从 0.135425 降至约 8e-6，排序损失约 0.798 且准确率下降。第 1 到第 8 轮总 train loss 降低 0.144356，其中文本项降低 0.135418（约 93.8%），属性项降低 0.009644，排序项反而增加 0.000706。第一轮“损失下降”不等于文本正确区分类别；梯度是否冲突、分类器是否可区分仍需真实缓存诊断。 |
| 排序损失方向 | 正例行减负例列，`softplus(margin-gap)`；同查询 pair mask，按有效 pair 聚合，未知位置不入对。回归测试验证正确方向。Micro 按 pair 计权，新增 Macro 按有有效 pair 的 query 等权。 |
| 训练/推理门控 | 已确认存在软门控/硬门控差异。诊断关闭 dropout，使用相同输入比较分数、Top-1 和排序指标；尚未认定为首轮性能下降的主因。 |
| Modify 与属性满足 BCE | 对概率属性输入，原 Modify 原始状态非负。若仅 Modify 激活且 scale>0、bias>=0，经过 tanh 后状态 logit 仍非负，因此 sigmoid 无法表达 <0.5 的违反状态。V0 Modify scale=1.022705、bias=0.031516，此表达限制值得检查；实际输出还混合操作概率，须结合解析正确率判断。先用 V2 隔离属性损失，不同时改模型结构。 |
| alpha 与残差 | 诊断输出原始正负相似度差、相邻排序差、delta 和 alpha 残差分布。alpha=0.2 是否干预过强尚待真实缓存验证；规则扫描 0/0.005/0.01/0.02/0.05/0.1/0.2。 |
| 操作 scale | 当前未加正值约束，保留 V0 结构以便最小对照。V0 实际四个 scale 都是正数，负 scale 不是已证实原因。 |
| 工程契约 | 已修复图库 manifest 强制 image_path；仅参考图需要原图。所有参考路径在加载大模型前核验。`root` 到 `context_root` 显式参数映射统一；Notebook 不再解包配置到 loader。 |
| 测试泄漏风险 | 旧训练结束默认评价 test。现在 `training.evaluate_test=false` 为默认；开发不创建 test Dataset、不计算 test 指标。划分契约核验可读取所有 split 的 ID，不属于测试指标评价。 |

最小修复没有改变模型结构、12 头分类器、冻结特征、原始候选集或任务范围。没有增加 V4；只有真实诊断支持时再决定结构调整。

## 入口与文件职责

| 文件 | 用途 |
| --- | --- |
| `data_interface.py` | 参考图/图库接口分离，三类文本目标选择监督；图像标签和条件监督独立 |
| `migrate_supervision.py` | 从旧缓存+原 query 标注迁移文本监督，独立目录保存 v2，逐字节验证推理资源未变 |
| `diagnosis.py` | 文本概率矩阵、目标 Top-1/阈值错误、Modify 准确率；A/B 条件分类、分数分布、AUROC；规则与 learned 对照；梯度/门控/残差诊断 |
| `experiments.py` | 生成独立 V0/V1/V2/V3 配置，只有显式 `--run` 才训练；V0 只保留历史记录 |
| `training.py` / `train.py` | 缓存训练、损失日志、时间、micro/macro、分目标指标，loss/排序指标选择及默认关闭 test |
| `restore_reference_images.py` | Viewer 命中立即保存；可选原始 stream 备用；原字节、断点续跑、来源/哈希/缺失/耗时清单 |
| `runtime_checks.py` | 最小依赖检查/补装、模型前路径核验、少量真实重编码+一条组合查询检查 |
| `resources.py` | images/prepared/cache/training 分别导出/恢复、SHA256/缓存版本检查、配置路径重定位 |
| `kaggle_cache.py` / `frozen_runtime.py` | 冻结模型缓存、引用路径前置核验、版本和代码来源记录 |
| `tests/test_diagnosis.py`、`tests/test_reranker.py` | 合成集成回归及已有真实资源接口测试 |

## 下一次 Kaggle 运行顺序与数据挂载

1. 优先寻找持久化的 cache、prepared、queries、参考图和可选 V0 best.pt。缺少文件明确报错，不默认为空数据。只有缓存确实不存在时才通过 stage3 显式构建；本轮没有执行恢复下载或正式训练。
2. 使用 [kaggle_stage3.ipynb](kaggle_stage3.ipynb) 做缓存恢复/构建。构建时挂载 `monica123444/cir-training-resources`、`monica123444/cir-model-weights`、`monica123444/epoch-30`，资源包支持已解压目录或唯一的本地交接 ZIP（prepare 开关打开时解压）；Python 3.13/T4 的真实兼容性尚待验收。Cell 1 可设 `RERANKER_COMMIT` 固定 SHA；默认查询远端分支并严格核验 checkout。过期或有修改的 checkout 拒绝复用，不自动清理。路径在 Cell 3 配置。
3. 先检查最小依赖；缺库时显式设 `INSTALL_MISSING=True`。只安装缺失的 einops-exts/einops/ftfy/regex/braceexpand/wandb/tensorboard/pyarrow 等；约束已有 torch/torchvision/torchaudio 版本，不安装论文旧 requirements，不升级 PyTorch/CUDA。
4. 复用仓库已持久化的 [固定查询](results/conditional_sleeve_modify_20261211/queries.csv)、[统计](results/conditional_sleeve_modify_20261211/query_statistics.json)、[参考 ID 清单](results/conditional_sleeve_modify_20261211/reference_images.csv)，不重新采样。仅在必要时打开 prepare/图片恢复开关。Viewer 部分索引未命中不会阻止已找到图片保存；显式打开 `ALLOW_STREAM_SCAN` 后按原数据流匹配，不替换缺失图。历史实际恢复约扫描 105,000 行、耗时 301.89 秒恢复 697 张；本轮未重跑。
5. 加载模型前 `preflight` 检查所有参考图。可开启 `RUN_REAL_SMOKE`：少量参考图重新编码、与历史 768 维特征比较余弦（默认门槛 0.98），执行一条真实组合查询，核验有限值、维度和冻结状态。该门槛是运行检查，不是识别性能指标。再显式开启完整缓存构建；已有缓存可直接由 Dataset 校验后复用。
6. 使用 [kaggle_reranker_diagnosis.ipynb](kaggle_reranker_diagnosis.ipynb)。只需缓存、固定查询、prepared 中的条件标签和实验配置；不需要重新加载大模型。先迁移文本监督、跑最多 6 条 validation 查询 Smoke，再显式开启完整 validation 诊断。Smoke 的 alpha 结果只证明流程，不能用于正式选择。V0 best.pt 若不存在，不输出该模型概率矩阵或 learned 指标。
7. 查看完整 validation 的解析矩阵、A/B 全集合与 Top-100 池诊断、Oracle Text 对照、梯度与门控，再开启 V1/V2/V3 正式训练。默认训练和 test 均关闭。配置与结果写独立目录，拒绝覆盖 best/last/log；按 validation 选择权重和 alpha。开发结束后停止，等待实际 Kaggle 结果。
8. 分别导出资源，保留 ZIP 及 `.sha256`，使用 Kaggle Save Version 保存输出或上传为资源 Dataset；仅保存在 working 不能保证会话重启后仍存在。原始 2.36 GiB checkpoint 由独立挂载复用。

## 可复用命令

以下命令在仓库根目录运行，路径替换为实际挂载。它们不会隐式重建缺失缓存。

```shell
# 缺依赖时才显式 --install-missing；可选 --real-smoke 做少量真实推理。
python -m experiments.learned_attribute_reranker.runtime_checks --config /path/config.json

# 仅对缺少的参考原图显式启用流扫描；不下载全量图片到本地。
python -m experiments.learned_attribute_reranker.restore_reference_images --manifest /path/references.csv --output-dir /path/images --streaming-fallback

# 保留 v1，生成 v2 文本监督；冻结模型、候选集合和特征均不重算。
python -m experiments.learned_attribute_reranker.migrate_supervision --source /path/cache_v1 --destination /path/cache_v2 --queries /path/queries.csv

# 没有 best.pt 时省略 --checkpoint；仍可做 Oracle 规则及 A/B 诊断。
python -m experiments.learned_attribute_reranker.diagnosis --cache /path/cache_v2 --queries /path/queries.csv --contrast /path/prepared/conditional_contrast_supervision.json --output /path/diagnosis_validation --model-config /path/config.json --device cpu
# 若 checkpoint 仍在，可加 --checkpoint /path/best.pt；必须用当时的结构参数。

# 只生成配置；确认完整 validation 诊断后再加 --run V1 V2 V3。
python -m experiments.learned_attribute_reranker.experiments --config /path/config.json --old-cache /path/cache_v1 --corrected-cache /path/cache_v2 --output /path/ablations_loss --selection-metric val_loss
# 另开输出目录，用 --selection-metric pairwise_accuracy 比较排序指标选择。

python -m experiments.learned_attribute_reranker.resources export --kind cache --source /path/cache_v2 --archive /path/exports/cache.zip
python -m experiments.learned_attribute_reranker.resources import --archive /path/exports/cache.zip --destination /path/restored/cache
python -m experiments.learned_attribute_reranker.resources verify --root /path/restored/cache
# relocate 使用 --config、--replacements JSON、--output，生成新配置而不改缓存元数据。
```

V0 是已保留的失败结果。V1 仅修文本监督；V2 继承 V1，lambda_attr=0；V3 仅反传文本损失、按 val_text_loss 选解析器，再读取 `Parsed-Text Fixed Rule-B (V3)` 的正式排序指标。V3 transition 输出仅为诊断，不作为方法结果。V1/V2 对照分别保留原 val_loss 选择模式与显式 pairwise/macro 选择模式，seed、alpha、其他配置继承 base。V4 未实施。

Oracle Text Rule-A/B 直接使用查询明确指定的目标，Reference-aware Rule-B 结合参考与候选的目标存在/变化及其他核心状态的下降；不使用候选真实标签构造分数。它们是已知正确文本解析的诊断上界对照，不属于自动解析方法，也不是理论绝对上界。alpha=0 返回原始分数的逐元素精确副本；阈值和参数仅根据 validation 选择。自动方法使用预测文本，标签只用于损失和评价。

## 测试与验收边界

```shell
python -m unittest discover -s experiments/learned_attribute_reranker/tests -v
python -m compileall -q experiments/learned_attribute_reranker
```

本地最终验证：61 项 unittest 全部通过；compileall、Notebook nbformat/代码单元编译及本轮实验目录的 git diff --check 通过。

本轮主要通过合成小样本完成 prepare→loader、监督迁移→诊断、缓存→训练→验证→best/last、导出→恢复→校验及默认不访问 test 的集成回归。新增测试验证三个高目标 logit 的修正 value loss 约 10，而旧正例监督小于 1e-5；未知图像标签不变；规则零权重严格还原；训练软门控/推理硬门控可比较；原图流按 ID 恢复原始字节并续跑。已有测试包含实际本地 A/B 检查点/词表接口抽样，不代表完整验证集识别能力。

Notebook 用 nbformat 验证并编译所有代码单元；本轮没有 Kaggle 挂载和 GPU 环境，**没有执行真实 Notebook 的完整端到端路径，也没有验收 Python 3.13/T4、网络数据流、完整分类器诊断或修正训练效果**。运行步骤就是上述两个 Notebook 的顺序。已查看一次 V0 test；后续正式报告必须披露这一事实，不能将重复调参后的 test 当未触碰的独立确认集。

资源与缓存契约见 [DATA_INTERFACE.md](DATA_INTERFACE.md)。代码和测试完成后停止，不在本地启动正式训练或下载全量数据。
