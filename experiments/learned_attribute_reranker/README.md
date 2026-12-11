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
| `kaggle_workflow.py` | 两个 Notebook 共用资源发现、v1/v2 衔接、严格预检、分阶段恢复及结果导出 |
| `runtime_checks.py` | 最小依赖检查/补装、模型前路径核验、少量真实重编码+一条组合查询检查 |
| `resources.py` | images/prepared/cache/training/experiment 分别导出/恢复、SHA256/缓存版本检查、配置路径重定位 |
| `kaggle_cache.py` / `frozen_runtime.py` | 冻结模型缓存、引用路径前置核验、版本和代码来源记录 |
| `tests/test_diagnosis.py`、`tests/test_reranker.py` | 合成集成回归及已有真实资源接口测试 |

## 正式实验前工程验收与 Kaggle 新会话步骤（2026-12-12）

本次基于远端 `51e880ce8aa9576c37bd06990ccb57513835ed76` 做最小工程修复。两个 Notebook 共用 `kaggle_workflow.py` 和 `/kaggle/working/learned_attribute_reranker/kaggle_session.json`；路径、设备、run_id 只在各 Notebook 的 **Cell 2** 设置。默认所有推理、诊断、正式训练、图片恢复、导出开关关闭，仅执行资源预检。模型结构、分类头和 Modify 状态转移公式未改；不增加研究模块。

### 需要挂载哪些数据

| 当前情况 | 必需资源 | 运行方式 |
| --- | --- | --- |
| 有完整 v1 缓存 | cache 全目录、该次原始 queries、原实验 config、prepared 中的 `conditional_contrast_supervision.json` | 保留 v1，自动创建独立 v2 监督 overlay；冻结 gallery/model_inputs/mapping 只读引用源，不重算 |
| 有原生或已迁移 v2 | 完整 v2、原 queries/config、上述条件标签；若是 overlay，还必须有其引用的源缓存 | 校验版本、SHA、schema、A/B、候选和监督后直接诊断；不要求 v1 或 migration 字段 |
| 无历史缓存 | `monica123444/cir-training-resources`、`monica123444/cir-model-weights`、`monica123444/epoch-30`；参考原图可挂载既有 images Dataset，否则显式恢复 | Stage3 用仓库固定 700 条查询构建 v2，随后直接诊断/消融；V0 仅保留真实历史记录 |

历史会话 working 不会自动出现在新会话中。将已保存的 cache/prepared Dataset 加入 Input；具体 Dataset 名称取决于用户保存的版本，本仓库不假定它已存在。**仅缓存模式不需要原始图库特征、参考原图或两个冻结模型权重**，A/B 预测和词表顺序从缓存读取；外部词表/权重若存在则进一步核验。完整诊断必须有独立条件标签，不会跳过 A/B 评价后声称诊断完整。所有输入必须来自可信资源。

若只保存了本工具导出的 ZIP，Cell 2 设置例如：

```python
SESSION['restore_archives'] = [
    ['/kaggle/input/my-cache/cache.zip', str(WORK/'restored/cache')],
    ['/kaggle/input/my-prepared/prepared.zip', str(WORK/'restored/prepared')],
]
```

导入到新目录，核验 sidecar/manifest 后使用。已导入的相同目录只校验，不重复解压；冲突拒绝覆盖。若原始 cir-training-resources 只有交接 ZIP，在 Stage3 Cell 2 设置 `SESSION['bundle_archive']='/kaggle/input/.../bundle.zip'`，明确选择归档；本工具不在多份 ZIP 中猜选。prepared 归档若用于重新构建，还需其来源特征文件；只做缓存诊断不需这些特征。

### 从新会话开始逐阶段运行

1. 从本分支下载 [kaggle_stage3.ipynb](kaggle_stage3.ipynb) 与 [kaggle_reranker_diagnosis.ipynb](kaggle_reranker_diagnosis.ipynb)，导入 Kaggle，打开 Internet。构建或训练选择 T4。Cell 1 核验实际 Git SHA 并输出；默认读取远端本分支 tip，可在运行前通过环境变量 `RERANKER_COMMIT` 固定验收后的 SHA。旧模块已加载时重启 kernel，避免混用版本；dirty checkout 不自动清理。两个 Notebook 若运行在不同 Kaggle 会话，必须分别挂载资源、重填路径。
2. 运行 Stage3 Cell 1–3。Cell 2 在计算前设置 `SESSION['device']='cuda:0'`（只预检可选 CPU）和本次 `run_id`。Cell 3 自动扫描 `/kaggle/working`、`/kaggle/input`，打印并保存 `resource_report.json`，列出路径、缓存版本、缺失项与歧义。同角色存在多份资源，即使内容相同也不静默择优。在 Cell 2 显式填写后重跑 Cell 2–3，例如：

   ```python
   SESSION['selections'].update({
       'cache': '/kaggle/input/my-cache/cache_sleeve_modify_v2',
       'queries': '/kaggle/input/my-cache/source_queries.csv',
       'base_config': '/kaggle/input/my-cache/experiment_config.json',
       'contrast': '/kaggle/input/my-prepared/conditional_contrast_supervision.json',
   })
   ```

   选择原始实验配置，不选择已改参数的 V1/V2/V3 配置。共享配置自动写盘供下一 Notebook 读取。修改输入、设备、配置或代码后换 `run_id`；同一套输入/配置保留 run_id 才能跨 kernel 复用阶段。原始构建阶段记录另存 `WORK/build_stages`；构建输入改变时使用新的 `RERANKER_WORK`，不能复用旧构建记录。
3. **资源预检/恢复或构建**：有 v1/v2 时 Stage3 Cell 4 自动衔接，`RUN_CACHE_BUILD=False` 保持关闭；Cell 5–7 跳过大模型。无缓存时，将 `RUN_CACHE_BUILD=True`；只有尚无 prepared 时设 `RUN_PREPARE=True`，选择 `heads`（含 vocabulary/inference/checkpoints 的包根）、`context_checkpoint`、`bundle`；已有 prepared 时选择 `prepared` 和 `features`。缺参考原图才设 `RUN_IMAGE_RECOVERY=True`，输出放 working；需要备用流扫描才设 `ALLOW_STREAM_SCAN=True`。缺库时显式 `INSTALL_MISSING=True`，不安装旧 requirements 或升级 torch/CUDA。先运行 Cell 5 准备输入，Cell 6 做原始资源预检；建议 `RUN_REAL_SMOKE=True` 做少量真实重编码/组合编码，成功后再执行 Cell 7 缓存构建。该 Smoke 与下一步缓存 Smoke 各有独立用途。Cell 7 写原生 v2，不构造 v1/V0 预测。缓存分片可恢复，完成阶段不会因后续失败重算。构建中断后保留 WORK，继续开启 RUN_CACHE_BUILD；本次未完成阶段的 metadata/部分分片会进入恢复分支，不按完整 v2 加载。
4. **缓存 Smoke Test**：切换诊断 Notebook（同一 kernel 已导入旧模块时先 Restart Session，保留 working 文件），运行 Cell 1–4，读取同一 session 配置，完成版本/资源预检。缺路径会明确失败。设置 `RUN_SMOKE=True`，运行 Cell 5，最多 6 条 validation 查询验证诊断接口；该结果不用于正式 alpha 选择。
5. **完整 validation 诊断**：设 `RUN_FULL_DIAGNOSIS=True`，运行 Cell 6。输出全部 validation 查询的 Baseline、Oracle-Text Rule-A/B、Reference-aware Rule-B、属性得分/残差分布及 alpha 扫描；A/B 分别输出全 validation 和 Top-100 唯一候选池的三类可信标签子集表现、总数/有标签数、Macro-F1、混淆矩阵、AUROC、分数差。全验证集含未知标签，不能伪造其分类真值或将条件子集准确率称为全数据准确率。没有 V0 best.pt 时明确跳过其解析器/门控；有真实 checkpoint 可填 `V0_CHECKPOINT`。训练后的每个变体会补齐相应解析器、梯度和门控诊断。完整 JSON 位于 `RUN_DIR/validation/diagnosis/diagnosis.json`。
6. **正式消融**：先审阅完整 validation，再设 `RUN_TRAINING=True` 运行 Cell 7。`VARIANTS=['V1','V2','V3']` 可改为单一变体以分开运行；`SELECTION_METRIC='val_loss'` 为原对照，改选择方式必须换 run_id。V1 仅修文本监督，V2 仅关闭属性损失，V3 只训练文本并按 val_text_loss 选解析器，正式排序看 `Parsed-Text Fixed Rule-B (V3)`。缺完整 validation 完成记录或输入不一致会阻止正式训练。每个 `train_V*/weights` 保存 best/last/log，每个 `evaluate_V*/validation` 独立后处理；后处理失败重跑不重训。V0 历史真实记录另存 `historical_V0.json`，不运行 V0，不捏造丢失缓存/预测。`EVALUATE_TEST=False` 保持关闭，入口同时拒绝配置中的 test 评价。
7. **结果导出**：设 `RUN_EXPORT=True`，运行 Cell 8；结果包在 `WORK/exports/<run_id>/results.zip`，含各阶段配置/输入哈希/报告/训练权重日志和 V0 历史记录。只导结果保持 `EXPORT_CACHE=False`，需迁移缓存到新会话才设 True 另写一次 `cache.zip`。Stage3 Cell 8 也可独立开 `EXPORT_CACHE=True` 导出缓存至 `WORK/cache_exports/<run_id>`。ZIP 与 `.zip.sha256` 一并保存，用 Kaggle Save Version 保留输出或上传为新 Dataset；working 本身不是持久化存储。相同导出可校验复用，实验增加阶段后用新的导出目录（不要覆盖旧包）。

每个阶段保存 `request.json/completed.json` 和输出 SHA。重新运行 Notebook 时保持上游开关 False，直接运行需要的阶段；函数从磁盘读取已完成记录，不依赖先前 kernel 中的 Smoke/FULL/RESULTS 变量。仍需先执行 Cell 1–4 建立当前路径配置。哈希变化或阶段输出损坏会失败，不静默刷新来源证明。

### 磁盘占用和源文件安全

v1→v2 Notebook 默认 `storage_mode='overlay'`，只复制本地监督及小型元数据，冻结 gallery/model_inputs/mapping 不再完整复制，也不用硬链接。`shared_groups.json` 保存源位置和每个源分片 SHA；读缓存时核验，源变化即停止。源缓存必须保持挂载且只读；跨会话建议直接导出为自包含 ZIP，导出将共享组直接流式写入归档，恢复后不依赖原绝对路径。CLI 的旧默认 `copy` 保留兼容性；省空间须显式 `--storage-mode overlay`。

原生 v2 直接复用，无迁移副本。压紧逐文件只需一个紧凑临时分片，导出额外约需一次归档大小，导入另需解压后大小；各操作预检这些额外空间并保留 64 MiB 余量。导出不创建完整中间缓存，也不打包原始 2.36 GiB 冻结权重。overlay 建立后禁止压紧其源；需要压紧应先完成并保存 receipt，再建立 overlay。CLI 拒绝对 overlay 自身做 `--in-place`，源被外部修改也会因哈希不符失败。压紧会改变物理 SHA：已有导入清单失效时保留旧清单/receipt，重新导出并导入到新目录得到匹配清单，再用于严格预检；不能把旧清单悄悄改成“通过”。失败只清理本次新建的临时项，不清理旧源或用户原有临时文件。

## 可复用命令

以下命令在仓库根目录运行，路径替换为实际挂载。它们不会隐式重建缺失缓存。

```shell
# 缺依赖时才显式 --install-missing；可选 --real-smoke 做少量真实推理。
python -m experiments.learned_attribute_reranker.runtime_checks --config /path/config.json

# 仅对缺少的参考原图显式启用流扫描；不下载全量图片到本地。
python -m experiments.learned_attribute_reranker.restore_reference_images --manifest /path/references.csv --output-dir /path/images --streaming-fallback

# 保留 v1，生成 v2 文本监督；冻结模型、候选集合和特征均不重算。
python -m experiments.learned_attribute_reranker.migrate_supervision --source /path/cache_v1 --destination /path/cache_v2 --queries /path/queries.csv --storage-mode overlay

# 没有 best.pt 时省略 --checkpoint；仍可做 Oracle 规则及 A/B 诊断。
python -m experiments.learned_attribute_reranker.diagnosis --cache /path/cache_v2 --queries /path/queries.csv --contrast /path/prepared/conditional_contrast_supervision.json --output /path/diagnosis_validation --model-config /path/config.json --device cpu
# 若 checkpoint 仍在，可加 --checkpoint /path/best.pt；必须用当时的结构参数。

# 只生成配置；Kaggle 正式执行优先用有阶段校验的 Notebook。v2-only 时省略 --old-cache。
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

2026-12-12 本地工程验收：85 项 unittest 全部通过；另核验 compileall、Notebook nbformat/代码单元编译及实验目录 git diff --check。新增模拟集成覆盖 v1 overlay、无 v1 的原生 v2、模拟新构建 v2 产物到 Smoke→完整 validation→V1/V2/V3→导出、来源哈希变更拒绝、阶段复用、后处理失败不重训、Notebook 中断构建分支和参考图字节校验。模拟构建产物不等于执行了真实冻结编码器。

本轮主要通过合成小样本完成 prepare→loader、监督迁移→诊断、缓存→训练→验证→best/last、导出→恢复→校验及默认不访问 test 的集成回归。新增测试验证三个高目标 logit 的修正 value loss 约 10，而旧正例监督小于 1e-5；未知图像标签不变；规则零权重严格还原；训练软门控/推理硬门控可比较；原图流按 ID 恢复原始字节并续跑。已有测试包含实际本地 A/B 检查点/词表接口抽样，不代表完整验证集识别能力。

Notebook 用 nbformat 验证并编译所有代码单元；本轮没有 Kaggle 挂载和 GPU 环境，**没有执行真实 Notebook 的完整端到端路径，也没有验收 Python 3.13/T4、网络数据流、完整分类器诊断或修正训练效果**。运行步骤就是上述两个 Notebook 的顺序。已查看一次 V0 test；后续正式报告必须披露这一事实，不能将重复调参后的 test 当未触碰的独立确认集。

资源与缓存契约见 [DATA_INTERFACE.md](DATA_INTERFACE.md)。代码和测试完成后停止，不在本地启动正式训练或下载全量数据。

## 本轮补充：基线细粒度属性瓶颈验证

新增主逻辑只有 `baseline_failure_analysis.py`，Kaggle 入口只有 `kaggle_baseline_analysis.ipynb`，回归测试在既有 tests 目录。复用 `diagnosis.py` 的规则分数、gallery 加载、pairwise 评价及现有缓存 Dataset，没有新建仓库、worktree、外层目录或第二套模型。结果统一位于 `results/baseline_failure_analysis/<日期或运行ID>/`。历史目录仅只读核查，未删除、合并或迁移。

### 本地真实统计与可得结论

本地已有完整三类官方 validation 文本：shirt 2,038、dress 2,017、toptee 1,961，共6,016条；另有 shirt 的6,346个图库ID与历史三组 baseline 逐查询精确排名。dress/toptee 标注是在项目外已存在的 attribute-transition-ivs/local_assets/fashion-iq/json 中只读找到；shirt 与当前副本语义一致。每条实际查询有两条 caption，不能拆成两个样本。历史结果中的 A/D/E/F/G 行只提取 A，重复 baseline 不叠加为新查询。

| 历史样本 | n | 原始 R@10 | R@50 | R@100 | 范围 |
| --- | ---: | ---: | ---: | ---: | --- |
| multi_shirt / uniform_shirt64 | 64 | 23.4375% | 46.8750% | 64.0625% | 按 seed=20261204 从 shirt 文本均匀抽样；历史暴露不能排除 |
| sleeve_independent64 | 64 | 21.8750% | 46.8750% | 60.9375% | 历史可解析袖长筛选并排除已暴露参考图；不是全量代表 |
| sleeve_regression32 | 32 | 31.2500% | 46.8750% | 56.2500% | 袖长筛选、已暴露的回归样本，只作探索 |

三组分别保存，不能按 160 个独立、随机查询合并。`independent64` 中有共享参考图，统计以类别+参考图聚类重采样。实际结果、精确 MRR/中位排名、各属性/衣类/单多属性分组、原文与匹配证据见各目录 report.md、summary.json、query_metrics.csv、group_metrics.csv、manual_review.csv 和 figures。

均匀 64 条样本中，当前保守规则识别的袖长明确修改有 8 条，其 R@10=0/8；未检测到袖长明确修改的 56 条为 15/56=26.7857%。R@50 为 1/8 对 29/56，R@100 为 5/8 对 36/56。这是小样本、规则识别后的探索性关联。只有 shirt 排名，尚未验证跨衣类结论；人工规则还未经过盲法审核。现有结果不能证明“所有细粒度属性修改普遍更难”，也不能用历史 E6 报告替代全量逐查询复算。

规则版本 `fashioniq_attribute_scope_v1` 在读取排名前固定。复用真实 12 头词表与历史 constraints.py 的原生别名，但不沿用旧规则将每句属性描述直接默认 Modify 的行为：单纯具体状态描述记 mention；明确 change/make/remove/from-to 或相对 longer/shorter 等才进入检测修改组；具体状态、相对修改和笼统修改分别保留。比较/否定范围以各 caption 的 clause 处理。多属性同句仍有范围歧义，manual_review.csv 提供待填的人审入口；不为获得正向结果调整规则。“未检测到修改”不等于真实没有修改，“提及属性”不等于细粒度难度。

统计输出包括查询/参考图数量、R@10/50/100、完整 MRR、中位排名及95%区间。主要属性对比家族固定为各属性修改 vs 未检测到修改的3个 Recall，使用 Bonferroni familywise 区间；其余分组为描述性探索。类别×两句总词数区间 [0,10)/[10,20)/[20,30)/[30,+∞) 用共同支持样本标准化差值，报告覆盖，不能解释为因果效应。

**小样本边界保护**：经验 Bootstrap 对全命中/全未中组无法生成未观察事件，会给过窄区间。原始 bootstrap 分布仍保留，但主区间在参考图均独立时采用保守 Clopper-Pearson 联合界；边界且有共享参考图时给无信息范围，不宣称显著。单参考图 MRR/中位排名不提供虚假的精确区间。不能仅看 0/8 或退化 bootstrap 区间得出研究问题成立。

### 项目结构与资源审计

只读审计结果在 `results/baseline_failure_analysis/20261211_uniform_shirt64/resource_inventory.json`。当前三套代码目录是已有 Git worktree，不是本轮生成的重复仓库；`attribute-transition-ivs` 另一个已有工作目录在项目外，远端分支和该已有目录也只读核查，未修改它。

| 检查 | 实际发现与建议 |
| --- | --- |
| 重复源码 | worktree、archive/base_snapshot、local_assets/amgm_old_extracted 有相同源码；不同研究版本是有意保留。按 commit/来源引用，不直接合并或删除 |
| 重复资源 | memberb-assets 的 step5b/deliverable 与 Kaggle upload 包中有相同小型头权重；属于交付打包复制，不据此断言重复下载。今后用资源清单/Dataset 版本引用 |
| 同名不同脚本 | audit 记录同名脚本不同 SHA 的候选；例如原模型 model.py 与新增重排序 model.py 本就不同用途，不可凭文件名合并 |
| 大型 Git 文件 | 开始审计时当前 HEAD 没有 >=10 MiB 的 blob；本地 epoch_30.pt 约2.36 GiB，仍是未跟踪资源，本轮不提交。模块 .gitignore 补充 pt/pth/ckpt/npy/npz/zip 排除 |
| 来源不明结果 | 静态检查记录相邻 provenance/config/input_signature/cache_audit 是否存在；不能据此声称复验了所有历史指标。E6 只有报告，没有找到原始全量输出 |
| 硬编码路径 | 发现历史/测试脚本中的 Windows 路径候选；保留历史内容。本轮核心函数只接受配置/参数，运行时路径集中在 Notebook |
| Notebook 入口 | 若干历史 sleeve Notebook 未见显式 EXPECTED_COMMIT 检查，列为静态风险，未连接 Kaggle 不能直接断言已失效。新入口核验 commit、拒绝旧 checkout/已加载旧模块 |

已核查远端研究分支：context-i2w-reproduction、attribute-guidance-module、attribute-transition-ivs、pilot-study、sleeve-pilot-20261203、learned-attribute-reranker；并比对实时远端 tip 与本地 tracking 快照。可获取资源路径及版本记录在 audit，未克隆新的完整仓库。

| 资源 | 状态及下一步 |
| --- | --- |
| shirt 官方验证文本与部分真实排名 | 本地可直接使用；部分 rank_changes.csv 也在 GitHub attribute-guidance-module 分支 |
| dress/toptee 官方标注 | 本地额外已有 attribute-transition-ivs 工作目录可直接读取；[官方仓库 captions](https://github.com/XiaoxiaoGuo/fashion-iq/tree/master/captions) 亦可获取。本轮未下载图片或全量数据 |
| E6 全量 baseline/E6 逐查询输出 | 未在所查本地/远端分支找到。需田果提供 query_id/category/reference_id/target_id、两句 caption、baseline/E6 精确 rank、Top-100 IDs/scores、配置及 commit；报告汇总不能代替 |
| 历史 gallery/query features | 仅见历史 Kaggle 缓存引用；本地 raw queries NPZ 是排名排列，不是特征，不能冒充图库/查询特征 |
| Context-I2W checkpoint、A/B 权重与词表 | 当前本地已有 checkpoint 及历史 memberb12 包；本轮未启动模型或正式训练 |
| V0 cache、training、prepared、参考图、queries、config | 用户报告在 `02-cache-generation` 当前 Kaggle 会话。Codex 本地不能直接读；是否持久化为 Dataset 必须现场检查 |
| FashionIQ 候选可信属性 GT | 未提供；不能用 A/B 预测当 GT 做真实目标 Oracle-GT Recall 结论 |
| 本轮全量 baseline 排名导出 | 未执行；仅提供显式导出入口，优先向组员获取已有结果 |

### Kaggle 入口与用户操作

实际相对路径：`experiments/learned_attribute_reranker/kaggle_baseline_analysis.ipynb`。从 GitHub 下载此 Notebook 导入 Kaggle，或在当前 **02-cache-generation** 会话运行其中代码。新 Notebook/新会话与旧 working 独立，不能自动继承旧文件或变量。

1. Cell 1 核验 Git commit 和最小统计依赖；复用已有代码 checkout，默认 CPU。不安装旧 requirements，不替换 torch/CUDA。
2. Cell 2 集中设置 RESOURCE_ROOT、FashionIQ 标注与精确排名路径、运行开关和输出。旧会话默认 `/kaggle/working/learned_attribute_reranker`；新会话必须指向已持久化缓存 Dataset。用户已有 cir-training-resources、cir-model-weights、epoch-30、imaterialist-features，不表示 V0 cache 已成功备份。
3. Cell 3 检查资源。完整 baseline 属性满足只需 cache 的 model_inputs/mapping/supervision/metadata/row_mapping、queries；A/B 规则另需 gallery A/B 属性分数。参考/六种转换组需 prepared 条件标签；缺该文件仍可做整体/目标组，参考状态标 unknown。
4. Cell 4 调用统一 Python 入口，独立执行可用的 FashionIQ 与 iMaterialist 分析。缺一种资源会明确记录，不阻塞另一种。Cell 5/6 分别展示基线满足能力与 Oracle。Cell 7 显示实际图表和报告。
5. Cell 8 导出 `/kaggle/working/baseline_analysis_<run_id>.zip` 和 `.zip.sha256`。只包含轻量统计，避免再压入16GiB缓存。右侧 Output/Files 下载两者，或 Save Version 后在 Output 下载；下载后本地核对 SHA256。

**需要返回本地的文件**：ZIP 与 SHA256；其中应含 config.json、provenance.json、summary.json、query_metrics.csv、group_metrics.csv、report.md、实际生成的 figures，以及 manual_review.csv（如有）。请另返回人工填写后的 manual_review.csv。缺数据的部分不会创建虚构指标或空图。无需返回2.36GiB原模型权重。

完整 FashionIQ 排名缺失时，可在 CONFIG.fashioniq.feature_resources 按类别提供 gallery_features.npy/gallery_ids.json/query_features.npy/query_ids.json，显式开启 `RUN_FULL_INFERENCE` 做全库打分导出。没有 query_features 时，还需官方模型配置和参考原图，可用同一入口生成组合特征；始终复用 gallery 特征。参考图在排名前排除，真实 target ID 仅在排序后定位名次；稳定 tie 顺序按图库原顺序。默认不执行完整推理。导出命令：

```shell
python -m experiments.learned_attribute_reranker.baseline_failure_analysis --config /path/analysis.json --export-feature-ranks /path/baseline_query_ranks.csv
# 若确实缺 query features，额外显式 --allow-inference，且提供 context_i2w/reference images。
python -m experiments.learned_attribute_reranker.baseline_failure_analysis --config /path/analysis.json --output /path/results/new_run --export-zip /path/baseline_analysis.zip
```

### iMaterialist 满足率与 Oracle 的定义

只读 validation 原始排序。Attribute Satisfaction@1/5/10/20/50/100 同时报 micro（已知满足总数/已知候选总数）、macro（有已知标签的查询等权）、已知覆盖、满足/违反/未知数，以及 First Satisfied Rank、未找到已知满足候选比例。按目标袖长、可信参考袖长和实际出现的六种转换方向分组，缺失参考状态明确 unknown。

随机参照针对**同一实际候选池**，逐查询计算精确已知覆盖、任一满足候选命中概率与 first-rank 期望；随机排列 Monte Carlo 估计整个池的 micro/macro 满足率，报告数值标准误，不假设满足率50%。随机 pairwise 期望在存在有效正负对时才为0.5。

Oracle-GT 先核验 metadata.supervision_label_source_types 仅含 real/deterministic_derived，来源缺失或含 CLIP 伪标签时明确跳过；再按“已知满足 > 未知 > 已知违反”分区，同区保留 baseline 顺序，候选集合不变。它直接使用评价标签，满足率提升有循环性，不是独立研究证据。Oracle-Text-A/B 复用 diagnosis.rule_scores，只使用已知文本目标和冻结分类器属性分数；alpha 扫描及选择仅用 validation。真实 FashionIQ Top-100 覆盖（R@100）给固定池目标召回上限，iMaterialist 模拟满足率不能替代真实 Recall。

### 缓存存储修复与空间预检

用户报告的 Kaggle 实测为149个 gallery 分片，单片逻辑0.75 MiB、底层storage 111.1875 MiB、冗余148.25倍，gallery 共16.254 GiB；这是用户现场记录，本轮没有本地复测该大缓存。已证实 `gallery_features[start:stop].cpu()` 在 CPU 上可能仍是大张量视图；连续视图调用 contiguous() 也不一定切断底层 storage。新写入使用独立 clone，并在 ResumableCache.save 递归压紧所有张量，包括 model_inputs 中的切片及 expand mask。保持 dtype/shape/数值、ID、split 不变，不修改模型结构。

旧缓存可逐分片压紧，无需重跑冻结模型。以下命令只在用户明确运行后原地替换，每个分片先写紧凑临时文件、重新加载并逐值校验，再替换；receipt 保存原/新文件大小、哈希及数值一致记录。用户正在手动修复时不要同时运行或并发统计。

```shell
python -m experiments.learned_attribute_reranker.resources compact --cache /kaggle/working/learned_attribute_reranker/cache_sleeve_modify_v1 --groups gallery --in-place --output /kaggle/working/gallery_compaction_receipt_new_run
# 不加 --in-place 时，仅将指定分组写入全新 output 目录；它不是完整可训练缓存。
```

物理压紧改变 .pt 的字节哈希，但不改变张量数值或 cache metadata；已通过数值验证的紧凑旧缓存继续被 Dataset/分析入口接受。若原目录有导入归档的旧 resource_manifest，它仍对应旧字节，verify 会报不匹配；保留它和 receipt 作为来源记录，重新 export 为紧凑资源生成新 manifest，不能把旧物理哈希当作仍然匹配。

缓存保存、压紧、监督迁移、ZIP 导出/恢复均做剩余磁盘空间预检（含64MiB安全余量）。只清理**本次创建**的失败临时文件/目录，不清理用户原有 .tmp/.migrating/.importing；原文件只有校验成功才替换。源缓存16GiB时 copy 模式迁移/ZIP仍可能需要同等额外空间；2026-12-12 Notebook 已默认 overlay 免复制冻结组，但归档仍需一次 ZIP 空间，应先完成逐分片压紧。未在当前 Kaggle 磁盘现场验收，不声称已修复用户正在运行的会话。

### 本轮验证边界

新增回归覆盖：两句caption范围、mention/modify区分、重复方法行与ID冲突、参考图聚类、Recall/MRR/中位数、极端小样本区间、类别/长度调整、未知标签/随机池期望、Oracle-GT候选不变、真目标不参与特征排序、紧凑序列化大小及数值一致、旧缓存兼容、空间不足和异常清理、缺一种资源时另一种正常执行、默认仅 validation、Notebook 8个单元格格式与安全开关。

真实 Kaggle V0 属性满足曲线、六类转换、A/B 与 Oracle-GT 对照仍须用户运行；Python 3.13/T4、网页运行和完整模型排名导出未验收。没有操作 Kaggle 网页、租服务器或启动正式训练；开发与现有本地 CPU 分析完成后停止。

2026-12-11 基线分析轮次验收：当时全套74项 unittest通过，compileall、Notebook nbformat/全部代码单元编译和实验目录 git diff --check 通过。真实部分排名的轻量 CPU 分析与图表已执行；真实 Kaggle Notebook、GPU推理和V0现场存储压紧未执行。

本轮最终三组报告均包含6,016条真实验证文本的规则计数；排名指标仍仅来自各组shirt样本。均匀64组袖长R@10差值的边界保护95%区间为[-42.19,+27.59]个百分点，包含零；R@50在多重比较校正后也不能据此断言差异。研究问题尚待全量排名及人工规则审核。

另有 results/baseline/fashioniq_<类别>_baseline.log 三类聚合日志，但没有与之配套的全量逐查询排名及完整来源核验；未将聚合日志用于本轮分组指标，也未据此补造查询结果。
