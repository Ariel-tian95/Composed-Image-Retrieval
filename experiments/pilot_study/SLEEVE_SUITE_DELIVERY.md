# 袖长对照实验交付与 Kaggle 操作（2026-12-04）

## 当前完成状态

沿用已完成的缓存修复、原始源码及结果保留、18 项历史单元测试和六头权重，不重新开发这些部分。新增流程与旧 `sleeve_pilot.py` 分离，历史 `sleeve_kaggle.ipynb` 和下载原件保留。

本地没有 FashionIQ 原图，用户已确认图片只在 Kaggle。因此本轮**没有进行本地真实图片前向，也没有运行真实 2/32/64 条 GPU 实验**。新 Notebook 将真实图片联调作为第一个实际执行阶段，通过后自动继续全部实验；不能把尚未产生的结果写为通过。

已完成的本地真实资产检查是“3 条历史真实图像特征 → 真实六个分类头”：形状 `[3,768]`、float32、L2 范数在 1 附近，六属性结构校验通过，批处理和原公开接口的最大分数误差为 `5.960464477539063e-08`。原始记录在 `evidence/sleeve_suite_20261204/local_real_feature_check.json`，其中保存全部六属性输出。该检查没有图像编码器前向，旧特征缓存也缺少完整像素/源码来源证明，不能据此认定历史训练编码器等价，更不能计算分类准确率。

| 历史图像 ID | 袖长预测 | 领口预测 | 图案输出 |
| --- | --- | --- | --- |
| B000KENMD8 | Short Sleeves | Round Neck | Hearts |
| B005AD7WZI | Short Sleeves | Round Neck | Camouflage |
| B0013EO152 | Short Sleeves | U-Necks | unknown（无类别过阈值） |

表中均为未经人工标签核实的模型输出，不是识别正确的证据。

## 最少上传文件

已整理的交付目录：

`D:/Projects/CourseProjects/Context-I2W/memberb-assets/kaggle_sleeve_suite_upload/`

必须使用本轮生成的匹配文件对：

1. `sleeve_comparison_kaggle.ipynb`：导入 Kaggle 的 Notebook。
2. `sleeve_suite_resources.zip`：约 1.9 MB，包含本轮代码、核验过的原始模型源码/分词资源、六个真实分类头、原词表/冻结阈值和冻结采样方案。

同目录 `sleeve_suite_resources/` 是可直接上传的展开版；其中 `attribute_recognition/heads/` 已摆好六头，无需从 step5b 手动复制。压缩包和展开目录二选一上传，不必同时挂载，也不需要重新上传 step5b.zip。Notebook 会核验整份资源清单，拒绝 Notebook/资源包版本不匹配。

主 Notebook 的绝对路径：

`D:/Projects/CourseProjects/Context-I2W/context-i2w-sleeve/experiments/pilot_study/sleeve_comparison_kaggle.ipynb`

## Kaggle 操作步骤

1. 新建一个私有 Kaggle Dataset，上传 `sleeve_suite_resources.zip`（或展开目录中的完整内容）。保留文件名。它不含 FashionIQ 原图或 2.5 GB 检查点。
2. 新建/导入 `sleeve_comparison_kaggle.ipynb`。用 **Add Input** 挂载新建的小资源 Dataset，再挂载你之前实际成功运行所用的 FashionIQ 图片、标注和官方检查点数据源。可以直接复用之前 Notebook 的输出作为输入，无需再次下载或上传原始资产。
3. 若有之前的 `sleeve-results` 输出，也挂载它，以便自动寻找 `images_*.pt`。如果只有打包后的旧 `sleeve-results.zip`，Notebook 也会自动解压并检查；新一轮的 `sleeve_suite_features.zip` 也支持直接挂载或展开后挂载。不带来源元数据的 `gallery_features_*.pt` 会明确拒绝复用，不会靠文件名猜测安全。
4. 在 Notebook **Settings → Accelerator** 选择可用 GPU。小依赖缺失时 Notebook 会自动安装；允许联网即可，不会下载图片、模型或额外权重。所有推理使用一个 GPU。
5. 直接执行 **Save Version → Save & Run All**。它在新的干净会话从头运行；不要只保存旧交互会话的状态。整个流程无需改源码、改路径或调整单元格顺序。
6. 完成后在保存版本的 Output 下载 `sleeve_suite_analysis.zip` 和 `sleeve_suite_features.zip`。Notebook 同时显示两个文件的下载链接。Kaggle 的输入挂载、GPU 配置和干净会话保存机制见 [官方 Notebook 文档](https://www.kaggle.com/docs/notebooks)。

Notebook 自动发现以下内容，不要求 Dataset 的顶层名字固定：

| 资源 | 发现与校验方式 |
| --- | --- |
| captions | `json/` 或 `captions/` 下的 `cap.shirt.val.json`，目标无关输入指纹必须符合冻结方案 |
| 图库列表 | `split.shirt.val.json`，固定原 6346 图的 ID 与顺序；标注分开挂载也能自动暂存拼接 |
| 图片 | `images/` 目录，检查参考图、图库首尾 ID，再在正式推理前核查全部所需图片存在 |
| 官方检查点 | `epoch_30.pt` 或 `official_checkpoint.pt`，大小 2,532,409,369 字节、SHA256 `155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4` |
| 历史完整资产包 | 如挂载 `context_i2w_assets.zip`，自动安全解压后发现上述资源 |
| 缓存 | 优先复用有完整元数据的图像缓存及本轮 query/attribute 缓存；不匹配或损坏缓存保留拒绝原因并重新计算缺失部分 |

## 自动执行顺序与实验组

1. **真实图片联调**：选择两个测试查询的参考图和一个按固定顺序选择的图库图，不按正确目标选图。实际检查 `[N,3,224,224]` 像素、`[N,768]` 图像特征、float32 和 L2 范数；调用原六头公开接口验证结构；核对批处理分数、标签、阈值决定与原接口一致。再计算一条组合查询并在这 3 张图上跑完反馈和重排序。这个小候选集阶段只产出功能检查，不计算检索成绩或分类准确率。
2. **2 条查询**：用完整图库做端到端测试。
3. **原 32 条**：沿用原文本筛选和 seed=20261203 所确定的顺序，包含前 2 条。
4. **独立 64 条**：运行前冻结；不根据 2 条或 32 条的结果改变任何参数，不按成绩提前停止。

| 分组 | 方法 | 袖长类别 |
| --- | --- | --- |
| A | 原始 Context-I2W | 不使用属性反馈 |
| B | 类别空间匹配的 CLIP 袖长反馈 | 无袖、短袖、长袖 |
| C | 成员 B 袖长分类头反馈 | 无袖、短袖、长袖 |
| D | 在同一查询候选集内随机打乱 C 的反馈 | 与 C 相同，只打乱反馈分配 |
| B4 | 历史四分类 CLIP 代理的额外对照 | 无袖、短袖、七分袖、长袖 |

主类别空间控制比较是 **C−B**，方法 B 不再指旧三组实验中的历史“方法 B”。旧三组结果的标识及成绩留在旧 Notebook，未重新命名覆盖。B4 保留原四个 prompt、顺序及计算规则；对原 32 条的反馈数值与旧函数做了直接等价性测试。新流程额外明确边界状态，旧源码仍保留原样供审计。

统一 Top100、权重 0.02、置信度门槛 0.35、第一二名分差门槛 0.06。证据不足、属性冲突、三类空间不支持的七分袖、未知解析及尚不支持的混合约束贡献 0，不删除查询。无指定值的 preserve 还要求参考图分布充分。satisfied/violation 是代理状态，不是人工确认事实。D 的证据标记明确说明是从 C 置乱而来，不伪装成该候选图的属性判断。

模型与六头全部冻结，不训练、不调参、不更新 IVS/VTE，不引入 SoFT；正确目标只在当前阶段全部排名落盘之后读入离线评价。真实六头的分数未经概率校准。

## 独立样本与统计口径

冻结文件为 `configs/sleeve_suite_frozen.json`，方案 SHA256：

`d351e5a110f2a9ad8bec831d5103c1915fcf69b7cc4ee098941cbc770bf09e19`

排除此前 160 条已知开发样本及原 32 条的并集，共 190 个查询 ID；排除它们的参考图以及相同“参考图＋规范化文本”组合。剩余合格的 64 条袖长查询全部固定下来，包含 63 条 modify、1 条 exclude，没有看目标排名筛样本。64 条内部有共享参考图，共 61 个参考图簇，所以不将 64 行简单视为独立图像。未记录的历史人工暴露无法由本地文件完全排除，交付方案中保留这一限制。

每个阶段均输出：Recall@10、Recall@50、Recall@100（百分比）、MRR@100（0–1，Top100 外目标贡献 0）、逐查询截断排名变化、改善/退化/不变数量、六属性预测、袖长分布、反馈覆盖率、查询覆盖率、非零反馈数量及各类证据状态计数。排名 101 仅表示 Top100 外；固定候选集使所有组 Recall@100 必须一致，程序会断言检查。

预先指定 C−A、C−B、C−D 三个主比较，对四个指标做参考图簇级配对 bootstrap 95% 区间和双侧簇级符号置换检验，同阶段 12 项主检验做 Holm 校正。查询级精确 McNemar 仅为描述性附加字段，不用它代替簇级主检验。32 条与 2 条只作回归/功能分析，不混入 64 条的验证结果；区间和 p 值不等于证明改进。

## 缓存、分包与失败处理

一个进程只加载一次编码器，先把少量联调图的新特征保存为可验证缓存，再准备一次“图库＋所有参考图”的联合特征。后续各组、各阶段共享此张量；2 条组合查询特征在 32 条阶段复用，独立 64 条不会重新编码图库。旧缓存的内存地址已由此前修复稳定化；仅允许已由成员 B 原始源码校验器确认的 LF/CRLF 官方源码等价指纹转换，并留下记录，不放宽检查点、图片字节、ID 顺序或预处理校验。

`sleeve_suite_analysis.zip` 保存冻结方案、日志、来源信息、真实图片联调 JSON、小候选重排序、图像属性摘要、各阶段指标/Top100 排名/反馈覆盖/配对统计和 `evaluation_private` 内的目标排名变化。

`sleeve_suite_features.zip` 单独保存验证过的图像特征、组合查询特征、六头完整逐类分数和 CLIP 分布；元数据包含类别顺序、冻结阈值、源码/权重/图片指纹。不含正确目标标签。下次直接作为输入挂载即可复用。

每次 Notebook 运行创建新的分析目录，缓存目录固定共享，避免失败时把旧成绩当成本次结果。即使推理子进程失败，后续下载单元格仍先打包本次日志和已有产物，再明确报错；未运行阶段不写占位指标。损坏派生缓存移为 `.rejected` 并记录原因，不要求手动删除。

## 本轮代码与验证

| 文件 | 用途 |
| --- | --- |
| `suite_protocol.py` | 冻结目标无关采样、统一证据规则、A/B/B4/C/D 排序 |
| `suite_runtime.py` | 真实编码器、批量六头、少量原图联调、来源验证与共享缓存 |
| `suite_evaluation.py` | 离线指标、聚类配对统计、Holm 校正 |
| `run_sleeve_suite.py` | 真实图片 → 2 → 32 → 64 自动顺序、结果与分包 |
| `build_suite_delivery.py` | 固定资源和采样清单、生成配套 Notebook 与上传目录 |
| `check_suite_real_features.py` | 已实际执行的本地 3 条真实历史特征/真实六头检查 |
| `test_sleeve_suite.py` | 本轮新增轻量测试；不重复开发历史 18 项测试 |

生成命令：

```powershell
python -B experiments/pilot_study/scripts/build_suite_delivery.py --data ../context-i2w/data/fashion-iq
python -B -m unittest discover -s experiments/pilot_study/scripts -p test_sleeve_suite.py -v
```

轻量测试使用合成特征/合成目标验证完整 2/32/64 控制流，断言图库准备只调用一次；不会使用独立 64 条的真实目标来评价开发中的替身模型。还执行 Notebook 的真实资源解压与自动发现代码，以模拟的分离挂载目录和检查点检查来源匹配、标注拼接及图片定位；该测试不等于真实 Kaggle GPU Run All。最终测试输出见 `evidence/sleeve_suite_20261204/unit_tests.txt`。

## 尚未验证

- Kaggle 上的原图前向、真实小候选端到端与完整 2/32/64 条 GPU 实验，均待本 Notebook 实际运行；本轮没有新增真实检索成绩。
- FashionIQ 人工属性标注准确率；本方案没有人为制造标签，少量照片输出或检索指标均不能替代分类准确率。
- 成员 B 历史训练特征的视觉编码器等价性。当前候选的源码、检查点、维度和推理规则已固定且可检查，但不能据此倒推出历史训练环境完全一致。
- Notebook 的实际输出图表和页面需在 Kaggle 成功运行后检查；本地仅完成结构、源码、资源发现与控制流验证。
