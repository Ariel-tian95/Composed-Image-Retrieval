# 连续语义子空间视觉变换实验（CSS-Edit，暂用名）

**状态：v3 已接入 experiment/continuous-semantic 分支。CPU 单元测试及真实缓存预检通过，完整权重加载、文本推理和正式检索待验证。** 本目录不是训练好的新模型，也不代表已经提升检索指标。它对应原始研究设想的一个可证伪的最小实现。

## 1. 与原目标的关系

研究目标是提高零样本组合图像检索（Zero-Shot Composed Image Retrieval, ZS-CIR）的真实检索性能，在尽量保留参考图像信息的同时，由完整修改文本连续调节图像特征。此前 `attribute_delta` 版本把文本和参考图先转为离散新旧属性，再查找固定差分，实际只覆盖 11/6016 条查询。本版本不使用属性识别头、不做关键字筛选、不判定查询是否属于某一属性、不使用目标图像构建查询。预定义词仅用于构造连续方向基底，所有完整修改文本参与软投影。数值上可能出现近零更新，这是待观察的结果，不是按文字规则回退。

## 2. 数学实现（冻结编码器，无模型训练）

在同一 CLIP ViT-L/14 最终共享空间（768 维）中工作。设单位参考图向量为 v，原始双句文本编码为 t，Context-I2W 最终组合查询为 q0，图库单位特征为 g。原始双句保留反序 `b and a` 口径，保证基线可比较。另将完整修改文本接到类别中性提示语之后，取差 d = E_T(neutral + full text) − E_T(neutral)。这是一种去除通用品类提示的文本对比方向假设，不等同于已知的真实目标−参考图方向。

**属性空间构造。** 对颜色、袖长、领型、衣长、图案、版型、纹理、风格八组词，使用固定的三个通用模板，分别进行单位化文本编码。在每个模板内按组中心化，跨模板平均，得到 D×S 方向矩阵；对该矩阵做 SVD（Singular Value Decomposition，奇异值分解）。每组保留相对最大奇异值超过 0.05、最多 4 个方向，得到正交列基 B_a。不同组允许重叠，不强制属性独立。实际有效秩和相互重叠必须从正式数据报告读取。该过程不是严格的因子旋转，也没有证明图像属性已被解耦。

**文本引导视觉变换。** 对任意修改文本，计算：

```text
p_a = B_a B_a^T d
w_a = ||p_a||² / Σ_b ||p_b||²
δ   = Σ_a w_a p_a
v'  = normalize(v + λ δ)
```

权重连续、可多属性共同响应，方向及幅度随完整文本变化；不要求知道旧属性、目标属性或明确的属性操作类型。参考图本身参与 v' 与 v'-v。更新量位于所有属性子空间的并空间内，所以归一化前其正交补保持不变；归一化后整体尺度会变化，不能由此保证现实中其他属性完全保持。子空间来自文本对比方向，能否对齐真实视觉语义仍待实验检验。

**两条检索路径。**

```text
A0 = normalize(v + t)
A_semantic = normalize(v' + t)
B0 = q0
B_semantic = normalize(q0 + (v' - v))
score(i) = q · g_i
```

A 路线先改图像表示再组合，是真正的视觉特征前置编辑实验；B 路线保留原 Context-I2W 的完整组合语义，将同一个视觉变化传递到最终查询。B 仍是最终共享空间中的残差纠正，而不是插入 IVS/VTE 内部的修改。原始 IVS 处理 1024 维中间视觉 token，最终共享空间为 768 维，不能直接混用。本实验不修改 IVS/VTE 或伪词映射，不重训模型，也不改候选评分规则。最终只按原余弦相似度全图库排序。

## 3. 实验设计与停止条件

| 方法 | 用途 |
|---|---|
| Image | 仅参考图检索 |
| A0 | 原普通 CLIP 图文组合 |
| A1 | 无训练 Slerp 基线，独立选择 α |
| A_plain | 不经子空间投影，用完整文本方向 d 编辑视觉特征，独立选 λ |
| A_semantic | 连续编辑视觉向量，再组合完整文本 |
| B0 | 官方 Context-I2W 原查询；主要比较基线 |
| B_plain | 不经子空间投影，用完整文本中心化方向 d 编辑；独立选 λ |
| B_semantic | 文本自适应子空间编辑；主要候选方法 |
| E6 | 如果三类缓存均有已验证全图库 visual 分数，仅作为额外基线；缺失则标记未评价 |

条件控制：对有正向检索结果的路线，额外评价同一 λ 下的 fullmatched（无投影方向等范数）、uniform（子空间均权等范数）、random（保持各子空间秩和重叠的随机朝向、等范数，3 种子）、shuffle（同类别同集合打乱文本方向、等范数，3 种子）、reverse（反向方向）。等范数指归一化前 δ，归一化后实际视觉位移可能不同。随机/打乱种子对每条查询的命中取均值，不当作独立样本。它们分别检查子空间选择、动态权重、方向的文本特异性、方向正负的作用；不是训练模型。

- 阶段一 `geometry`：输出子空间秩、重叠、视觉图库投影能量、逐查询软权重、更新幅度、视觉余弦及归一化前正交补误差。这是数值和几何诊断，不是属性识别准确率或真实语义对齐证明。无需 iMaterialist。可选视觉方向诊断见下方 v2 补充。
- 阶段二：固定原分组（按参考 ID SHA256，约 40%/60%，共享参考图不跨组）；选择集以三类别宏平均 R@10、R@50、小参数为顺序固定权重。λ 网格 0、0.1、0.25、0.5、1；Slerp α 网格 0.5–0.9。A_semantic、B_semantic 无选择集正增益时只在留出集确认预设 λ=0.25；A_plain、B_plain 始终使用各自选择集最优参数（允许 λ=0）。冻结文件写入后才计算留出检索排名。B 控制组只在选择集正增益、留出集相对 B0 正增益且 R@50 下降不超过 1 pp 时执行；A 控制组还要求留出集超过 B0，避免低于强基线仍扩展。A_plain、B_plain 无论对应语义子空间方法是否改善都作为必要简单对照。没有任何训练、无限调参、额外复杂模块。
- 阶段三：保存 R@10、R@50、逐类别、逐查询、相对基线增益、按参考图聚类的配对 Bootstrap 95% 区间（类别成员组合分层，共享参考图共同重采样，3000 次）。区分点估计、区间支持、≥1 pp 实际增益参考、R@50 保持和机制对照。未执行的控制组不能判定无效。A 的主要结论以 B0 为参照；同时报告相对 A0、A1 和 Image。A、B 均与各自独立调参的 plain 方法比较，并与可用 E6 比较。

FashionIQ val 曾用于历史探索，本次留出仅是本协议内隔离，不是从未使用的测试集。编码器冻结且没有 FashionIQ 训练三元组，但使用选择集调参属于目标基准校准；本版本另行输出固定 λ=0.25 和固定 Slerp α=0.8 的结果，不使用选择集决定这些固定组的参数；历史 val 使用局限仍在。多个对照区间未做多重比较校正。1 pp 是资源分配目标而非统计显著性门槛。

## 4. 基于远端仓库的改动

仓库 `Ariel-tian95/Composed-Image-Retrieval`，基础提交 `cd3ada08b6b5ef35bb9f8a42dbb8bc35315e221b`（分支 `experiment/attribute-delta`）。接入范围限于 `experiments/continuous_semantic/`。交付包根目录的 REVIEW、CHANGELOG 和检查日志保留在原 ZIP 中。请在含基础提交历史的 Git 仓库根目录运行。验证全部新旧单元测试可执行 `python -m pytest -q`。

复用原 `experiments/attribute_delta/prepare_features.py` 的 Frozen、files，原 `core.py` 的 SPACE，不调用原 `fashion()`、属性头、解析器或原 iMaterialist 代码；可选的独立视觉诊断仅使用经验证的真实标签缓存。预检核对两个依赖文件的 Git blob SHA、基础提交祖先关系和 model/、third_party/open_clip/ 与基础版本的差异。兼容已核查的 `staged_team_v1` G/Q 缓存；检查导出版本、两套提交 ID、checkpoint SHA、逐行图库与标注对应、文件 SHA、维度和范数。M 图文混合矩阵不能作为纯文本，本版首次需用同一个 checkpoint 编码 T、d 及概念模板。无可信缓存时默认停止，只有显式 `--allow-image-encoding` 才用原图重编码。

## 5. 无 GPU 优先运行

依赖：Python 3.11+，NumPy、pytest；真实模型部分使用原仓库已适配的 PyTorch/torchvision/Pillow、tokenizer、einops 等依赖（见原 `experiments/attribute_delta/requirements.txt`）。不另外安装不同版本的 CLIP。CPU 排名默认 NumPy，建议控制 BLAS 线程数。preflight 会校验 checkpoint 摘要并测试运行环境，不加载完整模型。prepare 仍会在 CPU 上读取权重和构建模型，请为权重、模型副本和中间张量留足内存。

数据布局：原 FashionIQ 标注 `captions/` 或 `json/`、`image_splits/`；缓存根目录包含 `visual/dress/meta.json`、`features.npz`，shirt、toptee 同理。缓存目录和标注目录可以不同。使用原 `cpu_assets.zip` 的解压目录，检查真实路径；不要传压缩包本身。`epoch_30.pt` 必须是原权重，SHA256 `155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4`。

下面示例在仓库根目录执行，可替换为 Windows 绝对路径（每条命令为一行）。输入目录与输出目录分离。输出 `work/css/prepared`、`work/css/run`、`work/css/check` 必须是不同目录且互不包含。

```bash
python -m experiments.continuous_semantic.run --stage preflight --device cpu --fashion data/fashion-iq --visual-root data/fashion-iq --checkpoint checkpoints/epoch_30.pt --prepared work/css/prepared --out work/css/check
python -m experiments.continuous_semantic.run --stage prepare --device cpu --fashion data/fashion-iq --visual-root data/fashion-iq --checkpoint checkpoints/epoch_30.pt --prepared work/css/prepared --out work/css/check
python -m experiments.continuous_semantic.run --stage smoke --device cpu --prepared work/css/prepared --out work/css/run
python -m experiments.continuous_semantic.run --stage baseline --device cpu --prepared work/css/prepared --out work/css/run
python -m experiments.continuous_semantic.run --stage run --device cpu --prepared work/css/prepared --out work/css/run
```

预检与 prepare 会核查原模型/tokenizer、权重、缓存、标注及设备；smoke 用每类前三条实际查询验证数值与排名接口，不报告检索指标。baseline 检查全量 B0 与历史结果逐类 R@10/R@50 最大绝对差不超过 0.5 pp；run 再次核查后才选参数。若预检失败先汇报，不自行启动 GPU 或重编码。CPU 只要已有 G/Q 缓存和权重就可尝试完成全部实验。若 CPU 文本推理太慢，再由用户决定是否以 `--device cuda` 运行 prepare（新的 prepared 目录）；已有准备包可在 CPU 或 CUDA 排名。切换设备时使用新 `--out`。不要让两个进程同时写相同目录。

单独几何诊断：`python -m experiments.continuous_semantic.run --stage geometry --prepared work/css/prepared --out work/css/geometry --device cpu`。重新生成报告：`python -m experiments.continuous_semantic.run --stage report --prepared work/css/prepared --out work/css/run`。`--stage all` 将 prepare 和 run 串联，适合已核查环境和全新的 prepared 目录。正常断点续跑使用相同 `--stage run`，按试验缓存恢复；准备阶段失败后需新建 prepared 目录重新准备，未封存的缓存不能用于正式检索。代码变动会使已封存特征包失效；结果目录锁定特征 manifest、设备与代码摘要。

## 6. 输出和交付

`prepared/manifest.json` 封存来源、协议、代码和特征摘要；`bases.npz`、`spectra.json`、类别 G/Q/T/d 与 ID 对齐数据。正式运行输出 `geometry.json`、`geometry_queries.csv`、`baseline_audit`（results.json 内）、`frozen.json`、`trials/`、`query_ranks.csv`、`results.json`、`report.json`、`report.md`、`metrics.csv`、`search.csv`。异常保留已落盘 trial、错误信息及报告。只提交代码、协议、摘要和经过筛选的报告，不提交图库、权重、逐条数据、大缓存。

交付前的合成测试与真实标注结构核查见原 ZIP 的 `REVIEW.md` 和 `checks/`。真实数据未随包分发。运行前不要把合成数据的高分写进论文。

## 7. v2 复审后补充

- 新增 `A_plain = normalize(normalize(v + λd) + t)`，与 A_semantic 同样使用视觉编辑后再组合的流程。A_plain 与 B_plain 各自在同一个选择集、同一 λ 网格独立选参；不能用语义方法选出的参数代替。两路线均输出相对各自 plain 的逐查询配对差与参考图聚类区间。
- 阶段二额外报告 `A1_fixed`（α=0.8）、`A_plain_fixed`、`A_semantic_fixed`、`B_plain_fixed`、`B_semantic_fixed`（λ=0.25）。参数在配置中预先确定，独立于选择结果；与校准后组分别报告。固定参数组不代表该设计从未参考 FashionIQ 历史结果。
- 阶段三 `beats_independently_tuned_plain` 只在对应 R@10 差值为正且参考图聚类 95% 区间下界大于零时为真。两条路线的 `semantic_specificity` 还必须满足原基线正向区间、R@50 限制以及全部预定机制对照的正向区间。未执行对照为 null（未评价），不等于无效；单项区间未校正多重比较，不能称为严格机制证明。原提前终止门槛保持不变。

### 可选真实视觉方向检验

在 `--stage prepare` 或 `--stage all` 的原命令后追加 `--imat data/imat`。输入必须是与 `attribute_delta` 相同 `SPACE` 的 768 维单位化真实 iMaterialist 特征及原始属性标注缓存：`provenance.json` 包含 `space`、`labels: iMaterialist-ground-truth`、`count`、`sha256`；标签文件 `labels.jsonl` 与 `feats.npy`，或 `labels_00000.jsonl` 与 `feats_00000.npy` 等连续分片。每行 `item_ID`、`labels`，可选全局连续 `idx`。没有可信来源或校验失败只将此诊断标记 NOT_EVALUATED，绝不自动重编码图片或阻断 FashionIQ。预检阶段仍只核查主检索资源，真正的可选缓存校验在 prepare 时进行。

`visual_alignment.py` 只做颜色、袖长、领型的保守标签映射。对每个无序状态对，选择同品类、目标状态明确且不同、至少一个共同已知非目标属性且所有共同已知非目标属性相同的图像对；同一状态对内图像不重复，固定 seed、每张源图最多抽查128个候选、每个状态对最多256对，不自动放宽条件。对每对图像的归一化真实视觉差分，计算与同模板平均文本差分的余弦，比较反向及三个随机方向，另外计算目标子空间捕获的视觉差分能量和保持秩/重叠的随机子空间能量。输出每方向配对数、匹配字段数、均值及配对 Bootstrap 区间（少于两对不报区间）。状态对之间可重复使用图片，不能合并为独立观察。结果仅为观测性跨模态诊断，不证明因果属性保持，也不用于选参、更新基底或控制检索；检索性能仍是主要目标。

`prepared/visual_alignment.json`（提供可选缓存时生成并封存）汇入 `geometry.json`、`results.json` 和 `report.json` 的 `geometry.visual_alignment`，未提供时标记未评价。主检索不需要 iMaterialist 或属性头。v2 源码摘要已变化，v1 的 prepared/run 不直接复用；原始 G/Q 缓存不受影响，使用新输出目录重新 prepare。未新增参考图依赖的方向函数，未改 IVS/VTE、软投影及视觉编辑公式；先检验当前最小假设再决定是否扩展。


## 8. v3 最终对照修正（本包以此为准）

- `evaluate.freeze_weight`：A_plain、B_plain 始终选各自选择集的最优参数，顺序为宏平均 R@10、R@50、更小 λ。零权重合法；若 R@10 无提升但 R@50 改善，也按该顺序选参。A1 保持原规则。A_semantic、B_semantic 仍按原协议在无选择集正增益时采用非零确认参数，不改变成本门槛。
- `frozen.json` 同时保存 `selection_best_weight`、实际 `weight`、`selection_positive`、`fallback`，避免把非零确认实验误称为最优选参结果。固定参数组保持独立。若语义组采用 fallback，其留出结果是预设非零确认，而非纯粹最优调参比较。
- 可选 `visual_alignment.json` 若存在必须列入 manifest 并匹配 SHA256；若 manifest 声明但文件缺失，或目录中存在未封存的诊断文件，拒绝读取。阶段一读取前再次校验。未配置可选视觉诊断且无该文件时，仍正常执行主检索。
- `prepare` 要求全新或空的输出目录，以避免历史未封存诊断残留。旧 v1/v2 prepared/run 因源码摘要变化不能直接续跑；原始 G/Q 和可信 iMaterialist 缓存可以复用。请使用新的 `work/css_v3/prepared`、`work/css_v3/run` 等路径。
- 不改变 `math_ops.py`、属性子空间构造、参考图划分、排序口径（相似度降序、精确同分按原图库索引升序）、参数网格、固定参数、模型权重或提前终止门槛。历史其他实验排序不一定一致，跨实验比较须以共同分数和统一评价重算为准。
- 本版新增 10 项 CPU 回归测试，总计 34 项通过，见原 ZIP 的 `checks/v3_pytest_all.txt`。合成测试不代表真实检索性能。

## 9. 仓库接入核验

在 Python 3.11.5、PyTorch 2.12.0+cpu、torchvision 0.27.0+cpu、NumPy 2.1.2 上通过 34 项新增测试和 44 项历史测试。真实 CPU preflight 通过了 Git、tokenizer、权重 SHA256 及三个类别的 G/Q 缓存校验。另核验三类均可读取 E6 对照。6016 条标注中 2386 条用于选参，3630 条用于留出评价，和原参考图划分一致。单句空白的 3 条均保留。

复用 cpu_assets.zip 时，按类别将 assets/visual_<类别>/ 下的 meta.json 和 features.npz 原样放入缓存根目录的 visual/<类别>/。仅需这六个文件，使用第 5 节的 --visual-root 指向缓存根目录。不要覆盖已有缓存。完整 prepare 仍需首次编码 12182 条文本输入（含模板和中性提示）。成功后复用 prepared 目录，后续执行 smoke、baseline 和 run。任一步失败应先核查错误。可选 iMaterialist 诊断需在首次 prepare 时指定。跨机器复用准备包时应确保 Python 文件字节及换行一致。
