# 文本属性差分残差实验

从 `research/context-i2w-reproduction` 的 `80796c15e63379a8de0dd892f585c9786f9d879f` 建立 `experiment/attribute-delta`。所有新代码位于本目录。只做冻结推理。本次在 `3897b21` 上更新至协议 v2。仅运行 CPU 模拟测试和独立的文本覆盖率检查，未运行正式检索。

## 历史依据

- 复用仓库 `model/model.py`、`model/clip.py`、`third_party/open_clip` 的 CLIP、IVS/VTE、伪词映射、预处理和 tokenizer。沿用 `src/data.py`、`src/eval_utils.py` 的反序双句、组合查询和同类全图库口径，含参考图。基线成绩见 [复现记录](../../results/baseline/summary.md)。
- [历史语义算术](https://github.com/Ariel-tian95/Composed-Image-Retrieval/blob/d49d10f3cf8f308c021d10b32de196591ffb33ba/ast/AST_Semantic_Geometry_append.txt) 已在外部任务计算单模板属性差分。沿用归一化编码、原始差分和图文相加定义。历史跨模态分类与候选分布反馈均不代替 G2 或 B1。
- [组员 E6](https://github.com/Ariel-tian95/I2W-LLM/blob/c17af8ab538b634efe5a9c7f48cad6b0c645f6f6/experiments/e6_full_gallery.py) 与 [分阶段版本](https://github.com/Ariel-tian95/Composed-Image-Retrieval/blob/f627a42409a0a67ce870ff81baf89d05f369624b/fusion/deploy/original/run_staged.py) 提供 E6 全图库算法、缓存结构及冻结加载流程。没有引入 VLM、AST 惩罚、ASML 重投影或额外训练。
- [memberA 的 iMaterialist 提取器](https://github.com/Ariel-tian95/Composed-Image-Retrieval/blob/0af745c7acbe9f97be624f8283e187e013ba16ec/src/dataset/extract_imat_features.py) 提供标签与分片布局。[step5b](https://github.com/Ariel-tian95/Composed-Image-Retrieval/tree/0af745c7acbe9f97be624f8283e187e013ba16ec/data/memberB/step5b) 提供可选的冻结属性识别接口。
- FashionIQ val 曾用于三类基线、调参和团队融合。这里的留出集仅在本次协议内隔离，不能作为严格独立的最终测试。历史分数只用于复现核查。

## 环境与输入

从仓库根目录运行。Python 3.11，先准备适配机器的 PyTorch、torchvision，再使用本目录 requirements.txt。已验证 CPU 开发环境为 PyTorch 2.12.0+cpu、torchvision 0.27.0+cpu、NumPy 2.1.2。旧版 tokenizer 依赖 pkg_resources.packaging。所有路径均可通过命令行调整。脚本不会下载数据或租用 GPU。

~~~text
checkpoints/epoch_30.pt
data/fashion-iq/
  captions/cap.{dress,shirt,toptee}.val.json
  image_splits/split.{dress,shirt,toptee}.val.json
  images/<ID>.jpg
  visual/<category>/{meta.json,features.npz}    可选
data/imat/
  labels.jsonl 或 labels_00000.jsonl、labels_00001.jsonl 等
  images/<item_ID>.jpg 或带来源证明的 feats 分片
data/step5b/deliverable/                       可选
~~~

- epoch_30.pt 同时包含 CLIP 和 Context-I2W 两个 state dict。仅在 SHA256 等于 `155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4` 时加载。使用 ViT-L/14、224 中心裁剪、最终共享投影、768 维 L2 单位特征。中间图像 token 仅进入原模型内部或 E6 条带评分。文本隐藏层、伪词和条带向量不能参与文本差分。字典随仓库提供。
- FashionIQ 每条含 candidate、target、captions 两句。按 dress、shirt、toptee 顺序，查询数 2017、2038、1961，图库 3817、6346、5373。标注也可放在 json/ 目录。使用原始 ID 串，图片可在 images 子目录，文件名主体须唯一。可复用解压后的 staged_team_v1，每类须有完整 meta 和原始 features.npz。校验导出版本、代码、模型、类别、逐行 ID 和文本、文件摘要、形状、单位范数及有限值。G 为图库、Q 为组合查询、visual 为 E6 全图库分数。M 已混合图文，不能当作纯文本。缺少此包时用原图生成 G、Q，触发 C 后再计算 E6。没有版本证明的同维裸矩阵不直接复用。
- iMaterialist 仅接受真实属性标注。每行示例为 `{"idx":0,"item_ID":"123","labels":{"category":["Shirts"],"sleeve":["Short Sleeves"],"color":["White"]}}`。idx 如存在必须全局连续。无标注、空列表、unknown 都按未知处理。提供图片时可直接编码。已有特征需同目录 provenance.json，字段 space 与 core.SPACE 完全一致，labels 为 iMaterialist-ground-truth，count 为总行数，sha256 为所有 labels 和对应 feats 文件名到 SHA256 的映射。例如 labels_00000.jsonl 对应 feats_00000.npy，labels.jsonl 对应 feats.npy。仅凭历史 meta.json 的数量无法证明模型身份。没有来源证明时以图片重新编码。
- 可加 `--heads data/step5b/deliverable` 使用原始交付的 predict.py、config.json、frozen_heads.json、thresholds.json、vocabulary.json 与 heads 目录六个权重。保留原交付文件字节，尤其阈值与词表的换行。校验代码及权重版本。只对参考图 G 调用 predict_from_features。仅接受单一预测、概率至少 0.90、前两名差至少 0.30 且与词表匹配的状态。此门限固定，不能保证所有预测正确。未指定时仅从两句文字中识别明确的 from X to Y 或 Y instead of X。缺失、冲突、否定、歧义、多属性指令均保守回退。属性范围沿用历史袖长、颜色、领型，具体词表见 [协议](configs/protocol.json)。
- 以默认 batch 16、FP32 推理估计，建议预留 8–12 GiB 显存、16–24 GiB 主存、5 GiB 可写空间，另计原图和已有输入。40,000 张 iMat 的原始 float32 矩阵约 117 MiB，三类 E6 分数约 119 MiB。显存与耗时须在实际设备上测量。

## 执行顺序

CPU 模拟测试不会加载正式模型或数据。

~~~bash
python -m pytest -q experiments/attribute_delta/tests
~~~

单独核对三类正式标注的纯文本覆盖率可用下列命令。只取 candidate 和 captions，不编码图片、不访问目标字段、不算排名。正式分析会在读取参考图证据后再次生成覆盖率。

~~~bash
python -m experiments.attribute_delta.coverage_audit --fashion data/fashion-iq --out /work/delta/captions
~~~

本地三类 val 的[纯文本统计](audit/caption_only.csv)中，支持数为 0/6016。留出集有 164/3630 条的首个阻碍是缺少参考证据，其中 dress 49/1219、shirt 62/1212、toptee 53/1199。即使这些查询均能补足，当前规则下 dress 和 toptee 仍低于总体覆盖门槛。此检查不能估计识别头准确率或检索增益。输入摘要见 [来源记录](audit/caption_source.json)。

以下命令仅供获准开启环境后使用。Linux 示例在仓库根运行，默认输入使用上方布局。各步使用相同路径选项。若未提供六头包，省略 --heads，覆盖率可能很低。

~~~bash
git status --short --branch
git rev-parse HEAD
nvidia-smi
python -c "import torch; print(torch.__version__,torch.version.cuda,torch.cuda.is_available())"
python -m experiments.attribute_delta.run_pipeline --device cuda --heads data/step5b/deliverable --stage preflight --out /work/delta/check
python -m experiments.attribute_delta.run_pipeline --device cuda --heads data/step5b/deliverable --stage smoke --out /work/delta/smoke
python -m experiments.attribute_delta.run_pipeline --device cuda --heads data/step5b/deliverable --stage baseline --out /work/delta/run
~~~

预检与小样本结果单独存放。smoke 只在每类前 12 条和小图库验证数值、排名、零权重及输出。小图库包含对应参考与目标，仅用于验证评估代码。baseline 在完整原图库核查 B0，逐类 R@10 和 R@50 相对已归档基线的绝对差不得超过 0.5 个百分点，沿用分阶段版本的容差。若偏差无法解释，先停止核查。确认通过后使用同一 run 目录执行正式流程。

~~~bash
python -m experiments.attribute_delta.run_pipeline --device cuda --heads data/step5b/deliverable --stage all --out /work/delta/run
python -m experiments.attribute_delta.run_pipeline --stage report --out /work/delta/run
~~~

`--device cpu` 使用相同口径。可分别执行 prepare、deltas、geometry、retrieval、report。all 依次运行几何、真实检索、报告，检索不依赖几何结论。若某组失败，独立组继续，进程返回非零并生成阶段三。每个任务按单写者运行。重复命令复用已完成的特征、G2/G3、参数试验和逐查询排名。中断批次从该特征文件或该试验重新计算。协议、输入文件摘要、代码、设备或依赖变化须换新目录。失败详情按时间保存在 failures，历史失败不会删除。report 可从已落盘结果单独重建。

每条正式入口都会重新预检当前运行输入，跨输出目录调用也不能绕过检查。公共权重或 tokenizer 不通过即停止。FashionIQ 任一类别缺失阻止三类检索。缺少 iMaterialist 只跳过 G2、G3，G1 与 FashionIQ 可独立运行。可选属性头未配置或未通过校验时明确警告并禁止使用该证据。E6 分数矩阵校验失败只阻止 C。preflight.json、state.json 和报告分别记录可运行范围、错误及跳过原因。

## 属性解析与覆盖率

沿用明确新旧值和可靠参考状态的识别规则。相对描述必须明确修饰袖长，两句都不得含其他修改、否定或冲突。只在三档词表内推断唯一方向。可靠短袖配 longer sleeves 可转为长袖。可靠长袖配 shorter sleeves 还需明确说仍有袖子或明确说短袖。只有更短、无袖变长、比较级未指明部位、冲突或置信度不足均回退。保留原置信度与前两名差值门限。文字明示的状态没有模型置信度，保存为空。

parsing.csv 与各类查询 JSON 记录参考来源、置信度、解析状态、差分、修改类型和首个跳过原因。coverage.csv 和 coverage.json 分全体、选择、留出三个范围，再按服装、属性、修改类型、跳过原因分别统计。混合属性归 multiple。原始解析覆盖率与统计充分性分开保存。

## 固定协议

- 各属性状态两两有向组合，5 种模板只替换目标词。先分别归一化新旧文本，取差，再算术平均。方向保留原范数。G1 报告每模板范数、单模板与平均方向、两两余弦分布。
- G2 宽松组按品类、单一旧值和新值配对，优先共同已知字段一致比例，再按相同字段数、输入顺序决定。严格组额外要求至少一个品类与目标字段之外的共同已知属性，且所有此类字段均一致。两组独立不放回，每个方向内同图只用一次。严格组不足时不降级，少于两对不报区间。正向与反向、其他属性、三个等范数随机方向及其均值分别报告余弦、配对差和 95% 区间。
- G2 按品类建索引，严格组另按相同属性和值建倒排表。每张源图从每个相关桶的剩余候选中最多抽 128 张，超过上限按 seed 20261215 无放回抽取，候选去重后再执行精确条件。抽样可能漏掉可用配对。字段数固定时每方向的配对时间和内存随样本数线性增长，不构建全量相似度矩阵。图像差每 512 对计算一次。
- G3 在同品类有标注图库排除自身，比较原图、正向、反向和种子 17、41、83 的等范数随机方向，λ=1。每批 64 张参考图分块遍历图库，每块至多 2048 张，保留精确 Top-1。G3_references.csv 保存逐参考图、方向、组别、命中图和三项判定。目标、非目标保持、同时满足三项各自记录已知分母、满足数、未知数和占比。除品类、目标项外的已知属性须全部保持。已知矛盾判失败，证据不全且无矛盾判未知。每个指标仅在所有组均可判定的同一批参考图上计算配对改善、退化、不变和百分点变化。代理汇总按各方向共同样本数加权，重复参考图不作为新的独立证据。
- 参考 ID 与 seed 的 SHA256 决定约 40% 选择、60% 留出，同一参考跨类亦不跨集合。解析不接收目标 ID 或目标属性。选择只看选择集三类宏平均 R@10，平手依次按 R@50、更小参数。冻结文件写入后才评价，所有网格以 protocol.json 为准。
- A0 取参考图和反序修改文本单位向量之和再归一化。A1 对二者做 Slerp。A2/A3 分别用首模板和平均差分加到参考图。Image-only 对所有查询只使用原图 v。A2/A3 在 λ=0 时对支持查询恢复原图，对其余查询恢复 A0。选择集逐条校验这两种回退。完整留出集与支持子集均以 A0 为主对照，并报告相对 Image-only 及冻结 A1 的配对差。B0 为官方最终组合向量，B1/B2/B3 分别叠加多模板、等范数随机、反向残差。B2 使用 17、41、83，按类别序号偏移，按查询平均命中与排名，并保留各次结果。A2/A3、B1–B3、C1 不支持的查询分别回退 A0、B0、C0。A1 对全部修改文本可用。
- A2/A3 均未超过 A0 时固定 λ=1。B1 非零强度均无正增益时固定 λ=0.1，保留必要对照，不扩展种子。仅当 B1 留出 R@10 正增益且胜过随机均值和反向，R@50 下降不超过 1 个百分点，才执行 C0/C1。C0 的全图库分数为 0.65 E1a + 0.25 Crop + 0.10 Attr，E1a 为 0.75 全局 + 0.25 局部。分数为余弦凸组合，绝对值上界 1，文本差分点积上界 2，因此预设 C1 权重 0、0.025、0.05、0.1、0.2。记录原始、辅助和加权分布。没有候选截断，候选上限为 100%。不支持把 Top-K 文件当作 E6 输入。
- 排名从 1 起，平分按图库顺序。先按同一查询做配对差。query_ci95 保留类别内查询级重采样。reference_ci95 和 ci95 为主要参考图聚类区间。按参考图所属类别组合分层，层内有放回抽相同数量的图，每次携带该图全部查询。共享参考图在不同类别使用同一抽样次数。按实际重采样查询数重算各类别均值，再等权平均类别。两套区间均取 3000 次重采样的 2.5% 和 97.5% 分位数。种子不充当独立样本。

## 结论规则

以下为报告判据，不改变参数网格、早停或 C1 触发条件。

- 预设每个留出类别至少 30 张不同的受支持参考图，且支持查询占比至少 5%，才报告属性方法的总体结论。支持子集单独检查每类 30 张参考图，不能外推。上述门槛为报告保护条件，没有进行功效分析。零覆盖或样本不足标 NOT_EVALUATED，仍展示实际分数。A1 无需解析，检查完整集参考图数量。
- 两个 Recall 指标均报告百分点差和两种区间。R@10 点估计及主要区间下限均为正标 POSITIVE，只有点估计为正标 INCONCLUSIVE。增益非正标 NO_GAIN。与 G3 对应的 A3 若仅在共同可评价样本上同时满足率提升，则标 PROXY_ONLY。失败标 FAILED。是否达到 1 个百分点单列。
- B1 另报是否超过随机平均与反向方向、R@50 是否下降不超过 1 个百分点。只有 B1 相对 B0、B2 和 B3 的 R@10 聚类区间下限全部为正、覆盖充分且 R@50 达标时，才支持该范围内的语义方向。其他情形只报告性能证据，缺少同路线对照的组不作机制判断。

## 输出

report.md、report.json、status.csv、geometry.csv、search.csv、metrics.csv 汇总执行、证据和限制。G2_pairs.csv 为配对明细，queries.csv 为留出逐查询排名与变动。各类 queries.json 保存解析和划分，trials 按固定顺序保存两集合的排名。protocol.json、environment.json、usage_*.json、state.json、frozen_*.json 记录身份、资源、执行与选择。运行目录保存在仓库外，未经筛选的缓存、图片、权重和逐查询文件不进入 Git。
