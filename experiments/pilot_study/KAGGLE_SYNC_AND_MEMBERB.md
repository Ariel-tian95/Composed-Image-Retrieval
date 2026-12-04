# Kaggle 修复同步与成员 B 接入（2026-12-04）

## 源码差异核对

工作目录为 `context-i2w-sleeve`，分支 `research/sleeve-pilot-20261203`。本次没有修改同级 `context-i2w` 目录，也没有合并成员 B 分支的无关文件。

已完整检查下载 Notebook 的 9 个单元格、16 份内嵌源码及保存的输出。同步前 16 份源码全部与本地相同，逐文件摘要见 `evidence/kaggle_20261203/source_audit.json`。Notebook 的执行计数为 `[null,1,2,3,4,9,10,6,8]`：正式 32 条执行发生在最后的修复单元格之后，单元格排列本身无法从头复现成功过程。

最后一格的 `patch` 定义了 `stable_transform_repr`，仅剔除 `_convert_to_rgb` 函数表示中的十六进制地址。它同时修改图像缓存键、旧图像缓存扫描比较与属性缓存键，然后备份并删除旧属性缓存。上述源码修复已落入 `feature_cache.py` 和 `sleeve_pilot.py`。进一步以 `load_probability_cache` 兼容历史属性缓存：只规范化该地址，其他元数据必须完全相同，且检查形状、浮点类型、有限值、取值区间和行和。不再依赖删除缓存来修复。

`sleeve_kaggle.ipynb` 的源码写入单元格已包含修复；末尾破坏性的补丁/删除操作替换为只读检查。`build_sleeve_notebook.py` 可从本地源码重新生成它，避免修改 Python 后遗忘内嵌副本。

## 实验逻辑与结果保留

下载原件逐字节保存在 `evidence/kaggle_20261203/notebook09a6e8d667.ipynb`，含原始失败诊断与最后的补丁。Downloads 原件未改动。32 条最终指标另存为 `metrics_32.json`；各阶段输出存为 `cell_*_outputs.json`。修订 Notebook 的 2 条、32 条输出仍与下载原件相同，并在开头标明是历史执行输出。

默认后端仍为四类 CLIP 代理：seed=20261203、weight=0.02、confidence=0.35、margin=0.06、完整 6346 图图库、文本选样、固定 Top100、A/B/C 及打乱反馈控制、目标仅在排名后用于评价、IVS=False 均保持原样。方法 B 指原始袖长反馈方法，不等同于“成员 B 分类头”。

| 历史方法 | 查询数 | R@10 | R@50 | R@100 | 改善/退化/不变 |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 32 | 31.25 | 46.875 | 56.25 | 0/0/32 |
| B | 32 | 25.0 | 46.875 | 56.25 | 8/7/17 |
| C | 32 | 31.25 | 46.875 | 56.25 | 8/9/15 |

单位为百分比，来自保存的 Kaggle 输出，不是本机重跑结果。当前只取得 Notebook 保存的汇总输出，未取得远端 `sleeve-results.zip` 内的逐查询排名、图像特征及全部输出文件，因此不能独立重新计算真实指标或恢复未嵌入的文件。

## 测试与执行边界

运行命令（仓库根目录）：

```powershell
python -B experiments/pilot_study/scripts/build_sleeve_notebook.py
python -B -m unittest discover -s experiments/pilot_study/scripts -p 'test_*.py' -v
```

测试包含：真实独立进程产生不同函数地址后复用缓存、历史图像及属性缓存兼容、不匹配来源和无效数值拒绝、nbformat 格式校验、实际执行 Notebook 源码写入单元格并核对文件，以及原版/修复版分别走 2/32 条合成主流程后的样本、分数、排名和指标等价性。可选成员 B 主流程以替身后端验证，成员 B 原始公开 API 则以临时合成六头实测加载、softmax/sigmoid、冻结阈值、完整结构、缺件和篡改拒绝。临时合成头不进入仓库，也不代表训练成果或精度。

本机为 PyTorch 2.12.0+cpu，CUDA=False；缺少本次 Kaggle 图像、官方检查点及成员 B 六头文件，未进行真实 GPU Run All，也未对修订 Notebook 进行可视化页面验收。测试通过只证明回归与接口行为，不证明修订版已在 Kaggle 成功执行。目标环境仍须挂载历史数据/检查点并启用 GPU，执行修订 Notebook 的 Run All，再保存新版本输出。

## 成员 B 接入

`attribute_recognition/` 原样引入自本地已存在的 `origin/memberb` 提交 `dbb2e55fc9c1215105f04b133b9666957580f968`，不改变原接口、词表和冻结阈值。`UPSTREAM_COMMIT` 记录来源。原接口六类输出为 category、color、sleeve_length、neckline、pattern、material_texture。其中 color、pattern、material_texture 使用独立 sigmoid 和逐类冻结阈值，不进行 softmax 归一化；无类别过阈值的 unknown 不解释为确认缺失。

`memberb_adapter.py` 校验本次官方检查点、成员 B 候选编码器源文件、预处理、六头文件摘要、类型、维度、词表及阈值；直接调用原 `predict_from_features` 复用 L2 归一化的 768 维 float32 图像特征。当前本地编码器源文件已通过成员 B 原始校验函数。此结果只说明与交付的候选编码器相符；成员 B 历史训练特征的编码器等价性仍待确认，不能仅凭 768 维相同认定一致。输出记录来源指纹和未验收边界。

袖长主流程可加 `--attribute-backend memberb --memberb-package <完整attribute_recognition目录>`。六头需置于该目录的 `heads/`，具体名称和 SHA256 见原始 `attribute_recognition/weights/README.md`。B 后端输出图库与参考图的全部六属性；袖长反馈仍沿用原来的袖长约束，原始 32 条样本不变。B 的三类袖长依次映射到原四类的无袖/短袖/长袖，七分袖占位为 0；任何七分袖约束直接标记 unsupported 且反馈为 0，不丢弃查询。B 后端必须写新结果目录，禁止覆盖已有正式指标。

```powershell
$env:CIR_DATA = '历史FashionIQ目录'
$env:CIR_RESULTS = '新的成员B结果目录/2'
python -B experiments/pilot_study/scripts/sleeve_pilot.py --checkpoint '已核验的官方检查点.pt' --queries 2 --attribute-backend memberb --memberb-package '完整attribute_recognition目录'
```

成功后设置另一个 `CIR_RESULTS` 目录再运行 `--queries 32`。Notebook 默认仍跑原始 CLIP 后端；需要 B 时在源码写入单元格设置 `ATTRIBUTE_BACKEND='memberb'` 和 `MEMBERB_PACKAGE`。它使用独立的 `memberb-results` 目录，允许共享已核验的图像缓存。

另有 `score_memberb.py`，对已有 Top100 和包含参考图/候选图的已验证 `images_*.pt` 缓存执行六属性反馈及固定权重 A/B/C 排序。输入完全不读目标标签；拒绝 target 列、缺失查询、非 100 个唯一候选、不完整特征与已有非空输出目录。输入示例：

```text
queries.csv: query_id,reference_id
rankings.csv: query_id,candidate_id,rank,cosine_similarity
constraints.csv: query_id,attribute,operation,requested_value,exclude_values,parse_status
q1,neckline,modify,V-Necks,,parsed
q1,material_texture,modify,Cotton,,parsed
```

约束用 B 原生标签（见 vocabulary.json），多项排除以 `|` 分隔；需要人工复核文本到这些标签的映射。旧四属性 parser 未自动改写到 B 的不同词表，未将 shirt、solid、graphic 等缺失或不等价类强行映射。保留操作无指定值时参考图也必须有足够证据。多标签未过阈值不构成否定证据；排除反馈仅在排除类别有正预测时给出负反馈。反馈状态不作人工确认事实。

```powershell
python -B experiments/pilot_study/scripts/score_memberb.py --features '已验证的images缓存.pt' --queries queries.csv --rankings rankings.csv --constraints constraints.csv --checkpoint '官方检查点.pt' --memberb-package '完整attribute_recognition目录' --output '新的六属性结果目录' --device cpu
```

该入口只写图像属性、证据、反馈分数、A/B/C 排名与来源记录，不生成虚构检索指标。获得真实六头和数据后，仍须完成真实图片/特征联调、GPU 验收、历史编码器等价性及 FashionIQ 目标域准确率评估。
