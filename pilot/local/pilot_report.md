# Pilot Study 初步报告

## 当前审计结果

- 官方仓库：`context-i2w/` Git 根目录，提交 `c524d5b`（Context-I2W 官方仓库）。审计前工作区干净；新增内容仅位于本 pilot 目录及新建的根目录 `.gitignore`。
- 目录整理：检查了工作区根和 Git 根下的 `experiments/pilot/`、`results/pilot/`；均不存在，所以没有移动、覆盖或删除旧实验结果。
- 环境目录：正式使用的 venv 位于 `experiments/pilot_study/.venv/`。一个较早创建的重复 venv `.venv-pilot/` 仍留在仓库根且被 `.gitignore` 排除；清理它的递归删除操作被执行工具策略拒绝，因此我保留了该目录，没有绕过限制。
- Python：3.11.5，路径见 `results/environment_audit.json`。PyTorch 2.12.0+cpu、torchvision 0.27.0+cpu，`torch.cuda.is_available() == false`；系统没有 `nvidia-smi`。
- 资源：审计时系统内存约 16.9 GB，剩余约 0.62 GB（96% 已用），项目盘剩余约 25.6 GB。即使数据/权重到位，本机也不适合启动 ViT-L/14 全库编码；先释放内存或转到 GPU 机器更稳妥。
- 数据：FashionIQ shirt validation 标注、图库 split、图像目录均缺失。尚无可报告的真实查询数、图库规模、属性类别频数或检索结果。
- 权重：缺少 Context-I2W 检查点。官方权重页指向 `epoch_30.pt`，应保存到 `checkpoints/epoch_30.pt`；目前没有本地文件可做摘要或加载验证。
- 环境：`experiments/pilot_study/.venv` 使用 Python 3.11.5，并复用系统 CPU Torch；已按最小清单装入 `ftfy 6.3.1`、`einops 0.8.2`、`einops-exts 0.0.4`。`wandb`、`tensorboard`、`pyarrow`、`braceexpand` 仍缺失，但自有适配不导入官方大评估入口的日志/数据训练模块，不依赖它们。没有安装或修改全仓库 requirements。
- 参数和泄漏审计：FashionIQ 类别参数在 `src/params.py` 中是 `--source-data`，模式参数是 `--eval_mode`；README 的 `--source` 和 `--eval-mode` 都不存在。README 的 `--resume` 示例写目录，但 loader 检查文件。官方指标在 `src/eval_utils.py:get_metrics_fashion` 中对完整图库按 `1 - cosine` 升序排序，之后才将 `answer_names` 与排名 ID 比较。官方 dataloader 会读取并编码查询正确目标图，但该特征未用于检索排序；新适配将目标 ID 独立保存，模型推理代码在生成排名后才打开评价文件。
- 代码兼容自检：全部 pilot Python 文件通过 `compileall` 和 CLI `--help`；官方 tokenizer、模型预处理及 `get_metrics_fashion` 可在当前 venv 导入；argparse 实际接受 `--eval_mode fashion --source-data shirt`。这些检查不等于 FashionIQ 推理/指标验证。

## 实施次序与执行状态

| 阶段 | 已准备内容 | 本机执行状态 |
|---|---|---|
| 审计 | 环境、Git、官方数据与权重预期、参数/评估/标签路径检查 | 已执行；结果在 `results/environment_audit.json`、`results/asset_audit.json` |
| A 原始基线 | 直接从官方检查点建模；官方预处理、组合文本和 `get_metrics_fashion`；full/sample 分开；目标文件后加载 | 未运行；缺 FashionIQ 和检查点 |
| B 研究问题 | 固定种子清单；颜色/袖长/类别/图案解析；unknown/unspecified 区分；人工复核与 Top-10 拼图 | 脚本已完成；没有数据，未生成真实清单/图像 |
| C 反馈信息价值 | CLIP 零样本属性预测、置信度门限、Top-100 属性反馈评分、开发集冻结权重、保留集与打乱反馈对照 | 脚本已完成；缺数据/检查点，未运行 |
| D IVS | 仅放开 `IM2TEXT_OWM_Attn.W_R`、KL 反馈对齐、原始查询锚点、幅度约束、裁剪、每查询恢复/回退 | 脚本已完成；缺数据/权重且无 GPU，未运行 |

## 研究问题回答

1. **问题是否真实存在？** 尚无本地 FashionIQ 样本或检索排名，当前不能给出数据结论。已准备的 A/B 流程会在不改变完整 shirt 图库的前提下，报告固定样本中明确属性约束查询比例、Top-5/10 违反率、证据不足率和错误类别。未执行前不声称相似但属性冲突的现象已被实验证实。
2. **属性评价是否可靠？** 尚未验证。首轮使用 CLIP 零样本分类作为探索代理，按属性类别输出值、置信度、margin 和 `evidence_insufficient`；需要人工复核 `results/evaluation_private/manual_review_template.csv` 与 `results/review_cases/`。目标图只展示给人工离线评审，不进入程序化属性评分。
3. **属性反馈是否有改进价值？** 尚未验证。C 阶段会用 dev 选取并冻结一个全局权重，在 holdout 对比原始检索、属性反馈重排序和反馈打乱对照，报告 R@10、R@50、属性违反率、改善/退化查询数及 Top-100 召回上限。重排序结果仅检验反馈信息价值。
4. **IVS 自适应是否得到直接验证？** 否。本机无 GPU，且数据和权重缺失；当前没有任何 IVS 更新/梯度/性能结果。脚本只提供之后可执行的单查询 `W_R` 受约束更新探针，结果必须由 `ivs_probe.py` 直接生成，不能用 C 的重排序代替。

## 尚未验证与继续运行

必须先按 [README](README.md) 下载 FashionIQ 标注和图像至 `data/fashion-iq/`，再从官方 Google Drive 下载 `epoch_30.pt` 至 `checkpoints/epoch_30.pt`。运行完整性脚本，然后按 README 顺序执行全量 A、抽样 A、B、C。D 仅在 A/B/C 产物齐全并使用 CUDA 环境后执行。缺失资源期间没有创建模拟样本、随机分数或虚构指标。

