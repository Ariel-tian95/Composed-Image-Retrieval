# 杨媛淋 → 田果：属性增强模块交接

## 目标
在田果现有局部视觉匹配 + VLM 双通道全图库检索上增加 ASML（属性子空间度量增强）与 AST V6（保守、只惩罚的属性状态转移）。不再训练，不改变 Context-I2W / CLIP 主干，不重跑裁剪图像或 Qwen；前提是已有对应的全图库分数缓存。若没有缓存，请在原有评分代码完成时直接接入本模块，而不是只使用目标排名。

## 最简单的接入方式：原有 Python / Notebook
解压并将本目录加入 Python 路径。在现有代码中得到全图库分数、归一化的 CLIP 图库特征、查询记录后调用：

```python
import sys
sys.path.insert(0, r'你的解压路径/team_attribute_handoff')
from attribute_fusion import run_category, team_scores, summarize

# 以下变量沿用自己的原程序，按实际变量名对应：
# G: [图库数量, 768] 原始 CLIP 全局图像特征（归一化）
# ids: G 的图像 ID 列表，同时也是分数矩阵的列顺序
# caps: 原始 cap.<类别>.val.json 内容，顺序与分数矩阵行相同
# model: 已加载同一 epoch_30.pt 的原版 CLIP 模型
# checkpoint: epoch_30.pt 的实际文件路径
# S_team: 自己完整双通道方案的最终分数矩阵，越大越相似
run_category('dress', G, ids, caps, {'team': S_team},
             model=model, checkpoint=checkpoint,
             out='attribute_fusion_results')
```

如果已有各通道分数而没有最终矩阵，先用以下方式重建（保持原权重）：

```python
scores = team_scores(S_e1a, S_crop, S_attr, G, q_vlm)
run_category('dress', G, ids, caps, scores,
             model=model, checkpoint=checkpoint,
             out='attribute_fusion_results')
```

`q_vlm` 是已经编码、归一化的 VLM 描述向量，不是原始 JSON；若尚未保存该向量，传 `None` 只测试纯视觉方案。模型和张量若在 GPU 上，图库、分数与 q_vlm 请先用 `.detach().float().cpu().numpy()` 转成 NumPy。若已经保存 ASML 实验所用的 CLIP 直接组合向量 M，可用 `mix_features=M` 代替 `model=model`；若仅保存原修改文本的归一化 CLIP 特征 T，可用 `text_features=T`。注意 T 必须是原始两条 caption 逆序以 ` and ` 拼接、不附加提示词后编码所得的文本向量，不能使用 q_vlm 代替。

分别用 Dress、Shirt、Toptee 对应的输入执行一次，然后调用 `summarize('attribute_fusion_results')`。请将输出目录压缩回传杨媛淋。无需发送图库原图或大模型描述缓存。

## 命令行方式（不修改原 Notebook）
需要原环境的 `numpy`, `torch`, `pandas`, `threadpoolctl`。模型文本编码仍依赖原 Context-I2W 仓库环境。以下是一条命令示意，文件路径按实际位置修改：

```bash
python run_from_cache.py --category dress --gallery dress_gallery_features.npy --gallery-ids dress_gallery_ids.json --captions cap.dress.val.json --checkpoint epoch_30.pt --repo /path/to/context-i2w --e1a S_e1a_dress.npy --crop S_crop_dress.npy --attr S_attr_dress.npy --vlm-query vlm_q_dress_full.npy --out attribute_fusion_results
```

已有最终矩阵时，改为 `--team-score S_team_dress.npy`（或同时提供 `--visual-score S_visual_dress.npy`），无需传各分数分量。已有对齐的 M 或 T 时可传 `--mix mix_dress.npy` 或 `--text text_dress.npy`，不需要加载 CLIP。三类跑完后：

```bash
python run_from_cache.py --summarize --out attribute_fusion_results
```

## 模块细节 / 对照组
ASML 使用 V4 训练好的 2、2、5 维袖长、颜色、领型方向的联合正交基 U（9 维），对图文直接组合查询 M 和图库 G 同时做 `normalize(x + 0.5 * (x @ U) @ U.T)`，其匹配分数以固定 0.10 权重加入主模型的完整图库分数。原分数单位为余弦相似度，不做额外 min-max 或 z-score 标准化。AST V6 在融合后固定的 Top-100 内，对确定违规项单次减 0.005；证据不足、冲突、未知状态不惩罚。只有长袖、无袖启用验证通过的门槛（分数≥0.70、第一第二类分数差≥0.30）。短袖、颜色、领型不作为可靠预测状态；显式短袖目标仍可惩罚确认的相反状态。

每种主模型输出六组：原始、普通 CLIP 直接组合辅助通道、等维随机子空间辅助通道、ASML、AST、ASML+AST。固定参数不按 FashionIQ 测试结果挑选。`weights.npz` 是原训练产物的数值参数，无需 joblib / sklearn 版本兼容或重训。`penalty_v6.py` 保留原 V6 文本解析和违规判断；重排采用已修正的 float32 距离加惩罚再稳定排序。

## 数据检查与输出
| 类别 | 查询 × 图库 | 田果完整模型 R@10 / R@50 |
|---|---|---|
| Dress | 2017 × 3817 | 26.97 / 49.78 |
| Shirt | 2038 × 6346 | 32.34 / 51.72 |
| Toptee | 1961 × 5373 | 33.30 / 55.99 |

程序检查 checkpoint SHA256、特征维数、图库 ID 唯一性、范数、分数形状和原模型 Recall（容许 0.10 个百分点误差）。调用者必须保证图像特征、分数列、图库 ID，及分数行、caption 和文本向量的实际顺序一致；仅凭数组形状无法证明排序一致。原模型指标不吻合时请先核查缓存和顺序，不要关掉 strict 后把结果当原模型复现。若果果缓存用的是不同 checkpoint 或不同实验版本，请先告知杨媛淋。

输出 `*_metrics.csv`、`*_ranks.csv`、`*_ast_audit.csv`、`*_checks.json` 和 `macro_metrics.csv`。`evidence/` 内为杨媛淋已经完成的原始 Context-I2W 融合实验摘要（R@10 29.30、R@50 50.19），不是田果双通道的融合结果。三类 FashionIQ 已经被前序研究查看，不属于全新独立测试；不要将探索性增益称为严格独立验证。当前包未在田果完整缓存上实际执行。

## 快速自检
`python attribute_fusion.py`：真实冻结权重读取、原始 V6 规则、9 维投影、归一化及 Top-100 集合不变检查。`selftest_report.json` 记录交接包在本地的数值和模拟测试结果。
