# 外部来源与复用边界

核验日期：2026-12-04（Asia/Shanghai）。`evidence/external_sources.json` 保存固定提交、实际读取路径及哈希；未复制不明确许可的代码。

| 来源 | 固定版本 / 路径 | 用途与许可 |
|---|---|---|
| [Context-I2W](https://github.com/Pter61/context-i2w) | `c524d5b9f1551ef14e26791b2bb21654319d0493`；`model/model.py` 的 IM2TEXT_OWM_Attn、CLIP、encode_text_img_retrieval；`model/clip.py`；`third_party/open_clip/` | 直接复用本项目已有编码/映射实现及预处理。根 LICENSE 实际是 Apache-2.0，README 的 MIT 徽章不能替代实际许可证；资源包保留 LICENSE。继承代码的来源继续保留。 |
| [项目仓库](https://github.com/Ariel-tian95/Composed-Image-Retrieval) | pilot `fefb7171764333ec8d977fce4aa94aaca916c226` 的 `experiments/pilot_study/scripts/ivs_probe.py`、`evaluate_ivs.py`、属性解析；最新本地 `1f50f28` 的 feature_cache / suite_runtime / memberb_adapter | 检查旧 KL/锚点/相对参数约束设计；新 adaptation.py 独立实现并修正缺证质量、全图库重新检索、跳过查询漏评和异常恢复。直接复用 common、缓存、真实头加载和模型兼容性校验。没有改写历史文件。 |
| 成员 B `attribute_recognition` | `dbb2e55fc9c1215105f04b133b9666957580f968`；predict.py / frozen_heads.json / vocabulary.json / thresholds.json / 六个 heads | 复用外部属性训练权重、标签和公开特征接口。每个权重哈希核验，保留独立交付内容。历史训练特征编码器完全等价性和 FashionIQ 识别准确率仍未得到验证。 |
| [SoFT](https://github.com/jjungyujin/SoFT) / [论文](https://arxiv.org/abs/2512.20781) | `3db620a6741c722f6dd32a1fa0a904731d1dfd46`；实际阅读 src/prompt.py、src/compute_results.py、README.md | 借鉴 Keep/Add/Remove、must-have/must-avoid 和双向过滤思想。根 LICENSE 返回 404，许可不明确；**未复制其代码**。原实现有多模态 LLM 与相似度乘性过滤，本项目 C 是规则和属性头的加性 SoFT-inspired 对照，不是原文复现。 |
| [E²](https://github.com/daiqing98/NeurIPS2024-Easy-Regional-Contrastive-Learning-of-Expressive-Fashion-Representations) | `a31b0e2bb200c64c63463ed6387d733379201491`；README.md | 服装细粒度表征与 CIR 背景；无代码/权重复用，无训练复现。 |
| [FG-CLIP](https://github.com/360CVGroup/FG-CLIP) / [论文](https://arxiv.org/abs/2505.05071) | `b1af1cda8ae62089664251670c7819b25e07a0bc`；README.md | 细粒度对齐与困难负样本研究背景；本次不引入训练。 |
| [CLIP-not-BoW-unimodally](https://github.com/kdariina/CLIP-not-BoW-unimodally) / [论文](https://arxiv.org/abs/2502.03566) | `5733528b1c163b75cf8ddf14b8991c08498eae4a`；README.md | 视觉内部属性绑定与跨模态利用差异的研究背景；不能推断本项目六头一定准确。无代码复用。 |
| [FashionIQ 官方元数据](https://github.com/XiaoxiaoGuo/fashion-iq) | `f71b16c3b09ef03b02c0fed160fa072fb3b8aa16`；captions/cap.{dress,toptee}.val.json 与 image_splits/split.{dress,toptee}.val.json | 只补充本地缺失的小型标注。shirt 复用已有文件。源 URL 与文件哈希在 local_resources.json；不下载原图和检查点。图片需按原数据来源和许可已有挂载。 |

外部 GitHub API 曾返回速率限制，随后通过 `git ls-remote` 和固定 raw 文件成功核验，未将请求失败当作内容证据。SoFT 仓库的 `.env` 未读取或打包。

新增设计及其效果待真实实验验证，不把双向重排序思想或原 IVS 架构宣称为本项目首创。
