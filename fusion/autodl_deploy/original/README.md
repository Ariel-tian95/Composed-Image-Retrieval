# 分段复现与融合：使用指南

## 为什么改版
旧版在 `/kaggle/working` 为每条 VLM 查询写入 JSON，但该目录并非跨会话永久存储；完整团队评价还要求三类全部完成。本版每类视觉阶段独立输出、每 200 条 VLM 查询独立输出原始描述、CLIP 向量、候选排名和消融指标。无需恢复 V1–V9 的训练过程。

## Kaggle 操作
1. 新会话：启用 GPU T4 ×2、Internet On，添加原来的 `epoch_30.pt` 模型权重 Dataset（旧 Notebook 的 input 可以保留）。
2. 在 Kaggle 建立一个私有 Dataset，上传 `staged_team_bundle.zip`，添加到 Notebook 输入。保留 ZIP，不需要手动解压。复制 `KAGGLE_staged_cell.txt` 到一个新 Code 单元。不要 Run All。
3. 默认 `STAGE="visual", CATEGORY="dress"`：重建 Dress 视觉模块、原始基线、ASML / AST、普通 CLIP 与随机子空间对照，完成后生成 `visual_dress.zip`。下载备份。可继续 Shirt / Toptee，也可以优先完成 Dress 全部 VLM。
4. 设置 `STAGE="vlm", CATEGORY="dress", BLOCK_INDEX=-1, BLOCKS_PER_RUN=1`，每次自动计算尚未完成的首段。每段最多 200 条，双 GPU 各处理约 100 条；最后一个分段可能更短。每段生成 `vlm_dress_0000_0200.zip` 等文件。
5. 每次完成后，**务必下载该 ZIP 到本地，或上传到自己的私有 Kaggle Dataset**。`/kaggle/working/staged_exports` 只是临时输出，不能单独作为跨会话备份。脚本不自动上传外部网站，不需要 Kaggle API 密钥。
6. 新会话恢复：添加代码包、模型权重、已下载的 `visual_*.zip` 和所有 `vlm_*.zip` 所在私有 Dataset，运行相同单元即可。重复分段会自动跳过；不同内容的同名分段会报错。必须保留同一次视觉重建得到的原始 ZIP，不能混用后来重新生成的视觉文件。跨会话应保持 PyTorch / Transformers 版本一致。
7. 设置 `STAGE="summary"` 汇总。未完成的 VLM 分段仅统计已完成查询，并提供同一批查询的视觉指标作为匹配对照；不把部分样本当全量。三类完成才报告完整团队宏平均和参考图分组 bootstrap。

## 每类分段
- Dress：2017 条，11 段（最后 17 条）
- Shirt：2038 条，11 段（最后 38 条）
- Toptee：1961 条，10 段（最后 161 条）
- 合计 6016 条，32 段，无抽样；每个查询仍检索对应类别完整图库。
- `BLOCKS_PER_RUN=1` 建议用于普通交互会话，每段结束立即备份；设置 2 或 3 时中间文件也会生成，但若不备份，临时存储仍可能被回收。
- `BLOCK_INDEX` 从 0 开始；-1 自动找缺失段。汇总按全局查询编号检查覆盖、重复、顺序及视觉缓存身份。

## 依赖与数据
- 原官方 Context-I2W commit 与果果公开报告 commit 均固定，caption / split / 已存 baseline target ranks 由旧脚本中的 Git blob SHA 校验。FashionIQ 图像可直接从输入读取，缺少时使用原实验的 WISER 镜像及 SHA256 校验；这可能重新下载约 0.98 GB 并解压。可以将原始合法获得的 fashion-iq.7z 作为私有输入，避免每个新会话重新下载。
- 同一 epoch_30.pt 由实际外部训练权重中的 SHA256 校验。ASML / AST 数值权重已经包含，不训练，不调用 iMaterialist。
- VLM 与旧版相同：Qwen2.5-VL-3B-Instruct，FP16，SDPA，单条生成，192 max_new_tokens，greedy；不为加速悄悄改提示词、图像分辨率或生成长度。第一次记录实际 HF 模型 revision，后续恢复时锁定；同时检查 torch / transformers 版本。首次还要下载模型。若 transformers 不支持 Qwen2.5-VL，请在新会话安装兼容版本并固定，避免中途升级。
- 视觉分数 S_visual=.65*S_e1a+.25*S_crop+.10*S_attr。完整分数 S_team=S_visual-.15*S_e1a+.15*S_vlm（与报告公式代数等价，浮点舍入可能影响少量平分）。分数层融合使用固定 ASML alpha=1.5、lambda=.10、AST top100 内只扣一次 .005；保留普通 CLIP、随机方向及三个敏感性权重。
- 原始 Qwen 描述和精确生成参数未公开，本次是独立复现。与果果报告指标的差异须审计；不能把独立复现结果称为原始分数复用。
- 自检：源码可编译，真实冻结权重读取、V6 自测、32 段无重无漏、合成特征排序和小规模融合均在本地通过。尚未在真实 Kaggle 双 T4 上端到端验证。
