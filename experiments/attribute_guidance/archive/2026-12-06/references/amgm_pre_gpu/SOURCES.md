# 实际来源与许可核查

本轮均为独立实现，没有复制外部待许可的算法源码；直接复用仅限本仓库既有Context-I2W和研究适配模块。固定版本及实际获取文件摘要见source_audit.json。API树查询遇到403限流后通过固定SHA raw链接读取所列文件，失败路径保留错误，未声称全部仓库逐文件验收。


## FTI4CIR

仓库：https://github.com/iLearn-Lab/SIGIR24-FTI4CIR

固定commit：`70159e6ee1fa7e84256f365f4e93a93d4942a4ce`。

实际读src/i2t_model.py的主体/属性伪词和局部筛选、src/MHTransformer.py跨注意力、src/train.py的AdamW与冻结CLIP。借鉴分离和轻量训练，不复制其模板或训练循环。LICENSE路径404，许可不明确。论文原文https://arxiv.org/html/2503.19296v1 已读方法；不是FTI4CIR完整复现。


## ConceptTransformer

仓库：https://github.com/IBM/concept_transformer

固定commit：`84c9c30108a6249e017d580c4120ea54af0064f7`。

实际读ctc/ctc.py的Attention、CrossAttention、ConceptTransformer、概念/空间解释损失及熵正则；ctc/ctc_model.py将解释监督加入分类损失；cvit_cub.py参数。Apache-2.0。启发命名语义及干预要求，本轮没有其概念真值监督，不能继承其解释性结论。OpenReview论文链接受403/浏览器检查限制，只通过索引摘要和作者代码核查，未声称完整读到PDF。


## TT-RLDR

仓库：https://github.com/HaoliangZhou/TT-RLDR

固定commit：`05df233fc98735a0175f1c53b3b8940d8cdaa0a0`。

实际读methods/reward.py的topk/temperature/random采样、RR/self奖励及reward-weighted CE、methods/base.py的优化与reset、test_time.py及cfgs/coir/reward.yaml（AdamW、8步等原参数）。论文PDF9页由固定commit原仓库取得。只借鉴反馈质量与episodic稳定性，AMGM使用显式属性教师KL，既不复现DRM/CMS也不更新原模型。LICENSE404，独立实现。


## SoFT

仓库：https://github.com/jjungyujin/SoFT

固定commit：`3db620a6741c722f6dd32a1fa0a904731d1dfd46`。

实际读src/prompt.py的正/反约束和src/compute_results.py保存/评分流程。LICENSE404，独立实现规则。相关论文https://arxiv.org/abs/2512.20781 已核查；简单重排序不作为AMGM主要创新。


## DiffComp

仓库：https://github.com/Orange1999/DiffComp

固定commit：`080ce3f57af852d01ab9b89b993858ab154622ec`。

当前可读README仅一句项目介绍；GitHub目录没有已确认可复用CSS/PSM/DAC实现。MIT许可证存在，不据此声称作者代码已复用。CVF论文10页实际下载/提取并读3.1-3.4：Super-patch、短语选择遮蔽和差异融合。只借鉴局部语义与干预思路，不实现其训练方案；原PDF不上传。


## RTD

仓库：https://github.com/jaeseokbyun/RTD

固定commit：`5ed1ee7e9519efb0604a0b1327b34c8f1abb7e69`。

实际读README和train_text_encoder.py：冻结目标文本对比、文本三元组训练及困难负例背景。MIT。本文本编码器更新不在本轮范围，所有CLIP参数冻结；论文https://arxiv.org/abs/2406.09188 已核查。


## 本仓库直接复用与新增设计

Context-I2W `Pter61/context-i2w@c524d5b`：model/model.py、model/clip.py和已有分词/预处理；论文https://arxiv.org/html/2309.16137v2 已读。原LICENSE为Apache-2.0，保留版权。原W_R与latent/VTE映射计算不变。图像全局与局部Token具体实现经实际读取并作真实权重接口检查。

属性状态转移基线 `5b9393e`：constraints.py/scoring.py/runtime.py/protocol.py、原adaptation.py:feedback_target（只复用教师构造）、suite_runtime和缓存/六头适配。六头固定 `dbb2e55`；十二头接口和schema固定 `55509218fa665979e2fe6e378e1b44c1325f884c`，通过组内仓库既有交付取得。新算法为独立语义方向控制、局部证据门控和AMGM-only优化，未直接复制外部代码。

FashionIQ冻结方案继承已有协议，不训练核心模型、不读目标进行反馈。LLM仅支持校验导入接口，本轮没有实际模型调用。E6在已核查memberA和本地研究目录未取得源码；仅记录联合检索接口，不构造虚假实现。辅助TEXTSPAN/V2C-CBM/NegBench/Fashionpedia本轮未作为实现来源，不声称完整调研。
