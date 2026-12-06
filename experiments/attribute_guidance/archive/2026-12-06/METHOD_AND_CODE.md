# 模型、函数和数学依据

## 原始 Context-I2W（保持完整）

IVS = Intent View Selector（意图视图选择器）；VTE = Visual Target Extractor（视觉目标提取器）。原始论文Figure 2、公式(1)–(7)。冻结CLIP图像编码器得到全局和局部特征；冻结文本编码器得到上下文向量t。IVS用可学习旋转矩阵与t逐元素结合：`ṽ_i = ((W^R)^T v_i) ⊙ t`；VTE用可学习查询跨注意力聚合，结合全局与局部映射生成伪词S*，最后用含修改描述和S*的组合文本编码为q0。候选图像由冻结CLIP编码，按归一化向量相似度排序。原模型训练见原论文，项目使用已训练权重。

```mermaid
flowchart TD
 I[参考图像] --> VI[冻结CLIP图像编码器]
 T[修改文本] --> CT[冻结CLIP上下文文本编码]
 VI --> IVS[原IVS 语义选择 冻结]
 CT --> IVS
 IVS --> VTE[原VTE 局部聚合 冻结]
 VI --> P[全局视觉信息]
 VTE --> M[原伪词映射 冻结]
 P --> M
 M --> Q[原组合文本编码 q0]
 T --> Q
 T --> O[结构化属性操作]
 O --> E[冻结CLIP属性文本向量]
 VI --> V[冻结投影后参考Patch]
 E --> A[AMGM 属性引导注意力及方向门控]
 V --> A
 Q --> A
 Q --> B[初始全库检索 Top100]
 B --> H[冻结六头及状态评价]
 H --> L[无标签反馈教师与损失]
 L -.仅更新AMGM.-> A
 A --> F[归一化的q0加有界属性残差]
 Q --> F
 F --> R[全图库重新检索]
```

图示包含训练反馈回路；不是替换IVS/VTE。源码中AMGM取的是原始参考图像编码器的Patch，不是IVS筛选或VTE聚合后的token。先保留全部原模型生成q0，再由独立模块修正最终查询。

## AMGM实际实现

- `runtime.py:Runtime.local`：`encode_image_tokens` 为[1,257,1024]，排除CLS，经冻结`visual.ln_post`与`visual.proj`，L2归一化至[1,256,768]。没有逐Patch的定位监督，不能认为天然实现属性定位。
- `operations.py:rule_operations, validate, build_tokens, legacy_constraints`：规则与原词表解析；支持导入已解析JSON，但本轮无LLM调用。每项保存属性、Modify/Keep/Add/Remove、source、target、排除、状态与可靠性；相对、冲突、未知等弃权。冻结CLIP编码正概念c、类型和源s；明确互斥袖长/领口且源已知时d=c−s；普通Modify/Add为c；Remove为−c；Keep无残差，仅保持损失。向量差只是语义近似。
- `module.py:AMGM.forward`：共享P（64×768，初始化取前64坐标）投影属性语义m及Patch v；归一化Q/K，`A=softmax(sqrt(h)·normalize(Pm)·normalize(Pv)^T)`。`z=Av`，与源或正概念余弦形成局部证据。局部、操作和全局增益决定固定方向d的权重；非Keep有效项平均，残差范数限制1。`q=normalize(q0+alpha·delta)`，默认alpha=.08。无有效操作/数值异常时回退。注意力只能调节语义方向幅度，不能学习任意新的属性方向。
- 新增49,158参数 = 49,152投影权重 + 4操作gain + 1局部gain + 1全局gain；full768变体改投影宽度（不是同参数量的纯注意力消融）。合成16维模型262参数，不与真实规模混用。

## 反馈和损失

初始Top100候选由冻结六头评价（属性头仅应用于真实图像特征）。`attribute_transition/scoring.py:evaluate`输出属性代理反馈f与可靠性；`adaptation.py:feedback_target`构造教师目标：原分布a=softmax(s/τ)，可靠集合内按softmax(s/τ+κf)重分配原质量，证据不足项保留原质量；τ=.07、κ=2。至少5个可靠候选且反馈有区分信息，否则不学习。v2修复后无反馈时保留合法固定AMGM查询，漂移超界/数值异常时返回q0；原开发文档中的直接回q0属于旧逻辑。

`optimize.py:losses, adapt`：

- 反馈损失 `Lf=KL(t_teacher || softmax(q·galleryTop100^T/τ))`；教师detach，无目标ID。
- 属性操作损失 `Lo=mean_active r·relu(0.01−dot(q−q0,normalize(d)))`，达到边界时梯度为零；不将该方向代理等同真实语义准确率。margin_005将边界改为0.05。
- 保持损失 `Lp=||q−q0||²+sum_Keep dot(q−q0,normalize(m))²`。
- 总损失 `L=Lf+0.1Lo+10Lp`（默认）。AdamW，lr=1e−4，weight_decay=0，3步，梯度裁剪0.1，最大查询漂移0.15；每条查询重新创建优化器并finally恢复AMGM初值、清空梯度。CLIP、IVS、VTE、映射与分类头冻结。不训练共享AMGM权重，不是training-free。

## 代码索引

|路径（相对仓库根）|功能|
|---|---|
|`model/model.py`, `model/clip.py`, `third_party/open_clip/`|原模型及CLIP相关实现|
|`experiments/pilot_study/scripts/{parse_attributes,sleeve_pilot,run_sleeve_suite,score_attributes,memberb_adapter,feature_cache,suite_runtime,suite_evaluation}.py`|历史属性实验、缓存、适配、评价|
|`experiments/attribute_transition/{constraints,scoring,adaptation,protocol,runtime,run,evaluation}.py`|状态评价、IVS历史优化和协议；AMGM仅复用教师构造与相关工具|
|`experiments/attribute_guidance/{module,operations,optimize,runtime,run,evaluation}.py`|上述新增模块、完整图库排名、聚类配对检验|
|`experiments/attribute_guidance/{synthetic,check_local,check_heads12,heads12}.py`|合成控制、真实权重合成输入、十二头接口|
|`experiments/attribute_guidance/{build_delivery,validate_delivery}.py`, `tests/`|打包、校验、单测|
|`code/amgm_auto_experiments.py:variants, prepare_code, run_variant, collect, rank_rows, metrics, diagnostics, main, export_suite`|17配置、隔离源码、断点恢复、去重、统计、锁定和归档（run_variant/collect为main内部函数）|

A原模型、D固定属性增强、E真实反馈AMGM、F关闭属性注意力/局部一致性门控、G仅置乱可靠候选反馈。F同时改变局部门控，不能称纯定位消融；G不是属性Token置乱。历史阶段A–G与当前组别含义不同。结果按完整图库排除参考图后排名，目标仅在排名落盘后关联。