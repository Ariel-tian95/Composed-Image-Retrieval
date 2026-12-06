# 数据、权重与训练协议

## 1. 基线与检索数据

- CLIP（Contrastive Language–Image Pre-training，图文对比预训练）：原作者用大规模图文对训练，项目复用ViT-L/14，不重新训练。Context-I2W论文使用Conceptual Captions 3M（CC3M）图文对训练映射模块，以图文对对比任务学习伪词映射，原论文报告6个跨注意力块、4个查询。项目直接加载官方 `epoch_30.pt`（2,532,409,369 bytes；SHA256 `155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4`）。官方权重链接见历史README与RESEARCH_STATUS。
- FashionIQ：参考图像+两条修改描述+目标图像的服装检索数据。官方元数据 https://github.com/XiaoxiaoGuo/fashion-iq ，历史第三方图像整理源 `royokong/fashioniq_val_imgs`。实际Kaggle图像挂载来源 `monica123444/notebookb032da4a6d` 输出 `context-i2w/data/fashion-iq/images/`；官方checkpoint挂载 `epoch_30`。本次真实实验仅Shirt，图库6346个ID；Dress需3817图、全部缺失；TopTee需5373图、缺5252。数量以 `results/auto_summary/availability.json` 为准。没有跨类别真实AMGM成绩。
- 冻结协议 `experiments/attribute_transition/protocol_frozen.json`：`regression32` 与 `multi_shirt` 各32/64，重叠2条，去重后94；smoke_shirt两条包含于multi_shirt；independent64与开发集无重复query及reference ID。独立验证只运行original和alpha_002。冻结协议摘要 `280a62c1c72a2acbaebd11f09a48cb55bcfef72708c00620db24a5afb3ca4e8a`。

## 2. 属性分类头训练（成员B）

实际六头来源：成员B `dbb2e55fc9c1215105f04b133b9666957580f968` 的 [DELIVERY_REPORT.md](https://github.com/Ariel-tian95/Composed-Image-Retrieval/blob/dbb2e55fc9c1215105f04b133b9666957580f968/docs/attribute_recognition/DELIVERY_REPORT.md)。外部数据 iMaterialist Fashion Attribute 2018（Marqo版本），冻结CLIP ViT-L/14已有768维特征；跳过空分片配对标签后37952行，按item_ID种子20261127划分8:1:1并排除跨集完全相同向量，安全训练/验证/测试30334/3784/3783。六个Linear(768,k)头，类别82、颜色20、袖长3、领口8、图案20、材质纹理34，共167输出。单标签加权交叉熵（训练频次平方根倒数、截断[.5,3]）；多标签弱负例BCE（未知并非确认负例；颜色权重.3，图案/材质.1）。AdamW lr=.001、wd=.0001、batch256、最多50轮，验证macro-F1选轮并冻结阈值。袖长独立测试86.11% accuracy、82.19% Macro-F1；类别53.55%/47.17%，领口60.23%/47.08%。颜色/图案/材质的代理Macro-F1为32.86%/42.15%/31.12%，不是真实完整标注准确率。目标域迁移、概率校准及训练编码器等价性仍待验证。

十二头另见 [memberb training_report.md](https://github.com/Ariel-tian95/Composed-Image-Retrieval/blob/55509218fa665979e2fe6e378e1b44c1325f884c/classification%20head/reports/training_report.md)。12头258独立Sigmoid输出；A/B均训练30轮、最佳25，训练30334/验证3784；A原始/派生正例158856，B另加132663伪正例、权重.3。加权非负PU（Positive-Unlabeled，正例与未标注学习）风险+0.5倍可靠三类袖长条件CE。共同已监督类别比较推荐A；三类条件袖长验证accuracy A/B 86.20/86.11%，Macro-F1 82.94/82.87%。新词表参考FashionIQ train修改文本，须披露；新类别无独立真值，旧阈值不能直接沿用。本轮只验证接口及训练掩码206/256，没有把它们用于真实AMGM反馈。

Fashionpedia、DeepFashion、VAW是开题拟调研数据集，不应误写成已用于本轮六头训练。现有分类头的外部监督与原CLIP预训练不等于使用FashionIQ训练三元组训练检索模型。

## 3. AMGM的学习与评价边界

采用协议B逐查询测试时自适应（TTA），不是协议A外部训练共享模型。候选反馈来自冻结六头和原相似度，只有新增模块参与反向传播；每次恢复。原模型冻结。参数探索用94条FashionIQ验证目标标签选择配置（R@10优先，MRR@100、R@50及事前顺序打破平局），故准确说法为“不使用FashionIQ训练三元组训练核心模型，但使用目标域开发验证标签选择超参数，测试时无目标标签反馈”。不称严格目标域无数据或完全training-free。64条独立结果在配置锁定后评估，但已被阅读，后续不得重新作为未见测试集。