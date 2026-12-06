# AMGM 自动实验报告

- 开发样本去重后：94；独立样本：64。
- 冻结选择：alpha_002；目标域验证标签用于开发集选参，非严格无目标域调参零样本。
- 所有原模型参数冻结；只对新增模块做逐查询优化并恢复。
- 六属性头的反馈是代理信号；属性准确率和真实视觉定位需要独立人工审查。
- 统计检验见各运行目录 paired_statistics.csv；开发集多配置比较仅用于探索，不报告为独立显著性。
- fixed_control 使用 lr=0：D 与 F 用于固定注意力/关闭局部门控比较；E/G 不代表有效参数学习。
- full768 是完整空间初始化与更大可训练投影的联合变化，D 可对比固定注意力，E 不宜解释成纯注意力维度因果效应。
- 语义组合变体包含去重、源状态补全、margin 及配置变化，不作为单因素消融。

## 指标

|阶段|配置|方法|N|R@10|R@50|R@100|MRR@100|改善/下降|
|---|---|---|---:|---:|---:|---:|---:|---:|
|development|original|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|original|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|original|E|94|24.47|45.74|61.70|0.14955|17/31|
|development|original|F|94|24.47|45.74|61.70|0.14974|18/31|
|development|original|G|94|24.47|45.74|61.70|0.14955|17/31|
|development|alpha_002|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|alpha_002|D|94|26.60|47.87|63.83|0.15055|18/25|
|development|alpha_002|E|94|26.60|47.87|63.83|0.15055|18/25|
|development|alpha_002|F|94|26.60|47.87|63.83|0.15054|18/25|
|development|alpha_002|G|94|26.60|47.87|63.83|0.15055|18/25|
|development|alpha_004|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|alpha_004|D|94|26.60|47.87|64.89|0.15030|19/26|
|development|alpha_004|E|94|26.60|47.87|64.89|0.15030|19/26|
|development|alpha_004|F|94|26.60|47.87|64.89|0.15030|19/26|
|development|alpha_004|G|94|26.60|47.87|64.89|0.15030|19/26|
|development|alpha_012|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|alpha_012|D|94|24.47|45.74|61.70|0.14698|19/36|
|development|alpha_012|E|94|24.47|45.74|61.70|0.14698|19/36|
|development|alpha_012|F|94|24.47|45.74|61.70|0.14701|19/36|
|development|alpha_012|G|94|24.47|45.74|61.70|0.14698|19/36|
|development|anchor_1|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|anchor_1|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|anchor_1|E|94|24.47|45.74|61.70|0.14955|17/31|
|development|anchor_1|F|94|24.47|45.74|61.70|0.14974|18/31|
|development|anchor_1|G|94|24.47|45.74|61.70|0.14955|17/31|
|development|anchor_01|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|anchor_01|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|anchor_01|E|94|24.47|45.74|61.70|0.14955|17/31|
|development|anchor_01|F|94|25.53|45.74|61.70|0.14984|18/31|
|development|anchor_01|G|94|24.47|45.74|61.70|0.14955|17/31|
|development|anchor_0|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|anchor_0|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|anchor_0|E|94|24.47|45.74|61.70|0.14955|17/31|
|development|anchor_0|F|94|25.53|45.74|61.70|0.14984|18/31|
|development|anchor_0|G|94|24.47|45.74|61.70|0.14955|17/31|
|development|lr_001|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|lr_001|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|lr_001|E|94|24.47|45.74|61.70|0.14974|18/31|
|development|lr_001|F|94|24.47|45.74|61.70|0.14974|18/31|
|development|lr_001|G|94|24.47|45.74|61.70|0.14974|18/31|
|development|steps_10|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|steps_10|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|steps_10|E|94|24.47|45.74|61.70|0.14955|17/31|
|development|steps_10|F|94|24.47|45.74|61.70|0.14974|18/31|
|development|steps_10|G|94|24.47|45.74|61.70|0.14955|17/31|
|development|feedback_5|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|feedback_5|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|feedback_5|E|94|24.47|45.74|61.70|0.14955|17/31|
|development|feedback_5|F|94|24.47|45.74|61.70|0.14974|18/31|
|development|feedback_5|G|94|24.47|45.74|61.70|0.14955|17/31|
|development|fixed_control|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|fixed_control|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|fixed_control|E|94|24.47|45.74|61.70|0.14955|17/31|
|development|fixed_control|F|94|24.47|45.74|61.70|0.14974|18/31|
|development|fixed_control|G|94|24.47|45.74|61.70|0.14955|17/31|
|development|full768|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|full768|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|full768|E|94|24.47|45.74|61.70|0.14955|17/31|
|development|full768|F|94|24.47|45.74|61.70|0.14974|18/31|
|development|full768|G|94|24.47|45.74|61.70|0.14955|17/31|
|development|margin_005|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|margin_005|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|margin_005|E|94|24.47|45.74|61.70|0.14955|17/31|
|development|margin_005|F|94|24.47|45.74|61.70|0.14974|18/31|
|development|margin_005|G|94|24.47|45.74|61.70|0.14955|17/31|
|development|dedup|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|dedup|D|94|24.47|45.74|61.70|0.14954|16/32|
|development|dedup|E|94|24.47|45.74|61.70|0.14954|16/32|
|development|dedup|F|94|24.47|45.74|61.70|0.14973|17/32|
|development|dedup|G|94|24.47|45.74|61.70|0.14954|16/32|
|development|source_fill|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|source_fill|D|94|24.47|45.74|62.77|0.14986|18/30|
|development|source_fill|E|94|24.47|45.74|62.77|0.14986|18/30|
|development|source_fill|F|94|24.47|45.74|62.77|0.14987|18/30|
|development|source_fill|G|94|24.47|45.74|62.77|0.14986|18/30|
|development|balanced_combo|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|balanced_combo|D|94|24.47|45.74|61.70|0.14955|17/31|
|development|balanced_combo|E|94|24.47|45.74|61.70|0.14974|18/31|
|development|balanced_combo|F|94|25.53|45.74|61.70|0.14984|18/31|
|development|balanced_combo|G|94|24.47|45.74|61.70|0.14974|18/31|
|development|semantic_combo|A|94|26.60|47.87|62.77|0.15598|0/0|
|development|semantic_combo|D|94|26.60|47.87|64.89|0.15052|20/28|
|development|semantic_combo|E|94|26.60|47.87|64.89|0.15052|20/28|
|development|semantic_combo|F|94|26.60|47.87|64.89|0.15051|20/28|
|development|semantic_combo|G|94|26.60|47.87|64.89|0.15052|20/28|
|independent64|original|A|64|21.88|46.88|60.94|0.12783|0/0|
|independent64|original|D|64|21.88|46.88|59.38|0.12835|23/24|
|independent64|original|E|64|21.88|46.88|59.38|0.12835|23/24|
|independent64|original|F|64|21.88|46.88|59.38|0.12836|23/24|
|independent64|original|G|64|21.88|46.88|59.38|0.12835|23/24|
|independent64|alpha_002|A|64|21.88|46.88|60.94|0.12783|0/0|
|independent64|alpha_002|D|64|21.88|46.88|60.94|0.12642|14/21|
|independent64|alpha_002|E|64|21.88|46.88|60.94|0.12642|14/21|
|independent64|alpha_002|F|64|21.88|46.88|60.94|0.12643|14/20|
|independent64|alpha_002|G|64|21.88|46.88|60.94|0.12642|14/21|

## 诊断摘要（E 组）

|阶段|配置|有效操作查询|更新/跳过/回退|操作损失全程零梯度/有梯度记录|E/G全库排序一致|
|---|---|---:|---:|---:|---:|
|development|original|66/94|66/28/0|64/66|50/94|
|development|alpha_002|66/94|66/28/0|39/66|52/94|
|development|alpha_004|66/94|66/28/0|64/66|52/94|
|development|alpha_012|66/94|66/28/0|64/66|45/94|
|development|anchor_1|66/94|66/28/0|64/66|46/94|
|development|anchor_01|66/94|66/28/0|64/66|45/94|
|development|anchor_0|66/94|66/28/0|64/66|45/94|
|development|lr_001|66/94|66/28/0|64/66|50/94|
|development|steps_10|66/94|66/28/0|64/66|47/94|
|development|feedback_5|66/94|66/28/0|64/66|47/94|
|development|fixed_control|66/94|66/28/0|64/66|94/94|
|development|full768|66/94|66/28/0|64/66|49/94|
|development|margin_005|66/94|66/28/0|8/66|47/94|
|development|dedup|66/94|66/28/0|64/66|50/94|
|development|source_fill|66/94|66/28/0|60/66|48/94|
|development|balanced_combo|66/94|66/28/0|64/66|45/94|
|development|semantic_combo|66/94|66/28/0|1/66|46/94|
|independent64|original|62/64|62/2/0|59/62|13/64|
|independent64|alpha_002|62/64|62/2/0|28/62|13/64|

## 失败、排除与跳过

- multi_dress/all: skipped_missing_images {'required': 3817, 'missing': 3817, 'missing_examples': ['B0007WIZYE', 'B0009T5VWY', 'B0009T8KS6', 'B0009VT6MI', 'B000AY2892', 'B000AYI3L4', 'B000BL6VJM', 'B000EC58G0', 'B000FCY9XM', 'B000FD3W3O', 'B000J4DX9M', 'B000JL47FE', 'B000LY7NC8', 'B000MWSM6A', 'B000NB1FAU', 'B000PUGW8O', 'B000QSGNOI', 'B000R362L6', 'B000RDGHN4', 'B000RL3V58']}
- multi_toptee/all: skipped_missing_images {'required': 5373, 'missing': 5252, 'missing_examples': ['B0000DZQD6', 'B00018A704', 'B00018A7Y0', 'B0001TOK8S', 'B0001TOLG4', 'B0001TOS2Q', 'B0001TOZRO', 'B0001TP406', 'B0001TPEPG', 'B0001W1KSI', 'B0002H75H2', 'B0002NZC58', 'B0002SJ448', 'B00065XUBU', 'B00066ZPNA', 'B0006UZHZM', 'B0007MVXES', 'B00081PZ3I', 'B000831PT4', 'B0009GAOYC']}

## 文件说明

- metrics_all.csv：各阶段所有方法的指标。
- development_selection.csv / selection_locked.json：开发集选择及冻结配置。
- diagnostics_all.csv / diagnostics_summary.csv / diagnostics：解析覆盖、反馈、梯度、恢复和排名数组差异。
- paired_statistics_all.csv / runs：各阶段配对统计，以及原始排名、注意力和人工审核模板。
- logs / status.csv / availability.json：失败及资源缺失记录。
- 本次不接入 LLM、十二头新后端或 E6，未验证的能力不宣称有效。
