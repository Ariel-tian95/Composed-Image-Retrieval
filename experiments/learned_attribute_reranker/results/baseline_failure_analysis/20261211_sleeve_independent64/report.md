# 基线细粒度属性瓶颈验证

本报告仅汇总本次实际可读资源；属性规则固定，不根据排序结果调整。

## FashionIQ

状态：ranked。官方查询 6016，有真实精确排名 64。

| 分组 | n | R@10 | R@50 | R@100 | MRR | 中位排名 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 64 | 21.88% | 46.88% | 60.94% | 0.1288 | 61.5 |
| sleeve_modified | 2 | 0.00% | 0.00% | 0.00% | 0.0048 | 1069.5 |
| sleeve_modification_not_detected | 62 | 22.58% | 48.39% | 62.90% | 0.1328 | 56.0 |
| single_attribute_modify | 6 | 0.00% | 33.33% | 50.00% | 0.0203 | 88.5 |
| multiple_attribute_modify | 2 | 0.00% | 50.00% | 50.00% | 0.0419 | 1021.0 |

原始 Top-100 目标覆盖上限：60.94%；固定该候选池的重排序无法找回池外目标。

袖长明确修改 vs 未检测到修改，R@10 差值 -22.58 pp，95%参考图聚类区间 [-100.00, 100.00] pp；控制类别和文本长度的共同支持查询数 48，调整后差值 -21.74 pp。
袖长明确修改 vs 未检测到修改，R@50 差值 -48.39 pp，95%参考图聚类区间 [-100.00, 100.00] pp；控制类别和文本长度的共同支持查询数 48，调整后差值 -50.00 pp。
袖长明确修改 vs 未检测到修改，R@100 差值 -62.90 pp，95%参考图聚类区间 [-100.00, 100.00] pp；控制类别和文本长度的共同支持查询数 48，调整后差值 -69.57 pp。

以上是统计关联，不是属性修改造成检索困难的因果证明。全中/全未中小组的经验 Bootstrap 会退化：参考图独立时改用保守 Clopper-Pearson 联合区间，存在共享参考图时给无信息范围；保留 raw_bootstrap 供核验。完整 pointwise/多重比较校正区间见 summary.json 和 group_metrics.csv。
实际有排名的衣类：shirt；只有 shirt 时不能据此验证跨衣类差异。

样本范围：independent64：历史 suite_protocol.py 先筛选可解析袖长约束并排除已暴露查询/参考图，再取64条。属于袖长预筛选验证样本，不能代表全量 FashionIQ，也不能据此独立证明袖长比其他查询难。
检测到属性词不等于细粒度难度。具体状态、相对修改、笼统修改及单纯提及分别记录；“未检测到修改”不表示真实没有修改。

## iMaterialist 与 Oracle

状态：missing resource: 缓存缺少版本/划分 metadata.json：\kaggle\working\learned_attribute_reranker\cache_sleeve_modify_v1\metadata.json。未操作用户 Kaggle 网页，也未把本地缺失视为 Kaggle 数据不存在。

Oracle-GT 使用可信评价标签排序，满足率提升有循环性，只说明理想属性信息的候选池内诊断空间；不能证明 FashionIQ 真实目标 Recall 必然提高。没有可信 FashionIQ 候选真标签时不做该 GT 推断。Oracle-Text-A/B 使用已知文本目标和冻结分类器分数；只在 validation 选择 alpha。

## 资源与复现

配置、文件来源/哈希和代码提交分别见 config.json、provenance.json；资源可用性和只读目录审计见 resource_inventory.json（如已执行）。
仅提交轻量结果。大模型/图片/缓存留在 Dataset 或本地资源目录。没有正式训练，也没有开发用 test 评价。

![分析图](figures/fashioniq_recall10.png)
