# 基线细粒度属性瓶颈验证

本报告仅汇总本次实际可读资源；属性规则固定，不根据排序结果调整。

## FashionIQ

状态：ranked。官方查询 6016，有真实精确排名 64。

| 分组 | n | R@10 | R@50 | R@100 | MRR | 中位排名 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 64 | 23.44% | 46.88% | 64.06% | 0.1630 | 62.0 |
| sleeve_modified | 8 | 0.00% | 12.50% | 62.50% | 0.0115 | 91.5 |
| sleeve_modification_not_detected | 56 | 26.79% | 51.79% | 64.29% | 0.1846 | 43.0 |
| single_attribute_modify | 16 | 12.50% | 43.75% | 68.75% | 0.0529 | 62.0 |
| multiple_attribute_modify | 7 | 0.00% | 28.57% | 57.14% | 0.0216 | 63.0 |

原始 Top-100 目标覆盖上限：64.06%；固定该候选池的重排序无法找回池外目标。

袖长明确修改 vs 未检测到修改，R@10 差值 -26.79 pp，95%参考图聚类区间 [-42.19, 27.59] pp；控制类别和文本长度的共同支持查询数 64，调整后差值 -26.72 pp。
袖长明确修改 vs 未检测到修改，R@50 差值 -39.29 pp，95%参考图聚类区间 [-61.11, -8.48] pp；控制类别和文本长度的共同支持查询数 64，调整后差值 -38.55 pp。
袖长明确修改 vs 未检测到修改，R@100 差值 -1.79 pp，95%参考图聚类区间 [-40.80, 35.00] pp；控制类别和文本长度的共同支持查询数 64，调整后差值 -0.98 pp。

以上是统计关联，不是属性修改造成检索困难的因果证明。全中/全未中小组的经验 Bootstrap 会退化：参考图独立时改用保守 Clopper-Pearson 联合区间，存在共享参考图时给无信息范围；保留 raw_bootstrap 供核验。完整 pointwise/多重比较校正区间见 summary.json 和 group_metrics.csv。
实际有排名的衣类：shirt；只有 shirt 时不能据此验证跨衣类差异。

样本范围：multi_shirt：原 protocol.py 以 seed=20261204 对全部 shirt 文本均匀抽取64条，包含解析失败，不读取 target/rank 选样。历史暴露不能排除；本次只探索，不能代表全部类别。
检测到属性词不等于细粒度难度。具体状态、相对修改、笼统修改及单纯提及分别记录；“未检测到修改”不表示真实没有修改。

## iMaterialist 与 Oracle

状态：missing resource: 缓存缺少版本/划分 metadata.json：\kaggle\working\learned_attribute_reranker\cache_sleeve_modify_v1\metadata.json。未操作用户 Kaggle 网页，也未把本地缺失视为 Kaggle 数据不存在。

Oracle-GT 使用可信评价标签排序，满足率提升有循环性，只说明理想属性信息的候选池内诊断空间；不能证明 FashionIQ 真实目标 Recall 必然提高。没有可信 FashionIQ 候选真标签时不做该 GT 推断。Oracle-Text-A/B 使用已知文本目标和冻结分类器分数；只在 validation 选择 alpha。

## 资源与复现

配置、文件来源/哈希和代码提交分别见 config.json、provenance.json；资源可用性和只读目录审计见 resource_inventory.json（如已执行）。
仅提交轻量结果。大模型/图片/缓存留在 Dataset 或本地资源目录。没有正式训练，也没有开发用 test 评价。

![分析图](figures/fashioniq_recall10.png)
