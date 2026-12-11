# 基线细粒度属性瓶颈验证

本报告仅汇总本次实际可读资源；属性规则固定，不根据排序结果调整。

## FashionIQ

状态：ranked。官方查询 6016，有真实精确排名 32。

| 分组 | n | R@10 | R@50 | R@100 | MRR | 中位排名 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 32 | 31.25% | 46.88% | 56.25% | 0.1360 | 75.5 |
| sleeve_modified | 1 | 0.00% | 0.00% | 0.00% | 0.0022 | 445.0 |
| sleeve_modification_not_detected | 31 | 32.26% | 48.39% | 58.06% | 0.1403 | 74.0 |
| single_attribute_modify | 4 | 25.00% | 25.00% | 50.00% | 0.1300 | 160.5 |

原始 Top-100 目标覆盖上限：56.25%；固定该候选池的重排序无法找回池外目标。

袖长明确修改 vs 未检测到修改，R@10 差值 -32.26 pp，95%参考图聚类区间 [-53.89, 83.73] pp；控制类别和文本长度的共同支持查询数 26，调整后差值 -36.00 pp。
袖长明确修改 vs 未检测到修改，R@50 差值 -48.39 pp，95%参考图聚类区间 [-69.19, 70.77] pp；控制类别和文本长度的共同支持查询数 26，调整后差值 -52.00 pp。
袖长明确修改 vs 未检测到修改，R@100 差值 -58.06 pp，95%参考图聚类区间 [-77.45, 62.06] pp；控制类别和文本长度的共同支持查询数 26，调整后差值 -64.00 pp。

以上是统计关联，不是属性修改造成检索困难的因果证明。全中/全未中小组的经验 Bootstrap 会退化：参考图独立时改用保守 Clopper-Pearson 联合区间，存在共享参考图时给无信息范围；保留 raw_bootstrap 供核验。完整 pointwise/多重比较校正区间见 summary.json 和 group_metrics.csv。
实际有排名的衣类：shirt；只有 shirt 时不能据此验证跨衣类差异。

样本范围：regression32：历史可解析袖长筛选及已暴露回归样本，32条。仅功能/探索性统计，不能代表全量 FashionIQ。
检测到属性词不等于细粒度难度。具体状态、相对修改、笼统修改及单纯提及分别记录；“未检测到修改”不表示真实没有修改。

## iMaterialist 与 Oracle

状态：missing resource: 缓存缺少版本/划分 metadata.json：\kaggle\working\learned_attribute_reranker\cache_sleeve_modify_v1\metadata.json。未操作用户 Kaggle 网页，也未把本地缺失视为 Kaggle 数据不存在。

Oracle-GT 使用可信评价标签排序，满足率提升有循环性，只说明理想属性信息的候选池内诊断空间；不能证明 FashionIQ 真实目标 Recall 必然提高。没有可信 FashionIQ 候选真标签时不做该 GT 推断。Oracle-Text-A/B 使用已知文本目标和冻结分类器分数；只在 validation 选择 alpha。

## 资源与复现

配置、文件来源/哈希和代码提交分别见 config.json、provenance.json；资源可用性和只读目录审计见 resource_inventory.json（如已执行）。
仅提交轻量结果。大模型/图片/缓存留在 Dataset 或本地资源目录。没有正式训练，也没有开发用 test 评价。

![分析图](figures/fashioniq_recall10.png)
