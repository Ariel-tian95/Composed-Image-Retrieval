# 可学习属性状态转移重排序器

本实验在 Context-I2W Top-K 初始结果后增加轻量 PyTorch 重排序模块。Context-I2W、CLIP 和 memberb 的 12 头分类器均保持冻结；此目录不复制分类器检查点，也不包含真实训练入口。

## 真实分类器接口

模型适配 `memberb` 分支 `classification head/` 中的 12 头资源。真实词表快照位于 `tests/fixtures/memberb_image_attribute_vocabulary.json`，来源 commit `55509218fa665979e2fe6e378e1b44c1325f884c`。`MemberBAttributeAdapter` 还可直接读取外部 `image_attribute_vocabulary.json` 和 A/B 检查点，核验头顺序、258 个 `attribute_id`、`head_indices`、训练掩码和每层张量形状。

A/B 检查点共享词表及模型结构；A 有 206 个训练类别，B 有 256 个。默认使用 B 时，`category::Maternity` 和 `color::Clear` 必须保持屏蔽。推理 API 的每头分数为独立 sigmoid 输出，`scores_are_calibrated_probabilities` 为 false。不得对同一头做 softmax，也不得把未训练类别当作负例。

扁平 `[B,258]` 顺序严格跟随词表 `attributes` / 检查点 `keys` 的全局顺序。各头的 `head_indices` 在这个全局顺序中并非简单按 dimension 拼接，因此必须使用适配器映射，不能手工拼接 12 个分头数组。

## 模型与限制

- 文本解析器将冻结的 `[B,768]` CLIP 特征映射到 `[B,12,5]` 操作 logits 和 `[B,258]` 类别值 logits。类别目标使用独立 sigmoid，不填充到最大头宽度。
- Modify、Add、Remove 使用目标类的候选分数、参考分数和变化量；Keep 使用有效类别上的参考/候选一致性，不要求目标值。未指定或低置信度操作不激活修正。
- 当前每个查询的每个属性头只输出一个主操作。相同属性头内同时要求多个不同操作的文本暂不支持；适配器/监督端应标为未知或排除此样本，不应把操作压成单一错误标签。
- 分类头词表声明的是层级、多标签属性，没有给出通用互斥类组。本实现的属性值 Text Loss 使用逐类 BCE；不使用未指定的“其他类竞争”。操作类型用交叉熵。
- 排序修正为 `S_final = S_original + alpha * delta_S`，`delta_S ∈ [-1,1]`。默认 `alpha=0.2`、隐藏层 128、dropout 0.1。`alpha` 和两个支持阈值需由后续验证集选择。
- 默认 768 维文本输入下，真实词表配置共有 157,510 个可训练参数。

## 运行测试

在 `context-i2w/` 根目录、PyTorch 环境中运行：

```shell
python -m unittest discover -s experiments/learned_attribute_reranker/tests -v
```

测试使用真实词表、从本地 `origin/memberb` 读取 A/B 检查点和官方推理代码，并用固定随机特征验证接口及逻辑，不计算真实图像准确率。未获取 `origin/memberb` 时，该 A/B 检查点集成项会跳过；真实词表测试仍执行。缓存 schema 不需要将 A/B 大体积权重复制到本分支。
