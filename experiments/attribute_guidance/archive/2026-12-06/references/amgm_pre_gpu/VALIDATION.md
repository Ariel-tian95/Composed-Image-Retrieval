# 验证边界

实际日志：results/unit_tests.txt（合成及模拟引擎控制流，不是检索成绩）；results/synthetic.json（已知轴实验）；results/local_contract.json（真实权重＋合成像素/历史真实全局特征）；results/heads12.json（实际A/B头接口）。Notebook校验另见results/delivery_validation.json。没有新FashionIQ检索成绩。

不把真实权重＋合成输入称为真实图像验证；不把3条历史真实特征的接口成功称为准确率；不把模拟完整排序指标当Recall证据。旧袖长真实32条仅为继承历史结果。

原模型逐字节哈希检查覆盖CLIP、IVS/VTE原映射器和六头；新增模块每query终于恢复。每步保存分项损失梯度及新增参数梯度，记录0梯度及hinge饱和，不声称所有项始终有效。多步优化成本为每方法每查询3次小模块反传，不需要重复反传CLIP。

首次冷解压的20项测试通过，但冻结协议preflight发现误用仅shirt标注目录、缺dress/toptee；保留delivery_initial_failure.json。已加入构建前协议校验，改用此前已有三类官方元数据后重新验收。
