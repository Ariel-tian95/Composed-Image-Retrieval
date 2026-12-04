# 实际验证与未验证事项

验证日期：2026-12-04（Asia/Shanghai）。没有运行完整 GPU/FashionIQ 实验，没有生成或填入新的检索成绩。

## 新增模块单元与集成测试

`python experiments/attribute_transition/test_transition.py`：**26 项通过**，最新输出保存于 `evidence/unit_tests.txt`。

覆盖约束操作、中英文原生值、冲突/相对/七分袖弃权、不隐式 Keep、多标签缺证不当作不存在、单选互斥惩罚、参考保留、参考相对增益、缺证候选反馈质量保持、参数恢复与重复查询一致、异常/NaN 回退、梯度与查询实际变化、A–G 完整排序、B/C Top100 边界、全图库精确名次与固定评价分母、协议篡改拒绝。合成张量测试不能说明真实检索或属性识别准确率。

## 历史回归检查

在原 `D:/Projects/CourseProjects/Context-I2W/context-i2w-sleeve` 执行：

```powershell
python -m unittest discover -s experiments/pilot_study/scripts -p 'test_*.py'
```

**30 项通过**。首次在新 worktree 执行时，3 项旧交付测试因硬编码兄弟目录、找不到历史资源包/标注而报错；其余 27 项通过。没有为适配这类路径而修改历史代码，改到实际旧资源所在的原 worktree 后全部通过。原 Notebook、历史结果和成员 B 文件内容未改写。

## 真实权重计算链路

使用原 `.venv-pilot`（Python 3.11、Torch 2.12.0+cpu、torchvision 0.27.0+cpu）执行：

```powershell
& 'D:/Projects/CourseProjects/Context-I2W/context-i2w/.venv-pilot/Scripts/python.exe' experiments/attribute_transition/check_checkpoint.py --checkpoint 'D:/Projects/CourseProjects/Context-I2W/context-i2w/checkpoints/epoch_30.pt' --output experiments/attribute_transition/evidence/checkpoint_smoke.json
```

**通过**。实际加载 SHA256 已核验的 2.5GB 检查点和六个真实分类头，输入为明确标记的合成随机像素/PNG 与合成候选特征。核验实际 `W_R.weight_g/weight_v` 梯度、伪词和冻结文本编码器反传、有效权重与查询变化、独立重复一致、恢复及所有其余参数冻结。另验证实际全局图像特征、六头分数与参考 token 缓存的写入/复用数值一致。

最新执行：IVS 梯度范数约 0.84014，相对参数变化 0.0014614，有效权重变化 0.0342893，查询 L2 变化 0.0409312，候选分数向量变化 0.0178656；一次固定无标签步幅回溯后满足边界。完整精度、设备和来源在 `evidence/checkpoint_smoke.json`。这些值只证明合成输入下的计算链路，**不是模型准确率或检索提升**。

开发中发现原始步长在此合成输入上超过查询漂移上限，最终采用明确记录且不读标签的固定回溯规则。还通过实际缓存路径发现 tokenizer 返回 int32，已在新缓存入口统一成 int64。没有依据目标数据正确名次调整参数。

## Notebook 与资源包检查

`build_delivery.py` 生成同版本 Notebook/ZIP；`validate_delivery.py` 校验 nbformat schema、5 个代码单元可编译、每个清单文件哈希、无额外归档文件和安全路径，并在临时目录冷解压后运行全部三类别冻结方案 preflight。最终结果在 `evidence/delivery_validation.json`，交付目录的 `delivery_receipt.json` 记录 Notebook / ZIP / 清单哈希。

上述检查**不等同于 Kaggle Run All**。本地未执行完整 Notebook，也未做 Notebook 可视界面渲染验收。必须在 Kaggle 挂载原图、已有权重和资源包并选择 GPU，执行 `attribute_transition_kaggle.ipynb` Run All 才能确认最终端到端运行状态。

## 资源核验

- 原基线工作区只有 shirt 小型标注，未找到本地 FashionIQ 原始图片目录。
- dress/toptee 缺失的小型标注来自官方固定提交；未重新下载图片、检查点、分类头。六头复制自本地现有交付并逐个核验 SHA256。
- 新方案包含每类别 64 条、多类别 smoke 各 2 条、原 regression32 和 independent64；协议指纹见 `protocol_frozen.json`。解析失败/不支持/冲突保留。
- 原裸图库张量有历史文件，但没有本轮要求的完整来源/图像内容元数据；代码不默许直接复用它。不通过的缓存应留拒用记录。
- 外部来源版本与实际读取路径见 `SOURCES.md` / `evidence/external_sources.json`。

## 尚未验证

1. FashionIQ 原始图片上的少量真实查询功能检查，以及 A–G 完整 GPU 实验和消融。
2. Kaggle 环境特定版本兼容性、显存峰值、实际反馈覆盖率、跳过/回退比例、GPU 耗时与真实召回变化。
3. 成员 B 历史训练特征编码器与当前检查点的完全等价性，六属性头在 FashionIQ 的人工标注识别准确率及分数校准。
4. 规则解析的真实语义准确率、状态转移评价的人工一致性和核心方法的研究贡献；人工案例模板在真实推理后导出。
5. 任何真实性能改善、统计显著性或“创新性成立”的结论。

以上事项应根据真实结果更新，不能从合成测试或代码可运行性推断。
