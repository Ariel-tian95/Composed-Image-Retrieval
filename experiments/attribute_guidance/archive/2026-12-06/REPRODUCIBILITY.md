# 复现、版本与证据范围

## 分支核验（2026-12-06）

远端仓库：https://github.com/Ariel-tian95/Composed-Image-Retrieval

|分支|已核验SHA|状态|
|---|---|---|
|research/context-i2w-reproduction|80796c15e63379a8de0dd892f585c9786f9d879f|基线|
|research/pilot-study|fefb7171764333ec8d977fce4aa94aaca916c226|历史实验|
|research/sleeve-pilot-20261203|b7d2bb12d45b02be9397509c6bce1548c31c40ff|历史32条与suite实现|
|research/attribute-transition-ivs|5b9393e8f84fc1651f3c824ae4cc5ac60bd4bad4|IVS代码与合成测试|
|research/attribute-guidance-module|05da83da1b2ed37dd28f4c6912d5b38e157dfa0a|AMGM v2已提交，未含自动实验及Kaggle结果|
|memberb|55509218fa665979e2fe6e378e1b44c1325f884c|12头训练报告与接口|
|memberA|8a27345bb85068f95a4e02e1bbe69133ae9f3115|当前树未找到E6报告中的脚本|

核对原始Kaggle资源清单及核心源码：远端7个核心源码经CRLF转LF后的Git blob hash与实际Kaggle字节一致；原始Kaggle文件是CRLF，不能直接把Windows文件哈希与Git LF文件哈希判作算法差异。`code/base_snapshot/`保存原始精确字节及manifest；`code/overlays/`保存四套实际隔离改动。根分支实现不覆盖，归档 `.gitattributes` 禁止换行转换以保存字节。

## Kaggle 实际步骤

1. 使用原仓库 `experiments/attribute_guidance/attribute_guidance_kaggle.ipynb` 和已生成 `amgm_upload_v2/amgm_resources.zip`（原资源清单SHA256 `15a39ad65f6d62b99077ca1e5e8ff628cdfc0eb5dc14464b22fac1dccad8930e`）。挂载私有 `AMGM Resources V2`、`epoch_30`、`notebookb032da4a6d`。GPU T4 x2，Internet on。资源包自动解压，因此首格改为复制已解压目录，必要时恢复CLIP BPE词表，原哈希检查全部保留。`code/kaggle_setup_cell.py`按对话实际修改重建，不是从线上编辑器导出的逐字节Notebook。未取得完整在线Notebook文件；若能手动从Kaggle导出，应另存历史实际Notebook到`code/kaggle_live_export.ipynb`，不得覆盖原模板或假装本文件已经导出。
2. 原第二格设`PHASES=['smoke_shirt']`，保留权重/图像检查；执行原第三格单测与合成实验、第四格真实检索、第五格导出。结果 `amgm-analysis.zip` 与 `amgm-features.zip`。
3. 追加第六格，将 `code/amgm_auto_experiments.py` 完整复制，使用已有repo,data,images,checkpoint,cache变量执行。脚本默认跨类别，实际缺图自动记录跳过；所有开发配置和独立验证完成。原固定源校验、冻结协议和资源哈希不能绕过。脚本需要确切v2资源字节；若重新打包生成新的manifest或换行格式，不应替换历史SHA来伪造复现；先核验实际源码内容、重新建立有记录的新实验版本。
4. 脚本将配置、日志、逐查询结果和计划写入 `/kaggle/working/amgm-auto-suite-v1`；同一配置与源码/资源签名下可断点续跑；开发选参锁定不可在看独立结果后改选。输出通过Kaggle右侧Output刷新后下载（FileLink曾404）。

## 归档保留策略

本包包含全部355个自动汇总文件、首轮冒烟文件、两套独立验证全部逐查询原始rank/attention/JSON证据、可读自动脚本、原始AMGM源码字节快照、实际overlay源码及校验收据。17套开发的每条目标名次、代理诊断汇总、配置与各阶段统计均已归档；不将全部开发完整图库排序数组和重复资源副本推入普通Git历史。原 `amgm-auto-full.zip` (约134MB) 原样保留在本地/私有外部存储，可用 `verification.json` 原始SHA256核验；它含全部开发原始数组、注意力、逐步诊断和四套重复资源代码/头权重。若团队需要远端长期保存原始大包，另行在有权限的私有发布/存储中上传，记录下载位置和SHA256；不要把>100MB单文件强行提交Git。保留 `amgm-features.zip` 作缓存（仅当数据、检查点、预处理和源码指纹一致才复用）。本包未分发原图、模型权重、属性头权重或原特征缓存，原图及权重需按旧README合法取得。成员报告只作组内引用，不能擅自把数据版权许可扩大。

归档的验证：重新计算95行汇总指标（17×5+2×5）和核心Git blob/hash核验、语法解析、ZIP完整性。没有GPU重跑，没有验证全部外部代码许可证，没有独立重跑E6或成员分类头训练。本包尚未上传，须由用户/DeepSeek按归档提示词提交。