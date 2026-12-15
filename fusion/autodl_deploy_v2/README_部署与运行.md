# AutoDL 无卡准备与可恢复推理

本目录基于用户提供的 `staged_team_bundle.zip` 开发。`original/` 保留原始源码与 ASML、AST 权重，未改动算法或重新训练。当前只执行无卡准备，不能由脚本自动切换 GPU、充值、购买资源或自动关机。

## 存储与来源

- `/root/autodl-fs` 必须真实挂载为 AutoDL 文件存储；当前实测软链接指向 `/autodl-fs/data`，文件系统 `fuse.autofs`，来源 `AutoFS:fswestbfourth1337761`。
- 模型、数据与可重算缓存位于 `/root/autodl-tmp/{models,datasets,cache}`；代码、结果、断点、日志与清单位于 `/root/autodl-fs/cir_project/{code,results,checkpoints,logs,manifests}`。
- 程序通过 `ismount` 与 `findmnt` 核验真实挂载，未挂载时停止，绝不创建普通目录冒充持久化存储。初始化步骤参考 [AutoDL 文件存储文档](https://api.autodl.com/docs/fs/)：控制台→文件存储→初始化西北B区，账号设置中确认挂载启用；必要时手动关机后以无卡模式开机。
- 原始 ZIP SHA256：`d1cc022e0bb417fc99a49ba757841cead8d29b10809186409924500f1caa8337`。
- 原始 `run_staged.py` SHA256：`44e2b8773e254a4196f96af7add8f1ea7632b6d04b531271c42857fb12ce13b6`。
- WISER 归档固定 SHA256：`06b4542d89b5e3b040017cd75e822236e094a110bde6a05ab06986e79d1ab1a8`。HF 直连失败时使用同一仓库的传输镜像，仍强制原校验值。
- FashionIQ 验证查询从原脚本固定的团队 commit `c17af8ab538b634efe5a9c7f48cad6b0c645f6f6` 获取，逐文件验证原 Git blob，并记录 SHA256。Dress/Shirt/Toptee 分别为 2017/2038/1961 条，索引从0开始，不排序或交换两条 captions。
- 推理输入清单 `queries.json` 只有类别、原始索引、参考图 ID、两条修改描述，不含目标图。下载的原始元数据保留用于核验，但不传给推理模型。
- 模型来源、真实 Git commit、每个文件的实际 revision、SHA256 和文件大小写入 `manifests/model.json`。ModelScope commit 与 HF commit 属于不同仓库，不能互相冒称；两者是否逐字节一致须另行证实。

## 重新连接、查看后台与下载进度

```bash
ssh ACCOUNT@HOST
cd /root/autodl-fs/cir_project/code
python check_status.py
screen -ls
tail -n 40 /root/autodl-fs/cir_project/logs/deploy_*.log
# 持续查看最新日志
tail -f "$(ls -t /root/autodl-fs/cir_project/logs/deploy_*.log | head -n 1)"
```

查看会话可用 `screen -r cir_prepare`；按 `Ctrl+A` 再按 `D` 退出查看、保持后台运行。不要在控制台关机、释放实例或切换 GPU。`screen` 能跨 SSH 断线继续运行，但不会跨实例重启自动恢复；重启后需要运行下述断点恢复命令。

## 准备任务失败后的恢复

确认没有同名运行会话后再执行，禁止同时启动多个下载写入同一目录：

```bash
cd /root/autodl-fs/cir_project/code
screen -ls
screen -dmS cir_prepare bash /root/autodl-fs/cir_project/code/deploy_background.sh
python check_status.py
```

`curl -C -` 对 `.part` 续传，失败自动重试；校验失败副本会保留。已完成文件通过 SHA256 后复用。`deployment_status.json` 和 `deployment_events.jsonl` 记录当前阶段和失败原因。完成标志为 `prepare_verified.json` 及阶段“无卡准备完成”。没有完整模型和数据清单时不得开始正式推理。

若需要手动停止准备任务，可向 screen 前台任务发送中断：

```bash
screen -S cir_prepare -p 0 -X stuff $'\003'
```

随后检查会话、状态与进程；下载断点仍在数据盘。准备阶段不加载完整模型，只验证模型类及依赖可导入，保留镜像 PyTorch、CUDA 和驱动。

## 未来有卡阶段的性能与一致性实测

以下命令当前没有执行。用户自行在控制台切换 GPU 后，先实测 batch size=1、2、4、8；每种配置独立目录，固定相同32条 Dress 查询，不把合成测试当作性能证据。

```bash
cd /root/autodl-fs/cir_project/code
screen -dmS cir_bench bash -c 'bash benchmark_batches.sh bench_20261214 > /root/autodl-fs/cir_project/logs/bench_20261214.log 2>&1'
tail -f /root/autodl-fs/cir_project/logs/bench_20261214.log
```

结果保存在 `results/bench_20261214_comparison.json`，逐条比较原始输出、解析 JSON、最终 description，记录首批耗时、预热后吞吐与峰值显存。如果出现 OOM，不自动降低批大小或混用输出；根据实际结果决定正式统一配置。32条一致只证明该样本，不能证明全部6016条完全相同。正式实验默认批大小1，测试数据与正式实验分开。

## 正式推理、监控与停止

以下命令仅供后续 GPU 阶段使用。脚本在无 GPU 时会在模型加载前退出。

```bash
cd /root/autodl-fs/cir_project/code
# 三类别全量，同一配置；也可指定 --category toptee 等单类别
bash start_inference.sh --category all --batch-size 1 --run-id formal_b1
# 原始查询区间：0起始，左闭右开，不改变编号
# bash start_inference.sh --category dress --start 200 --end 400 --batch-size 1 --run-id formal_b1
python check_status.py
cat /root/autodl-fs/cir_project/checkpoints/formal_b1/progress.json
tail -f "$(ls -t /root/autodl-fs/cir_project/logs/inference_*.log | head -n 1)"
```

优雅停止（保存当前批次的每条记录后退出，不删除结果）：

```bash
touch /root/autodl-fs/cir_project/checkpoints/formal_b1/STOP
```

等待 `progress.json` 显示“已优雅停止”。若需要信号方式，可核实 `pid.json` 中 PID 确为本次 `infer_vlm.py` 后发送 `kill -TERM <PID>`；不要使用 `kill -9`。重启后先把停止标记改名存档，再使用相同 run-id、批大小、模型与环境运行相同命令：

```bash
cd /root/autodl-fs/cir_project/checkpoints/formal_b1
test ! -f STOP || mv -- STOP "STOP.saved.$(date -u +%Y%m%dT%H%M%SZ)"
cd /root/autodl-fs/cir_project/code
bash start_inference.sh --category all --batch-size 1 --run-id formal_b1
```

每条记录先写入同目录临时文件，执行文件 `fsync`、原子 `rename`、目录 `fsync` 后才算完成。每200条生成独立ZIP；停止或正常完成时额外备份尾段。启动时校验所有已完成记录的哈希、查询身份与原始解析规则，发现错误会停止；临时文件不视为已完成。恢复时补齐恰在200条边界中断而缺失的备份。模型、运行环境、脚本或批大小变化会拒绝复用同一目录。

原 JSON 解析失败时严格保留原 `describe(None, category)` 的回退文本并标记 `parsed=false`，不会擅自修改算法或偷偷重新采样。这些记录已完成模型生成，但不是JSON解析成功，应在报告中单独统计。

## 损坏记录与独立备份恢复

先停止推理，确认同一目录没有写入进程：

```bash
cd /root/autodl-fs/cir_project/code
python result_admin.py verify --run /root/autodl-fs/cir_project/checkpoints/formal_b1
# 保留损坏原件到quarantine，重新推理只补算缺失记录
python result_admin.py quarantine --run /root/autodl-fs/cir_project/checkpoints/formal_b1
# 备份身份必须与run.json完全相同；不覆盖冲突记录
python result_admin.py restore --run /root/autodl-fs/cir_project/checkpoints/formal_b1 --backup /root/autodl-fs/cir_project/checkpoints/formal_b1/backups/backup_00200.zip
```

恢复到新位置时，先从已校验ZIP的 `manifest.json` 取出 `run` 原样保存为新目录的 `run.json`，再调用 restore。不要手工伪造或修改 revision、torch/transformers 版本、提示词哈希或记录校验值。

## 导出到 Kaggle

先导出完整分段。原脚本分段按每类 `[0:200]`、`[200:400]` 等划分，末段使用该类真实查询上界；`--allow-partial` 只能用于备份，Kaggle 融合仍要求完整原始分段。

```bash
cd /root/autodl-fs/cir_project/code
python export_results.py --run /root/autodl-fs/cir_project/checkpoints/formal_b1 --category dress --start 0 --end 200 --output /root/autodl-fs/cir_project/results/descriptions_dress_0000_0200.zip
```

将描述ZIP、部署代码包、原有 `visual_dress.zip` 和原始 `epoch_30.pt` 作为私有 Kaggle Dataset 输入。此处不自动上传任何外部服务。Kaggle 解压部署包后运行示例：

```python
import os, subprocess, sys
os.environ['STAGED_WORK'] = '/kaggle/working/autodl_fusion'
os.environ['TEAM_CHECKPOINT'] = '/kaggle/input/你的权重目录/epoch_30.pt'
code = '/kaggle/working/autodl_vlm_deploy'
subprocess.run([
    sys.executable, code + '/kaggle_import_and_fuse.py',
    '--descriptions', '/kaggle/input/你的描述目录/descriptions_dress_0000_0200.zip',
    '--category', 'dress', '--block', '0',
], check=True, env=os.environ.copy())
# 导入各完整分段后，可用原始summary汇总
subprocess.run([sys.executable, code + '/original/run_staged.py', 'summary'], check=True, env=os.environ.copy())
```

Kaggle 所需 CLIP 依赖仍按原 `KAGGLE_staged_cell.txt` 准备；AutoDL 的最小依赖集不承担 CLIP 融合。新增导入工具使用原始视觉包校验、CLIP tokenizer与编码、`V-.15*E+.15*S_vlm`、`evaluate` 和 ASML/AST，不重复 VLM 推理。生成配置保留 AutoDL 的真实版本，Kaggle 编码环境另行记录在 `autodl_provenance.json`。

如果已有 Kaggle VLM 分段的真实环境、模型版本或批大小不同，原有 `known_generation` 检查会报错；不能改版本字符串强行混合。即使只是另设 `STAGED_WORK`，原脚本仍会扫描 `/kaggle/input`，所以输入中也不能同时挂载不兼容的旧 `vlm_*.zip`。视觉包可复用。不同仓库、硬件或环境的对照只有经过明确验证和独立披露后才能讨论，不能声称全量严格同条件。

## 已执行验证与剩余限制

`test_recovery.py` 使用明确标记的合成字符串，覆盖断电前提交失败、重启去重、记录篡改、错误配置、caption顺序、目标字段拒绝、200条备份恢复和重复导出冲突。云端另需执行同一测试及真实文件存储写入校验。它们验证数据安全与接口，不代表真实VLM输出、速度、检索指标或GPU端到端验证。

无卡阶段不能完成GPU模型加载、32条批大小对照、真实VLM推理和Kaggle GPU融合端到端测试。准备脚本完成后停在无卡阶段，不自动启动上述实验。原始仓库自带README已保留；所有新增说明均为中文。SSH密码只用于交互登录，不写入代码、日志或仓库。
