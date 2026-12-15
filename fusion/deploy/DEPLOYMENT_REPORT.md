# AutoDL 无卡部署检查报告

更新时间（UTC）：2026-12-14T01:08:09Z；北京时间为UTC加8小时。
当前阶段：**无卡准备完成**。正式GPU推理未执行，未开启GPU、充值或购买资源。

## 1. 服务器环境

操作系统：Ubuntu 22.04.4 LTS；Python 3.12.3；pip 24.0；Conda base环境。
PyTorch 2.5.1+cu124、torchvision 0.20.1+cu124、CUDA 12.4保留镜像原样。
cgroup实测CPU限额50000/100000，即0.5核；内存上限2147483648字节，即2GiB。free/lscpu显示宿主机资源，不能当作当前实例限额。
当前无卡，torch.cuda.is_available()为False；nvidia-smi在无卡模式下权限受限，未安装或改动驱动。
Git、wget、curl、screen可用；已补充p7zip-full。tmux未安装，采用已有screen。详细命令输出保存于manifests/environment_latest.json。

## 2. 持久化挂载

/root/autodl-fs真实解析为/autodl-fs/data；findmnt确认来源AutoFS:fswestbfourth1337761、类型fuse.autofs，独立文件存储已挂载。/root/autodl-tmp是/dev/md0上的xfs数据盘，不是系统盘普通目录。
真实文件存储原子写入、重开读取、备份测试：通过。

## 3. 数据与模型

数据状态：已下载、解压并校验；查询数：{'dress': 2017, 'shirt': 2038, 'toptee': 1961}；不同参考图：4315。
WISER归档SHA256：`06b4542d89b5e3b040017cd75e822236e094a110bde6a05ab06986e79d1ab1a8`。原始期望值见original/run_staged.py，必须逐字节相同。
查询来源固定为原团队commit，逐文件验证Git blob与SHA256；参考图ID、原始编号、两条caption的原始顺序不变。推理输入不含target字段。
模型：Qwen/Qwen2.5-VL-3B-Instruct；完整下载状态：True。已传输约7.521GB / 清单7.521GB（此数字仅表示磁盘字节，未完成的.part不代表已校验）。
模型完整校验后实际revision：`1b5a7674d40a0ac9acef541a46fed12d710bd36b`；来源：modelscope。
ModelScope仓库Git commit与逐文件Revision分别存档，不冒充HF版本。全部实际文件SHA256和大小见manifests/model.json；下载计划/中间内容指纹不能当成正式模型revision。
模型分文件已完成进度：12/12。
网络实测：HF直连超时；ModelScope官方API、GitHub与raw下载可用。WISER通过同仓库传输镜像下载并强制原始SHA256；模型通过ModelScope官方源固定逐文件版本下载。

## 4. 依赖

| 包 | 实际版本 |
|---|---|
| torch | 2.5.1+cu124 |
| torchvision | 0.20.1+cu124 |
| torchaudio | 未安装（非必须） |
| transformers | 4.51.3 |
| huggingface-hub | 0.30.2 |
| modelscope | 未安装（非必须） |
| Pillow | 11.0.0 |
| safetensors | 0.8.0 |
| tokenizers | 0.21.4 |
| accelerate | 1.6.0 |
| requests | 2.31.0 |

pip check已通过，原镜像GPU库受约束保护；完整pip freeze及安装前后记录位于manifests。ModelScope SDK不是必需项，下载工具直接使用官方API和curl，未为此引入额外重型依赖。

## 5. 脚本与日志

所有云端代码：`/root/autodl-fs/cir_project/code/`。
- deploy_background.sh / cloud_prepare.py：无卡环境、依赖、断点下载、SHA256、处理器兼容性及最终状态。
- infer_vlm.py / vlm_common.py：独立VLM、原提示词与解析函数、按条原子保存和200条独立备份。
- export_results.py / result_admin.py：导出校验、保留损坏原件及备份恢复。
- kaggle_import_and_fuse.py：已有描述的CLIP编码及原融合公式，保留真实AutoDL生成环境与独立Kaggle编码环境。
- start_inference.sh / benchmark_batches.sh / compare_batches.py：后续GPU阶段的启动、实测与一致性比较。
- check_status.py / validate_deployment.py / test_recovery.py：检查进度、实际Linux/文件存储验证与数据安全测试。
后台会话cir_prepare，主日志logs/deploy_*.log；当前阶段manifests/deployment_status.json，事件logs/deployment_events.jsonl。
代码验证结果：通过；GPU模型加载、真实推理与Kaggle端到端验证未执行。

## 6. 当前磁盘

```text
Filesystem                  Type         Size  Used Avail Use% Mounted on
overlay                     overlay       30G  355M   30G   2% /
/dev/md0                    xfs           50G   10G   41G  20% /root/autodl-tmp
AutoFS:fswestbfourth1337761 fuse.autofs  200G  4.3M  200G   1% /autodl-fs/data
```

## 7. 正式GPU条件与待办

无卡模型/数据最终准备校验：已完成。
正式GPU推理条件仍需用户手动切换GPU后，执行batch size=1、2、4、8实测；未测量吞吐或宣称输出完全一致。正式实验使用统一配置和独立run-id。
若已有Kaggle VLM分段与AutoDL模型源、真实revision、torch/transformers或批大小不同，导入工具会报错，不能改版本号绕过。原脚本扫描/kaggle/input，因此不兼容的旧VLM包也不能同时挂载。

## 8. 定时关机与断线验证

控制台检查记录：{"timezone": "Asia/Shanghai", "checked_local": "2026-12-14 08:16", "instance": "cs5mruhs40-66e5b0cd", "mode": "no_gpu", "scheduled_shutdown_set": false, "shutdown_time_field": "", "ui_action": "read_settings_then_cancel", "ssh_disconnect_reconnect_verified": true, "screen_pid": 1226}。
容器没有systemd作为PID1，crontab/atq工具不存在；已检查/etc/cron.d与/run/systemd/shutdown/scheduled及相关进程，未发现定时关机记录。平台控制台另行检查，结果见上。
已实际断开初始SSH并重新连接：原screen PID1226仍由PID1托管，准备shell PID1228持续运行；断线期间完成依赖与数据准备并进入模型下载。
screen跨SSH断线运行，实例重启后需要手动恢复；没有自动开启GPU、自动关机或充值配置。

## 9. 常用命令

```bash
ssh ACCOUNT@HOST
cd /root/autodl-fs/cir_project/code
python check_status.py
screen -ls
tail -n 40 /root/autodl-fs/cir_project/logs/deploy_*.log
# 准备失败或实例重启后，仅在确认无同名活动会话时执行：
screen -dmS cir_prepare bash /root/autodl-fs/cir_project/code/deploy_background.sh
# 以下仅供用户后续手动切换GPU后执行，当前未运行：
bash start_inference.sh --category all --batch-size 1 --run-id formal_b1
touch /root/autodl-fs/cir_project/checkpoints/formal_b1/STOP
```

性能测试、区间运行、停止标记归档、恢复、导出与Kaggle接入的完整命令见code/README_部署与运行.md。
当前没有任何真实VLM推理结果。results/deployment_selftest_*仅为明确标记的合成I/O验证，不计入实验。
