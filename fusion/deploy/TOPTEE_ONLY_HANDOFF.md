# AutoDL 算力分工更新（2026-12-14）

AutoDL 仅执行 Toptee 1961 条，采用已获确认的 batch=16 独立实验组。Kaggle 已完成 Dress 2017 条及 Shirt 前600条，正在执行 Shirt [600,800)。云端不自动进入 Shirt，不重复计算已通过完整性校验的记录。

## 云端任务

项目根目录：`/root/autodl-fs/cir_project/instances/rtx6000d`，已确认属于真实 AutoFS 挂载。

- `screen -r cir_toptee16`：Toptee 推理、逐条原子持久化、每200条备份、完成校验与完整导出。
- `screen -r cir_toptee_audit`：等待完整导出，检查全部1961条及所有200条备份，归档已完成的CPU分析；不加载GPU模型，不启动其他类别。
- 完整描述包：`results/descriptions_toptee_b16.zip`，完成后产生。
- 完成交接清单：`results/toptee_handoff_verified.json`，校验成功后产生。
- CPU分析归档：`results/cpu_stage23_independent.zip`，完成交接时产生。

CPU首轮分析已完成：统一融合权重下普通CLIP/随机子空间/ASML敏感性、修复与破坏查询交集、memberb十二头A/B全图库预测及分布审计。主分析位于 `results/cpu_stage23_i2w`，使用原始Context-I2W分数作为共同基线。`results/cpu_stage23` 为另存的e1a基线探索组，两组不混合。

缓存含G/Q/M/e1a/visual，没有独立Crop及Attr分数，不能从混合visual唯一恢复，尚未完成Crop/Attr拆分消融。不得将该缺口视为已完成。分类头数值接口兼容已验证，但训练编码器来源的语义一致性仍需补充证据。

生成阶段保留真实torch 2.8.0+cu128、transformers 4.51.3、ModelScope实际revision等信息；不改为Kaggle版本，不纳入Kaggle原有严格汇总。Kaggle与AutoDL的前32条对照有2条差异，不能声称200条完全一致。

## 重新连接与检查

```bash
ssh ACCOUNT@HOST
R=/root/autodl-fs/cir_project/instances/rtx6000d
screen -ls
tail -n 8 "$R/logs/toptee_only_b16.log"
tail -n 8 "$R/logs/toptee_handoff.log"
cat "$R/results/toptee_handoff_verified.json"
pgrep -af 'infer_vlm|toptee_only|toptee_handoff'
```

停止推理时创建 `checkpoints/stage1_6000_toptee_b16/STOP`，等待当前批次逐条落盘后退出。恢复前移走STOP，并执行原有 `toptee_only_b16.sh`，保持同一环境、run-id和batch=16；不要重复启动已有推理进程。

本地官方Context-I2W权重下载仍在进行。通过严格大小与SHA256校验并传至云端之前，不运行描述向量编码和完整融合，不把描述生成完成报告为全部融合完成。
