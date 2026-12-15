# Dress 跨平台一致性与 Toptee 推理准备

本文件中的GPU命令仅供后续用户手动开启GPU后使用，本轮未执行真实VLM推理。原模型为 `Qwen/Qwen2.5-VL-3B-Instruct`，提示词与JSON解析直接从原始 `run_staged.py` 提取并校验源码SHA256；FP16、SDPA、贪心生成、`max_new_tokens=192`、`use_cache=True`、像素限制 `4*28*28` 到 `512*28*28` 均保持原设置，caption原序拼接为 ` and `。

## 实际已完成与未知项

AutoDL完整模型包含12个文件，共7,520,892,510字节。ModelScope真实Git revision为 `1b5a7674d40a0ac9acef541a46fed12d710bd36b`，下载文件已逐项对照固定commit的官方文件SHA256，未将它冒充HF commit。实际模型manifest、处理器兼容性与最终准备标志在 `/root/autodl-fs/cir_project/manifests/`。

指定的本地 `E:\12wdata\CIR_Experiment_Archive` 中找到三类别视觉结果，尚未找到 `vlm_dress_0000_0200.zip`。因此可以核对真实查询输入并准备测试，但不能声称已经比较Kaggle与AutoDL的真实输出，也不能声明Kaggle的实际Qwen revision和权重已相同。

注意不同Transformers版本可能选择不同的图像处理器默认实现。原脚本没有指定 `use_fast`，本次也不擅自改变它。AutoDL运行会额外记录实际处理器类、配置哈希及真实依赖版本；跨平台工具会保留所有差异，不能通过改版本字段消除差异。

## 固定相同查询

云端 `manifests/dress_first_segment_plan.json` 记录从原始Kaggle Dress视觉meta与云端元数据逐条核对的查询。跨平台段为 **Dress [0,200)**，批大小测试子集为 **Dress [0,32)**，全部索引从0开始；两条caption保持原顺序，模型只接收参考图和修改文本。测试清单不包含target。

有卡后生成完整对照段，默认单条推理：

```bash
cd /root/autodl-fs/cir_project/code
bash start_dress_comparison.sh dress_cross_b1
```

此命令通过screen在后台运行。若停止后重启，继续使用相同run-id与参数，完整性校验通过的记录会跳过。停止命令：

```bash
touch /root/autodl-fs/cir_project/checkpoints/dress_cross_b1/STOP
```

停止标记改名存档后才能继续，详细步骤见 `README_部署与运行.md`。

## 批大小1、2、4、8的真实对照

```bash
cd /root/autodl-fs/cir_project/code
screen -dmS cir_bench bash -c 'bash benchmark_batches.sh bench_dress_20261214 > /root/autodl-fs/cir_project/logs/bench_dress_20261214.log 2>&1'
```

四种批大小分别写入 `checkpoints/bench_dress_20261214_b1`、`_b2`、`_b4`、`_b8`，不混入正式推理。若某一配置OOM，保留错误并继续测试其余配置，不自动缩减批大小。比较文件为 `results/bench_dress_20261214_comparison.json`，分别记录原始文本、JSON和description一致条数、首批耗时、首批后吞吐、总吞吐和峰值显存。

请为全新的性能测量选择新的前缀。恢复运行只计本次新生成记录的时间，不能把恢复后的局部吞吐当作完整32条从头运行结果。未完成32条的运行会单独列为失败，不参与输出一致性结论。

## 模型文件哈希

无卡模式可安全运行以下流式校验，不加载权重到模型内存：

```bash
cd /root/autodl-fs/cir_project/code
screen -dmS cir_hashes bash -c 'python model_hashes.py scan --manifest /root/autodl-fs/cir_project/manifests/model.json --output /root/autodl-fs/cir_project/manifests/model_hashes.json --sha256sums /root/autodl-fs/cir_project/manifests/model_SHA256SUMS.txt > /root/autodl-fs/cir_project/logs/model_hashes.log 2>&1'
```

生成的JSON绑定真实 `model.json` 的SHA256，记录每个文件的字节数和SHA256，同时提供完整文件集合及推理文件集合的指纹。`configuration.json` 是ModelScope框架元信息，原Transformers推理没有读取它；工具会明确列出这一排除项，而不会把有差异的完整文件集合称为完全一致。

## Kaggle第一段输出的证据采集

第一段完成后，应保留原始 `vlm_dress_0000_0200.zip`。在该Kaggle会话中运行下面工具，指定原推理实际使用的模型snapshot目录与参考图目录；它只读取文件，不重复推理：

```python
import subprocess, sys
code = '/kaggle/working/autodl_vlm_deploy'
subprocess.run([
    sys.executable, code + '/kaggle_capture_evidence.py',
    '--segment', '/kaggle/working/staged_exports/vlm_dress_0000_0200.zip',
    '--model-dir', '/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/实际commit',
    '--images-root', '/kaggle/working/实际参考图目录',
    '--output', '/kaggle/working/kaggle_dress_first_evidence.json',
], check=True)
```

路径仅为占位示例，必须取原推理使用的真实snapshot，不能手工将某个目录重命名为所需revision。原分段的 `generation` 字段原样保留。证据采集时的环境另列为 `capture_environment`，不能冒充已经发生的历史生成环境。

工具核验原ZIP中description、ranks及CLIP特征文件的SHA256，记录实际参考图与模型文件哈希，并将证据绑定原ZIP的SHA256。如果旧会话已结束且实际模型或图片无法取回，只能比较已有输出与声明参数，模型/图片字节一致性必须标记为未知。

## 比较两平台真实输出

把Kaggle原分段和证据JSON复制至AutoDL持久化目录后运行：

```bash
cd /root/autodl-fs/cir_project/code
python compare_platforms.py \
  --kaggle-segment /root/autodl-fs/cir_project/results/vlm_dress_0000_0200.zip \
  --kaggle-evidence /root/autodl-fs/cir_project/results/kaggle_dress_first_evidence.json \
  --autodl-run /root/autodl-fs/cir_project/checkpoints/dress_cross_b1 \
  --autodl-model-hashes /root/autodl-fs/cir_project/manifests/model_hashes.json \
  --start 0 --end 200 \
  --output /root/autodl-fs/cir_project/results/dress_cross_platform_comparison.json
```

也支持 `--autodl-export` 读取已校验的AutoDL描述ZIP，此时用 `--autodl-images` 显式提供与run身份绑定的图片清单。若仅先比较32条，可使用 `--start 0 --end 32` 并指定batch size=1的真实32条运行目录。

报告逐条检查原编号、参考图ID和caption顺序，再分别统计raw、JSON和description，保留所有不一致内容。模型、参考图、生成参数、真实版本签名分别报告；缺少模型或图片证据时不能标为已验证。输出相同只证明该测试区间，本工具不会修改版本信息、写入融合缓存或放宽原 `known_generation` 检查。

## Toptee全量与导出

有卡后默认batch size=1，全量原始编号 `[0,1961)`：

```bash
cd /root/autodl-fs/cir_project/code
bash start_toptee.sh toptee_b1
python check_status.py
```

每条结果执行文件fsync、原子重命名与目录fsync，累计每200条独立备份，完成或优雅停止时备份尾段；模型、提示词、生成参数或环境变化会拒绝复用同一目录。停止与恢复：

```bash
touch /root/autodl-fs/cir_project/checkpoints/toptee_b1/STOP
# 确认progress.json显示已停止后，恢复时保留停止标记副本
mv /root/autodl-fs/cir_project/checkpoints/toptee_b1/STOP /root/autodl-fs/cir_project/checkpoints/toptee_b1/STOP.saved
cd /root/autodl-fs/cir_project/code
bash start_toptee.sh toptee_b1
```

以上命令没有自动切换GPU、充值或关机逻辑。若 `STOP.saved` 已存在，改用新的时间戳名称，避免覆盖旧标记。正式结果导出仍使用 `export_results.py`，Kaggle融合仍保留原始版本一致性限制。
