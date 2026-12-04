# 袖长最小实验交付记录（2026-12-03）

> 2026-12-04 更新：已收到包含真实 2/32 条输出的 Kaggle Notebook，完成缓存修复同步及成员 B 可选接口接入。最新结果、测试、运行方法与缺件边界见 [KAGGLE_SYNC_AND_MEMBERB.md](KAGGLE_SYNC_AND_MEMBERB.md)。下文保留为 12 月 3 日交付时的历史状态。

## 实际完成与证据

独立工作目录 context-i2w-sleeve，分支 research/sleeve-pilot-20261203，基于 Pilot fefb717。原目录未修改。test_sleeve.log 为六项合成逻辑测试实际输出；这些不是检索成绩。results/sleeve_prepared/sample32.csv 为真实 shirt 修改文本选择的32条样本，目标字段已去除；config.json 固定 seed=20261203、weight=0.02、confidence=0.35、margin=0.06。选择不依赖目标排名或目标属性；仅在操作解析明确时入选，比较级和多值歧义保守排除。

修复 CSV 类型比较、图像编码关闭梯度、袖长拼写及3/4表达。feature_cache.py 核验检查点、图片字节哈希、图库ID顺序、预处理、源码、维度、类型、有限值及L2范数；可从已验证图库缓存复用候选图像特征。sleeve_pilot.py 另外持久化并核验属性分布缓存。新入口固定权重，不调用旧入口的开发集标签调参。无有效反馈时分数为零，使用稳定排序；评价始终包含全部选定查询。IVS 旧入口未运行，不在本轮结果范围。

## Kaggle 历史资产检查

从 memberb dbb2e55 的 docs/kaggle_baseline_run.md、scripts/run_context_baseline.py 和 notebooks/context_i2w_baseline.ipynb 确认历史工作目录 /kaggle/working/team-baseline，资产包 context_i2w_assets.zip，数据目录 data/fashion_iq/captions、image_splits、images，检查点 checkpoints/context_i2w/official_checkpoint.pt。旧脚本导出 shirt_full.json（含目标排名和Top10），没有写出图库特征、查询特征或Top100；不能从它恢复Top100及候选余弦分数。其他历史预实验产物是否存在仍待远端检查，不能据本地缺件认定不存在。

本地下载目录有三类基线日志及旧 Kaggle 编辑页截图 monica123444/context-i2w-pilot-study。未发现 ~/.kaggle/kaggle.json、access_token 或 KAGGLE 环境变量。尝试通过浏览器访问历史 Notebook 时超时，未取得可用会话；未执行远端代码、未检查已保存版本内容。

## 最少操作

1. 在已登录 Kaggle 的历史 Notebook 附近新建/导入 sleeve_kaggle.ipynb；保留旧版本。挂载原 context_i2w_assets 数据集（图片+官方检查点），启用GPU。需要缺失依赖或官方源码时才联网获取小依赖/源码，不下载图片或权重。
2. 如有历史缓存输出，将其作为 Input 挂载。Notebook 会列出历史特征、Top100和shirt_full.json候选；仅自动复用本轮有完整来源元数据的 images_*.pt，未验证的旧特征不能强行接入。找不到资产会明确报错，不生成随机替代物。
3. Run All：先64图测速（缓存缺失时），保守全图库耗时估计超过3600秒则停止；再进行2条完整图库测试，成功后32条。正式样本包含前2条，缓存共享。
4. Save Version 保留输出；下载 /kaggle/working/sleeve-results.zip。本地 Notebook 未执行 GPU 单元格，仅完成所有单元格编译检查。

已有工作目录命令（使用匹配CUDA的Python环境）：

```bash
export CIR_DATA=/kaggle/working/team-baseline/data/fashion_iq
export CIR_RESULTS=/kaggle/working/sleeve-results/2
python -B -u experiments/pilot_study/scripts/sleeve_pilot.py --checkpoint /kaggle/working/team-baseline/checkpoints/context_i2w/official_checkpoint.pt --queries 2 --batch-size 4
# 2条成功后，使用单独输出目录并共享cache，再运行 --queries 32；Notebook已自动处理。
```

## 输出和指标口径

运行后每阶段导出 config.json、sample32.csv、benchmark.json、attribute_predictions.csv、constraint_evidence.csv、rankings.csv、query_features.pt、metrics.json、run.log；目标排名及案例仅在 evaluation_private/。特征缓存位于共享 cache/。A为原始Context-I2W，B为袖长反馈，C为同查询候选反馈打乱；Top100候选固定，不能提升R@100。目标排名101明确表示Top100之外，不能解释成真实全库第101名；改善/退化/不变采用该截断口径。正确目标仅用于排名生成后的离线评价，不按目标筛样本或调参数。

属性分数是未校准的冻结CLIP代理，satisfied/violation为代理判断，需要人工复核。长袖/短袖/无袖/七分袖四类。preserve由参考图分布和候选分布相似度评价；modify/exclude来自文本明确的期望/排除状态。首轮不使用memberb外部监督头，也不更新IVS。

## 未完成与真实结果边界

本轮尚未取得GPU上的2条或32条检索结果，R@10、R@50、R@100及目标排名变化均未生成，不能写为0或引用历史基线替代。典型成功/失败案例会在真实执行后按排名变化导出，不预选虚构案例。memberb头权重获取、历史编码器等价性、FashionIQ目标域准确率仍待验证。

中文提交说明：修复袖长解析与重排序类型错误，增加可核验特征缓存、固定权重真实样本实验入口和自包含Kaggle运行本。
