"""测速完成后立即落盘简报；跨平台不一致时不自动启动正式全量。"""
from pathlib import Path
import json,time,subprocess,sys
from vlm_common import read,atomic,now
ROOT=Path('/root/autodl-fs/cir_project/instances/rtx6000d')
while True:
    p=ROOT/'results/benchmark_progress.json'
    if p.exists() and len(read(p)['runs'])==4: break
    err=ROOT/'manifests/migration_error.json'
    # 历史失败记录保留，不将历史网络错误误判为当前后台失败。
    time.sleep(15)
runs=read(p)['runs']
subprocess.run([sys.executable,'compare_batches.py','--runs',*[r['run'] for r in runs],'--output',str(ROOT/'results/batch_comparison.json')],check=True)
metrics=[]
for r in runs:
    f=Path(r['run'])/'performance.json'
    if not f.exists(): metrics.append(r); continue
    perf=read(f); n=perf['generated']; seconds=perf['wall_seconds']; qph=3600*n/seconds
    metrics.append(dict(batch_size=r['batch_size'],queries=n,seconds_per_query=seconds/n,queries_per_hour=qph,peak_gpu_gib=max(b['peak_memory_bytes'] for b in perf['batches'])/2**30,toptee_estimated_hours=1961/qph,shirt_estimated_hours=2038/qph,toptee_estimated_cny=1961/qph*6.46,shirt_estimated_cny=2038/qph*6.46,measured_launch_wall_seconds=r['wall_seconds'],note='时间外推来自32条Dress样本；未包含新阶段模型加载，费用不是实际账单'))
atomic(ROOT/'results/benchmark_brief.json',dict(time_utc=now(),price_cny_per_hour=6.46,reported_balance_cny_approx=59,measurements=metrics,status='等待跨平台比较与正式配置审阅，未自动混合环境结果'))
print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)
