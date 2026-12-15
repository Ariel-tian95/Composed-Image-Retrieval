"""比较真实单条/批量运行的输出和性能，不预设一致性。"""
from pathlib import Path
import argparse, json
from vlm_common import Store, atomic, identity, now, read

def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs',nargs='+',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    runs=[]
    failed=[]
    for root in map(Path,a.runs):
        if not (root/'run.json').exists():
            failed.append({'run':str(root),'status':'未生成运行清单，无有效性能证据'}); continue
        run=read(root/'run.json'); store=Store(root,run); records=store.all()
        if len(records)!=32 or not (root/'performance.json').exists():
            failed.append({'run':str(root),'batch_size':run['generation']['batch_size'],'status':'未完成固定32条测试','records':len(records),'errors':[read(p) for p in root.glob('error_*.json')]}); continue
        runs.append((root,run,{(r['category'],r['index']):r for r in records}))
    if not runs or runs[0][1]['generation']['batch_size']!=1:
        atomic(a.output,{'time_utc':now(),'failed_runs':failed,'comparisons':[],'status':'没有完整单条推理对照，不能认定批量输出一致'}); return
    base_root,base,base_rows=runs[0]; report=[]
    if not base_rows: raise ValueError('基准运行没有真实输出')
    for root,run,rows in runs[1:]:
        # 除batch size外模型、环境、脚本与生成配置必须完全相同。
        b=json.loads(json.dumps(base)); r=json.loads(json.dumps(run))
        b['generation'].pop('batch_size'); r['generation'].pop('batch_size')
        if b!=r: raise ValueError('比较运行除批大小外还有环境或模型差异: '+str(root))
        if rows.keys()!=base_rows.keys(): raise ValueError('比较运行的查询集合不相同')
        mismatches=[]
        for k in sorted(base_rows):
            x,y=base_rows[k],rows[k]
            if (x['candidate'],x['captions'])!=(y['candidate'],y['captions']): raise ValueError('查询不对应')
            fields=[f for f in ('raw','json','description') if x[f]!=y[f]]
            if fields: mismatches.append({'category':k[0],'index':k[1],'different_fields':fields})
        perf=read(root/'performance.json'); base_perf=read(base_root/'performance.json')
        def summary(v):
            warmed=v['batches'][1:]
            return {'generated':v['generated'],'wall_seconds':v['wall_seconds'],
                    'overall_queries_per_second':v['generated']/v['wall_seconds'] if v['wall_seconds'] else None,
                    'first_batch':v['batches'][0] if v['batches'] else None,
                    'after_first_batch_queries_per_second':sum(b['count'] for b in warmed)/sum(b['seconds'] for b in warmed) if warmed else None,
                    'peak_memory_bytes':max((b['peak_memory_bytes'] for b in v['batches']),default=None)}
        report.append({'batch_size':run['generation']['batch_size'],'queries':len(rows),'exact_raw_matches':sum(base_rows[k]['raw']==rows[k]['raw'] for k in rows),
                       'json_matches':sum(base_rows[k]['json']==rows[k]['json'] for k in rows),'description_matches':sum(base_rows[k]['description']==rows[k]['description'] for k in rows),
                       'differences':mismatches,'performance':summary(perf),'baseline_performance':summary(base_perf),
                       'limitation':'一致性结论仅覆盖本次实测查询；不外推为全量完全相同'})
    atomic(a.output,{'time_utc':now(),'baseline_run_identity':identity(base),'comparisons':report,'failed_runs':failed})
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
