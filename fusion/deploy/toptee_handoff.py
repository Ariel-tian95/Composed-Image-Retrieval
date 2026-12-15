"""Toptee 完成后的 CPU 校验与分析归档；不启动其他类别或 GPU 任务。"""
import os,time,json,zipfile,hashlib
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
from vlm_common import atomic,read,read_export,sha,now
R=Path('/root/autodl-fs/cir_project/instances/rtx6000d')
def main():
    exported=R/'results/descriptions_toptee_b16.zip'
    while not exported.exists():
        time.sleep(20)
    bundle=read_export(exported)
    rows=bundle['payload']['records']
    assert len(rows)==1961 and [r['index'] for r in rows]==list(range(1961))
    assert all(r['category']=='toptee' for r in rows)
    backups=[]
    for path in sorted((R/'checkpoints/stage1_6000_toptee_b16/backups').glob('*.zip')):
        data=read_export(path)
        backups.append(dict(name=path.name,records=len(data['payload']['records']),sha256=sha(path)))
    assert all(any(b['records']==n for b in backups) for n in range(200,1801,200))
    assert any(b['records']==1961 for b in backups)
    counts={}
    for cat in ('dress','shirt','toptee'):
        p=R/'results/cpu_stage23_i2w'/cat
        assert (p/'complete.json').is_file()
        x=read(p/'repair_intersections.json')['results']['10']
        counts[cat]={key:value['count'] for key,value in x.items()}
    archive=R/'results/cpu_stage23_independent.zip'
    files=sorted(p for base in ('cpu_stage23','cpu_stage23_i2w','stage3_prototype') for p in (R/'results'/base).rglob('*') if p.is_file())
    manifest={str(p.relative_to(R/'results')):sha(p) for p in files}
    tmp=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in files:z.write(p,str(p.relative_to(R/'results')))
        z.writestr('SHA256.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    os.replace(tmp,archive)
    atomic(R/'results/toptee_handoff_verified.json',dict(time_utc=now(),category='toptee',records=1961,description_export_sha256=sha(exported),backups=backups,cpu_archive_sha256=sha(archive),repair_counts_at10=counts,note='仅Toptee；batch16独立实验组；未启动Shirt；CPU首轮分析已独立归档；缺少独立Crop/Attr缓存，未编造拆分结果。'))
    print('Toptee全部记录、备份与CPU分析归档校验完成；不启动其他类别。',flush=True)
if __name__=='__main__':main()
