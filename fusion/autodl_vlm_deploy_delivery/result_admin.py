"""结果校验、保留损坏原件的隔离，以及从已验证备份恢复。"""
from pathlib import Path
import argparse, json, os, time
from vlm_common import Store, atomic, exclusive, identity, now, read, read_export, validate_record

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['verify','quarantine','restore']); p.add_argument('--run',required=True); p.add_argument('--backup')
    a=p.parse_args(); root=Path(a.run)
    if a.action=='restore' and not (root/'run.json').exists():
        if not a.backup: raise ValueError('restore需要--backup')
        package=read_export(a.backup); run=package['manifest']['run']
    else: run=read(root/'run.json')
    with exclusive(root):
        store=Store(root,run)
        if a.action=='verify':
            rows=store.all(); print('完整有效记录:',len(rows),'解析成功:',sum(r['parsed'] for r in rows)); return
        if a.action=='quarantine':
            moved=[]
            for path in sorted(store.records.glob('*/*.json')):
                try:
                    r=read(path); validate_record(r,run)
                    if path!=store.path(r['category'],r['index']): raise ValueError('文件名与查询身份不符')
                except (ValueError,KeyError,TypeError) as e:
                    dest=root/'quarantine'/str(time.time_ns())/path.relative_to(store.records)
                    dest.parent.mkdir(parents=True,exist_ok=True); os.replace(path,dest)
                    moved.append({'original':str(path),'preserved':str(dest),'reason':str(e)})
            atomic(root/f'quarantine_{time.time_ns()}.json',{'time_utc':now(),'records':moved})
            print('已保留原件并隔离:',len(moved),'条；恢复推理会重算这些查询。'); return
        if not a.backup: raise ValueError('restore需要--backup')
        package=read_export(a.backup)
        if package['manifest']['run']!=run: raise ValueError('备份模型/环境/生成配置不匹配')
        count=0
        for row in package['payload']['records']:
            path=store.path(row['category'],row['index'])
            if path.exists():
                if read(path)!=row: raise ValueError('现有记录冲突，保留所有原件并停止: '+str(path))
            else: atomic(path,row); count+=1
        print('从已验证备份恢复:',count,'条；没有覆盖已有成果。')

if __name__=='__main__': main()
