"""校验并导出独立描述包；不会伪装成已完成CLIP融合的原始vlm分段。"""
from pathlib import Path
import argparse, json
from vlm_common import P, Store, read, write_export

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--output',required=True)
    p.add_argument('--category',choices=[*P['CATS'],'all'],default='all'); p.add_argument('--start',type=int,default=0); p.add_argument('--end',type=int)
    p.add_argument('--allow-partial',action='store_true',help='仅用于备份，Kaggle融合仍要求完整200条分段')
    a=p.parse_args(); root=Path(a.run); store=Store(root,read(root/'run.json')); records=store.all()
    cats=P['CATS'] if a.category=='all' else [a.category]
    chosen=[]
    for cat in cats:
        end=P['EXPECTED'][cat][0] if a.end is None else a.end
        if not 0<=a.start<end<=P['EXPECTED'][cat][0]: raise ValueError('查询区间越界')
        rows=[r for r in records if r['category']==cat and a.start<=r['index']<end]
        if not a.allow_partial and [r['index'] for r in rows]!=list(range(a.start,end)): raise ValueError('区间尚未完整完成: '+cat)
        chosen.extend(rows)
    if not chosen: raise ValueError('没有可导出的结果')
    out=write_export(a.output,store.run,chosen)
    print('已校验导出:',out,'记录数:',len(chosen),'JSON解析成功数:',sum(r['parsed'] for r in chosen))

if __name__=='__main__': main()
