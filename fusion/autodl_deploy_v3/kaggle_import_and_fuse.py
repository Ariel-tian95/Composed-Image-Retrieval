"""将真实AutoDL描述导入原分段融合流程；不调用VLM、不伪造任何版本信息。"""
from pathlib import Path
import argparse, gc, importlib.util, json, os, sys
from vlm_common import ORIGINAL_SHA, P, atomic, environment, identity, read_export, sha

def fuse(a):
    bundle=read_export(a.descriptions); run=bundle['payload']['run']; gen=run['generation']
    code=Path(a.staged_code).resolve()
    if sha(code/'run_staged.py')!=ORIGINAL_SHA: raise ValueError('Kaggle原脚本与已审核版本不一致')
    if run['source_sha256']!=ORIGINAL_SHA: raise ValueError('描述来自其他源码版本')
    sys.path.insert(0,str(code))
    spec=importlib.util.spec_from_file_location('staged_original',code/'run_staged.py')
    s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
    import torch, numpy as np, transformers
    if not torch.cuda.is_available(): raise RuntimeError('CLIP编码及融合需要Kaggle GPU，不在AutoDL无卡环境运行')
    start,end=s.blocks(a.category)[a.block]
    records=[r for r in bundle['payload']['records'] if r['category']==a.category and start<=r['index']<end]
    records.sort(key=lambda r:r['index'])
    if [r['index'] for r in records]!=list(range(start,end)): raise ValueError('该原始200条分段的描述不完整')
    # 保留原始分段之间的生成配置一致性检查；有差异时明确报错。
    prior=s.known_generation()
    if prior is not None and prior!=gen: raise ValueError('已有Kaggle VLM分段使用不同模型/torch/transformers/批大小。请使用独立STAGED_WORK和只含匹配输入的数据挂载，不得伪造版本绕过检查。')
    vp,meta,vid=s.verify_visual(s.locate_zip(f'visual_{a.category}.zip'),a.category)
    caps=meta['caps']; ids=meta['ids']
    for row in records:
        q=caps[row['index']]
        if row['candidate']!=q['candidate'] or row['captions']!=q['captions']: raise ValueError('导入描述与Kaggle视觉分段查询身份不一致')
    # AutoDL环境与Kaggle编码环境分开记录；generation保留真正的AutoDL版本。
    provenance={'format':'autodl_to_kaggle_v1','description_package_sha256':sha(a.descriptions),
                'autodl_run':run,'kaggle_encoding_environment':environment(),
                'note':'generation是AutoDL真实生成配置；Kaggle仅编码已生成description，未更改原始公式与权重'}
    name=s.segment_name(a.category,start,end); saved=s.locate_zip(name,False)
    if saved:
        import zipfile
        with zipfile.ZipFile(saved) as z: old=json.loads(z.read('meta.json'))
        if old.get('visual_identity')!=vid or old.get('generation')!=gen or old.get('autodl_run_identity')!=identity(run): raise ValueError('已有融合分段身份不一致')
        print('已有相同融合分段:',saved); return
    ck,ckhash=s.checkpoint()
    if ckhash!=meta['checkpoint_sha']: raise ValueError('原CLIP checkpoint不一致')
    s.repo_ready(); model,adapter,prep,_,_=s.clip_load(ck)
    from third_party.open_clip.simple_tokenizer import SimpleTokenizer
    tok=SimpleTokenizer()
    def token(text):
        tokens=[tok.encoder['<|startoftext|>']]+tok.encode(text)[:75]+[tok.encoder['<|endoftext|>']]
        x=torch.zeros(77,dtype=torch.long); x[:len(tokens)]=torch.tensor(tokens); return x
    q=[]
    with torch.inference_mode():
        for i in range(0,len(records),64):
            x=torch.stack([token(r['description']) for r in records[i:i+64]]).to('cuda:0')
            q.append(s.F.normalize(model.encode_text(x).float(),dim=-1).cpu().numpy())
    q=np.concatenate(q); del model,adapter; gc.collect(); torch.cuda.empty_cache()
    with np.load(vp/'features.npz',allow_pickle=False) as z:
        G=z['G']; M=z['M'][start:end]; E=z['e1a'][start:end]; V=z['visual'][start:end]
    sv=(torch.from_numpy(q)@torch.from_numpy(G).T).numpy()
    S=V-.15*E+.15*sv
    out=s.O/a.category/f'segment_{start:04d}_{end:04d}'
    fr,report=s.evaluate(a.category,G,M,ids,caps[start:end],{'team':S},start,out)
    s.write(out/'descriptions.json',records); s.atomic_npz(out/'vlm_features.npz',idx=np.arange(start,end),q=q)
    s.write(out/'autodl_provenance.json',provenance)
    smeta={'version':s.VERSION,'category':a.category,'start':start,'end':end,'visual_identity':vid,'generation':gen,
           'parsed':sum(r['parsed'] for r in records),'n':len(records),'ranks_sha':s.sha(out/'ranks.csv'),
           'descriptions_sha':s.sha(out/'descriptions.json'),'vlm_features_sha':s.sha(out/'vlm_features.npz'),
           'autodl_run_identity':identity(run),'autodl_provenance_sha':s.sha(out/'autodl_provenance.json')}
    s.write(out/'meta.json',smeta)
    s.publish(name,{n:out/n for n in ('meta.json','ranks.csv','metrics.csv','ast_audit.csv','descriptions.json','vlm_features.npz','autodl_provenance.json')})

def main():
    p=argparse.ArgumentParser(); p.add_argument('--descriptions',required=True); p.add_argument('--staged-code',default=str(Path(__file__).parent/'original'))
    p.add_argument('--category',choices=P['CATS'],required=True); p.add_argument('--block',type=int,required=True)
    a=p.parse_args()
    if not 0<=a.block<(P['EXPECTED'][a.category][0]+199)//200: raise ValueError('block超出范围')
    fuse(a)

if __name__=='__main__': main()
