"""CPU独立分析：缓存审计、同权重敏感性、修复交集和12头A/B属性预测。"""
import os
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
from pathlib import Path
import json,sys,hashlib,csv,time
import numpy as np, torch
torch.set_num_threads(4); torch.set_num_interop_threads(1)
from vlm_common import atomic,read,sha,now
ROOT=Path('/root/autodl-fs/cir_project/instances/rtx6000d')
OUT=ROOT/'results/cpu_stage23'; OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(Path(__file__).parent/'original'))
from attribute_fusion import read_weights,transform
def main():
    w,U,RU=read_weights()
    sys.path.insert(0,str(ROOT/'assets/memberb/inference'))
    from inference_12_heads import Predictor
    predictors={v:Predictor(ROOT/f'assets/memberb/checkpoints/attribute_heads_{v}.pt') for v in ['A','B']}
    sums=(ROOT/'assets/memberb/SHA256SUMS').read_text().splitlines()
    for line in sums:
        h,name=line.split(None,1); path=ROOT/'assets/memberb'/name.strip()
        if path.exists() and sha(path)!=h: raise ValueError('成员B交付哈希失败: '+name)
    for cat in ['toptee','shirt','dress']:
        dest=OUT/cat; dest.mkdir(exist_ok=True)
        folder=ROOT/'assets'/('visual_'+cat); meta=read(folder/'meta.json')
        assert meta['category']==cat and sha(folder/'features.npz')==meta['feature_sha']
        with np.load(folder/'features.npz',allow_pickle=False) as z:
            audit={k:list(z[k].shape) for k in z.files}; G=z['G']; M=z['M']; E=z['e1a']; V=z['visual']
        atomic(dest/'cache_audit.json',dict(arrays=audit,missing=['独立Crop分数','独立Attr分数','原始CLIP编码器完整权重'],e6_split_status='无法从混合visual唯一恢复Crop与Attr，未编造消融',feature_sha256=meta['feature_sha']))
        target=np.array([{v:i for i,v in enumerate(meta['ids'])}[r['target']] for r in meta['caps']])
        plain=M@G.T; asml=transform(M,U)@transform(G,U).T; rand=transform(M,RU)@transform(G,RU).T
        ranks={}; metrics=[]
        def rank(S):
            # 与原排序公式一致，稳定保留全部候选以处理平分。
            order=torch.argsort(torch.from_numpy(np.ascontiguousarray(np.float32(1)-S)),dim=1).numpy()
            return np.argmax(order==target[:,None],axis=1)+1
        base=rank(E); visual=rank(V); corrected=rank(.9*E+.1*asml)
        for channel,S in [('e1a',E),('visual',V)]:
            for method,A in [('plain_clip',plain),('random',rand),('asml',asml)]:
                for lam in [0,.05,.1,.15,.25,.5,1.]:
                    key=f'{channel}_{method}_{lam:g}'; r=rank((1-lam)*S+lam*A); ranks[key]=r
                    metrics.append(dict(channel=channel,method=method,weight=lam,**{f'R@{k}':float(100*np.mean(r<=k)) for k in [1,5,10,50,100]}))
        np.savez_compressed(dest/'per_query_ranks.npz',query_index=np.arange(len(base)),**ranks)
        atomic(dest/'sensitivity.json',dict(config=dict(weights=[0,.05,.1,.15,.25,.5,1],alpha=1.5,ast_applied=False,selection='描述性敏感性分析，不据此改变正式配置'),metrics=metrics))
        overlap={}
        for k in [10,50,100]:
            er=(base>k)&(visual<=k); ar=(base>k)&(corrected<=k)
            groups=dict(e6_only=np.where(er&~ar)[0].tolist(),asml_only=np.where(ar&~er)[0].tolist(),both_repaired=np.where(er&ar)[0].tolist(),e6_broken=np.where((base<=k)&(visual>k))[0].tolist(),asml_broken=np.where((base<=k)&(corrected>k))[0].tolist())
            overlap[str(k)]={name:dict(count=len(ids),query_indices=ids) for name,ids in groups.items()}
        atomic(dest/'repair_intersections.json',dict(results=overlap,note='以e1a为共同基线；仅描述信息重叠，不能单独证明因果冗余'))
        predictions={}; schemas={}
        for variant,predictor in predictors.items():
            pred=predictor.predict_from_features(G); arrays={name:v['scores'] for name,v in pred.items()}
            np.savez_compressed(dest/f'attributes_{variant}.npz',**arrays)
            schemas[variant]={name:{k:v for k,v in entry.items() if k!='scores'} for name,entry in pred.items()}
            predictions[variant]=arrays
            atomic(dest/f'attribute_distribution_{variant}.json',{name:dict(mean=a.mean(0).tolist(),std=a.std(0).tolist(),min=a.min(0).tolist(),max=a.max(0).tolist()) for name,a in arrays.items()})
        atomic(dest/'attribute_schema.json',dict(gallery_ids=meta['ids'],models=schemas,compatibility='768维数值接口兼容且非零有限；CLIP编码器语义等价仍需原checkpoint和训练来源证据，不声称概率已校准',memberb_commit='55509218fa665979e2fe6e378e1b44c1325f884c'))
        atomic(dest/'AB_difference.json',{name:dict(mean_absolute_difference=np.abs(predictions['A'][name]-predictions['B'][name]).mean(0).tolist()) for name in predictions['A']})
        atomic(dest/'complete.json',dict(time_utc=now(),threads=4,training_performed=False,queries=len(base)))
        print(cat,'CPU分析已保存',flush=True)
if __name__=='__main__': main()
