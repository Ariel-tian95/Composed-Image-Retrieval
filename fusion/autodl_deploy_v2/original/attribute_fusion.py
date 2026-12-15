"""Inference-only handoff: ASML + V6 AST. All scores are original cosine-score units."""
from pathlib import Path
import json, hashlib, sys, time
import numpy as np
import torch
from penalty_v6 import PenaltyAST, selftest
ROOT=Path(__file__).resolve().parent
META=json.loads((ROOT/'weights.json').read_text(encoding='utf-8'))
ATTRS=('sleeve','color','neckline'); KS=(1,5,10,50,100)
EXPECTED={'dress':(2017,3817,26.97,49.78),'shirt':(2038,6346,32.34,51.72),'toptee':(1961,5373,33.30,55.99)}
def unit(x):
 x=np.asarray(x,dtype=np.float32);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def basis(w):
 u,s,_=np.linalg.svd(np.asarray(w,np.float64),full_matrices=False);return u[:,s>s[0]*1e-8].astype(np.float32)
def transform(x,U):return unit(x+.5*((x@U)@U.T))
def softmax(z):
 z=z-z.max(axis=1,keepdims=True);e=np.exp(z);return e/e.sum(axis=1,keepdims=True)
def read_weights():
 with np.load(ROOT/'weights.npz',allow_pickle=False) as f:w={k:f[k] for k in f.files}
 U=basis(np.concatenate([basis(w[a+'_W']) for a in ATTRS],axis=1));assert U.shape==(768,9)
 RU=basis(np.random.default_rng(META['seed']).normal(size=U.shape));return w,U,RU

def verify_checkpoint(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 if h.hexdigest()!=META['checkpoint_sha256']:raise ValueError('CLIP checkpoint differs from V4/V6 training checkpoint; do not claim exact reproduction.')
 return h.hexdigest()

def make_ast(G,ids,w):
 x=unit(G).astype(np.float64);states={a:{'classes':META['classes'][a]} for a in ATTRS};h={}
 for a in ATTRS:
  if META['models'][a]=='logreg':
   z=(x-w[a+'_mean'])/w[a+'_scale'];h[a]=softmax(z@w[a+'_coef'].T+w[a+'_intercept'])
  else:
   z=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12);h[a]=softmax(20*(z@w[a+'_text'].T))
 return PenaltyAST(ids,states,h,META['gates'])

def encode_modifications(model,caps,batch=64):
 """Match the ASML source: reverse captions, join with ' and ', no prompt."""
 from model import clip as cm
 enc=cm._tokenizer.encoder
 for dst,src in [('<start_of_text>','<|startoftext|>'),('<end_of_text>','<|endoftext|>')]:
  if dst not in enc:enc[dst]=enc[src]
 dev=next(model.parameters()).device;model.eval();out=[]
 texts=[' and '.join(c['captions'][::-1]) for c in caps]
 with torch.inference_mode():
  for i in range(0,len(texts),batch):out.append(model.encode_text(cm.tokenize(texts[i:i+batch]).to(dev)).float().cpu().numpy())
 return unit(np.concatenate(out))

def team_scores(S_e1a,S_crop,S_attr,G,q_vlm=None):
 """Existing teammate matrices, not target ranks. Same row/column order."""
 e,c,a=(np.asarray(x,dtype=np.float32) for x in (S_e1a,S_crop,S_attr));assert e.shape==c.shape==a.shape
 visual=.65*e+.25*c+.10*a
 if q_vlm is None:return {'visual':visual}
 q=np.asarray(q_vlm,dtype=np.float32);assert q.shape==(len(e),768)
 assert np.max(abs(np.linalg.norm(q,axis=1)-1))<.01
 return {'visual':visual,'team':.50*e+.25*c+.10*a+.15*(q@G.T)}

def ordered(s):return torch.argsort(torch.from_numpy(np.ascontiguousarray(np.float32(1)-s)),dim=1).numpy()
def metrics(r):return {'n':len(r),**{f'R@{k}':float(100*np.mean(r<=k)) for k in KS},'MRR':float(np.mean(1/r))}
def rerank_orders(s,ids,caps,ast):
 o=ordered(s);new=o.copy();counts=[]
 for i,c in enumerate(caps):
  top=o[i,:min(100,len(ids))];bad,ops,reasons,_=ast.inspect(c['candidate'],[ids[j] for j in top],c['captions']);dist=(np.float32(1)-s[i,top]).astype(np.float64)
  perm=np.argsort(dist+.005*bad,kind='stable');new[i,:len(top)]=top[perm];counts.append((bool(ops),int(bad.sum())))
 return o,new,counts

def run_category(category,G,ids,caps,scores,*,model=None,text_features=None,mix_features=None,checkpoint=None,out='attribute_fusion_results',strict=True):
 """Add our modules to existing teammate scores. No target information used to score/rerank.
 G: original normalized gallery features; ids: exact G/score column order;
 caps: original caption JSON in exact score row order; scores: {'team': S_team, 'visual': S_visual, 'i2w': S_ctx} (any subset).
 Supply model or aligned text_features or mix_features; checkpoint path required for strict verification.
 """
 import pandas as pd
 from threadpoolctl import threadpool_limits
 if strict and checkpoint is None:raise ValueError('Supply checkpoint=path_to_epoch_30.pt to verify model identity')
 if checkpoint is not None:verify_checkpoint(checkpoint)
 ids=list(map(str,ids));caps=[{'candidate':str(c['candidate']),'target':str(c['target']),'captions':list(c['captions'])} for c in caps];G=np.asarray(G,dtype=np.float32);n,g=len(caps),len(ids)
 if strict:assert (n,g)==EXPECTED[category][:2],(category,n,g)
 assert len(set(ids))==g and G.shape==(g,768) and np.isfinite(G).all() and np.max(abs(np.linalg.norm(G,axis=1)-1))<.01
 idx={x:i for i,x in enumerate(ids)};ref=np.array([idx[c['candidate']] for c in caps]);t=np.array([idx[c['target']] for c in caps]);assert all(len(c['captions'])==2 for c in caps)
 if mix_features is None:
  if text_features is None:
   if model is None:raise ValueError('Need model, text_features or mix_features')
   text_features=encode_modifications(model,caps)
  T=unit(text_features);assert T.shape==(n,768);M=unit(G[ref]+T)
 else:M=np.asarray(mix_features,dtype=np.float32)
 assert M.shape==(n,768) and np.isfinite(M).all() and np.max(abs(np.linalg.norm(M,axis=1)-1))<.01
 w,U,RU=read_weights();ast=make_ast(G,ids,w);gg=transform(G,U);mm=transform(M,U);rg=transform(G,RU);rm=transform(M,RU)
 out=Path(out);out.mkdir(parents=True,exist_ok=True);rankcols={};aud=[];checks={};st=time.perf_counter()
 with threadpool_limits(limits=4):
  for prefix,score in scores.items():
   S=np.asarray(score,dtype=np.float32);assert S.shape==(n,g) and np.isfinite(S).all() and np.max(abs(S))<=1.001
   for i in range(0,n,128):
    sl=slice(i,i+128);bt=t[sl];cc=caps[sl];base=S[sl]
    def dot(x,y):return (torch.from_numpy(np.ascontiguousarray(x[sl]))@torch.from_numpy(np.ascontiguousarray(y)).T).numpy()
    plain,asml,rand=dot(M,G),dot(mm,gg),dot(rm,rg)
    arms={prefix:base,prefix+'_plain_mix':.9*base+.1*plain,prefix+'_random':.9*base+.1*rand,prefix+'_asml':.9*base+.1*asml}
    for name,z in arms.items():
     if name in (prefix,prefix+'_asml'):
      order,new,counts=rerank_orders(z,ids,cc,ast);rankcols.setdefault(name+'_ast',[]).extend((np.argmax(new==bt[:,None],axis=1)+1).tolist())
      for j,(parsed,count) in enumerate(counts):aud.append({'arm':name,'query_index':i+j,'parsed':parsed,'penalized':count})
     else:order=ordered(z)
     rankcols.setdefault(name,[]).extend((np.argmax(order==bt[:,None],axis=1)+1).tolist())
   b=metrics(np.array(rankcols[prefix]));checks[prefix]=b
   if prefix=='team' and strict:
    e=EXPECTED[category][2:];gap=max(abs(b['R@10']-e[0]),abs(b['R@50']-e[1]));checks['team_baseline_gap_pp']=gap
    if gap>.10:raise ValueError(f'{category} teammate baseline mismatch: {b}; expected {e}. Check source/cache alignment.')
 rows=[{'category':category,'arm':k,**metrics(np.asarray(v))} for k,v in rankcols.items()]
 pd.DataFrame(rows).to_csv(out/f'{category}_metrics.csv',index=False);pd.DataFrame({'reference_id':[c['candidate'] for c in caps],'target_id':[c['target'] for c in caps],'captions':[json.dumps(c['captions'],ensure_ascii=False) for c in caps],**rankcols}).to_csv(out/f'{category}_ranks.csv',index=False);pd.DataFrame(aud).to_csv(out/f'{category}_ast_audit.csv',index=False)
 (out/f'{category}_checks.json').write_text(json.dumps({'baseline':checks,'checkpoint_verified':checkpoint is not None,'cached_analysis_sec':time.perf_counter()-st,'strict':strict},indent=2),encoding='utf-8');print(pd.DataFrame(rows).round(4).to_string(index=False));return rows

def summarize(out='attribute_fusion_results'):
 import pandas as pd
 out=Path(out);paths=[out/f'{c}_metrics.csv' for c in EXPECTED];assert all(p.is_file() for p in paths),'Need all three categories'
 df=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True);macro=df.groupby('arm').filter(lambda x:x.category.nunique()==3).groupby('arm')[[f'R@{k}' for k in KS]+['MRR']].mean().reset_index();macro.to_csv(out/'macro_metrics.csv',index=False);print(macro.round(4).to_string(index=False));return macro

if __name__=='__main__':
 selftest();w,U,R=read_weights();rng=np.random.default_rng(123);g=unit(rng.normal(size=(130,768)));ids=list(map(str,range(130)));caps=[{'candidate':str(i),'target':str(i+1),'captions':['long sleeves','red']} for i in range(4)];ast=make_ast(g,ids,w);s=unit(g[:4])@g.T;o,n,_=rerank_orders(s,ids,caps,ast);assert np.array_equal(o[:,100:],n[:,100:]);assert all(set(a[:100])==set(b[:100]) for a,b in zip(o,n));assert np.max(abs(np.linalg.norm(transform(g,U),axis=1)-1))<1e-5;print('Selftest OK: actual frozen weights, normalization, Top100 membership, original V6 parser')
