"""Shared attribute metric validation. Append after semantic geometry in Kaggle.
No FashionIQ labels enter fitting. Original model frozen; no AST penalty.
"""
from pathlib import Path
import sys, json, time, shutil, gc, hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import joblib, requests
from threadpoolctl import threadpool_limits

WORK=Path('/kaggle/working'); OUT=WORK/'ast_metric_validation'
OUT.mkdir(exist_ok=True); sys.path.insert(0,str(WORK))
import ast_fashioniq_dress as prev
import ast_attribute_ivs_v8 as v8
import ast_attribute_ivs_v9 as v9
ATTRS=('sleeve','color','neckline'); SEED=20261213
CATS=('dress','shirt','toptee'); BATCH=16
# Set CATS=('dress',) for cached exploratory evaluation only (external query fitting still uses GPU).
# No target labels are used for fitting, even for Dress.
FILES={
 'shirt':('deb212a7a20fb8da5d09fe96cff109439090b2e1','e7eda347d43305a0251a9828d9d97db57aadf9d1','99b5954718dbeedceba622aa89277872fbd27651'),
 'toptee':('da6e44a6c2af25e46aba791b09519263049fafcf','a45be27ee3f244bb793725fa058b897fec583311','78edba80b6d622f99bd40e19c4ca1f0cfd281aae')}
# Exact Git blob IDs pinned to the same baseline commit as Dress.

def unit(x):
 x=np.asarray(x,dtype=np.float32);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def basis(w):
 u,s,_=np.linalg.svd(np.asarray(w,np.float64),full_matrices=False)
 return u[:,s>s[0]*1e-8].astype(np.float32)
def getfile(rel,sha,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists() and prev.blob_sha(path.read_bytes())==sha:return path
 for k in range(3):
  try:
   r=requests.get(prev.RAW+rel,timeout=(15,120));r.raise_for_status();b=r.content
   if prev.blob_sha(b)!=sha:raise ValueError('Blob hash mismatch '+rel)
   tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_bytes(b);tmp.replace(path);return path
  except Exception:
   if k==2:raise
   time.sleep(k+1)
def atomic_npz(p,**kw):
 tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**kw);tmp.replace(p)
def phrase(a,c):return 'a photo of a garment that '+v9.phrase(a,c)
def modtext(c):return ' and '.join(c['captions'][::-1])
def proxytext(t):return ' and '.join(t['captions'])

def ranks(q,g,t):
 out=[]
 for st in range(0,len(q),128):
  z=1-torch.from_numpy(np.ascontiguousarray(q[st:st+128]))@torch.from_numpy(np.ascontiguousarray(g)).T
  order=torch.argsort(z,dim=1).numpy();out.extend((np.argmax(order==t[st:st+128,None],axis=1)+1).tolist())
 return np.asarray(out)

def fit_transform(x,B,beta):
 # x + sum beta_a P_a x. beta>=-.25, hence min eigenvalue >= .25 for 3 factors.
 z=np.array(x,dtype=np.float32,copy=True)
 for u,b in zip(B,beta):z+=float(b)*((x@u)@u.T)
 return unit(z)
def union_transform(x,U,alpha):return unit(x+(alpha-1)*((x@U)@U.T))

def make_pack(tasks,Q,G,B):
 # Training hard positives/negatives are fixed by reference similarity (V9 tasks).
 # All positive-negative pairs per task; equal task weight.
 n=len(tasks);m=max(len(t['train_gallery']) for t in tasks)
 ix=np.zeros((n,m),int); valid=np.zeros((n,m),bool); good=valid.copy()
 for i,t in enumerate(tasks):
  j=t['train_gallery'];ix[i,:len(j)]=j;valid[i,:len(j)]=True;good[i,:len(j)]=t['train_positive']
 X=G[ix]; q=torch.tensor(Q); g=torch.tensor(X)
 # [N,A,D] and [N,M,A,D], fixed projection components; no gradients to backbone.
 qb=torch.stack([q@torch.tensor(u)@torch.tensor(u).T for u in B],1)
 gb=torch.stack([g@torch.tensor(u)@torch.tensor(u).T for u in B],2)
 return q,g,qb,gb,torch.tensor(good[:,:,None]&valid[:,None,:]&~good[:,None,:])

def batch_loss(pack,beta,ix):
 q,g,qb,gb,mask=[v[ix] for v in pack]
 q=F.normalize(q+torch.einsum('nad,a->nd',qb,beta),dim=-1)
 g=F.normalize(g+torch.einsum('nmad,a->nmd',gb,beta),dim=-1)
 s=torch.einsum('nd,nmd->nm',q,g)
 loss=F.softplus((s[:,None,:]-s[:,:,None])/.07)
 return ((loss*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)).mean()

def external_eval(tasks,q,g,B,beta):
 q=fit_transform(q,B,beta);g=fit_transform(g,B,beta);rs=[]
 for x,t in zip(q,tasks):
  idx=np.asarray(t['gallery']);pos=np.asarray(t['positive'],bool);o=np.argsort(-(g[idx]@x),kind='stable');rs.append(int(np.flatnonzero(pos[o])[0])+1)
 return np.asarray(rs)

def run():
 torch.set_num_threads(min(4,torch.get_num_threads()));rng=np.random.default_rng(SEED)
 v5,_,_,_,prov=prev.load_ast(WORK);v4=v5.v4;res=WORK/'ast_final_v4'/'results'
 report=read(res/'summary.json');rows=read(res/'manifest.json');splits=read(res/'split_ids.json')
 assert {k:v for k,v in report['feature_provenance'].items() if k!='rows'}=={k:v for k,v in prov.items() if k!='rows'}
 pack=joblib.load(res/'selected_models.joblib');states={a:pack[a]['family_best']['label'] for a in ATTRS}
 assert all(s['kind']=='factor' and s['rep']=='global' and s['W'].shape[0]==768 for s in states.values())
 B=[basis(states[a]['W']) for a in ATTRS];U=basis(np.concatenate(B,1));rank=U.shape[1]
 RU=basis(np.random.default_rng(SEED).normal(size=U.shape)) # exact fixed random control from geometry test
 RB=[basis(rng.normal(size=u.shape)) for u in B];assert basis(np.concatenate(RB,1)).shape==U.shape
 G4=unit(v5.cache_globals(WORK/'ast_final_v4',report,rows))
 tasks=read(WORK/'ast_attribute_ivs_v9'/'tasks.json')
 for split in ('train','validation','test'):
  allowed=set(map(str,splits[split]));assert all(str(rows[t['ref']]['id']) in allowed and all(str(rows[j]['id']) in allowed for j in t['gallery']+t['train_gallery']) for t in tasks[split])
 ck=v4.locate('/kaggle/input','epoch_30.pt');cksha=v4.sha_file(ck);assert cksha==prov['clip_sha']
 sig={'checkpoint':cksha,'factors':v8.sha(res/'selected_models.joblib'),'tasks':v8.sha(WORK/'ast_attribute_ivs_v9'/'tasks.json'),'commit':prev.COMMIT,'script':v8.sha(__file__)}
 sp=OUT/'signature.json'
 if sp.exists() and read(sp)!=sig:raise RuntimeError('Configuration changed; rename ast_metric_validation folder before rerun.')
 write(sp,sig)
 if not torch.cuda.is_available():raise RuntimeError('Enable GPU for Shirt/Toptee and external query encoding.')
 dev='cuda:0';gc.collect();torch.cuda.empty_cache();model,adapter,prep,_,txt_tokenize=v4.load_models(WORK/'context-i2w-official',ck,dev)
 try:
  import pkg_resources,packaging,packaging.version
  if not hasattr(pkg_resources,'packaging'):pkg_resources.packaging=packaging
 except ImportError:
  import types,packaging,packaging.version
  shim=types.ModuleType('pkg_resources');shim.packaging=packaging;sys.modules['pkg_resources']=shim
 from third_party.open_clip.clip import tokenize
 split_token=int(tokenize(['<|replace|>'])[0,1])
 @torch.inference_mode()
 def enc_text(texts):
  return unit(np.concatenate([model.encode_text(txt_tokenize(texts[i:i+64]).to(dev)).float().cpu().numpy() for i in range(0,len(texts),64)]))
 # Use the original V9 cached visual tokens; signature checked by its loader.
 vp=WORK/'ast_attribute_ivs_v9';vs=read(vp/'external_token_signature.json')
 assert vs['checkpoint']==cksha and vs['manifest']==v8.sha(res/'manifest.json')
 print('External query encoding, no backbone training',flush=True)
 ep=OUT/'external_queries.npz'
 if ep.exists():
  with np.load(ep,allow_pickle=False) as z:ex={k:z[k] for k in z.files}
 else:
  tokens=v9.encode_external_tokens(model,prep,rows,WORK,vp,vs,dev,BATCH);ex={}
  for s in ('train','validation','test'):
   ex[s+'_i2w']=v9.prepare_external(model,adapter,tokenize,tasks[s],tokens,dev,split_token,BATCH)[2].numpy()
   ex[s+'_mix']=unit(G4[[t['ref'] for t in tasks[s]]]+enc_text([proxytext(t) for t in tasks[s]]))
  del tokens;atomic_npz(ep,**ex)
 # Cross-modal class prototypes are train-only auxiliary supervision.
 class_text={a:enc_text([phrase(a,c) for c in states[a]['classes']]) for a in ATTRS}
 train_ids=set(map(str,splits['train']));train_ix=[i for i,r in enumerate(rows) if str(r['id']) in train_ids]
 align_sets=[]
 for a in ATTRS:
  cls=list(states[a]['classes']);ix=[i for i in train_ix if rows[i]['labels'].get(a) in cls]
  if ix:align_sets.append((torch.tensor(G4[ix]),torch.tensor(class_text[a]),torch.tensor([cls.index(rows[i]['labels'][a]) for i in ix])))
 def alignloss(beta,Bt):
  vals=[]
  for x,t,y in align_sets:
   xx=x+sum(beta[j]*(x@u@u.T) for j,u in enumerate(Bt));tt=t+sum(beta[j]*(t@u@u.T) for j,u in enumerate(Bt))
   vals.append(F.cross_entropy(F.normalize(xx,dim=-1)@F.normalize(tt,dim=-1).T/.07,y))
  return torch.stack(vals).mean()
 learned={};hist=[];exrows=[];alignment_rows=[]
 with threadpool_limits(limits=4):
  for kind in ('i2w','mix'):
   for arm,bases,aux in [('learned_rank',B,0.),('learned_align',B,.2),('learned_random',RB,.2)]:
    tr=make_pack(tasks['train'],ex['train_'+kind],G4,bases);Bt=[torch.tensor(u) for u in bases];train_rng=np.random.default_rng(SEED)
    # Bound the three scaling offsets in [-.25,.75], zero init -> exact identity.
    # Zero baseline remains eligible; validation selects checkpoints, not Dress.
    p=torch.nn.Parameter(torch.zeros(3));opt=torch.optim.Adam([p],lr=.025)
    def beta():return torch.where(p>=0,.75*p.tanh(),.25*p.tanh())
    def vm(b):return float(np.mean(1/external_eval(tasks['validation'],ex['validation_'+kind],G4,bases,b)))
    best=np.zeros(3,np.float32);bestval=vm(best);bestepoch=0
    for epoch in range(1,31):
     for ix in np.array_split(train_rng.permutation(len(tasks['train'])),max(1,int(np.ceil(len(tasks['train'])/64)))):
      opt.zero_grad();b=beta();loss=batch_loss(tr,b,ix)+.02*b.square().mean()
      if aux:loss=loss+aux*alignloss(b,Bt)
      loss.backward();opt.step()
     b=beta().detach().numpy().copy();val=vm(b);hist.append({'query_type':kind,'arm':arm,'epoch':epoch,'validation_MRR':val,'loss_last_batch':float(loss.detach()),**{a:float(x) for a,x in zip(ATTRS,b)}})
     if val>bestval+1e-8:best,bestval,bestepoch=b,val,epoch
    learned[kind,arm]=best
    print(kind,arm,'selected epoch',bestepoch,'beta',best,'val MRR',round(bestval,5),flush=True)
    del tr
   for arm,bases in [('learned_rank',B),('learned_align',B),('learned_random',RB)]:
    b=learned[kind,arm]
    for s in ('validation','test'):
     for method,bb in [('baseline',np.zeros(3)),(arm,b)]:
      rr=external_eval(tasks[s],ex[s+'_'+kind],G4,bases,bb)
      for scope,mask in [('all',np.ones(len(rr),bool))]+[(a,np.array([t['attribute']==a for t in tasks[s]])) for a in ATTRS]:
       if mask.any():exrows.append({'query_type':kind,'arm':arm,'method':method,'split':s,'scope':scope,'n':int(mask.sum()),'MRR':float(np.mean(1/rr[mask])),'Hit@1':float(100*np.mean(rr[mask]==1)),'Hit@5':float(100*np.mean(rr[mask]<=5))})
 for kind in ('i2w','mix'):
  for arm,bases,bb in [('baseline',B,np.zeros(3))]+[(a,B if a!='learned_random' else RB,learned[kind,a]) for a in ('learned_rank','learned_align','learned_random')]:
   for s in ('validation','test'):
    allowed=set(map(str,splits[s]))
    for a in ATTRS:
     cls=list(states[a]['classes']);ix=[i for i,r in enumerate(rows) if str(r['id']) in allowed and r['labels'].get(a) in cls]
     if not ix:continue
     y=np.array([cls.index(rows[i]['labels'][a]) for i in ix]);scores=fit_transform(G4[ix],bases,bb)@fit_transform(class_text[a],bases,bb).T;pred=scores.argmax(1)
     alignment_rows.append({'query_type':kind,'method':arm,'split':s,'attribute':a,'n':len(ix),'balanced_accuracy':float(np.mean([np.mean(pred[y==c]==c) for c in np.unique(y)])),'matched_minus_best_wrong':float(np.mean(scores[np.arange(len(y)),y]-np.max(np.where(np.eye(len(cls),dtype=bool)[y],-np.inf,scores),axis=1)))})
 pd.DataFrame(alignment_rows).to_csv(OUT/'external_crossmodal_alignment.csv',index=False)
 pd.DataFrame(hist).to_csv(OUT/'training_history.csv',index=False);pd.DataFrame(exrows).to_csv(OUT/'external_validation.csv',index=False)
 write(OUT/'learned_parameters.json',{kind+'_'+arm:{a:float(x) for a,x in zip(ATTRS,b)} for (kind,arm),b in learned.items()})
 # Target-independent parameters frozen at this point.
 metrics=[];cis=[];preflight=[]
 def save_results():
  pd.DataFrame(metrics).to_csv(OUT/'retrieval_comparison.csv',index=False);pd.DataFrame(cis).to_csv(OUT/'paired_bootstrap.csv',index=False);write(OUT/'baseline_checks.json',preflight)
  finish()
 for cat in CATS:
  print('\nCATEGORY',cat,flush=True);dest=OUT/cat;dest.mkdir(exist_ok=True)
  if cat=='dress':
   cache=prev.fetch_cache(WORK/'ast_fashioniq_cache_dress');G=np.load(cache/'dress_gallery_features.npy').astype(np.float32);Q=np.load(cache/'dress_query_features.npy').astype(np.float32);ids=read(cache/'dress_gallery_ids.json');caps=read(cache/'cap.dress.val.json');tids=read(cache/'dress_target_ids.json');stored=np.load(cache/'dress_target_ranks.npy').reshape(-1);source='pinned remote cache'
   assert tids==[c['target'] for c in caps]
  else:
   hashes=FILES[cat];caps=read(getfile(f'data/diagnostics/raw/cap.{cat}.val.json',hashes[0],dest/'captions.json'));ids=read(getfile(f'data/diagnostics/raw/split.{cat}.val.json',hashes[1],dest/'gallery_ids.json'));ids=list(ids);stored=np.load(getfile(prev.BASE+f'features/{cat}_target_ranks.npy',hashes[2],dest/'stored_ranks.npy')).reshape(-1)
   assert (len(ids),len(caps))=={'shirt':(6346,2038),'toptee':(5373,1961)}[cat]
   images,source=v8.fetch_images(WORK,set(ids)|{c['candidate'] for c in caps},None,True)
   gp=dest/'gallery.npy';qp=dest/'query.npy'
   # Cache per batch; interrupted runs resume without re-encoding completed batches.
   if not gp.exists():
    d=dest/'gallery_batches';d.mkdir(exist_ok=True);parts=[]
    for st in range(0,len(ids),BATCH):
     p=d/f'{st:06d}.npz';ii=ids[st:st+BATCH]
     if not p.exists():
      with torch.inference_mode():g=F.normalize(model.encode_image(v8.load_images([images[i] for i in ii],prep).to(dev)).float(),dim=-1).cpu().numpy()
      atomic_npz(p,ids=np.asarray(ii),g=g)
     with np.load(p,allow_pickle=False) as z:assert z['ids'].tolist()==ii;parts.append(z['g'])
     if st% (BATCH*30)==0:print(cat,'gallery',min(st+BATCH,len(ids)),'/',len(ids),flush=True)
    np.save(gp,np.concatenate(parts))
   G=np.load(gp).astype(np.float32)
   if not qp.exists():
    d=dest/'query_batches';d.mkdir(exist_ok=True);parts=[]
    for st in range(0,len(caps),BATCH):
     p=d/f'{st:06d}.npz';rr=caps[st:st+BATCH];ii=[c['candidate'] for c in rr]
     if not p.exists():
      with torch.inference_mode():
       x=model.encode_image_tokens(v8.load_images([images[i] for i in ii],prep).to(dev));tt,c=v9.get_text(model,tokenize,rr,dev);q=v9.composed(model,tt,adapter(c,x),split_token).cpu().numpy()
      atomic_npz(p,ids=np.asarray(ii),q=q)
     with np.load(p,allow_pickle=False) as z:assert z['ids'].tolist()==ii;parts.append(z['q'])
     if st%(BATCH*30)==0:print(cat,'query',min(st+BATCH,len(caps)),'/',len(caps),flush=True)
    np.save(qp,np.concatenate(parts))
   Q=np.load(qp).astype(np.float32)
  lookup={i:j for j,i in enumerate(ids)};assert len(lookup)==len(ids)==len(G) and len(Q)==len(caps)==len(stored)
  targets=np.array([lookup[c['target']] for c in caps]);refs=np.array([c['candidate'] for c in caps]);refidx=np.array([lookup[r] for r in refs]);base=ranks(Q,G,targets);bm=v8.metrics(base);sm=v8.metrics(stored)
  dif=max(abs(bm[f'R@{k}']-sm[f'R@{k}']) for k in (10,50,100));passed=dif<=.5
  preflight.append({'category':cat,'source':source,'n':len(caps),'gallery':len(ids),'reproduced':bm,'stored':sm,'rank_exact_fraction':float(np.mean(base==stored)),'max_recall_gap_pp':dif,'pass':passed})
  if not passed:save_results();raise RuntimeError(f'{cat} baseline mismatch {dif:.3f} pp; do not interpret results')
  mp=dest/'mix.npy'
  if not mp.exists():np.save(mp,unit(G[refidx]+enc_text([modtext(c) for c in caps])))
  M=np.load(mp);routes=np.array([v8.routing(c['captions']) for c in caps]);audit={'reference_id':refs,'target_id':[c['target'] for c in caps],'captions':[json.dumps(c['captions']) for c in caps]}
  for kind,X in [('i2w',Q),('mix',M)]:
   b0=ranks(X,G,targets)
   arms={'B0':(X,G),'fixed_query_1.5':(union_transform(X,U,1.5),G),'fixed_shared_1.5':(union_transform(X,U,1.5),union_transform(G,U,1.5)),'fixed_shared_2':(union_transform(X,U,2),union_transform(G,U,2)),'random_shared_1.5':(union_transform(X,RU,1.5),union_transform(G,RU,1.5))}
   for arm,bases in [('learned_rank',B),('learned_align',B),('learned_random',RB)]:
    beta=learned[kind,arm];arms[arm]=(fit_transform(X,bases,beta),fit_transform(G,bases,beta))
   for arm,(qq,gg) in arms.items():
    r=ranks(qq,gg,targets);audit[kind+'_'+arm]=r
    for scope,mask in [('all',np.ones(len(r),bool)),('routed',routes.any(1)),('unrouted',~routes.any(1))]+[(a,routes[:,j]) for j,a in enumerate(ATTRS)]:
     if not mask.any():continue
     m=v8.metrics(r[mask]);b=v8.metrics(b0[mask]);metrics.append({'category':cat,'query_type':kind,'method':arm,'scope':scope,**m,**{f'delta_R@{k}_pp':m[f'R@{k}']-b[f'R@{k}'] for k in (10,50,100)},'rank_improved':int((r[mask]<b0[mask]).sum()),'rank_worsened':int((r[mask]>b0[mask]).sum())})
    if arm!='B0':
     for k in (10,50,100):
      lo,hi=v8.paired_bootstrap(b0,r,refs,k,B=3000);cis.append({'category':cat,'query_type':kind,'method':arm,'metric':f'R@{k}','lo_pp':lo,'hi_pp':hi})
   del arms
  pd.DataFrame(audit).to_csv(OUT/f'{cat}_query_audit.csv',index=False);save_results()
  print(pd.DataFrame(metrics).query('category==@cat and scope=="all"')[['query_type','method','R@10','R@50','R@100']].round(4).to_string(index=False),flush=True)
 df=pd.DataFrame(metrics);allr=df[df.scope=='all'];avg=allr.groupby(['query_type','method'],as_index=False)[['R@10','R@50','R@100','MRR']].mean();avg['mean_R10_R50']=(avg['R@10']+avg['R@50'])/2;avg.to_csv(OUT/'macro_average.csv',index=False)
 held=allr[allr.category.isin(['shirt','toptee'])].groupby(['query_type','method'],as_index=False)[['R@10','R@50','R@100','MRR']].mean();held['mean_R10_R50']=(held['R@10']+held['R@50'])/2;held.to_csv(OUT/'heldout_macro_average.csv',index=False)
 write(OUT/'summary.json',{'categories':list(CATS),'factor_dims':[u.shape[1] for u in B],'union_rank':rank,'fit':'external iMaterialist train only; checkpoints by external validation MRR, identity eligible','fixed_arms':'predeclared after Dress exploration; Shirt/Toptee held out from our metric development', 'primary_fixed_comparison':{'i2w':'fixed_query_1.5','mix':'fixed_shared_1.5'},'secondary':'all other fixed/learned arms, exploratory comparisons','limitations':['External compatibility proxy is not exact CIR target supervision.','Class text alignment auxiliary objective is not a proof of semantic disentanglement.','Dress previously inspected; all intervals descriptive, no multiple-testing correction.','Shirt/Toptee fresh encoding baseline compared to stored ranks with 0.5 pp tolerance; remote checkpoint hash unavailable.','Random control single seed; no claims of general superiority from one seed.','No AST or IVS/VTE changes.','Cached retrieval comparisons; not end-to-end latency.']})
 # Archive results only, not multi-GB image or intermediate feature caches.
 return finish()

def finish():
 import zipfile
 target=Path(str(OUT)+'_results.zip')
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in OUT.iterdir():
   if p.is_file() and p.suffix in ('.csv','.json'):z.write(p,p.name)
  z.write(__file__,Path(__file__).name)
 print('Results:',target,flush=True);return target

if __name__=='__main__':
 from IPython.display import display,FileLink
 display(FileLink(str(run())))
