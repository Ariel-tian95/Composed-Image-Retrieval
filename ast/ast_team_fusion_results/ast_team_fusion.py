"""Frozen score-level integration of Context-I2W, ASML, and V6 penalty-only AST.
Run in the existing Kaggle ASML session. Optional team exports: team_<cat>.npz.
No FashionIQ tuning, no GPU required, no training. Partial results are clearly labelled.
"""
from pathlib import Path
import json, sys, time, hashlib, zipfile
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

W=Path('/kaggle/working'); D=W/'ast_metric_validation'; O=W/'ast_team_fusion'
CATS=('dress','shirt','toptee'); ATTRS=('sleeve','color','neckline')
LAM=.10; ALPHA=1.5; PENALTY=.005; TOPK=100; SEED=20261213; NBOOT=3000
TEAM_EXPECTED={'dress':{'visual':(25.53,48.49),'team':(26.97,49.78)},'shirt':{'visual':(31.89,51.42),'team':(32.34,51.72)},'toptee':{'visual':(32.69,55.07),'team':(33.30,55.99)}}
GATES={'sleeve':{'Long Sleeved':.70,'Sleeveless':.70},'color':{},'neckline':{}}

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def metrics(r):
 r=np.asarray(r);return {'n':len(r),**{f'R@{k}':float(100*np.mean(r<=k)) for k in (1,5,10,50,100)},'MRR':float(np.mean(1/r))}
def sort_scores(s):return torch.argsort(torch.from_numpy(np.ascontiguousarray(np.float32(1)-s)),dim=1).numpy()

def rank_only(s,t):return np.argmax(sort_scores(s)==t[:,None],axis=1)+1

def rank_penalty(s,t,caps,ids,ast):
 # The runtime inspection sees only reference, text and candidates. t is used for metrics AFTER ranking.
 order=sort_scores(s);base=np.argmax(order==t[:,None],axis=1)+1;new=base.copy()
 top=order[:,:min(TOPK,len(ids))]; audits=[]
 for i,c in enumerate(caps):
  ii=top[i]; vals=s[i,ii].astype(np.float64)
  bad,ops,reasons,_=ast.inspect(c['candidate'],[ids[j] for j in ii],c['captions'])
  dist=(np.float32(1)-vals.astype(np.float32)).astype(np.float64)
  # same stable distance convention as the corrected V6; at most one .005 deduction.
  assert np.all(dist[1:]>=dist[:-1]); order2=np.argsort(dist+PENALTY*bad,kind='stable')
  assert np.all(vals-PENALTY*bad<=vals)
  if base[i]<=len(ii):new[i]=int(np.flatnonzero(order2==base[i]-1)[0])+1
  audits.append({'parsed':bool(ops),'penalized':int(bad.sum()),'target_penalized':bool(bad[base[i]-1]) if base[i]<=len(ii) else False,'operations':json.dumps(ops,ensure_ascii=False),'violations':json.dumps(reasons,ensure_ascii=False)})
 assert np.array_equal(base[base>len(top[0])],new[base>len(top[0])])
 assert np.array_equal(base<=len(top[0]),new<=len(top[0]))
 assert all(a['penalized'] or b==n for a,b,n in zip(audits,base,new))
 return base,new,audits

def find_export(cat):
 # Prefer explicit path; refuse ambiguous duplicates instead of silently selecting a run.
 exact=W/'team_scores'/f'team_{cat}.npz'
 if exact.is_file():return exact
 paths=sorted(Path('/kaggle/input').rglob(f'team_{cat}.npz'))
 if len(paths)>1:raise ValueError(f'Multiple {cat} exports: copy the intended one to {exact}')
 return paths[0] if paths else None

def load_team(path,ids,caps,cat):
 # Exact query order required. Gallery columns may be reordered by exact ID.
 with np.load(path,allow_pickle=False) as z:
  meta=json.loads(str(z['metadata'].item())); other_ids=z['gallery_ids'].astype(str).tolist()
  rows=json.loads(str(z['captions_json'].item()))
  expected=[{'candidate':str(c['candidate']),'target':str(c['target']),'captions':list(c['captions'])} for c in caps]
  assert rows==expected, f'{cat}: query metadata/order mismatch; export using exact score row order'
  assert meta['category']==cat and meta['schema']=='team_score_v1'
  assert meta['source_commit']=='c17af8ab538b634efe5a9c7f48cad6b0c645f6f6', 'Unexpected teammate source commit'
  assert len(set(other_ids))==len(other_ids) and set(other_ids)==set(ids),f'{cat}: gallery mismatch'
  lookup={x:i for i,x in enumerate(other_ids)};perm=[lookup[x] for x in ids]
  arrays={}
  for key in ('visual','team'):
   if key not in z.files:continue
   a=z[key];assert a.shape==(len(caps),len(ids)) and np.isfinite(a).all()
   assert np.max(np.abs(a))<=1.001, 'Expected original cosine convex-combination scores, not ranks or distances'
   arrays[key]=a[:,perm].astype(np.float32,copy=False)
  assert arrays,'No score matrix in export'
 return arrays,meta

def grouped_ci(parts,k,seed=SEED,B=NBOOT):
 # Equal category weights; resample reference clusters jointly across categories.
 refs=np.concatenate([p[0] for p in parts]);_,inv=np.unique(refs,return_inverse=True);n=inv.max()+1
 cnt=[];num=[];obs=[];st=0
 for r,a,b in parts:
  ix=inv[st:st+len(r)];st+=len(r);d=(a<=k).astype(float)-(b<=k).astype(float)
  cnt.append(np.bincount(ix,minlength=n));num.append(np.bincount(ix,weights=d,minlength=n));obs.append(100*d.mean())
 cnt=np.array(cnt);num=np.array(num);rng=np.random.default_rng(seed);out=[]
 for _ in range(B):
  ix=rng.integers(n,size=n);den=cnt[:,ix].sum(1)
  if np.all(den):out.append(100*np.mean(num[:,ix].sum(1)/den))
 lo,hi=np.quantile(out,[.025,.975]);return float(np.mean(obs)),float(lo),float(hi)

def run():
 import joblib
 O.mkdir(exist_ok=True);sys.path.insert(0,str(W))
 import ast_metric_validation as m
 import ast_fashioniq_dress as prev
 import ast_penalty_v6 as p6
 p6.selftest();torch.set_num_threads(min(torch.get_num_threads(),4))
 assert (D/'summary.json').is_file(),'Complete ASML first; feature cache is required.'
 sig=read(D/'signature.json');assert sig['script']==sha(m.__file__) and sig['commit']==prev.COMMIT
 checks={r['category']:r for r in read(D/'baseline_checks.json')}
 assert all(checks[c]['pass'] for c in CATS)
 res=W/'ast_final_v4'/'results';pack_path=res/'selected_models.joblib';assert sha(pack_path)==sig['factors']
 pack=joblib.load(pack_path);U=m.basis(np.concatenate([m.basis(pack[a]['family_best']['label']['W']) for a in ATTRS],axis=1));assert U.shape==(768,9)
 RU=m.basis(np.random.default_rng(SEED).normal(size=U.shape))
 v5,states,_,_,prov=prev.load_ast(W);report=read(res/'summary.json');rows=read(res/'manifest.json');splits=read(res/'split_ids.json')
 assert {k:v for k,v in report['feature_provenance'].items() if k!='rows'}=={k:v for k,v in prov.items() if k!='rows'}
 assert sig['checkpoint']==prov['clip_sha']
 g4=v5.cache_globals(W/'ast_final_v4',report,rows);_,h4=v5.encode_states(g4,states)
 gates,gdf=p6.confidence_gates(h4,rows,splits['validation'],states);assert gates==GATES, f'Frozen V6 gates changed: {gates}'
 gdf.to_csv(O/'v6_gates.csv',index=False)
 config={'asml_signature':sig,'v6_gate':gates,'alpha':ALPHA,'lambda_primary':LAM,'penalty':PENALTY,'topk':TOPK,'random_seed':SEED,'team_commit':prev.COMMIT,'bootstrap':NBOOT,'script':sha(__file__)}
 write(O/'config.json',config)
 allrows=[];frames={};status={};complement=[];cost=[]
 for cat in CATS:
  st=time.perf_counter();d=D/cat
  if cat=='dress':
   c=prev.fetch_cache(W/'ast_fashioniq_cache_dress');ids=read(c/'dress_gallery_ids.json');caps=read(c/'cap.dress.val.json');G=np.load(c/'dress_gallery_features.npy').astype(np.float32);Q=np.load(c/'dress_query_features.npy').astype(np.float32)
  else:
   ids=read(d/'gallery_ids.json');caps=read(d/'captions.json');G=np.load(d/'gallery.npy').astype(np.float32);Q=np.load(d/'query.npy').astype(np.float32)
  ids=list(map(str,ids));M=np.load(d/'mix.npy').astype(np.float32);lookup={x:i for i,x in enumerate(ids)};t=np.array([lookup[str(c['target'])] for c in caps]);refs=np.array([str(c['candidate']) for c in caps]);assert len(lookup)==len(G)==len(ids)
  assert G.shape==(len(ids),768) and Q.shape==M.shape==(len(caps),768)
  assert all(np.isfinite(x).all() for x in (G,Q,M))
  old=pd.read_csv(D/f'{cat}_query_audit.csv',dtype={'reference_id':str,'target_id':str});assert old.reference_id.tolist()==refs.tolist() and old.target_id.tolist()==[str(c['target']) for c in caps];assert all(json.loads(a)==c['captions'] for a,c in zip(old.captions,caps))
  assert np.array_equal(m.ranks(Q,G,t),old.i2w_B0.to_numpy())
  assert np.array_equal(m.ranks(m.union_transform(M,U,ALPHA),m.union_transform(G,U,ALPHA),t),old['mix_fixed_shared_1.5'].to_numpy())
  _,h=v5.encode_states(G,states);ast=p6.PenaltyAST(ids,states,h,gates)
  gg=m.union_transform(G,U,ALPHA);mm=m.union_transform(M,U,ALPHA);rg=m.union_transform(G,RU,ALPHA);rm=m.union_transform(M,RU,ALPHA)
  status[cat]={'team_export':None,'available':['i2w']};team={}
  path=find_export(cat)
  if path:
   team,meta=load_team(path,ids,caps,cat)
   for key,a in team.items():
    rr=[]
    for i in range(0,len(caps),128):rr.extend(rank_only(a[i:i+128],t[i:i+128]))
    mt=metrics(rr);gap=max(abs(mt['R@10']-TEAM_EXPECTED[cat][key][0]),abs(mt['R@50']-TEAM_EXPECTED[cat][key][1]))
    assert gap<=.10,f'{cat}/{key}: teammate reproduction failed: {mt}; expected {TEAM_EXPECTED[cat][key]}'
    status[cat][key+'_reproduced']=mt
   status[cat].update({'team_export':str(path),'sha256':sha(path),'metadata':meta,'available':['i2w',*team]})
  else:print(cat,'No teammate score export: running I2W integration only.',flush=True)
  data={'reference_id':refs,'target_id':[str(c['target']) for c in caps],'captions':[json.dumps(c['captions'],ensure_ascii=False) for c in caps]};col={};aud=[]
  for i in range(0,len(caps),128):
   sl=slice(i,i+128);bt=t[sl];cc=caps[sl]
   # Matrix products use cached unit CLIP vectors; no new encoding.
   def dot(x,y):return (torch.from_numpy(np.ascontiguousarray(x[sl]))@torch.from_numpy(np.ascontiguousarray(y)).T).numpy()
   base=dot(Q,G); mix=dot(M,G); asml=dot(mm,gg); random=dot(rm,rg)
   arms={'mix':mix,'asml':asml}
   mains={'i2w':base,**{k:v[sl] for k,v in team.items()}}
   for prefix,S in mains.items():
    arms[prefix]=S
    arms[prefix+'_plain_mix']=(1-LAM)*S+LAM*mix
    arms[prefix+'_asml']=(1-LAM)*S+LAM*asml
    arms[prefix+'_random']=(1-LAM)*S+LAM*random
    # Secondary sensitivity only; no choice based on FashionIQ outcomes.
    for lam in (.05,.15,.25):arms[f'{prefix}_asml_w{lam:g}']=(1-lam)*S+lam*asml
   for name,S in arms.items():
    if name in mains or any(name==p+'_asml' for p in mains):
     r,rp,a=rank_penalty(S,bt,cc,ids,ast);col.setdefault(name+'_ast',[]).extend(rp.tolist())
     for j,row in enumerate(a):aud.append({'category':cat,'query_index':i+j,'arm':name,**row})
    else:r=rank_only(S,bt)
    col.setdefault(name,[]).extend(r.tolist())
  assert np.array_equal(col['i2w'],old.i2w_B0.to_numpy()), 'Integrated baseline differs from ASML cache'
  assert np.array_equal(col['asml'],old['mix_fixed_shared_1.5'].to_numpy()), 'Integrated ASML baseline differs from prior result'
  fr=pd.DataFrame({**data,**col});frames[cat]=fr;fr.to_csv(O/f'{cat}_query_ranks.csv',index=False);pd.DataFrame(aud).to_csv(O/f'{cat}_ast_audit.csv',index=False)
  for name,rr in col.items():
   r=np.asarray(rr);pfx=name.split('_')[0];ref=col[pfx] if pfx in ('i2w','visual','team') else col['i2w'];b=np.asarray(ref)
   allrows.append({'category':cat,'arm':name,'comparison':pfx if pfx in ('i2w','visual','team') else 'i2w',**metrics(r),**{f'delta_R{k}_pp':float(100*((r<=k).mean()-(b<=k).mean())) for k in (10,50,100)}})
  for prefix in mains:
   for arm in ('mix','asml',prefix+'_asml',prefix+'_ast',prefix+'_asml_ast'):
    for k in (10,50,100):
     a=fr[arm].to_numpy()<=k;b=fr[prefix].to_numpy()<=k
     complement.append({'category':cat,'main':prefix,'arm':arm,'k':k,'rescued':int((a&~b).sum()),'lost':int((~a&b).sum()),'both_hit':int((a&b).sum()),'oracle_union_pct':float(100*(a|b).mean())})
  cost.append({'category':cat,'elapsed_cached_analysis_sec':time.perf_counter()-st})
  pd.DataFrame(allrows).to_csv(O/'category_metrics.csv',index=False);write(O/'status.json',status)
  print(cat,pd.DataFrame(allrows).query('category==@cat')[['arm','R@10','R@50']].round(4).to_string(index=False),flush=True)
 df=pd.DataFrame(allrows);macro=[];cis=[]
 for prefix in ('i2w','visual','team'):
  available=[c for c in CATS if prefix in frames[c]]
  if not available:continue
  for scope,catset in [('all_three',CATS),('shirt_toptee',('shirt','toptee'))]:
   if not set(catset)<=set(available):continue
   for arm in sorted(set.intersection(*[set(frames[c].columns) for c in catset])):
    if arm!=prefix and not arm.startswith(prefix+'_'):continue
    s=df[(df.arm==arm)&df.category.isin(catset)];macro.append({'scope':scope,'main':prefix,'arm':arm,**{k:float(s[k].mean()) for k in ('R@1','R@5','R@10','R@50','R@100','MRR','delta_R10_pp','delta_R50_pp','delta_R100_pp')}})
   for arm,b in [(prefix+'_plain_mix',prefix),(prefix+'_asml',prefix),(prefix+'_asml',prefix+'_plain_mix'),(prefix+'_asml',prefix+'_random'),(prefix+'_ast',prefix),(prefix+'_asml_ast',prefix+'_asml'),(prefix+'_asml_ast',prefix)]:
    for k in (10,50,100):
     parts=[(frames[c].reference_id.to_numpy(),frames[c][arm].to_numpy(),frames[c][b].to_numpy()) for c in catset]
     delta,lo,hi=grouped_ci(parts,k);cis.append({'scope':scope,'main':prefix,'arm':arm,'comparison':b,'k':k,'delta_pp':delta,'lo_pp':lo,'hi_pp':hi})
 pd.DataFrame(macro).to_csv(O/'macro_metrics.csv',index=False);pd.DataFrame(cis).to_csv(O/'bootstrap.csv',index=False);pd.DataFrame(complement).to_csv(O/'complementarity.csv',index=False);pd.DataFrame(cost).to_csv(O/'runtime_cached_analysis.csv',index=False)
 full=all('team' in status[c]['available'] for c in CATS)
 write(O/'summary.json',{'full_team_complete':full,'status':status,'limitations':['ASML fixed alpha 1.5 and fusion lambda .10 are frozen exploratory choices; no fitting on FashionIQ. All categories already inspected in earlier research, not independent confirmation.','Sensitivity weights are descriptive only.','AST V6 gates fitted on external iMaterialist; confidence not calibrated on FashionIQ; only two sleeve classes enabled. Top100 membership fixed by each arm; no bonus, no accumulation.','Team export must be supplied in original score units; reproduced against reported Recall tolerance .10 pp, not byte-exact identity.','Reference-group bootstrap descriptive; no multiple-testing correction.','Timing is cached analysis (including metrics), not end-to-end latency.']})
 z=W/'ast_team_fusion_results.zip'
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
  for p in O.glob('*'):
   if p.suffix in ('.csv','.json'):f.write(p,p.name)
  f.write(__file__,Path(__file__).name)
 print('Full team integration complete:',full,flush=True);return z

if __name__=='__main__':
 from IPython.display import display,FileLink
 with threadpool_limits(limits=4):display(FileLink(str(run())))
