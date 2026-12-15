# Append in a NEW Kaggle code cell AFTER AST_Metric_Validation.
# Frozen post-evaluation: no training, no new image/text encoding, no target-label tuning.
from pathlib import Path
import json, sys, zipfile
import numpy as np
import pandas as pd
import torch, joblib
from threadpoolctl import threadpool_limits
from IPython.display import display, FileLink
W=Path('/kaggle/working'); D=W/'ast_metric_validation'; O=W/'ast_metric_followup'
O.mkdir(exist_ok=True); sys.path.insert(0,str(W))
import ast_metric_validation as m
import ast_attribute_ivs_v8 as v8
CATS=('shirt','toptee'); ATTRS=('sleeve','color','neckline')
PRIMARY={'i2w':'fixed_query_1.5','mix':'fixed_shared_1.5'}
SEEDS=tuple(range(20261213,20261223)); NBOOT=3000

def read(p): return json.loads(p.read_text())
def write(p,d): p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf-8')
def check():
    assert (D/'summary.json').is_file(), 'ASML has not finished successfully. Run/resume the previous cell first.'
    assert set(CATS).issubset(read(D/'summary.json')['categories'])
    checks={r['category']:r for r in read(D/'baseline_checks.json')}
    assert all(checks.get(c,{}).get('pass') for c in CATS), 'Baseline check failed or incomplete.'
    sig=read(D/'signature.json')
    f=W/'ast_final_v4'/'results'/'selected_models.joblib'
    assert sig['factors']==v8.sha(f) and sig['script']==v8.sha(Path(m.__file__)), 'ASML provenance mismatch.'
    return f,sig

def grouped_ci(parts,k,seed=20261213,B=NBOOT,other=False):
    # Resample unique reference IDs jointly across categories (including shared IDs).
    # Equal weight per category; repeated queries within reference stay together.
    allrefs=np.concatenate([p[0] for p in parts]); _,ix=np.unique(allrefs,return_inverse=True)
    n=int(ix.max())+1; off=0; cnt=[]; num=[]; observed=[]
    for refs,a,b in parts:
        g=ix[off:off+len(refs)]; off+=len(refs)
        d=(a<=k).astype(float)-(b<=k).astype(float)
        cnt.append(np.bincount(g,minlength=n)); num.append(np.bincount(g,weights=d,minlength=n)); observed.append(d.mean()*100)
    cnt=np.asarray(cnt);num=np.asarray(num);rng=np.random.default_rng(seed);vals=[]
    for _ in range(B):
        draw=rng.integers(0,n,n);den=cnt[:,draw].sum(1)
        if np.all(den): vals.append(float(100*np.mean(num[:,draw].sum(1)/den)))
    lo,hi=np.quantile(vals,[.025,.975]);return float(np.mean(observed)),float(lo),float(hi)

def run_followup():
    f,sig=check();pack=joblib.load(f); bases=[m.basis(pack[a]['family_best']['label']['W']) for a in ATTRS]
    U=m.basis(np.concatenate(bases,axis=1)); assert U.shape[1]==read(D/'summary.json')['union_rank']
    config={'asml_signature':sig,'seeds':list(SEEDS),'bootstrap':NBOOT,'categories':list(CATS),'primary':PRIMARY,'scale':1.5}
    cp=O/'config.json'
    if cp.exists(): assert read(cp)==config,'Follow-up configuration changed; rename output folder first.'
    write(cp,config)
    torch.set_num_threads(min(4,torch.get_num_threads())); metrics=[]; frames={}
    with threadpool_limits(limits=4):
        for cat in CATS:
            d=D/cat; G=np.load(d/'gallery.npy').astype(np.float32); ids=read(d/'gallery_ids.json'); caps=read(d/'captions.json')
            audit=pd.read_csv(D/f'{cat}_query_audit.csv',dtype={'reference_id':str,'target_id':str})
            assert audit.reference_id.tolist()==[str(c['candidate']) for c in caps]
            assert audit.target_id.tolist()==[str(c['target']) for c in caps]
            idx={x:i for i,x in enumerate(ids)}; t=np.array([idx[c['target']] for c in caps]); assert len(idx)==len(G)
            for kind,filename in [('i2w','query.npy'),('mix','mix.npy')]:
                X=np.load(d/filename).astype(np.float32);base=audit[kind+'_B0'].to_numpy(int);full=audit[kind+'_'+PRIMARY[kind]].to_numpy(int)
                assert np.array_equal(m.ranks(X,G,t),base),'Cached baseline mismatch'
                def eval_u(u):
                    q=m.union_transform(X,u,1.5);g=G if kind=='i2w' else m.union_transform(G,u,1.5)
                    return m.ranks(q,g,t)
                assert np.array_equal(eval_u(U),full),'Primary fixed-arm mismatch'
                data={'reference_id':audit.reference_id.to_numpy(),'target_id':audit.target_id.to_numpy(),'B0':base,'attribute_full':full}
                for seed in SEEDS:
                    name=f'random_{seed}'; p=O/f'{cat}_{kind}_{name}.npy'
                    if p.exists(): r=np.load(p)
                    else:
                        r=eval_u(m.basis(np.random.default_rng(seed).normal(size=U.shape)));np.save(p,r)
                    assert r.shape==base.shape; data[name]=r
                    print(cat,kind,name,flush=True)
                for j,a in enumerate(ATTRS):
                    name='without_'+a; p=O/f'{cat}_{kind}_{name}.npy'
                    if p.exists(): r=np.load(p)
                    else:
                        r=eval_u(m.basis(np.concatenate([u for i,u in enumerate(bases) if i!=j],axis=1)));np.save(p,r)
                    assert r.shape==base.shape;data[name]=r
                fr=pd.DataFrame(data);fr.to_csv(O/f'{cat}_{kind}_ranks.csv',index=False);frames[cat,kind]=fr
                for arm in [c for c in fr if c not in ('reference_id','target_id')]:
                    r=fr[arm].to_numpy();metrics.append({'category':cat,'query_type':kind,'method':arm,**v8.metrics(r),'delta_R10_pp':float(100*((r<=10).mean()-(base<=10).mean())),'delta_R50_pp':float(100*((r<=50).mean()-(base<=50).mean()))})
    pd.DataFrame(metrics).to_csv(O/'category_metrics.csv',index=False)
    df=pd.DataFrame(metrics); macro=df.groupby(['query_type','method'],as_index=False)[['R@10','R@50','R@100','MRR','delta_R10_pp','delta_R50_pp']].mean();macro.to_csv(O/'macro_metrics.csv',index=False)
    cis=[];decisions={}
    for kind in PRIMARY:
        def parts(a,b):return [(frames[c,kind].reference_id.to_numpy(),frames[c,kind][a].to_numpy(),frames[c,kind][b].to_numpy()) for c in CATS]
        for arm in ['attribute_full']+['without_'+a for a in ATTRS]:
            for k in (10,50,100):
                delta,lo,hi=grouped_ci(parts(arm,'B0'),k);cis.append({'query_type':kind,'method':arm,'comparison':'B0','k':k,'delta_pp':delta,'lo_pp':lo,'hi_pp':hi})
                if arm!='attribute_full':
                    delta,lo,hi=grouped_ci(parts('attribute_full',arm),k);cis.append({'query_type':kind,'method':'attribute_full','comparison':arm,'k':k,'delta_pp':delta,'lo_pp':lo,'hi_pp':hi})
        a=macro[(macro.query_type==kind)&(macro.method=='attribute_full')].iloc[0]; r=macro[(macro.query_type==kind)&macro.method.str.startswith('random_')]
        stats={}
        for k in (10,50):
            col=f'delta_R{k}_pp'; d=float(a[col]); rr=r[col].to_numpy(); row=next(x for x in cis if x['query_type']==kind and x['method']=='attribute_full' and x['comparison']=='B0' and x['k']==k)
            stats[str(k)]={'delta_pp':d,'ci95_pp':[row['lo_pp'],row['hi_pp']],'random_mean_pp':float(rr.mean()),'random_min_pp':float(rr.min()),'random_max_pp':float(rr.max()),'random_seeds_below_attribute':int((rr<d).sum())}
        # Descriptive decision rule, not a significance test or model selection.
        passed=all(s['ci95_pp'][0]>0 and s['random_seeds_below_attribute']>=9 for s in stats.values())
        decisions[kind]={'primary':PRIMARY[kind],'metrics':stats,'decision':'positive_replication_freeze_and_report' if passed else 'inconclusive_or_negative_stop_tuning_on_this_benchmark'}
    pd.DataFrame(cis).to_csv(O/'heldout_cluster_bootstrap.csv',index=False)
    write(O/'decision.json',{'decisions':decisions,'limitations':['Shirt/Toptee are categories of FashionIQ, not independent datasets.','Descriptive 95% intervals, no multiplicity correction; 10 random seeds are sensitivity controls, not a formal p-value.','Leave-one-attribute-out changes rank/dimension; diagnostic only.','No training or FashionIQ-driven parameter selection.','The primary arms were fixed after prior Dress exploration. Further adaptive changes require new independent evaluation.']})
    z=W/'ast_metric_followup_results.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as out:
        for p in O.glob('*'):
            if p.suffix in ('.csv','.json'):out.write(p,p.name)
        for p in D.glob('*'):
            if p.suffix in ('.csv','.json'):out.write(p,'asml/'+p.name)
        out.write(Path(m.__file__),'asml/ast_metric_validation.py')
        if (W/'ast_metric_followup.py').exists():out.write(W/'ast_metric_followup.py','ast_metric_followup.py')
    print(json.dumps(decisions,indent=2,ensure_ascii=False));display(FileLink(str(z)))

run_followup()
