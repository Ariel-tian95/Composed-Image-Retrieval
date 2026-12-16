"""Frozen protocol: geometry, selection, holdout, optional matched controls."""
import csv
import numpy as np
from pathlib import Path
from .io_utils import CATS,BASE,CHECKPOINT,read,save,digest,source_files,verify_features,split,check_protocol
from .math_ops import unit,orth,project,soft_direction,match_norm,random_bases,edit_visual,query_edit,slerp,ranks


def hits(r):
    r=np.asarray(r)
    if r.ndim==1:r=r[:,None]
    return (r[:,:,None]<=np.array([10,50])).mean(1)*100


def macro(parts):
    return np.mean([hits(parts[c]).mean(0) for c in CATS],axis=0)


def clustered(deltas,refs,seed,reps):
    # Shared reference IDs retain a common multiplicity across categories.
    clusters={}
    for j,c in enumerate(CATS):
        for d,r in zip(deltas[c],refs[c],strict=True):
            a=clusters.setdefault(r,np.zeros((3,3)))
            a[j,:2]+=d; a[j,2]+=1
    strata={}
    for a in clusters.values():
        strata.setdefault(tuple(np.flatnonzero(a[:,2])),[]).append(a)
    rng=np.random.default_rng(seed); total=np.zeros((reps,3,3))
    for members,rows in sorted(strata.items()):
        arr=np.stack(rows)[:,members,:]; n=len(arr)
        for i in range(0,reps,64):
            ix=rng.integers(n,size=(min(64,reps-i),n))
            total[i:i+len(ix),members,:]+=arr[ix].sum(1)
    return np.percentile((total[:,:,:2]/total[:,:,2:]).mean(1),[2.5,97.5],axis=0).T.tolist()


def load_bundle(path,allow_simulated=False):
    path=Path(path); m=read(path/'manifest.json'); cfg=m['config'];check_protocol(cfg)
    if m['kind']!='formal' and not (allow_simulated and m['kind']=='synthetic'):
        raise ValueError('not a formal prepared bundle')
    if m['source']!=source_files():raise ValueError('source changed; prepare again')
    if m['kind']=='formal' and (m['base']!=BASE or m['checkpoint']!=CHECKPOINT or m['space']['projection']!='CLIP-final-shared' or m['space']['dim']!=768 or m['space']['checkpoint']!=CHECKPOINT):raise ValueError('feature provenance mismatch')
    required={'bases.npz','spectra.json',*[f'{c}.{ext}' for c in CATS for ext in ('json','npz')]}
    if not required<=set(m['files']):raise ValueError('incomplete bundle manifest')
    # Optional visual diagnostics are evidence, not an unverified sidecar.
    diagnostic='visual_alignment.json'
    if (path/diagnostic).exists() != (diagnostic in m['files']):
        raise ValueError('visual alignment manifest mismatch')
    for name,sha in m['files'].items():
        if Path(name).name!=name or not (path/name).is_file() or digest(path/name)!=sha:raise ValueError('bundle checksum: '+name)
    data={}; dimension=m['space']['dim']; names=list(cfg['concepts'])
    with np.load(path/'bases.npz',allow_pickle=False) as z:
        bases=[z[k].astype('f') for k in names]
    for b in bases:
        if b.ndim!=2 or b.shape[0]!=dimension or not 1<=b.shape[1]<=cfg['rank_cap'] or not np.allclose(b.T@b,np.eye(b.shape[1]),atol=1e-5):raise ValueError('nonorthonormal basis')
    for c in CATS:
        meta=read(path/f'{c}.json'); ids,rows=meta['ids'],meta['rows']; n=len(rows)
        if [n,len(ids)]!=cfg['counts'][c] or len(set(ids))!=len(ids) or len({r['id'] for r in rows})!=n:raise ValueError('data identity')
        with np.load(path/f'{c}.npz',allow_pickle=False) as z:
            a={k:z[k] for k in ('g','q','t','d','targets','indices')}
            if 'e6_ranks' in z.files:
                rr=z['e6_ranks']
                if rr.shape!=(n,) or not np.issubdtype(rr.dtype,np.integer) or np.any(rr<1) or np.any(rr>len(ids)):raise ValueError('invalid optional E6 ranks')
                a['e6_ranks']=rr
        for k,nr in [('g',len(ids)),('q',n),('t',n)]:a[k]=verify_features(a[k],(nr,dimension))
        if a['d'].shape!=(n,dimension) or not np.isfinite(a['d']).all():raise ValueError('invalid continuous directions')
        for key in ('indices','targets'):
            if a[key].shape!=(n,) or not np.issubdtype(a[key].dtype,np.integer) or np.any(a[key]<0) or np.any(a[key]>=len(ids)):raise ValueError('invalid index '+key)
        if np.any(a['indices']==a['targets']):raise ValueError('identical reference and target')
        for i,r in enumerate(rows):
            if r['cat']!=c or r['id']!=f'{c}-{i}' or r['ref']!=ids[a['indices'][i]] or r['split']!=split(r['ref'],cfg):raise ValueError('row or split mismatch')
        if {r['split'] for r in rows}!={'select','eval'}:raise ValueError('empty split')
        data[c]={**a,'rows':rows,'ids':ids}
    return m,data,bases,names


def geometry(data,bases,names,cfg):
    u,_=orth(np.concatenate(bases,axis=1)); out={'ranks':dict(zip(names,[b.shape[1] for b in bases])),'union_rank':u.shape[1],'overlap':{},'categories':{}}
    for i,a in enumerate(bases):
        for j,b in enumerate(bases):out['overlap'][names[i]+'/'+names[j]]=float(np.linalg.norm(a.T@b,'fro')**2/min(a.shape[1],b.shape[1]))
    for c,z in data.items():
        v=z['g'][z['indices']]; d,w=soft_direction(z['d'],bases); pre=v+cfg['fallback_lambda']*d; changed=edit_visual(v,d,cfg['fallback_lambda'])
        complement=pre-v-project(pre-v,u)
        out['categories'][c]={'n':len(v),'nonzero_update':int((np.linalg.norm(d,axis=1)>1e-8).sum()),'mean_gate':dict(zip(names,w.mean(0).astype(float).tolist())),'mean_update_norm':float(np.linalg.norm(d,axis=1).mean()),'max_pre_normalization_complement_change':float(np.linalg.norm(complement,axis=1).max()),'mean_visual_cosine':float((v*changed).sum(1).mean()),'gallery_mean_projected_energy':float(np.mean(np.sum((z['g']@u)**2,axis=1)))}
    return out


def freeze_weight(method, records, cfg):
    """Plain controls always use their own best selection weight, including 0.

    Preserve the predeclared nonzero confirmation for semantic arms with
    no positive selection gain. Fixed-parameter arms remain separate.
    """
    best=max(records,key=lambda x:(x['recall'][0],x['recall'][1],-x['weight']))
    positive=any(x['gain_r10_pp']>0 and x['weight']!=0 for x in records)
    fallback=method in ('A_semantic','B_semantic') and not positive
    return {'weight':cfg['fallback_lambda'] if fallback else best['weight'],
            'selection_best_weight':best['weight'],
            'selection_positive':positive,'fallback':fallback}


class Experiment:
    def __init__(self,prepared,out,device='cpu',allow_simulated=False):
        self.prepared=Path(prepared);self.out=Path(out);self.device=device
        self.m,self.data,self.bases,self.names=load_bundle(prepared,allow_simulated)
        self.cfg=self.m['config']; self.out.mkdir(parents=True,exist_ok=True)
        identity={'manifest_sha':digest(self.prepared/'manifest.json'),'device':device,'source':source_files(),'kind':self.m['kind']}
        p=self.out/'run_identity.json'
        if p.exists() and read(p)!=identity:raise ValueError('run identity changed: use fresh output')
        save(p,identity)
        self.result={'kind':self.m['kind'],'identity':identity,'search':{},'metrics':{},'decisions':{},'status':'RUNNING','config':self.cfg}
        self.held={}

    def flush(self):save(self.out/'results.json',self.result)

    def trial(self,method,subset,w=0,seed=0):
        key=f'{subset}_{method}_{w}_{seed}'
        p=self.out/'trials'/(key+'.json')
        if p.exists():
            doc=read(p); rr=doc['ranks']
            import hashlib,json
            if doc['sha']!=hashlib.sha256(json.dumps(rr,sort_keys=True).encode()).hexdigest():raise ValueError('trial corrupted')
            ans={c:np.asarray(rr[c],dtype=np.int64) for c in CATS}
            for c in CATS:
                n=sum(r['split']==subset for r in self.data[c]['rows'])
                if ans[c].shape!=(n,) or np.any(ans[c]<1) or np.any(ans[c]>len(self.data[c]['g'])):raise ValueError('trial alignment')
            return ans
        ans={}
        for c,z in self.data.items():
            ix=np.array([i for i,r in enumerate(z['rows']) if r['split']==subset]); v=z['g'][z['indices'][ix]];t=z['t'][ix];q=z['q'][ix];d=z['d'][ix]
            if method=='Image':x=v
            elif method=='A0':x=unit(v+t)
            elif method=='A1':x=slerp(v,t,w)
            elif method=='B0':x=q
            else:
                semantic,_=soft_direction(d,self.bases)
                if method.endswith('_plain'):delta=d
                elif method.endswith('_fullmatched'):delta=match_norm(d,semantic)
                elif method.endswith('_uniform'):delta=match_norm(soft_direction(d,self.bases,True)[0],semantic)
                elif method.endswith('_random'):delta=match_norm(soft_direction(d,random_bases(self.bases,seed+CATS.index(c)))[0],semantic)
                elif method.endswith('_shuffle'):
                    if len(d)<2:raise ValueError('need >=2 queries for shuffle')
                    # Use a nonzero cyclic shift of fixed random ordering, within split/category.
                    order=np.random.default_rng(seed+CATS.index(c)).permutation(len(d)); perm=np.empty(len(d),int);perm[order]=np.roll(order,1)
                    delta=match_norm(semantic[perm],semantic)
                elif method.endswith('_reverse'):delta=-semantic
                elif method.endswith('_semantic'):delta=semantic
                else:raise ValueError('unknown method '+method)
                x=query_edit(v,t,q,delta,w,method[0])
            ans[c]=ranks(x,z['g'],z['targets'][ix],self.cfg['score_batch'],self.device)
        import hashlib,json
        rr={c:r.tolist() for c,r in ans.items()};save(p,{'ranks':rr,'sha':hashlib.sha256(json.dumps(rr,sort_keys=True).encode()).hexdigest()})
        return ans

    def compare(self,parts,base):
        delta={c:hits(parts[c])-hits(base[c]) for c in CATS}
        refs={c:[r['ref'] for r in self.data[c]['rows'] if r['split']=='eval'] for c in CATS}
        return {'recall':macro(parts).tolist(),'gain_pp':np.mean([d.mean(0) for d in delta.values()],axis=0).tolist(),'ci95':clustered(delta,refs,self.cfg['seed'],self.cfg['bootstrap']),'categories':{c:{'n':len(parts[c]),'recall':hits(parts[c]).mean(0).tolist(),'gain_pp':delta[c].mean(0).tolist()} for c in CATS}}

    def audit_baseline(self):
        result={}
        for c,z in self.data.items():
            r=ranks(z['q'],z['g'],z['targets'],self.cfg['score_batch'],self.device);score=hits(r).mean(0);expected=self.cfg['historical_B0'][c]
            result[c]={'actual':score.tolist(),'expected':expected,'gap_pp':float(np.max(np.abs(score-expected)))}
        self.result['baseline_audit']=result;self.flush()
        if self.m['kind']=='formal' and max(v['gap_pp'] for v in result.values())>self.cfg['baseline_tolerance_pp']:raise ValueError('historical B0 discrepancy; inspect before full experiment')

    def stage_geometry(self):
        self.result['geometry']=geometry(self.data,self.bases,self.names,self.cfg)
        p=self.prepared/'visual_alignment.json'
        if p.exists() != (p.name in self.m['files']):raise ValueError('visual alignment manifest mismatch')
        if p.name in self.m['files'] and digest(p)!=self.m['files'][p.name]:raise ValueError('bundle checksum: '+p.name)
        self.result['geometry']['visual_alignment']=read(p) if p.name in self.m['files'] else {'status':'NOT_EVALUATED','reason':'no optional verified visual attribute cache supplied'}
        save(self.out/'geometry.json',self.result['geometry'])
        with (self.out/'geometry_queries.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['category','query_id','reference_id','direction_norm','visual_cosine',*self.names])
            for c,z in self.data.items():
                v=z['g'][z['indices']];d,weights=soft_direction(z['d'],self.bases);changed=edit_visual(v,d,self.cfg['fallback_lambda'])
                for i,r in enumerate(z['rows']):w.writerow([c,r['id'],r['ref'],float(np.linalg.norm(d[i])),float(v[i]@changed[i]),*weights[i].tolist()])
        self.flush()

    def smoke(self):
        out={}
        for c,z in self.data.items():
            ix=np.arange(min(3,len(z['rows'])));v=z['g'][z['indices'][ix]];t=z['t'][ix];q=z['q'][ix]
            d,w=soft_direction(z['d'][ix],self.bases)
            if not np.array_equal(query_edit(v,t,q,d,0,'B'),q) or not np.array_equal(query_edit(v,t,q,d,0,'A'),unit(v+t)):
                raise ValueError('smoke zero-weight failure')
            x=query_edit(v,t,q,d,self.cfg['fallback_lambda'],'B');rr=ranks(x,z['g'],z['targets'][ix],self.cfg['score_batch'],self.device)
            out[c]={'queries':len(ix),'ranks_shape':list(rr.shape),'unit_norm':bool(np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-6)),'not_a_retrieval_metric':True}
        save(self.out/'smoke.json',out)
        return out

    def run(self):
        self.stage_geometry()
        self.audit_baseline()
        baselines={k:self.trial(k,'select') for k in ('A0','B0','Image')}
        chosen={}
        for k in ('A1','A_plain','A_semantic','B_plain','B_semantic'):
            grid=self.cfg['slerp_grid'] if k=='A1' else self.cfg['lambda_grid']
            base=baselines[k[0]+'0'];b=macro(base)[0];records=[]
            for w in grid:
                p=self.trial(k,'select',w);score=macro(p)
                if w==0 and not all(np.array_equal(p[c],base[c]) for c in CATS):raise ValueError('zero weight changed baseline')
                records.append({'weight':w,'recall':score.tolist(),'gain_r10_pp':float(score[0]-b)})
                self.result['search'][k]=records;self.flush()
            chosen[k]=freeze_weight(k,records,self.cfg)
        lock=self.out/'frozen.json'
        if lock.exists() and read(lock)!=chosen:raise ValueError('selection freeze changed')
        save(lock,chosen);self.result['decisions']['frozen']=chosen;self.flush()
        # Only after all weights are frozen, read holdout ranks.
        for k in ('Image','A0','B0','A1','A_plain','A_semantic','B_plain','B_semantic'):
            self.held[k]=self.trial(k,'eval',chosen.get(k,{}).get('weight',0))
            base=self.held.get(k[0]+'0',self.held[k]);self.result['metrics'][k]=self.compare(self.held[k],base);self.flush()
        for comp in ('A0','A1','B_plain'):
            self.result['metrics']['B_semantic_vs_'+comp]=self.compare(self.held['B_semantic'],self.held[comp])
        for comp in ('Image','A1','B0','A_plain'):
            self.result['metrics']['A_semantic_vs_'+comp]=self.compare(self.held['A_semantic'],self.held[comp])
        # Predeclared fixed parameters; never selected using holdout results.
        for k in ('A1','A_plain','A_semantic','B_plain','B_semantic'):
            name=k+'_fixed'; w=self.cfg['fixed_slerp_alpha'] if k=='A1' else self.cfg['fixed_lambda']
            self.held[name]=self.trial(k,'eval',w)
            self.result['metrics'][name]=self.compare(self.held[name],self.held[k[0]+'0'])
        for route in ('A','B'):
            name=route+'_semantic_fixed'
            for comp in (route+'_plain_fixed','B0') if route=='A' else (route+'_plain_fixed',):
                self.result['metrics'][name+'_vs_'+comp]=self.compare(self.held[name],self.held[comp])
        self.result['decisions']['fixed_parameters']={'lambda':self.cfg['fixed_lambda'],'slerp_alpha':self.cfg['fixed_slerp_alpha'],'note':'No selection-set parameter choice for fixed arms; historical val reuse still applies.'}
        self.flush()
        if all('e6_ranks' in z for z in self.data.values()):
            self.held['E6']={c:z['e6_ranks'][np.array([r['split']=='eval' for r in z['rows']])] for c,z in self.data.items()}
            self.result['metrics']['E6']=self.compare(self.held['E6'],self.held['B0'])
            for name in ('A_semantic','B_semantic'):
                self.result['metrics'][name+'_vs_E6']=self.compare(self.held[name],self.held['E6'])
            self.result['decisions']['E6_comparator']='verified staged E6 scores; reporting only'
        else:self.result['decisions']['E6_comparator']='not available in all three staged caches; no cross-method superiority claim'
        b=self.result['metrics']['B_semantic'];a=self.result['metrics']['A_semantic_vs_B0']
        # Controls only for a promising route: pre-specified cost gate, not a significance claim.
        for route,primary in [('B',b),('A',a)]:
            name=route+'_semantic'; w=chosen[name]['weight']
            enabled=chosen[name]['selection_positive'] and primary['gain_pp'][0]>0 and primary['gain_pp'][1]>=self.cfg['r50_floor_pp']
            self.result['decisions'][route+'_controls']={'run':bool(enabled),'reason':'selection and holdout positive, R50 within bound' if enabled else 'cost stop: selection/holdout or R50 criterion failed'};self.flush()
            if not enabled:continue
            for control in ('fullmatched','uniform','random','shuffle','reverse'):
                k=route+'_'+control
                seeds=self.cfg['random_seeds'] if control in ('random','shuffle') else [0]
                trials=[self.trial(k,'eval',w,seed) for seed in seeds]
                self.held[k]={c:np.stack([t[c] for t in trials],axis=1) for c in CATS}
                self.result['metrics'][k]=self.compare(self.held[k],self.held[route+'0'])
                self.result['metrics'][name+'_vs_'+k]=self.compare(self.held[name],self.held[k]);self.flush()
        self.result['status']='COMPLETE';self.flush();self.export()

    def export(self):
        if not self.held:return
        p=self.out/'query_ranks.csv'
        with p.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['category','query_id','reference_id',*self.held])
            for c,z in self.data.items():
                for i,r in enumerate(x for x in z['rows'] if x['split']=='eval'):
                    w.writerow([c,r['id'],r['ref'],*[np.asarray(v[c][i]).tolist() for v in self.held.values()]])


def report(out):
    out=Path(out);p=out/'results.json'
    r=read(p) if p.exists() else {'status':'NOT_EVALUATED','metrics':{},'decisions':{}}
    metrics=r['metrics']; conclusions={}
    for route in ('A','B'):
        k=route+'_semantic';primary=metrics.get(k if route=='B' else k+'_vs_B0')
        if not primary:conclusions[route]={'status':'NOT_EVALUATED'};continue
        g=primary['gain_pp'];ci=primary['ci95']; cfg=r.get('config',{}); practical=cfg.get('practical_gain_pp',1); floor=cfg.get('r50_floor_pp',-1); controls=[metrics.get(k+'_vs_'+route+'_'+x) for x in ('fullmatched','uniform','random','shuffle','reverse')]
        plain=metrics.get(k+'_vs_'+route+'_plain')
        plain_positive=None if plain is None else bool(plain['gain_pp'][0]>0 and plain['ci95'][0][0]>0)
        conclusions[route]={'status':'NO_GAIN' if g[0]<=0 else 'POSITIVE' if ci[0][0]>0 else 'INCONCLUSIVE',
            'practical_gain':g[0]>=practical,'r50_preserved':g[1]>=floor,
            'beats_independently_tuned_plain':plain_positive,
            'plain_comparison':plain,
            'semantic_specificity':None if plain is None or not all(controls) else bool(ci[0][0]>0 and g[1]>=floor and plain_positive and all(x['ci95'][0][0]>0 for x in controls)),
            'fixed_parameter_comparison':metrics.get(k+'_fixed_vs_'+route+'_plain_fixed')}

    if r['status']!='COMPLETE':
        for v in conclusions.values():v['provisional']=True
    r['conclusions']=conclusions;save(out/'report.json',r)
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['method','R10','R50','gain_R10_pp','gain_R50_pp','R10_ci_low','R10_ci_high','R50_ci_low','R50_ci_high'])
        for k,m in metrics.items():w.writerow([k,*m['recall'],*m['gain_pp'],*m['ci95'][0],*m['ci95'][1]])
    with (out/'search.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['method','weight','select_R10','select_R50','gain_R10_pp'])
        for k,rows in r.get('search',{}).items():
            for row in rows:w.writerow([k,row['weight'],*row['recall'],row['gain_r10_pp']])
    lines=['# 连续语义子空间检索实验','',f"状态：{r['status']}；数据：{r.get('kind','unknown')}",'','|方法|R@10|R@50|ΔR@10 (pp)|ΔR@50 (pp)|R@10 聚类95%区间|','|---|---:|---:|---:|---:|---|']
    for k,m in metrics.items():lines.append(f"|{k}|{m['recall'][0]:.3f}|{m['recall'][1]:.3f}|{m['gain_pp'][0]:+.3f}|{m['gain_pp'][1]:+.3f}|{m['ci95'][0]}|")
    lines+=['','结论（A 对 B0；B 对 B0）：', '```json',__import__('json').dumps(conclusions,ensure_ascii=False,indent=2),'```','','控制组仅在预定门槛通过后运行；未运行不等于无效。POSITIVE 是相对基线的区间证据，不等于机制证明。多个比较未做校正，FashionIQ val 历史已使用，非严格独立测试。未用 FashionIQ 训练模型，但选择集调参属于目标基准校准。合成数据不得作为正式结果。']
    va=r.get('geometry',{}).get('visual_alignment',{'status':'NOT_EVALUATED'})
    lines+=['','可选真实视觉方向诊断：'+va['status']+'；完整方向统计见 report.json 中 geometry.visual_alignment。']
    if 'error' in r:lines+=['','错误：'+r['error']]
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return r
