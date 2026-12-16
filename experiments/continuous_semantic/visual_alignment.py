"""Optional cache-only diagnostic. No FashionIQ targets, training or feedback into editing."""
import itertools
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .io_utils import digest,read,verify_features
from .math_ops import unit,project,random_bases

# Deliberately conservative exact label alignment with the text concepts.
ALIASES={
    'sleeve': {'short sleeves':'short-sleeved','short sleeve':'short-sleeved','long sleeves':'long-sleeved','long sleeve':'long-sleeved','sleeveless':'sleeveless','three quarter sleeves':'three-quarter-sleeved','3/4 sleeves':'three-quarter-sleeved'},
    'neckline': {'v neck':'with a V neckline','v-neck':'with a V neckline','round neck':'with a round neckline','round-neck':'with a round neckline','collared':'with a collar','off the shoulder':'off the shoulder'},
    'color': {'gray':'grey'},
}

def clean(x):
    return ' '.join(str(x).lower().replace('_',' ').strip().split())


def labels_of(row,concepts):
    out={}
    for key,raw in row['labels'].items():
        key={'sleeve_length':'sleeve'}.get(key,key)
        vals={clean(x) for x in (raw if isinstance(raw,list) else [raw]) if x is not None and clean(x) not in ('','unknown','none','unspecified','n/a')}
        if key in concepts:
            mapping={clean(x):x for x in concepts[key]}
            mapping.update({k:v for k,v in ALIASES.get(key,{}).items() if v in concepts[key]})
            # Do not discard unmapped labels: multi-valued/unknown states cannot become single-valued.
            vals={mapping.get(x,'unmapped:'+x) for x in vals}
        if vals:out[key]=tuple(sorted(vals))
    return out


def load_cache(root,space,concepts):
    root=Path(root);p=root/'provenance.json';meta=read(p)
    if meta['space']!=space or meta['labels']!='iMaterialist-ground-truth':raise ValueError('untrusted iMaterialist provenance')
    shards=sorted(root.glob('labels_*.jsonl')) or [root/'labels.jsonl'];ids=[];labels=[];features=[];checks={}
    for f in shards:
        v=f.with_name(f.stem.replace('labels','feats')+'.npy')
        for q in (f,v):
            sha=digest(q)
            if sha!=meta['sha256'][q.name]:raise ValueError('iMaterialist checksum '+q.name)
            checks[q.name]=sha
        block=[json.loads(line) for line in f.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        for row in block:
            if row.get('idx',len(ids))!=len(ids):raise ValueError('iMaterialist row order')
            ids.append(str(row['item_ID']));labels.append(labels_of(row,concepts))
        features.append(verify_features(np.load(v,allow_pickle=False),(len(block),space['dim'])))
    if len(ids)!=meta['count'] or len(ids)!=len(set(ids)) or {'','None'} & set(ids) or len(ids)<2:raise ValueError('iMaterialist IDs/count')
    return ids,labels,np.concatenate(features),{'manifest_sha':digest(p),'files':checks}


def match_pairs(labels,attribute,old,new,cfg):
    rng=np.random.default_rng(cfg['seed']);left=[];right=defaultdict(list)
    for i,r in enumerate(labels):
        if not r.get('category'):continue
        if r.get(attribute)==(old,):left.append(i)
        if r.get(attribute)==(new,):right[r['category']].append(i)
    used=set();pairs=[]
    for i in rng.permutation(left):
        src=labels[i];pool=right[src['category']]
        if not pool:continue
        choices=rng.choice(pool,min(len(pool),cfg['visual_candidate_cap']),replace=False)
        best=None
        for j in choices:
            if j in used:continue
            dst=labels[j];fields=(src.keys()&dst.keys())-{attribute,'category'}
            if not fields or any(src[k]!=dst[k] for k in fields):continue
            candidate=(len(fields),-int(j))
            if best is None or candidate>best:best=candidate
        if best is not None:
            j=-best[1];used.add(j);pairs.append((int(i),j,best[0]))
            if len(pairs)>=cfg['visual_pair_cap']:break
    return pairs


def diagnose(labels,g,bases,encoded,cfg):
    """Each contrast uses disjoint image pairs; no global independence across contrasts."""
    result={};seeds=cfg['random_seeds'];names=list(bases);rb=[dict(zip(names,random_bases(list(bases.values()),s))) for s in seeds]
    for a in ('color','sleeve','neckline'):
        if a not in encoded:continue
        states=cfg['concepts'][a];x=unit(encoded[a]);means=x.mean(0)
        for i,j in itertools.combinations(range(len(states)),2):
            key=f'{a}/{states[i]} -> {states[j]}';pairs=match_pairs(labels,a,states[i],states[j],cfg)
            pairs=[p for p in pairs if np.linalg.norm(g[p[1]]-g[p[0]])>1e-8]
            if not pairs:result[key]={'n':0,'status':'NOT_EVALUATED'};continue
            l,r,quality=zip(*pairs);dv=unit(g[list(r)]-g[list(l)]);d=unit(means[j]-means[i]);forward=dv@d
            rnd=np.stack([dv@unit(np.random.default_rng(s).normal(size=g.shape[1])) for s in seeds]).mean(0)
            energy=np.sum(project(dv,bases[a])**2,axis=1);random_energy=np.stack([np.sum(project(dv,b[a])**2,axis=1) for b in rb]).mean(0)
            diffs=np.stack([2*forward,forward-rnd,energy-random_energy],axis=1)
            ci=None
            if len(pairs)>=2:
                rng=np.random.default_rng(cfg['seed']);boot=np.concatenate([diffs[rng.integers(len(diffs),size=(min(64,cfg['bootstrap']-k),len(diffs)))].mean(1) for k in range(0,cfg['bootstrap'],64)])
                ci=np.percentile(boot,[2.5,97.5],axis=0).T.tolist()
            result[key]={'n':len(pairs),'status':'DESCRIPTIVE','mean_matching_fields':float(np.mean(quality)), 'forward_cosine':float(forward.mean()),'reverse_cosine':float(-forward.mean()),'random_cosine':float(rnd.mean()),'visual_projected_energy':float(energy.mean()),'random_projected_energy':float(random_energy.mean()),'paired_difference_ci95':dict(zip(('forward_vs_reverse','forward_vs_random','energy_vs_random'),ci)) if ci else None}
    return {'status':'DESCRIPTIVE' if any(v['n'] for v in result.values()) else 'NOT_EVALUATED','contrasts':result,'limitations':['strict same-category matched pairs are observational, not same-image controlled edits','fixed candidate sampling can miss valid pairs; each contrast uses unique images, images may recur across contrasts','only exact conservatively aligned color/sleeve/neckline labels; no pooling or multiplicity correction','no feedback to retrieval, no proof of causal attribute preservation']}
