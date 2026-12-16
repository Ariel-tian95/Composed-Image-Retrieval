import hashlib
import json
import os
from pathlib import Path
import numpy as np

CATS = ('dress','shirt','toptee')
BASE = 'cd3ada08b6b5ef35bb9f8a42dbb8bc35315e221b'
CHECKPOINT = '155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4'


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def save(p, obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,p)


def array_save(p, **arrays):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    with tmp.open('wb') as f:
        np.savez(f,**arrays)
    os.replace(tmp,p)


def split(ref, cfg):
    # Byte-for-byte same digest convention as attribute_delta.core.signature.
    key=hashlib.sha256(json.dumps([cfg['seed'],ref],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return 'select' if int(key[:12],16)/16**12 < cfg['selection_fraction'] else 'eval'


def metadata(root,cat,cfg):
    root=Path(root)
    ids=read(root/'image_splits'/f'split.{cat}.val.json')
    p=root/'captions'/f'cap.{cat}.val.json'
    caps=read(p if p.exists() else root/'json'/p.name)
    if [len(caps),len(ids)]!=cfg['counts'][cat] or len(set(ids))!=len(ids):
        raise ValueError('unexpected counts or duplicate IDs: '+cat)
    ix={v:i for i,v in enumerate(ids)}
    rows=[]; targets=[]
    for i,c in enumerate(caps):
        a,b,t=c['candidate'],c['target'],c['captions']
        # Preserve original captions for upstream Q alignment, including one empty clause.
        if a==b or a not in ix or b not in ix or not isinstance(t,list) or len(t)!=2 or not all(isinstance(s,str) for s in t) or not any(s.strip() for s in t):
            raise ValueError(f'invalid query {cat}-{i}')
        rows.append(dict(id=f'{cat}-{i}',cat=cat,ref=a,index=ix[a],captions=t,split=split(a,cfg)))
        targets.append(ix[b])
    if {r['split'] for r in rows}!={'select','eval'}:
        raise ValueError('empty split')
    return ids,rows,np.array(targets,dtype=np.int64)


def verify_features(x,shape):
    if x.shape!=shape or not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=-1),1,atol=2e-4):
        raise ValueError(f'invalid unit feature, expected {shape}, got {x.shape}')
    return x.astype('f',copy=False)


def source_files():
    return {p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def check_protocol(cfg):
    if not 0<cfg['selection_fraction']<1 or cfg['bootstrap']<1 or cfg['batch']<1 or cfg['score_batch']<1:
        raise ValueError('invalid split/batch/bootstrap')
    if not cfg['concepts'] or not all(len(set(x))>=2 for x in cfg['concepts'].values()) or len(cfg['templates'])<2:
        raise ValueError('invalid concepts/templates')
    if cfg['rank_cap']<1 or not 0<cfg['svd_relative_tol']<1:
        raise ValueError('invalid SVD settings')
    grid=cfg['lambda_grid']; sg=cfg['slerp_grid']
    if not grid or 0 not in grid or cfg['fallback_lambda'] not in grid or cfg['fallback_lambda']<=0 or not all(np.isfinite(x) and x>=0 for x in grid) or not sg or not all(0<x<1 for x in sg):
        raise ValueError('invalid fixed parameter grids')
    if not np.isfinite(cfg['fixed_lambda']) or cfg['fixed_lambda']<=0 or not 0<cfg['fixed_slerp_alpha']<1 or min(cfg['visual_pair_cap'],cfg['visual_candidate_cap'])<1:
        raise ValueError('invalid fixed parameters or visual diagnostic budget')
    if len(set(cfg['random_seeds']))!=3 or len(cfg['random_seeds'])!=3:
        raise ValueError('need three fixed random seeds')
    if set(cfg['counts'])!=set(CATS) or not all(len(v)==2 and min(v)>1 for v in cfg['counts'].values()):
        raise ValueError('invalid category counts')
