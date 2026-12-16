"""Real-data adapter to the audited upstream commit; no attribute heads or parse calls."""
from pathlib import Path
from types import SimpleNamespace
import subprocess
import numpy as np
from .io_utils import CATS,BASE,CHECKPOINT,digest,read,save,array_save,metadata,verify_features,source_files,check_protocol
from .math_ops import concept_basis


def upstream_check():
    root=Path(__file__).resolve().parents[2]
    # Check the exact files depended on, not merely equal dimensionality.
    expected={'prepare_features.py':'e6001e50fa17d111d45766a273791581a4161001','core.py':'9bfe06b251cff8edae281a03888cf896c3b518b0'}
    for name,sha in expected.items():
        p=root/'experiments'/'attribute_delta'/name
        got=subprocess.check_output(['git','hash-object','--path',str(p.relative_to(root)),str(p)],cwd=root,text=True).strip()
        if got!=sha:
            raise ValueError(f'upstream file differs: {name} {got}; review against {BASE}')
    subprocess.run(['git','merge-base','--is-ancestor',BASE,'HEAD'],cwd=root,check=True)
    # Prevent unreviewed changes to model/tokenizer, including untracked files.
    diff=subprocess.check_output(['git','diff',BASE,'--','model','third_party/open_clip'],cwd=root)
    untracked=subprocess.check_output(['git','ls-files','--others','--exclude-standard','--','model','third_party/open_clip'],cwd=root)
    if diff or untracked:
        raise ValueError('upstream model or tokenizer differs from audited base')
    return root


def cache_arrays(root, cat, ids, rows, targets, with_e6=False):
    # Verify G/Q without allocating E6 visual matrix or requiring images.
    p=Path(root)/'visual'/cat
    m=read(p/'meta.json')
    expected=dict(version='staged_team_v1',clip_commit='a81192007981bf547b5966e06c1d95e79628af1f',team_commit='c17af8ab538b634efe5a9c7f48cad6b0c645f6f6',checkpoint_sha=CHECKPOINT,category=cat)
    if any(m.get(k)!=v for k,v in expected.items()) or m['ids']!=ids or m['caps']!=[dict(candidate=r['ref'],captions=r['captions'],target=ids[t]) for r,t in zip(rows,targets)]:
        raise ValueError('staged metadata mismatch: '+cat)
    f=p/'features.npz'
    if digest(f)!=m['feature_sha']:
        raise ValueError('staged checksum mismatch: '+cat)
    with np.load(f,allow_pickle=False) as z:
        g=verify_features(z['G'],(len(ids),768));q=verify_features(z['Q'],(len(rows),768))
        e6=None
        if with_e6 and 'visual' in z.files:
            score=z['visual']
            if score.shape==(len(rows),len(ids)) and np.isfinite(score).all() and np.abs(score).max()<=1.001:
                parts=[]
                for i in range(0,len(rows),128):
                    y=targets[i:i+128];a=score[i:i+len(y)];t=a[np.arange(len(y)),y,None]
                    parts.append(1+(a>t).sum(1)+((a==t)&(np.arange(len(ids))<y[:,None])).sum(1))
                e6=np.concatenate(parts).astype(np.int64)
    src={'feature_sha':m['feature_sha'],'meta_sha':digest(p/'meta.json')}
    return (g,q,src,e6) if with_e6 else (g,q,src)


def runtime_check(device):
    import torch
    from model.clip import _transform
    from model.model import IM2TEXT_OWM_Attn, build_model
    from third_party.open_clip.clip import tokenize
    if int(tokenize(["<|replace|>"])[0,1])!=49405:
        raise ValueError('unexpected tokenizer token ID')
    if device=='cuda':
        if not torch.cuda.is_available():raise ValueError('CUDA unavailable')
        torch.ones(1,device='cuda').cpu()
    else:
        torch.set_num_threads(min(4,torch.get_num_threads()))
    return {'torch':str(torch.__version__),'cuda':torch.version.cuda,'device':device,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None}


def preflight(fashion,visual,checkpoint,cfg,allow_encode=False):
    check_protocol(cfg)
    upstream_check()
    if digest(checkpoint)!=CHECKPOINT:
        raise ValueError('checkpoint SHA256 mismatch')
    info={}
    for c in CATS:
        ids,rows,targets=metadata(fashion,c,cfg)
        p=Path(visual)/'visual'/c/'meta.json'
        if p.exists():
            _,_,src=cache_arrays(visual,c,ids,rows,targets)
            info[c]={'mode':'staged','source':src,'queries':len(rows),'one_empty_clause':sum(not all(t.strip() for t in r['captions']) for r in rows)}
        elif allow_encode:
            from experiments.attribute_delta.prepare_features import files
            paths=files(Path(fashion),ids)
            info[c]={'mode':'encode','source':{str(i):digest(p) for i,p in zip(ids,paths)},'queries':len(rows),'one_empty_clause':sum(not all(t.strip() for t in r['captions']) for r in rows)}
        else:
            raise ValueError(f'{c}: missing verified staged cache; no automatic image encoding')
    return info


def prepare(fashion,visual,checkpoint,out,cfg,device='cpu',allow_encode=False,imat=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('prepared directory is not empty; use run or a new directory')
    info=preflight(fashion,visual,checkpoint,cfg,allow_encode)
    runtime=runtime_check(device)
    from experiments.attribute_delta.prepare_features import Frozen,files
    from experiments.attribute_delta.core import SPACE
    enc=Frozen(SimpleNamespace(cfg=cfg,device=device),Path(checkpoint))
    bases={}; spectra={}; encoded={}
    for name,states in cfg['concepts'].items():
        prompts=[t.format(state=s) for t in cfg['templates'] for s in states]
        vec=enc.text(prompts).reshape(len(cfg['templates']),len(states),768)
        encoded[name]=vec
        bases[name],spectra[name]=concept_basis(vec,cfg['rank_cap'],cfg['svd_relative_tol'])
    array_save(out/'bases.npz',**bases)
    save(out/'spectra.json',spectra)
    if imat is not None:
        from .visual_alignment import load_cache,diagnose
        try:
            _,labels,vg,source=load_cache(imat,SPACE,cfg['concepts'])
            diagnostic=diagnose(labels,vg,bases,encoded,cfg)
            diagnostic['source']=source
        except (OSError,ValueError,KeyError,TypeError) as exc:
            diagnostic={'status':'NOT_EVALUATED','reason':f'{type(exc).__name__}: {exc}'}
        save(out/'visual_alignment.json',diagnostic)

    for c in CATS:
        ids,rows,targets=metadata(fashion,c,cfg)
        e6=None
        if info[c]['mode']=='staged':
            g,q,_,e6=cache_arrays(visual,c,ids,rows,targets,with_e6=True)
        else:
            paths=files(Path(fashion),ids)
            g=enc.gallery(paths);q=enc.context([(paths[r['index']],r['captions']) for r in rows])
        # Original A0 text order and separator exactly as upstream; keep even empty clause.
        texts=[' and '.join(r['captions'][::-1]) for r in rows]
        t=enc.text(texts)
        word='top' if c=='toptee' else c
        neutral=f'a photo of a {word}'
        # The full pair of modification captions remains intact except a blank clause.
        contextual=[neutral+', '+' and '.join(x.strip() for x in r['captions'][::-1] if x.strip()) for r in rows]
        dt=enc.text(contextual)-enc.text([neutral])[0]
        for a,shape in [(g,(len(ids),768)),(q,(len(rows),768)),(t,(len(rows),768))]:
            verify_features(a,shape)
        if not np.isfinite(dt).all():
            raise ValueError('nonfinite text direction')
        array_save(out/f'{c}.npz',g=g,q=q,t=t,d=dt,targets=targets,indices=np.array([r['index'] for r in rows]),**({'e6_ranks':e6} if e6 is not None else {}))
        info[c]['e6_comparator_available']=e6 is not None
        save(out/f'{c}.json',{'ids':ids,'rows':rows})
    manifest={'kind':'formal','base':BASE,'space':SPACE,'checkpoint':CHECKPOINT,'config':cfg,'input_sources':info,'runtime':runtime,'source':source_files(),'files':{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix in ('.npz','.json') and p.name!='manifest.json'}}
    save(out/'manifest.json',manifest)
    return manifest
