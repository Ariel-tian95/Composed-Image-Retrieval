"""AST V1: frozen Context-I2W attribute-conditioned VTE + linear change detector.
Requires trusted official epoch_30.pt. Smoke test uses real cached labels and synthetic features only.
"""
from __future__ import annotations
import gc, hashlib, json, random, subprocess, sys, time, zipfile
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import ast_hybrid_v2 as data

COMMIT='a81192007981bf547b5966e06c1d95e79628af1f'
PROMPTS={'sleeve':'sleeve length','color':'garment color','neckline':'neckline shape','length':'garment length','fit':'garment fit and silhouette','pattern':'fabric pattern'}
ATTRS=list(PROMPTS)
DEFAULT=dict(seed=20261213,new_images=0,max_scan=480,teacher_batch=4,feature_batch=4,pair_cap_per_class=250,epochs=30,batch_size=64,lr=0.001,patience=6,target_pad=True,context_commit=COMMIT)

def filehash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text())
def save(p,x): data.atomic_json(p,x)

def prepare(work,archive,cfg):
    """V1/V2 real resource zip reuse. Fresh mode uses V1 train only + newly downloaded images."""
    work=Path(work); work.mkdir(parents=True,exist_ok=True)
    signature={'cfg':cfg,'archive_sha':filehash(archive),'prompts':PROMPTS}
    if (work/'config.json').exists() and read(work/'config.json')!=signature: raise RuntimeError('Config/archive changed: change RUN_ID.')
    save(work/'config.json',signature)
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist()); is_v2='hybrid_labels.json' in names and 'selected_rows.json' in names
        rows=json.loads(z.read('selected_rows.json' if is_v2 else 'images.json'))
        ann=json.loads(z.read('hybrid_labels.json' if is_v2 else 'teacher_labels.json'))
        splits=json.loads(z.read('split_ids.json'))
        lookup={r['id']:r for r in rows}
        allowed={i for ids in splits.values() for i in ids}
        for i in allowed:
            r=lookup[i]; rel=Path(r['file'])
            if len(rel.parts)!=2 or rel.parts[0]!='images' or rel.suffix!='.png': raise ValueError('Unsafe image path')
            p=work/rel; p.parent.mkdir(exist_ok=True)
            if not p.exists(): p.write_bytes(z.read(r['file']))
            if filehash(p)!=r['sha256']: raise ValueError('Image hash mismatch')
    if cfg['new_images']:
        if is_v2: raise ValueError('For new online data attach V1 archive; V2 archive is supported in reuse-only mode.')
        # Reuse the tested hybrid downloader/annotator. Its V1 extractor restores all rows and verifies hashes.
        old,ids=data.seed_v1(work,archive)
        hc={**data.HYBRID_DEFAULT,'new_images':cfg['new_images'],'max_images':len(old)+cfg['new_images'],'max_scan':cfg['max_scan'],'teacher_batch':cfg['teacher_batch']}
        raw=data.download_rows(work,hc); rows=data.select_rows(raw,old,ids)
        if sum(r['v2_origin']=='new' for r in rows)<24: raise RuntimeError('Fewer than 24 fresh relevant images; increase scan cap in a new run.')
        ann=data.annotate_hybrid(work,rows,hc,set(ids['train']))
        rows=[r for r in rows if any(ann[r['id']]['labels'].get(a,'unknown') in data.VOCAB[a] for a in ATTRS)]
        idx=data.partition(rows,ann,cfg['seed']); splits={k:[rows[i]['id'] for i in v] for k,v in idx.items()}
        mode='fresh_holdout'
    else:
        # Existing pilot validation/test have already been viewed; exploratory only.
        rows=[r for r in rows if r['id'] in allowed and ann.get(r['id'],{}).get('labels',{}).get('category') in ('top','dress','outerwear')]
        if not is_v2:
            for r in rows:
                entry=ann[r['id']]; merged,orig,conf=data.merge_labels(data.metadata_labels(r),entry['labels'],'teacher_v1_reused')
                # metadata does not recognize every subtype; preserve teacher category where unknown.
                entry['labels']=merged; entry['origins']=orig; entry['conflicts']=conf
        mode='reused_exploratory_splits'
    rows=[r for r in rows if ann.get(r['id'],{}).get('labels',{}).get('category') in ('top','dress','outerwear') and ann[r['id']].get('image_sha')==r['sha256']]
    byid={r['id']:i for i,r in enumerate(rows)}
    if len(byid)!=len(rows): raise ValueError('Duplicate image IDs')
    idx={k:[byid[i] for i in splits[k] if i in byid] for k in ('train','validation','test')}
    hashes={k:{rows[i]['sha256'] for i in v} for k,v in idx.items()}
    for a,b in combinations(idx,2):
        if set(idx[a])&set(idx[b]) or hashes[a]&hashes[b]: raise ValueError('Cross-split image leakage')
    if any(len(v)<3 for v in idx.values()): raise ValueError('Insufficient images in a split')
    save(work/'selected_rows.json',rows); save(work/'labels_used.json',{r['id']:ann[r['id']] for r in rows}); save(work/'split_ids.json',{k:[rows[i]['id'] for i in v] for k,v in idx.items()}); save(work/'data_summary.json',{'mode':mode,'images':{k:len(v) for k,v in idx.items()},'category':dict(Counter(ann[r['id']]['labels']['category'] for r in rows))})
    return rows,ann,idx,mode

def make_pairs(rows,ann,idx,cfg):
    """Balanced changed/unchanged pairs per attribute per split; same garment category only.
    No cross-split pair, no unknown label, no identical file pair. Labels are weak supervision.
    """
    result={}; summary={}
    for split,indices in idx.items():
        rng=random.Random(cfg['seed']+{'train':0,'validation':1,'test':2}[split]); pairs=[]; stats={}
        cats=defaultdict(list)
        for i in indices: cats[ann[rows[i]['id']]['labels']['category']].append(i)
        for a,attr in enumerate(ATTRS):
            pos=[]; neg=[]
            for group in cats.values():
                for i,j in combinations(group,2):
                    if rows[i]['sha256']==rows[j]['sha256']: continue
                    x=ann[rows[i]['id']]['labels'].get(attr,'unknown'); y=ann[rows[j]['id']]['labels'].get(attr,'unknown')
                    if x not in data.VOCAB[attr] or y not in data.VOCAB[attr]: continue
                    # Other attributes may differ in either class; avoid forcing non-target identity.
                    (pos if x!=y else neg).append([i,j,a,int(x!=y)])
            rng.shuffle(pos); rng.shuffle(neg); n=min(len(pos),len(neg),cfg['pair_cap_per_class']); pairs+=pos[:n]+neg[:n]
            stats[attr]={'available_changed':len(pos),'available_same':len(neg),'used_each':n}
        rng.shuffle(pairs)
        if not pairs: raise RuntimeError(f'No balanced pairs in {split}; increase real image sample size.')
        result[split]=torch.tensor(pairs,dtype=torch.long); summary[split]={'pairs':len(pairs),'attributes':stats}
    return result,summary

def load_context(repo,checkpoint,cfg):
    repo=Path(repo); checkpoint=Path(checkpoint)
    if not repo.exists(): subprocess.check_call(['git','clone','https://github.com/Pter61/context-i2w.git',str(repo)])
    subprocess.check_call(['git','-C',str(repo),'checkout','--detach',cfg['context_commit']])
    actual=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if actual!=cfg['context_commit']: raise RuntimeError('Wrong Context-I2W version')
    sys.path.insert(0,str(repo))
    from model.model import build_model, IM2TEXT_OWM_Attn
    from model.clip import _transform, tokenize
    from src.utils import TargetPad
    from torchvision.transforms import Compose
    # Trusted original weights only. Do not download random checkpoints.
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    def strip(sd): return {k.removeprefix('module.'):v for k,v in sd.items()}
    sd=strip(ck['state_dict']); ad=strip(ck['state_dict_img2text']); del ck
    model=build_model(sd).float().eval(); del sd
    adapter=IM2TEXT_OWM_Attn(transformer_width=model.transformer_width,vision_width=model.vision_width,embed_dim=model.embed_dim,middle_dim=512,output_dim=model.token_embedding.weight.shape[1],n_layer=2)
    adapter.load_state_dict(ad,strict=True); del ad; gc.collect()
    model=model.to('cuda:0').requires_grad_(False).eval(); adapter=adapter.to('cuda:0').requires_grad_(False).eval()
    resolution=int(model.visual.input_resolution)
    prep=_transform(resolution,False)
    if cfg['target_pad']: prep=Compose([TargetPad(1.25),*prep.transforms])
    return model,adapter,prep,tokenize

@torch.no_grad()
def vte_features(model,adapter,tokens,contexts):
    """Faithfully reuse official forward up through VT_Extractor, stop before local/global fusion.
    tokens [B,257,1024], contexts [A,768]; output [B,A,1024].
    """
    rotated=adapter.W_R(tokens)
    conditioned=adapter.to_c(contexts)
    out=[]
    for c in conditioned:
        x=rotated*c[None,None,:]
        latent=adapter.VT_Extractor(x[:,1:,:].unsqueeze(1)) # [B,1,4,D]
        if latent.ndim!=4 or latent.shape[1]!=1: raise RuntimeError(f'Unexpected VTE shape {latent.shape}')
        pooled=latent.mean(dim=-2).squeeze(1)  # same pooling of four latents as official
        out.append(F.normalize(pooled.float(),dim=-1))
    return torch.stack(out,dim=1)

def extract(work,rows,repo,checkpoint,cfg):
    from PIL import Image
    work=Path(work); path=work/'vte_features.pt'; cksha=filehash(checkpoint)
    meta={'keys':[(r['id'],r['sha256']) for r in rows],'checkpoint_sha256':cksha,'context_commit':cfg['context_commit'],'prompts':PROMPTS,'target_pad':cfg['target_pad'],'representation':'mean_4_VTE_latents_before_projection_L2'}
    if path.exists():
        cached=torch.load(path,map_location='cpu',weights_only=True)
        if cached['meta']!=meta: raise RuntimeError('Feature provenance mismatch; new RUN_ID required')
        return cached['features'],meta
    if not torch.cuda.is_available(): raise RuntimeError('Enable Kaggle GPU')
    start=time.monotonic(); model,adapter,prep,tokenize=load_context(repo,checkpoint,cfg)
    with torch.no_grad():
        context=model.encode_text(tokenize(['a photo of a garment, focusing on '+PROMPTS[a] for a in ATTRS]).to('cuda:0'))
        chunks=[]
        for k in range(0,len(rows),cfg['feature_batch']):
            shard=work/'feature_shards'/f'{k:05d}.pt'; shard.parent.mkdir(exist_ok=True)
            partmeta={'meta_sha':data.sha(meta),'start':k,'count':min(cfg['feature_batch'],len(rows)-k)}
            if shard.exists():
                old=torch.load(shard,map_location='cpu',weights_only=True)
                if old['meta']!=partmeta: raise RuntimeError('Feature shard mismatch')
                f=old['features']
            else:
                imgs=[]
                for row in rows[k:k+cfg['feature_batch']]:
                    with Image.open(work/row['file']) as im: imgs.append(prep(im.convert('RGB')))
                tokens=model.encode_image_tokens(torch.stack(imgs).to('cuda:0'))
                f=vte_features(model,adapter,tokens,context).cpu().contiguous()
                if not torch.isfinite(f).all(): raise RuntimeError('Nonfinite VTE features')
                data.atomic_torch(shard,{'meta':partmeta,'features':f})
            chunks.append(f); print('IVS/VTE',min(k+len(f),len(rows)),'/',len(rows),tuple(f.shape),flush=True)
    features=torch.cat(chunks); data.atomic_torch(path,{'meta':meta,'features':features}); del model,adapter; gc.collect(); torch.cuda.empty_cache()
    save(work/'feature_report.json',{'shape':list(features.shape),'seconds':round(time.monotonic()-start,2),'meta':meta})
    return features,meta

class ChangeNet(nn.Module):
    def __init__(self,dim): super().__init__(); self.linear=nn.Linear(dim,1)
    def forward(self,diff): return self.linear(diff).squeeze(-1)

def comparisons(features,pairs):
    i,j,a,y=pairs.T; r=features[i,a]; c=features[j,a]
    return (r-c).abs(),(1-F.cosine_similarity(r,c,dim=-1)),y.float()

def metrics(y,pred,score):
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,roc_auc_score
    y=np.asarray(y,dtype=int); pred=np.asarray(pred,dtype=int); score=np.asarray(score)
    return {'n':len(y),'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),'auroc':float(roc_auc_score(y,score)) if len(set(y))==2 else None}

def evaluate(y,score,pred,pairs):
    result={'overall':metrics(y,pred,score),'per_attribute':{}}
    for a,attr in enumerate(ATTRS):
        m=pairs[:,2].numpy()==a
        if m.any(): result['per_attribute'][attr]=metrics(y[m],pred[m],score[m])
    return result

def train(work,features,pairs,cfg,meta,mode):
    work=Path(work); data.seed_all(cfg['seed']); device='cuda:0' if torch.cuda.is_available() else 'cpu'
    X={k:comparisons(features,v) for k,v in pairs.items()}; model=ChangeNet(features.shape[-1]).to(device); opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr']); criterion=nn.BCEWithLogitsLoss(); initial=model.linear.weight.detach().cpu().clone()
    # V0: single cosine threshold selected solely on validation, same pairs as V1.
    _,vcos,vy=X['validation']; thresholds=np.unique(np.r_[np.nextafter(float(vcos.min()),-np.inf),vcos.numpy().astype(float),np.nextafter(float(vcos.max()),np.inf)])
    tau=float(max(thresholds,key=lambda t:metrics(vy.numpy(),vcos.numpy().astype(float)>=t,vcos.numpy())['balanced_accuracy']))
    best=-1.; best_loss=float('inf'); wait=0; history=[]
    for epoch in range(1,cfg['epochs']+1):
        model.train(); d,_,y=X['train']; order=torch.randperm(len(y)); total=0.
        for b in order.split(cfg['batch_size']):
            opt.zero_grad(); logits=model(d[b].to(device)); loss=criterion(logits,y[b].to(device)); loss.backward(); opt.step(); total+=loss.item()*len(b)
        model.eval()
        with torch.no_grad():
            vd,_,vy=X['validation']; vl=model(vd.to(device)).cpu(); vloss=criterion(vl,vy).item(); prob=vl.sigmoid().numpy(); m=metrics(vy.numpy(),prob>=.5,prob)
        record={'epoch':epoch,'train_loss':total/len(y),'validation_loss':vloss,**m}; history.append(record); print(record,flush=True)
        if m['balanced_accuracy']>best+1e-9 or (abs(m['balanced_accuracy']-best)<1e-9 and vloss<best_loss-1e-7):
            best=m['balanced_accuracy']; best_loss=vloss; wait=0; data.atomic_torch(work/'best.pt',{'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'dim':features.shape[-1],'feature_meta':meta,'mode':mode,'best_epoch':epoch,'cosine_threshold':tau,'attrs':ATTRS})
        else: wait+=1
        save(work/'training_history.json',history)
        if wait>=cfg['patience']: break
    ck=torch.load(work/'best.pt',map_location='cpu',weights_only=True); model.load_state_dict(ck['state_dict']); model.eval()
    report={'mode':mode,'not_fashioniq_recall':True,'best_epoch':ck['best_epoch'],'cosine_threshold':tau,'weight_update_l1':float((model.linear.weight.detach().cpu()-initial).abs().sum()),'splits':{}}
    for k,(d,cos,y) in X.items():
        with torch.no_grad(): prob=model(d.to(device)).cpu().sigmoid().numpy()
        report['splits'][k]={'V0_cosine':evaluate(y.numpy(),cos.numpy(),cos.numpy().astype(float)>=tau,pairs[k]),'V1_linear':evaluate(y.numpy(),prob,prob>=.5,pairs[k])}
        np.savez_compressed(work/f'{k}_predictions.npz',pairs=pairs[k].numpy(),cosine_distance=cos.numpy(),change_probability=prob)
    save(work/'evaluation.json',report); return report

@torch.no_grad()
def change_probability(model,ref,cand):
    """Same attribute-conditioned embeddings; broadcasting supported. Return p(change)."""
    return model((ref-cand).abs()).sigmoid()

def fusion_delta(prob,required,weights=None):
    """required: +1 change, -1 preserve, 0 unknown; p=0.5 neutral. Weighted average in [-1,1].
    Not used to train or claim retrieval gains in this pilot.
    """
    w=torch.ones_like(prob) if weights is None else weights
    return (w*required*(2*prob-1)).sum(-1)/(w*required.abs()).sum(-1).clamp_min(1e-8)

def export(work,archive):
    work=Path(work); archive=Path(archive)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in work.rglob('*'):
            if p.is_file() and not {'prior_v1','feature_shards'}.intersection(p.relative_to(work).parts): z.write(p,p.relative_to(work))
    return archive
