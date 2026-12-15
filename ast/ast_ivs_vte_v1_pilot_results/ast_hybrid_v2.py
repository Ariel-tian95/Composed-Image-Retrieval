"""Multi-attribute AST pilot: real mode on Kaggle; self-test uses synthetic data only."""
from __future__ import annotations
import os, json, re, random, hashlib, io, gc, time, copy, argparse
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DATASET = 'Marqo/iMaterialist'
DATA_REV = 'eb8784de7111ede9c186d22407ab72173a84dca8'
TEACHER = 'Qwen/Qwen2.5-VL-3B-Instruct'
ENCODER = 'openai/clip-vit-large-patch14'
VOCAB = {
 'sleeve': ['sleeveless','short','three_quarter','long'],
 'color': ['black','white','gray','red','pink','orange','yellow','green','blue','purple','brown','beige','multicolor'],
 'neckline': ['round','v_neck','collared','square','high_neck','off_shoulder','halter'],
 'length': ['cropped','regular','long'],
 'fit': ['fitted','regular','loose'],
 'pattern': ['solid','striped','floral','plaid','graphic','polka_dot','other_pattern'],
}
ATTRS = list(VOCAB)
OPS = ['modify','shorter','longer','keep','add','remove']
CATEGORIES = ['top','dress','outerwear','other','unknown']
# Only sleeve and garment length have ordered states in this first pilot.
ORDERED = {'sleeve','length'}
PROMPT = '''Inspect this single fashion product photo. Return ONLY a JSON object with keys category, sleeve, color, neckline, length, fit, pattern. Choose exactly one allowed value per field, or "unknown" if ambiguous, not visible, or not applicable. Do not infer hidden parts. For category use top (shirts, tees, blouses, sweaters), dress, outerwear, other, unknown. For length use cropped/regular/long relative to garments of the SAME category (unknown when ambiguous). For fit use visible garment cut, not body shape; unknown when uncertain. Color means dominant color, multicolor only when no single color dominates. Pattern solid means clearly no visible repeating/graphic pattern. Three-quarter sleeves cover most forearm but not wrist. Allowed values: ''' + json.dumps(VOCAB) + '. All values lowercase. No explanations.'

DEFAULT = dict(seed=20261213, max_images=72, max_scan=120, page_size=12, offsets=[0, 1000, 10000, 30000, 60000, 100000, 200000, 300000, 400000, 500000], max_groups_per_split=400, epochs=12, batch_size=32, lr=0.001, patience=4, max_new_tokens=160, teacher_revision='main', encoder_revision='main', min_teacher_images=18, allow_stream_fallback=True)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def atomic_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(path)

def atomic_torch(path, data):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(data,tmp); tmp.replace(path)

def sha(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def file_sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def parse_teacher(raw):
    # Reject malformed JSON rather than inventing labels.
    decoder=json.JSONDecoder(); result=None
    for m in re.finditer(r'\{',raw):
        try:
            value,_=decoder.raw_decode(raw[m.start():]);
            if isinstance(value,dict): result=value; break
        except json.JSONDecodeError: pass
    if result is None: raise ValueError('No JSON object in teacher response')
    def norm(v): return re.sub(r'[\s-]+','_',v.strip().lower()) if isinstance(v,str) else 'unknown'
    cat=norm(result.get('category')); cat=cat if cat in CATEGORIES else 'unknown'
    labels={a: (v if (v:=norm(result.get(a))) in VOCAB[a] else 'unknown') for a in ATTRS}
    if not any(v!='unknown' for v in labels.values()): raise ValueError('No usable attribute labels')
    return {'category':cat,**labels}

def download_rows(work,cfg):
    """Bounded viewer requests. Fallback to bounded streaming only if viewer cannot supply rows.
    Dataset viewer is a live snapshot; record image content hashes. Streaming pins original revision.
    """
    import requests
    from PIL import Image
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    work=Path(work); images=work/'images'; images.mkdir(exist_ok=True,parents=True)
    manifest=work/'images.json'; rows=json.loads(manifest.read_text()) if manifest.exists() else []
    for row in rows:
        p=work/row['file'];
        if not p.is_file() or file_sha(p)!=row['sha256']: raise RuntimeError(f'Image cache invalid: {p}')
    seen={r['id'] for r in rows}
    s=requests.Session(); s.mount('https://',HTTPAdapter(max_retries=Retry(total=2,backoff_factor=1,status_forcelist=[429,500,502,503,504],allowed_methods=['GET'])))
    def add(row,image,source):
        ident=str(row['item_ID']);
        if ident in seen: return
        if cfg.get('filter_category') and meta_category(row.get('category')) not in ('top','dress'): return
        if isinstance(image,dict):
            if image.get('bytes'): image=Image.open(io.BytesIO(image['bytes']))
            elif image.get('src'):
                with s.get(image['src'],timeout=(10,35),stream=True) as response:
                    response.raise_for_status(); parts=[]; size=0
                    for chunk in response.iter_content(65536):
                        size+=len(chunk)
                        if size>8*1024*1024: raise ValueError('Image exceeds 8 MiB cap')
                        parts.append(chunk)
                image=Image.open(io.BytesIO(b''.join(parts)))
            else: raise ValueError('Unsupported image payload')
        image=image.convert('RGB'); image.thumbnail((768,768))
        fname='images/'+hashlib.sha256(ident.encode()).hexdigest()[:24]+'.png'; image.save(work/fname)
        meta={k:row.get(k) for k in ['category','sleeve','color','neckline','style','pattern','material']}
        rows.append(dict(id=ident,file=fname,sha256=file_sha(work/fname),source=source,metadata=meta)); seen.add(ident); atomic_json(manifest,rows)
    scanned=0; errors=[]
    if len(rows)<cfg['max_images']:
        for offset in cfg['offsets']:
            n=min(cfg['page_size'],cfg['max_scan']-scanned)
            if n<=0 or len(rows)>=cfg['max_images']: break
            try:
                resp=s.get('https://datasets-server.huggingface.co/rows',params=dict(dataset=DATASET,config='default',split='data',offset=offset,length=n),timeout=(10,40)); resp.raise_for_status(); batch=resp.json()['rows']
            except Exception as e:
                errors.append({'offset':offset,'error':str(e)}); print('Viewer failed:',str(e)[:180]); break
            for item in batch:
                if len(rows)>=cfg['max_images']: break
                scanned+=1; row=item['row']
                try: add(row,row['image'],f'viewer:data:{item.get("row_idx",offset)}')
                except Exception as e: errors.append({'id':str(row.get('item_ID')),'error':str(e)})
            print('Viewer images:',len(rows),'scanned:',scanned,flush=True)
    if cfg['allow_stream_fallback'] and len(rows)<cfg['max_images'] and scanned<cfg['max_scan']:
        try:
            from datasets import load_dataset
            ds=load_dataset(DATASET,split='data',streaming=True,revision=DATA_REV)
            for row in ds.take(cfg['max_scan']-scanned):
                if len(rows)>=cfg['max_images']: break
                scanned+=1
                try: add(row,row['image'],'stream:'+DATA_REV)
                except Exception as e: errors.append({'id':str(row.get('item_ID')),'error':str(e)})
            print('Streaming images:',len(rows),flush=True)
        except Exception as e: errors.append({'stream_error':str(e)}); print('Streaming failed:',str(e)[:300])
    atomic_json(work/'download_report.json',dict(images=len(rows),scanned_this_run=scanned,errors=errors,dataset=DATASET,stream_revision=DATA_REV,viewer_snapshot='live; not revision-pinned'))
    if len(rows)<cfg['min_teacher_images']: raise RuntimeError(f'Only {len(rows)} real images; see download_report.json. No synthetic fallback.')
    return rows[:cfg['max_images']]

def annotate(work, rows, cfg):
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    work=Path(work); path=work/'teacher_labels.json'
    data=json.loads(path.read_text()) if path.exists() else {}
    pending=[r for r in rows if r['id'] not in data or 'labels' not in data[r['id']]]
    if not pending: return data
    if not torch.cuda.is_available(): raise RuntimeError('Real Qwen run requires Kaggle GPU')
    processor=AutoProcessor.from_pretrained(TEACHER,revision=cfg['teacher_revision'],min_pixels=128*28*28,max_pixels=384*28*28)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(TEACHER,revision=cfg['teacher_revision'],torch_dtype=torch.float16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
    revision=getattr(model.config,'_commit_hash',None)
    for i,row in enumerate(pending,1):
        try:
            with Image.open(work/row['file']) as im: image=im.convert('RGB')
            messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':PROMPT}]}]
            text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[text],images=[image],padding=True,return_tensors='pt').to('cuda:0')
            with torch.inference_mode(): out=model.generate(**inputs,max_new_tokens=cfg['max_new_tokens'],do_sample=False)
            raw=processor.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
            entry=dict(raw=raw,teacher_commit=revision,image_sha=row['sha256'],prompt_hash=sha(PROMPT))
            try: entry['labels']=parse_teacher(raw)
            except ValueError as e: entry['error']=str(e)
            data[row['id']]=entry
        except Exception as e:
            data[row['id']]=dict(error=repr(e),image_sha=row['sha256'],prompt_hash=sha(PROMPT))
            if isinstance(e,torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
        atomic_json(path,data)
        print(f'Qwen {i}/{len(pending)} {row["id"]}:',data[row['id']].get('labels',data[row['id']].get('error')),flush=True)
    del model,processor; gc.collect(); torch.cuda.empty_cache()
    return data

def encode_images(work,rows,cfg):
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    work=Path(work); path=work/'features.pt'; keys=[(r['id'],r['sha256']) for r in rows]
    if path.exists():
        cache=torch.load(path,map_location='cpu',weights_only=True)
        if cache['keys']!=keys: raise RuntimeError('Feature cache identity mismatch; use new run directory')
        return cache['features'],cache.get('encoder_commit')
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    model=CLIPModel.from_pretrained(ENCODER,revision=cfg['encoder_revision']).eval().to(device)
    processor=CLIPProcessor.from_pretrained(ENCODER,revision=cfg['encoder_revision']); features=[]
    with torch.inference_mode():
        for i in range(0,len(rows),8):
            images=[]
            for r in rows[i:i+8]:
                with Image.open(work/r['file']) as im: images.append(im.convert('RGB'))
            x=processor(images=images,return_tensors='pt')['pixel_values'].to(device)
            z=model.get_image_features(pixel_values=x)
            if not torch.is_tensor(z): z=z.pooler_output
            features.append(F.normalize(z.float(),dim=-1).cpu())
    feature=torch.cat(features); assert feature.ndim==2 and torch.isfinite(feature).all()
    revision=getattr(model.config,'_commit_hash',None)
    atomic_torch(path,dict(keys=keys,features=feature,encoder_commit=revision)); del model,processor; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return feature,revision

def label_matrix(rows,annotations):
    return torch.tensor([[VOCAB[a].index(annotations[r['id']]['labels'][a]) if annotations[r['id']]['labels'][a] in VOCAB[a] else -100 for a in ATTRS] for r in rows],dtype=torch.long)

def partition(rows,annotations,seed):
    # Group exact saved-image duplicates before splitting. No image ID or byte-identical image crosses splits.
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[r['sha256']].append(i)
    keys=list(groups); random.Random(seed).shuffle(keys)
    n=len(keys); a=int(n*.65); b=int(n*.82)
    return {k:[i for h in subset for i in groups[h]] for k,subset in zip(['train','validation','test'],[keys[:a],keys[a:b],keys[b:]])}

def condition(a,op,r,c,t):
    if r<0 or c<0: return None
    if op=='modify': return int(c==t) if r!=t else None
    if op=='keep': return int(c==r)
    if op=='shorter': return int(c<r) if a in ORDERED else None
    if op=='longer': return int(c>r) if a in ORDERED else None
    if op=='add': return int(c==t) if a=='pattern' and r==0 and t>0 else None
    if op=='remove': return int(c==0) if a=='pattern' and r>0 else None
    raise ValueError(op)

def build_groups(indices,rows,annotations,Y,limit,seed):
    rng=random.Random(seed); pools=defaultdict(list); out=[]
    for i in indices: pools[annotations[rows[i]['id']]['labels']['category']].append(i)
    for r in indices:
        cat=annotations[rows[r]['id']]['labels']['category']
        if cat in ('unknown','other'): continue
        pool=[c for c in pools[cat] if c!=r and rows[c]['sha256']!=rows[r]['sha256']]
        for ai,a in enumerate(ATTRS):
            rv=int(Y[r,ai]);
            if rv<0: continue
            targets=[('modify',t) for t in range(len(VOCAB[a])) if t!=rv]+[('keep',-1)]
            if a in ORDERED: targets += [('shorter',-1),('longer',-1)]
            if a=='pattern': targets += ([('add',t) for t in range(1,len(VOCAB[a]))] if rv==0 else [('remove',-1)])
            for op,t in targets:
                pos=[]; neg=[]
                for c in pool:
                    z=condition(a,op,rv,int(Y[c,ai]),t)
                    if z==1: pos.append(c)
                    elif z==0: neg.append(c)
                if pos and neg:
                    # One positive and negative per constraint per round; no actual target image is asserted.
                    p=rng.choice(pos); negatives=[c for c in neg if rows[c]['sha256']!=rows[p]['sha256']]
                    if negatives: out.append((r,p,rng.choice(negatives),ai,OPS.index(op),t))
    # Round-robin attribute/operation buckets to improve diversity under cap.
    bins=defaultdict(list)
    for g in out: bins[(g[3],g[4])].append(g)
    for v in bins.values(): rng.shuffle(v)
    selected=[]; keys=list(bins); rng.shuffle(keys)
    while keys and len(selected)<limit:
        for k in keys[:]:
            if bins[k] and len(selected)<limit: selected.append(bins[k].pop())
            if not bins[k]: keys.remove(k)
    return selected

class AST(nn.Module):
    """Image features -> independent attribute states -> learned transition residual [-1,1]."""
    def __init__(self,dim=768,hidden=96):
        super().__init__(); self.dim=dim; self.hidden=hidden
        self.heads=nn.ModuleList([nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,hidden),nn.GELU(),nn.Linear(hidden,len(VOCAB[a]))) for a in ATTRS])
        self.width=max(map(len,VOCAB.values())); self.attr_emb=nn.Embedding(len(ATTRS),16); self.op_emb=nn.Embedding(len(OPS),12)
        self.transition=nn.Sequential(nn.Linear(5*self.width+28,hidden),nn.GELU(),nn.Linear(hidden,1))
    def states(self,x): return [h(x) for h in self.heads]
    def padded_probs(self,logits): return torch.stack([F.pad(z.softmax(-1),(0,self.width-z.shape[-1])) for z in logits],dim=1)
    def score_logits(self,ref,cand,attr,op,target):
        b=torch.arange(len(attr),device=attr.device); r=ref[b,attr]; c=cand[b,attr]
        t=F.one_hot(target.clamp_min(0),self.width).float()*(target>=0).unsqueeze(-1)
        x=torch.cat([r,c,c-r,(c-r).abs(),t,self.attr_emb(attr),self.op_emb(op)],-1)
        return self.transition(x).squeeze(-1)
    def forward(self,ref,cand,attr,op,target):
        return self.score_logits(self.padded_probs(self.states(ref)),self.padded_probs(self.states(cand)),attr,op,target)
    @torch.inference_mode()
    def score_gallery(self,ref,gallery,attribute,operation,target=None,chunk=512):
        """Structured input; returns standalone AST residual, not a final retrieval score."""
        if attribute not in VOCAB or operation not in OPS: raise ValueError('Unsupported constraint')
        if operation in ('shorter','longer') and attribute not in ORDERED: raise ValueError('Attribute is unordered')
        if operation in ('add','remove') and attribute!='pattern': raise ValueError('Add/remove only supported for pattern')
        if operation in ('modify','add') and target not in VOCAB[attribute]: raise ValueError('Explicit target required')
        if operation=='add' and target=='solid': raise ValueError('Cannot add solid pattern')
        if ref.ndim==1: ref=ref.unsqueeze(0)
        if ref.shape[0]!=1: raise ValueError('One reference at a time')
        dev=next(self.parameters()).device; ref=ref.to(dev); rs=self.padded_probs(self.states(ref)); result=[]
        ai=ATTRS.index(attribute); oi=OPS.index(operation); ti=VOCAB[attribute].index(target) if operation in ('modify','add') else -1
        for z in gallery.split(chunk):
            z=z.to(dev); n=len(z); at=torch.full((n,),ai,device=dev,dtype=torch.long); op=torch.full_like(at,oi); tar=torch.full_like(at,ti)
            cs=self.padded_probs(self.states(z)); result.append(torch.tanh(self.score_logits(rs.expand(n,-1,-1),cs,at,op,tar)).cpu())
        return torch.cat(result)

def attr_loss(logits,y):
    losses=[F.cross_entropy(z[y[:,i]>=0],y[y[:,i]>=0,i]) for i,z in enumerate(logits) if (y[:,i]>=0).any()]
    return torch.stack(losses).mean() if losses else logits[0].sum()*0

def run_epoch(model,features,Y,groups,batch_size,device,optimizer=None,seed=0):
    train=optimizer is not None; model.train(train); order=list(range(len(groups)))
    if train: random.Random(seed).shuffle(order)
    stats=Counter(); by=defaultdict(lambda:[0,0]); grad_norms=[]
    with torch.set_grad_enabled(train):
        for i in range(0,len(order),batch_size):
            g=torch.tensor([groups[j] for j in order[i:i+batch_size]],device=device); r,p,n,a,o,t=g.T
            ids=torch.cat([r,p,n]); logits=model.states(features[ids]); probs=model.padded_probs(logits); rp,pp,np_=probs.chunk(3)
            s1=model.score_logits(rp,pp,a,o,t); s0=model.score_logits(rp,np_,a,o,t)
            la=attr_loss(logits,Y[ids]); lb=.5*(F.binary_cross_entropy_with_logits(s1,torch.ones_like(s1))+F.binary_cross_entropy_with_logits(s0,torch.zeros_like(s0))); lr=F.softplus(s0-s1).mean(); loss=la+lb+lr
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            if train:
                optimizer.zero_grad(); loss.backward(); gn=torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); grad_norms.append(float(gn)); optimizer.step()
            count=len(g); stats.update(n=count,loss=float(loss.detach())*count,attr_loss=float(la.detach())*count,bce=float(lb.detach())*count,rank_loss=float(lr.detach())*count,correct=int((s1>s0).sum()),ties=int((s1==s0).sum()),binary_correct=int((s1>0).sum()+(s0<0).sum()))
            for ai,oi,ok in zip(a.tolist(),o.tolist(),(s1>s0).tolist()):
                key=f'{ATTRS[ai]}:{OPS[oi]}'; by[key][0]+=int(ok); by[key][1]+=1
    if not stats['n']: raise RuntimeError('No valid groups')
    n=stats['n']; return dict(groups=n,loss=stats['loss']/n,attribute_loss=stats['attr_loss']/n,bce=stats['bce']/n,rank_loss=stats['rank_loss']/n,pairwise_accuracy=stats['correct']/n,ties=stats['ties'],binary_accuracy=stats['binary_correct']/(2*n),max_gradient_norm=max(grad_norms,default=0),by_constraint={k:dict(n=v[1],accuracy=v[0]/v[1]) for k,v in sorted(by.items())})

def train_ast(work,rows,annotations,features,cfg,mode,encoder_commit=None):
    work=Path(work); Y=label_matrix(rows,annotations); splits=partition(rows,annotations,cfg['seed']); groups={k:build_groups(v,rows,annotations,Y,cfg['max_groups_per_split'],cfg['seed']+i) for i,(k,v) in enumerate(splits.items())}
    summary={k:dict(images=len(v),groups=len(groups[k]),attributes=dict(Counter(ATTRS[g[3]] for g in groups[k])),operations=dict(Counter(OPS[g[4]] for g in groups[k]))) for k,v in splits.items()}; atomic_json(work/'sample_summary.json',summary); print('SPLIT SUMMARY:',summary)
    atomic_json(work/'split_ids.json',{k:[rows[i]['id'] for i in v] for k,v in splits.items()}); atomic_json(work/'groups.json',{k:[dict(reference=rows[r]['id'],positive=rows[p]['id'],negative=rows[n]['id'],attribute=ATTRS[a],operation=OPS[o],target=VOCAB[ATTRS[a]][t] if t>=0 else None) for r,p,n,a,o,t in v] for k,v in groups.items()})
    if any(len(g)<2 for g in groups.values()): raise RuntimeError('Insufficient within-category positive/negative pairs in a split; increase max_images/max_scan in NEW run; no fabricated samples.')
    # All labels are teacher pseudo-labels. Test only after best epoch fixed by validation.
    device='cuda:0' if torch.cuda.is_available() and mode=='real' else 'cpu'; seed_all(cfg['seed']); model=AST(features.shape[1]).to(device); features=features.to(device); Y=Y.to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr']); initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; history=[]; best=None; best_score=None; bad=0
    for epoch in range(cfg['epochs']):
        tr=run_epoch(model,features,Y,groups['train'],cfg['batch_size'],device,optimizer,cfg['seed']+epoch); va=run_epoch(model,features,Y,groups['validation'],cfg['batch_size'],device); history.append(dict(epoch=epoch+1,train=tr,validation=va)); atomic_json(work/'training_history.json',history)
        print(f'Epoch {epoch+1}: train loss={tr["loss"]:.4f}; val loss={va["loss"]:.4f}; val pair acc={va["pairwise_accuracy"]:.3f}',flush=True)
        score=(va['pairwise_accuracy'],-va['loss'])
        if best_score is None or score>best_score:
            best_score=score; best=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()}); bad=0
            atomic_torch(work/'best.pt',dict(state_dict=best,dim=model.dim,hidden=model.hidden,vocab=VOCAB,operations=OPS,encoder=ENCODER if mode=='real' else 'synthetic',encoder_commit=encoder_commit,mode=mode,epoch=epoch+1,observed_constraints=sorted({f'{ATTRS[g[3]]}:{OPS[g[4]]}' for g in groups['train']})))
        else:
            bad+=1
            if bad>=cfg['patience']: break
    changed=sum(float((v-initial[k]).abs().sum()) for k,v in best.items()); assert changed>0
    model.load_state_dict(best); model.eval(); te=run_epoch(model,features,Y,groups['test'],cfg['batch_size'],device)
    g=groups['test'][0]; r,p,n,a,o,t=g; delta=model.score_gallery(features[r],features[[p,n]],ATTRS[a],OPS[o],VOCAB[ATTRS[a]][t] if t>=0 else None); assert delta.shape==(2,) and torch.isfinite(delta).all() and (delta.abs()<=1).all()
    ck=torch.load(work/'best.pt',map_location='cpu',weights_only=True); reload=AST(ck['dim'],ck['hidden']); reload.load_state_dict(ck['state_dict']); reload.eval(); reload_delta=reload.score_gallery(features[r].cpu(),features[[p,n]].cpu(),ATTRS[a],OPS[o],VOCAB[ATTRS[a]][t] if t>=0 else None); assert torch.allclose(delta,reload_delta,atol=1e-5,rtol=1e-4)
    report=dict(mode=mode,real_teacher_labels=(mode=='real'),metrics_meaning='pairwise agreement with constructed teacher pseudo-labels; not FashionIQ Recall',best_epoch=ck['epoch'],parameters_changed_l1=changed,checkpoint_reload_passed=True,delta_example=delta.tolist(),split_summary=summary,test=te,untrained_constraints='Any attribute/operation absent from training groups is unsupported; guard at integration',encoder=ck['encoder'],encoder_commit=encoder_commit,checkpoint_sha256=file_sha(work/'best.pt'))
    atomic_json(work/'evaluation.json',report); print('RESULT:',json.dumps(report,ensure_ascii=False)); return report

def prepare_run(work,cfg):
    work=Path(work); work.mkdir(parents=True,exist_ok=True); seed_all(cfg['seed']); identity=dict(config=cfg,dataset=DATASET,data_revision=DATA_REV,teacher=TEACHER,encoder=ENCODER,prompt_hash=sha(PROMPT),vocab=VOCAB,operations=OPS,code_version='ast-hybrid-v2')
    p=work/'run_config.json'
    if p.exists() and json.loads(p.read_text())!=identity: raise RuntimeError('Configuration changed; use NEW run directory')
    atomic_json(p,identity); return work

def usable_rows(rows,ann,cfg):
    rows=[r for r in rows if 'labels' in ann.get(r['id'],{}) and ann[r['id']].get('image_sha')==r['sha256'] and ann[r['id']].get('prompt_hash')==sha(PROMPT) and ann[r['id']]['labels']['category'] in ('top','dress','outerwear')]
    if len(rows)<cfg['min_teacher_images']: raise RuntimeError(f'Only {len(rows)} usable garment annotations; see teacher_labels.json, use new run with larger cap.')
    return rows

def real(work,cfg):
    work=prepare_run(work,cfg); rows=download_rows(work,cfg); ann=annotate(work,rows,cfg)
    rows=usable_rows(rows,ann,cfg); feature,rev=encode_images(work,rows,cfg); return train_ast(work,rows,ann,feature,cfg,'real',rev)

def load_frozen_ast(path, device='cpu', allow_synthetic=False):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['mode']!='real' and not allow_synthetic: raise ValueError('Synthetic checkpoint is not a deployable model')
    if ck['vocab']!=VOCAB or ck['operations']!=OPS: raise ValueError('Vocabulary mismatch')
    model=AST(ck['dim'],ck['hidden']); model.load_state_dict(ck['state_dict']); model.to(device).eval().requires_grad_(False)
    return model,ck

def fused_scores(model,ck,ref_feature,gallery_features,main_scores,attribute,operation,target=None,weight=0.02):
    # Caller MUST verify image-ID alignment and exact encoder/processor compatibility.
    if ck['mode']!='real': raise ValueError('Do not deploy synthetic weights')
    if f'{attribute}:{operation}' not in ck['observed_constraints']: return main_scores.clone()
    delta=model.score_gallery(ref_feature,gallery_features,attribute,operation,target)
    if main_scores.ndim!=1 or main_scores.shape!=delta.shape: raise ValueError('Candidate alignment mismatch')
    return main_scores+weight*delta.to(main_scores.device,dtype=main_scores.dtype)

def selftest(work):
    work=Path(work); work.mkdir(parents=True,exist_ok=True); cfg={**DEFAULT,'epochs':4,'max_groups_per_split':144,'batch_size':24}; seed_all(cfg['seed']); rng=np.random.default_rng(12); rows=[]; ann={}; X=[]
    # Explicitly synthetic. Encode known states into synthetic features; no images or Qwen used here.
    for i in range(96):
        ident=str(i); labels={a:VOCAB[a][int(rng.integers(len(VOCAB[a])))] for a in ATTRS}; raw=json.dumps(dict(category='top',**labels)); parsed=parse_teacher('```json\n'+raw+'\n```'); ann[ident]={'labels':parsed}; rows.append({'id':ident,'sha256':sha(ident)})
        z=np.concatenate([np.eye(len(VOCAB[a]))[VOCAB[a].index(labels[a])] for a in ATTRS]); X.append(np.concatenate([z,rng.normal(0,.1,8)]))
    assert parse_teacher('{"category":"top","sleeve":"long","color":"not_a_color"}')['color']=='unknown'
    assert condition('sleeve','shorter',3,1,-1)==1 and condition('sleeve','shorter',1,3,-1)==0 and condition('sleeve','shorter',-100,3,-1) is None
    assert condition('pattern','remove',2,0,-1)==1 and condition('pattern','add',0,2,2)==1
    splits=partition(rows,ann,cfg['seed']); assert sum(map(len,splits.values()))==len(rows) and not set(splits['train'])&set(splits['test'])
    return train_ast(work,rows,ann,F.normalize(torch.tensor(np.array(X),dtype=torch.float32),dim=-1),cfg,'synthetic_selftest')


# Hybrid V2: metadata-first, teacher completion, batched generation, V1 reuse.
import zipfile

TEACHER_PIN='66285546d2b821cf421d4f5eb2576359d3770cd3'
ENCODER_PIN='32bd64288804d66eefd0ccbe215aa642df71cc41'
HYBRID_DEFAULT={**DEFAULT,'new_images':72,'max_scan':480,'page_size':48,
 'offsets':[1000,10000,30000,60000,100000,200000,300000,400000,500000,600000],
 'filter_category':True,'allow_stream_fallback':False,'teacher_batch':4,'max_new_tokens':112,
 'teacher_revision':TEACHER_PIN,'encoder_revision':ENCODER_PIN,'max_groups_per_split':600,
 'epochs':12,'min_teacher_images':18}
TOP={'blouses','shirts','dress shirts','t-shirts','tank tops','crop tops','polos','sweaters','tops','tees','sweatshirts','hoodies'}
DRESS={'dresses','casual dresses','party dresses','wedding dresses','clubbing dresses','cocktail dresses','maxi dresses','mini dresses','evening dresses','formal dresses','summer dresses','day dresses','prom dresses','midi dresses','sweater dresses','bodycon dresses'}
def norm_meta(x): return re.sub(r'\s+',' ',str(x).strip().lower()) if x is not None else ''
def meta_category(x):
    x=norm_meta(x)
    return 'top' if x in TOP else 'dress' if x in DRESS else 'unknown'
MAPS={
 'sleeve':{'sleeveless':'sleeveless','short sleeves':'short','long sleeved':'long','three quarter sleeves':'three_quarter','3/4 sleeves':'three_quarter','strapless':'sleeveless'},
 'neckline':{'round neck':'round','v-necks':'v_neck','collared':'collared','square necked':'square','turtlenecks':'high_neck','off the shoulder':'off_shoulder','halter neck':'halter'},
 'pattern':{'floral':'floral','stripes':'striped','striped':'striped','plaid':'plaid','polka dots':'polka_dot','polka dot':'polka_dot','solid':'solid','solid color':'solid'},
 'color':{**{x:x for x in VOCAB['color'] if x!='multicolor'},'grey':'gray','multi color':'multicolor','multicolor':'multicolor'},
}
def metadata_labels(row):
    m=row.get('metadata',{})
    out={'category':meta_category(m.get('category'))}
    for a in ATTRS: out[a]=MAPS.get(a,{}).get(norm_meta(m.get(a)),'unknown')
    # Do not interpret a product's multi-color option list as the photographed color.
    # Length and fit have no directly equivalent fields in the V1 manifest.
    return out

def read_json(p): return json.loads(Path(p).read_text())

def seed_v1(work, archive):
    work=Path(work); prior=work/'prior_v1'; prior.mkdir(parents=True,exist_ok=True)
    if not archive: raise ValueError('Attach V1 results ZIP to reuse cached labels and features')
    arc_hash=file_sha(archive); stamp=prior/'archive_sha.txt'
    if stamp.exists() and stamp.read_text()!=arc_hash: raise RuntimeError('V1 archive changed; choose a new run directory')
    with zipfile.ZipFile(archive) as z:
        old=json.loads(z.read('images.json')); ids=json.loads(z.read('split_ids.json'))
        for name in ['images.json','teacher_labels.json','features.pt','split_ids.json','run_config.json','evaluation.json']:
            p=prior/name
            if not p.exists(): p.write_bytes(z.read(name))
        for r in old:
            rel=Path(r['file'])
            if len(rel.parts)!=2 or rel.parts[0]!='images' or rel.suffix!='.png': raise ValueError('Unexpected archive path')
            p=work/rel; p.parent.mkdir(exist_ok=True)
            if not p.exists(): p.write_bytes(z.read(r['file']))
            if file_sha(p)!=r['sha256']: raise RuntimeError('V1 image hash mismatch')
    stamp.write_text(arc_hash)
    manifest=work/'images.json'
    if not manifest.exists(): atomic_json(manifest,old)
    else:
        lookup={r['id']:r['sha256'] for r in read_json(manifest)}
        if any(lookup.get(r['id'])!=r['sha256'] for r in old): raise RuntimeError('V1 manifest mismatch')
    return old,ids

def hybrid_prompt(meta):
    missing={a:VOCAB[a] for a in ATTRS if meta[a]=='unknown'}
    return ('Inspect the photographed '+meta['category']+'. Output ONLY a compact JSON object for the requested fields. '
            'One allowed value per field, unknown if invisible or uncertain. Color is dominant photographed color. '
            'Length is relative to the same garment category. Fit is garment cut, not body shape. '
            'Fields: '+json.dumps(missing,separators=(',',':'))+'. No other fields or explanation.')

def merge_labels(meta, predicted, source):
    final={}; origins={}; conflicts={}
    for a in ['category',*ATTRS]:
        m=meta.get(a,'unknown'); p=predicted.get(a,'unknown')
        allowed=CATEGORIES if a=='category' else VOCAB[a]
        if p not in allowed: p='unknown'
        if m!='unknown':
            final[a]=m; origins[a]='metadata'
            if p!='unknown' and p!=m: conflicts[a]=[m,p]
        else:
            final[a]=p; origins[a]=source if p!='unknown' else 'unknown'
    return final,origins,conflicts

def annotate_hybrid(work,rows,cfg,old_train):
    from PIL import Image
    work=Path(work); path=work/'hybrid_labels.json'; data=read_json(path) if path.exists() else {}
    old_labels=read_json(work/'prior_v1/teacher_labels.json'); old_prompt=read_json(work/'prior_v1/run_config.json')['prompt_hash']
    pending=[]; start=time.monotonic(); count_calls=0; oom_retries=0
    for r in rows:
        ident=r['id']; meta=metadata_labels(r)
        if ident in data and data[ident].get('image_sha')==r['sha256'] and 'labels' in data[ident]: continue
        old=old_labels.get(ident,{}) if ident in old_train else {}
        if ('labels' in old and old.get('image_sha')==r['sha256'] and old.get('prompt_hash')==old_prompt and old.get('teacher_commit')==cfg['teacher_revision']):
            final,origins,conflicts=merge_labels(meta,old['labels'],'teacher_v1_reused')
            data[ident]=dict(labels=final,origins=origins,conflicts=conflicts,image_sha=r['sha256'],teacher_commit=old.get('teacher_commit'),raw=old.get('raw')); continue
        if all(meta[a]!='unknown' for a in ATTRS):
            final,origins,conflicts=merge_labels(meta,{},'unknown'); data[ident]=dict(labels=final,origins=origins,conflicts=conflicts,image_sha=r['sha256']); continue
        pending.append((r,meta))
    atomic_json(path,data)
    print('Cached or metadata-only:',len(rows)-len(pending),'Qwen pending:',len(pending),flush=True)
    if pending:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        if not torch.cuda.is_available(): raise RuntimeError('Enable GPU for real annotation')
        load_start=time.monotonic()
        processor=AutoProcessor.from_pretrained(TEACHER,revision=cfg['teacher_revision'],min_pixels=128*28*28,max_pixels=256*28*28)
        processor.tokenizer.padding_side='left'
        model=Qwen2_5_VLForConditionalGeneration.from_pretrained(TEACHER,revision=cfg['teacher_revision'],torch_dtype=torch.float16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
        print('Teacher load seconds:',round(time.monotonic()-load_start,1),flush=True)
        def generate_batch(batch):
            nonlocal count_calls
            images=[]; texts=[]
            for r,meta in batch:
                with Image.open(work/r['file']) as im: image=im.convert('RGB')
                images.append(image); msg=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':hybrid_prompt(meta)}]}]
                texts.append(processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))
            inputs=processor(text=texts,images=images,padding=True,return_tensors='pt').to('cuda:0')
            with torch.inference_mode():
                count_calls+=1; out=model.generate(**inputs,max_new_tokens=cfg['max_new_tokens'],do_sample=False)
            return processor.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        def process(batch):
            nonlocal oom_retries
            oom=False
            try: raws=generate_batch(batch)
            except torch.cuda.OutOfMemoryError: oom=True; raws=None
            if oom:
                oom_retries+=1; gc.collect(); torch.cuda.empty_cache()
                if len(batch)==1: raise RuntimeError('Single-image Qwen OOM; reduce visual resolution')
                n=len(batch)//2; process(batch[:n]); process(batch[n:]); return
            if len(raws)!=len(batch): raise RuntimeError('Qwen batch alignment mismatch')
            for (r,meta),raw in zip(batch,raws):
                # Parse only the requested fields. Metadata stays authoritative for this experiment.
                try: pred=parse_teacher(raw); error=None
                except ValueError as e: pred={}; error=str(e)
                final,origins,conflicts=merge_labels(meta,pred,'teacher_v2')
                entry=dict(labels=final,origins=origins,conflicts=conflicts,image_sha=r['sha256'],raw=raw,teacher_commit=cfg['teacher_revision'],prompt_hash=sha(hybrid_prompt(meta)))
                if error: entry['parse_error']=error
                data[r['id']]=entry
            atomic_json(path,data)
        for i in range(0,len(pending),cfg['teacher_batch']):
            batch=pending[i:i+cfg['teacher_batch']]; process(batch)
            print('Qwen completed',min(i+len(batch),len(pending)),'/',len(pending),'elapsed',round(time.monotonic()-start,1),'s',flush=True)
        del model,processor; gc.collect(); torch.cuda.empty_cache()
    used=[data[r['id']] for r in rows]
    report=dict(pending_this_run=len(pending),generation_calls=count_calls,oom_retries=oom_retries,seconds=round(time.monotonic()-start,2),origins=dict(Counter(v for x in used for v in x['origins'].values())),metadata_teacher_conflicts=sum(len(x['conflicts']) for x in used),parse_errors=sum('parse_error' in x for x in used))
    atomic_json(work/'hybrid_annotation_report.json',report); print(report,flush=True); return data

_base_partition=partition
def partition(rows,annotations,seed):
    if not any('v2_origin' in r for r in rows): return _base_partition(rows,annotations,seed)
    prior_hash={r['sha256'] for r in rows if r['v2_origin']=='v1_train'}
    out={'train':[i for i,r in enumerate(rows) if r['v2_origin']=='v1_train'],'validation':[],'test':[]}
    by_cat=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(rows):
        if r['v2_origin']=='new':
            if r['sha256'] in prior_hash: raise RuntimeError('V1 duplicate leaked into new split')
            by_cat[annotations[r['id']]['labels']['category']][r['sha256']].append(i)
    rng=random.Random(seed)
    for cat,groups in sorted(by_cat.items()):
        keys=list(groups); rng.shuffle(keys); n=len(keys); k=max(1,int(n*.20)) if n>=5 else 0
        for split,subset in [('validation',keys[:k]),('test',keys[k:2*k]),('train',keys[2*k:])]:
            out[split].extend(i for h in subset for i in groups[h])
    hashes={k:{rows[i]['sha256'] for i in v} for k,v in out.items()}
    if any(hashes[a]&hashes[b] for a,b in [('train','validation'),('train','test'),('validation','test')]): raise RuntimeError('Cross-split duplicate')
    return out

def encode_hybrid(work,rows,cfg):
    from PIL import Image
    work=Path(work); path=work/'features.pt'; keys=[(r['id'],r['sha256']) for r in rows]
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['keys']==keys and ck['encoder_commit']==cfg['encoder_revision']: return ck['features'],ck['encoder_commit']
        raise RuntimeError('V2 feature cache mismatch; use new run directory')
    old=torch.load(work/'prior_v1/features.pt',map_location='cpu',weights_only=True)
    if old['encoder_commit']!=cfg['encoder_revision']: raise RuntimeError('V1 encoder mismatch')
    lookup={tuple(k):old['features'][i] for i,k in enumerate(old['keys'])}; missing=[i for i,k in enumerate(keys) if k not in lookup]; start=time.monotonic()
    if missing:
        from transformers import CLIPModel, CLIPProcessor
        device='cuda:0' if torch.cuda.is_available() else 'cpu'
        model=CLIPModel.from_pretrained(ENCODER,revision=cfg['encoder_revision']).eval().to(device)
        processor=CLIPProcessor.from_pretrained(ENCODER,revision=cfg['encoder_revision'])
        with torch.inference_mode():
            for j in range(0,len(missing),8):
                ids=missing[j:j+8]; images=[]
                for i in ids:
                    with Image.open(work/rows[i]['file']) as im: images.append(im.convert('RGB'))
                x=processor(images=images,return_tensors='pt')['pixel_values'].to(device); f=model.get_image_features(pixel_values=x)
                if not torch.is_tensor(f): f=f.pooler_output
                f=F.normalize(f.float(),dim=-1).cpu()
                for i,v in zip(ids,f): lookup[keys[i]]=v.clone()
        del model,processor; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    features=torch.stack([lookup[k] for k in keys]); assert torch.isfinite(features).all()
    atomic_torch(path,dict(keys=keys,features=features,encoder_commit=cfg['encoder_revision']))
    atomic_json(work/'feature_reuse_report.json',dict(reused=len(keys)-len(missing),new=len(missing),seconds=round(time.monotonic()-start,2)))
    return features,cfg['encoder_revision']

def select_rows(raw,old,ids):
    old_ids={r['id'] for r in old}; old_hashes={r['sha256'] for r in old}; train=set(ids['train']); result=[]
    for row in raw:
        ident=row['id']; cat=metadata_labels(row)['category']
        if cat not in ('top','dress'): continue
        if ident in old_ids:
            if ident not in train: continue
            origin='v1_train'
        else:
            if row['sha256'] in old_hashes: continue
            origin='new'
        result.append({**row,'v2_origin':origin})
    return result

def hybrid_real(work,archive,cfg):
    work=Path(work); work.mkdir(parents=True,exist_ok=True)
    old,ids=seed_v1(work,archive)
    cfg={**cfg,'max_images':len(old)+cfg['new_images']}; prepare_run(work,cfg)
    t=time.monotonic(); raw=download_rows(work,cfg); download_seconds=round(time.monotonic()-t,2)
    selected=select_rows(raw,old,ids); print('Selected origins:',Counter(r['v2_origin'] for r in selected),flush=True)
    if sum(r['v2_origin']=='new' for r in selected)<24: raise RuntimeError('Too few new eligible images; increase scan limit in new run')
    t=time.monotonic(); ann=annotate_hybrid(work,selected,cfg,set(ids['train'])); teacher_seconds=round(time.monotonic()-t,2)
    selected=[r for r in selected if any(ann[r['id']]['labels'][a]!='unknown' for a in ATTRS)]
    atomic_json(work/'selected_rows.json',selected)
    t=time.monotonic(); features,rev=encode_hybrid(work,selected,cfg); feature_seconds=round(time.monotonic()-t,2)
    t=time.monotonic(); result=train_ast(work,selected,ann,features,cfg,'real',rev); train_seconds=round(time.monotonic()-t,2)
    atomic_json(work/'stage_times.json',dict(download=download_seconds,teacher=teacher_seconds,clip=feature_seconds,train=train_seconds))
    return result
