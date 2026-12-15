"""Staged team fusion. Reuses frozen model/weights and original E6 / Qwen formulas.
Each category visual stage and each 200-query VLM block is independently portable.
No FashionIQ target information enters model inference or parameter selection.
"""
from pathlib import Path
import os, sys, json, hashlib, subprocess, time, gc, shutil, tarfile, zipfile, argparse, tempfile, math
import numpy as np
import pandas as pd
import requests, torch
import torch.nn.functional as F
from PIL import Image
from threadpoolctl import threadpool_limits
from attribute_fusion import read_weights, make_ast, transform, unit, encode_modifications, verify_checkpoint

W=Path(os.getenv("STAGED_WORK","/kaggle/working"))
O=W/"staged_team"; O.mkdir(parents=True,exist_ok=True)
OUT=W/"staged_exports"; OUT.mkdir(parents=True,exist_ok=True)
INPUT=Path("/kaggle/input")
CATS=("dress","shirt","toptee")
EXPECTED={"dress":(2017,3817),"shirt":(2038,6346),"toptee":(1961,5373)}
REPORT={"dress":{"visual":(25.53,48.49),"team":(26.97,49.78)},"shirt":{"visual":(31.89,51.42),"team":(32.34,51.72)},"toptee":{"visual":(32.69,55.07),"team":(33.30,55.99)}}
COMMIT="a81192007981bf547b5966e06c1d95e79628af1f"
TEAM_COMMIT="c17af8ab538b634efe5a9c7f48cad6b0c645f6f6"
RAW=f"https://raw.githubusercontent.com/Ariel-tian95/I2W-LLM/{TEAM_COMMIT}/"
BASE="results/phase2/gpu/phase2_out/baseline/"
MIRROR="https://huggingface.co/datasets/Physicsmile/WISER/resolve/main/fashion-iq.7z"
MIRROR_SHA="06b4542d89b5e3b040017cd75e822236e094a110bde6a05ab06986e79d1ab1a8"
VLM_ID="Qwen/Qwen2.5-VL-3B-Instruct"
SEED=20261213; TOPK=100; PENALTY=.005; LAM=.10; ALPHA=1.5; NBOOT=3000
BLOCK=200; VIS_BATCH=8; VERSION="staged_team_v1"

DRESS_FILES={
 'dress_gallery_features.npy':(BASE+'features/dress_gallery_features.npy','9414ab27657f3e28d69255cecc3e6617f9c5f0ca'),
 'dress_query_features.npy':(BASE+'features/dress_query_features.npy','23af24e94ba076fef8403a9a15bd20835ddf2cca'),
 'dress_gallery_ids.json':(BASE+'features/dress_gallery_ids.json','fc012fe30b74506417b575f52f71c4cb31aba562'),
 'dress_target_ids.json':(BASE+'features/dress_target_ids.json','afb3b25dead0964322b896a155c88b6f528d75ae'),
 'dress_target_ranks.npy':(BASE+'features/dress_target_ranks.npy','8443811dcc4fbc47c68bc60fef08bbbf3a0c00ad'),
 'cap.dress.val.json':('data/diagnostics/raw/cap.dress.val.json','8058b4f6939644bb74956d488fe83b927d8b1d75'),
 'split.dress.val.json':('data/diagnostics/raw/split.dress.val.json','043c875df540c80b1c9b04313d971fee0d97f97a'),
 'baseline_summary.json':(BASE+'summary.json','cf7ef25455c725c65de283d010aab2031e80d7bb')}
OTHER_FILES={
 'shirt':('deb212a7a20fb8da5d09fe96cff109439090b2e1','e7eda347d43305a0251a9828d9d97db57aadf9d1','99b5954718dbeedceba622aa89277872fbd27651'),
 'toptee':('da6e44a6c2af25e46aba791b09519263049fafcf','a45be27ee3f244bb793725fa058b897fec583311','78edba80b6d622f99bd40e19c4ca1f0cfd281aae')}
PROMPT='''You are shown a REFERENCE garment photo and a short modification instruction.

Think silently:
1) Note the reference's visible attributes.
2) Apply the instruction to imagine the TARGET garment.
3) Report the TARGET's attributes.

Output ONLY a JSON object.

Schema: {"color": [..], "sleeve": "...", "neckline": "...", "silhouette": "...", "length": "...", "details": [..]}

Hard rules:
- Describe what is VISIBLE. The instruction only tells you WHAT CHANGED.
- NEVER copy the instruction's words into a field. If the instruction says "shorter", report the resulting value such as "short sleeve", not the word "shorter".'''
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)

def atomic_npz(p,**kw):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**kw);tmp.replace(p)

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def blob_sha(data): return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()

def load_models(repo,checkpoint,device):
    if not repo.exists():subprocess.check_call(['git','clone','https://github.com/Pter61/context-i2w.git',str(repo)])
    if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=COMMIT:subprocess.check_call(['git','-C',str(repo),'checkout','--detach',COMMIT])
    sys.path.insert(0,str(repo))
    from model.model import build_model,IM2TEXT_OWM_Attn
    from model import clip as cm
    from src.utils import TargetPad
    from torchvision.transforms import Compose
    enc=cm._tokenizer.encoder
    for dst,src in [('<start_of_text>','<|startoftext|>'),('<end_of_text>','<|endoftext|>')]:
        if dst not in enc:enc[dst]=enc[src]
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False);strip=lambda sd:{k.removeprefix('module.'):v for k,v in sd.items()}
    sd=strip(ck['state_dict']);ad=strip(ck['state_dict_img2text']);del ck
    m=build_model(sd).float().eval();del sd
    adapter=IM2TEXT_OWM_Attn(transformer_width=m.transformer_width,vision_width=m.vision_width,embed_dim=m.embed_dim,middle_dim=512,output_dim=m.token_embedding.weight.shape[1],n_layer=2);adapter.load_state_dict(ad,strict=True);del ad;gc.collect()
    m=m.to(device).requires_grad_(False);adapter=adapter.to(device).eval().requires_grad_(False)
    prep=cm._transform(int(m.visual.input_resolution),False);pad=Compose([TargetPad(1.25),*prep.transforms])
    return m,adapter,prep,pad,cm.tokenize

def find_imgs(roots,needed):
 found={}
 for root in roots:
  if not root or not Path(root).exists():continue
  for p in Path(root).rglob('*'):
   if p.suffix.lower() in ('.png','.jpg','.jpeg','.webp') and p.stem in needed and p.is_file():found.setdefault(p.stem,p)
   if len(found)==len(needed):return found
 return found

def fetch_images(work,needed,custom=None,allow_download=True):
 found=find_imgs([custom,work/'ast_v8_mirror'/'raw',Path('/kaggle/input'),work],needed)
 if len(found)==len(needed):
  mirror=work/'ast_v8_mirror'/'raw'
  return found,('WISER verified SHA256' if all(p.is_relative_to(mirror) for p in found.values()) else 'existing image files')
 print('Local reference images:',len(found),'/',len(needed),flush=True)
 if not allow_download:raise FileNotFoundError('Attach FashionIQ images or set ALLOW_DOWNLOAD=True')
 dest=work/'ast_v8_mirror';dest.mkdir(exist_ok=True);archive=dest/'fashion-iq.7z';raw=dest/'raw'
 local=list(Path('/kaggle/input').rglob('fashion-iq.7z'))
 if local and not archive.exists():archive=local[0]
 if not archive.exists():
  import requests
  tmp=archive.with_suffix('.part');done=0
  print('Downloading verified WISER archive (~0.98 GB)',flush=True)
  with requests.get(MIRROR,stream=True,timeout=(30,180)) as r:
   r.raise_for_status()
   with tmp.open('wb') as f:
    for b in r.iter_content(8<<20):
     if b:f.write(b);done+=len(b)
     if done%(128<<20)<(8<<20):print('Downloaded MB:',round(done/1e6),flush=True)
  if sha(tmp)!=MIRROR_SHA:raise ValueError('WISER archive SHA256 mismatch; refusing to mix datasets')
  tmp.replace(archive)
 if sha(archive)!=MIRROR_SHA:raise ValueError('WISER archive SHA256 mismatch')
 if not (raw/'.outer_done').exists():
  raw.mkdir(exist_ok=True)
  exe=next((shutil.which(x) for x in ('7z','7za','7zr') if shutil.which(x)),None)
  if exe:subprocess.run([exe,'x',str(archive),f'-o{raw}','-y'],check=True)
  else:
   try:import py7zr
   except ImportError:
    subprocess.check_call([sys.executable,'-m','pip','-q','install','py7zr']);import py7zr
   with py7zr.SevenZipFile(archive) as z:z.extractall(raw)
  (raw/'.outer_done').touch()
 for p in list(raw.rglob('*')):
  if not p.is_file() or not p.name.lower().endswith(('.tar.gz','.tgz','.tar','.zip')):continue
  to=p.parent/(p.name+'__extracted');to.mkdir(exist_ok=True)
  if not (to/'.done').exists():
   if p.suffix=='.zip':
    with zipfile.ZipFile(p) as z:
     for n in z.namelist():
      if Path(n).is_absolute() or '..' in Path(n).parts:raise ValueError('Unsafe archive path')
     z.extractall(to)
   else:
    with tarfile.open(p) as z:z.extractall(to,filter='data')
   (to/'.done').touch()
 # Prefer mirror for all refs rather than combining image sources.
 mirror=find_imgs([raw],needed)
 if len(mirror)!=len(needed):raise FileNotFoundError(f'Mirror missing {len(needed-mirror.keys())} reference IDs')
 return mirror,'WISER verified SHA256'

def load_images(paths,prep):
 ims=[]
 for p in paths:
  with Image.open(p) as im:ims.append(prep(im.convert('RGB')))
 return torch.stack(ims)

def text_template(c):return 'a photo of <|replace|> , {} and {}'.format(c[1].strip(),c[0].strip())

def composed(model,tt,pseudo,split):return F.normalize(model.encode_text_img_retrieval(tt,pseudo,split_ind=split,repeat=False).float(),dim=-1)

def parse_json(s):
 dec=json.JSONDecoder()
 for i,c in enumerate(s):
  if c=='{':
   try:
    r,_=dec.raw_decode(s[i:]);
    if isinstance(r,dict):return r
   except ValueError:pass
 return None

def describe(js,cat):
 js=js or {};word={'toptee':'top'}.get(cat,cat)
 def g(k):
  x=js.get(k);x=[x] if isinstance(x,str) else x if isinstance(x,list) else []
  return [str(v).strip().lower() for v in x if str(v).strip()]
 head=' '.join(g('color')[:2]+g('sleeve')[:1]+g('length')[:1]+g('silhouette')[:1]);tail=', '.join(g('details')[:3]+g('neckline')[:1]);s=f'a photo of a {head} {word}'
 if tail:s+=' with '+tail
 return ' '.join(s.split())+f' , {word}'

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

def getfile(rel, expected, dest):
    dest=Path(dest); dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and blob_sha(dest.read_bytes())==expected:return dest
    for k in range(3):
        try:
            r=requests.get(RAW+rel,timeout=(15,120));r.raise_for_status()
            if blob_sha(r.content)!=expected:raise ValueError("Git blob mismatch: "+rel)
            tmp=dest.with_suffix(dest.suffix+".tmp");tmp.write_bytes(r.content);tmp.replace(dest);return dest
        except Exception:
            if k==2:raise
            time.sleep(k+1)

def metadata(cat):
    p=O/cat/"source";p.mkdir(parents=True,exist_ok=True)
    if cat=="dress":
        for name in ("dress_gallery_features.npy","dress_query_features.npy","dress_gallery_ids.json","dress_target_ranks.npy","cap.dress.val.json"):
            getfile(*DRESS_FILES[name],p/name)
        ids=read(p/"dress_gallery_ids.json");caps=read(p/"cap.dress.val.json")
        rank=np.load(p/"dress_target_ranks.npy").reshape(-1)
    else:
        a,b,c=OTHER_FILES[cat]
        caps=read(getfile(f"data/diagnostics/raw/cap.{cat}.val.json",a,p/"captions.json"))
        ids=read(getfile(f"data/diagnostics/raw/split.{cat}.val.json",b,p/"gallery_ids.json"))
        rank=np.load(getfile(BASE+f"features/{cat}_target_ranks.npy",c,p/"stored_ranks.npy")).reshape(-1)
    ids=list(map(str,ids))
    caps=[{"candidate":str(x["candidate"]),"target":str(x["target"]),"captions":list(x["captions"])} for x in caps]
    assert (len(caps),len(ids))==EXPECTED[cat] and len(rank)==len(caps)
    assert len(set(ids))==len(ids) and all(len(x["captions"])==2 and x["candidate"] in set(ids) and x["target"] in set(ids) for x in caps)
    return ids,caps,rank

def checkpoint():
    override=os.getenv("TEAM_CHECKPOINT")
    hits=[Path(override)] if override else sorted(INPUT.rglob("epoch_30.pt"))
    if len(hits)!=1:raise RuntimeError(f"Attach original epoch_30.pt or set TEAM_CHECKPOINT. Found {hits}")
    return hits[0],verify_checkpoint(hits[0])

def repo_ready():
    repo=W/"context-i2w-official"
    if not repo.exists():subprocess.check_call(["git","clone","https://github.com/Pter61/context-i2w.git",str(repo)])
    if subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()!=COMMIT:
        subprocess.check_call(["git","-C",str(repo),"checkout","--detach",COMMIT])
    return repo

def clip_load(ck):
    import types,packaging,packaging.version
    try:import pkg_resources
    except ImportError:
        pkg_resources=types.ModuleType("pkg_resources");sys.modules["pkg_resources"]=pkg_resources
    if not hasattr(pkg_resources,"packaging"):pkg_resources.packaging=packaging
    return load_models(repo_ready(),Path(ck),"cuda:0")

def ranges(start,end,shard,bs):
    mid=start+(end-start)//2
    lo,hi=(start,mid) if shard==0 else (mid,end)
    return [(i,min(i+bs,hi)) for i in range(lo,hi,bs)]

def cfg_read(cat):return read(O/cat/"runtime.json")

def visual_worker(cat,shard):
    torch.set_num_threads(2);cfg=cfg_read(cat);ids,caps,paths=cfg["ids"],cfg["caps"],cfg["images"]
    p=O/cat/"vision";p.mkdir(exist_ok=True)
    model,adapter,prep,_,txt_tokenize=clip_load(cfg["checkpoint"])
    from third_party.open_clip.clip import tokenize
    split=int(tokenize(["<|replace|>"])[0,1])
    norm=lambda x:F.normalize(x.float(),dim=-1)
    for count,(i,j) in enumerate(ranges(0,len(ids),shard,VIS_BATCH)):
        file=p/f"g_{i:05d}_{j:05d}.npz"
        if file.exists():continue
        plain=[];crops=[]
        for id in ids[i:j]:
            with Image.open(paths[id]) as im:
                im=im.convert("RGB");plain.append(prep(im));w,h=im.size
                y1=max(1,h//3);y2=max(y1+1,2*h//3)
                crops.extend(prep(im.crop(box)) for box in [(0,0,w,y1),(0,y1,w,y2),(0,y2,w,h)])
        with torch.inference_mode():
            x=model.encode_image_tokens(torch.stack(plain).to("cuda:0"))
            assert x.shape[1:]==(257,1024)
            g=norm(model.visual.ln_post(x[:,0])@model.visual.proj)
            stripe=F.adaptive_avg_pool2d(x[:,1:].transpose(1,2).reshape(j-i,1024,16,16),(3,1)).flatten(2).transpose(1,2)
            local=norm(adapter.ln_post_local(stripe)@adapter.proj_local)
            crop=torch.cat([norm(model.encode_image(torch.stack(crops[k:k+VIS_BATCH]).to("cuda:0"))) for k in range(0,len(crops),VIS_BATCH)]).reshape(j-i,3,768)
        atomic_npz(file,idx=np.arange(i,j),g=g.cpu().numpy(),local=local.cpu().numpy(),crop=crop.cpu().numpy())
        if count%30==0:print(f"{cat} GPU{shard} gallery row {j}/{len(ids)}",flush=True)
    word={"toptee":"top"}.get(cat,cat)
    for count,(i,j) in enumerate(ranges(0,len(caps),shard,VIS_BATCH)):
        file=p/f"q_{i:05d}_{j:05d}.npz"
        if file.exists():continue
        rr=caps[i:j];prompts=[]
        for r in rr:
            a,b=[str(x).strip() for x in r["captions"]]
            prompts.extend([f"a photo of a {word}, {a} and {b}",f"a photo of a {word}, {a}",f"a photo of a {word}, {b}"])
        with torch.inference_mode():
            pp=norm(model.encode_text(tokenize(prompts).to("cuda:0"))).reshape(j-i,3,768).cpu().numpy()
            t=norm(model.encode_text(txt_tokenize([" and ".join(c["captions"][::-1]) for c in rr]).to("cuda:0"))).cpu().numpy()
            kw={"idx":np.arange(i,j),"prompts":pp,"text":t}
            if cat!="dress":
                x=model.encode_image_tokens(load_images([paths[r["candidate"]] for r in rr],prep).to("cuda:0"))
                tt=tokenize([text_template(r["captions"]) for r in rr]).to("cuda:0");c=model.encode_text(tt)
                kw["q"]=composed(model,tt,adapter(c,x),split).cpu().numpy()
        atomic_npz(file,**kw)
        if count%30==0:print(f"{cat} GPU{shard} query row {j}/{len(caps)}",flush=True)
    print(f"{cat} visual shard {shard} done",flush=True)

def collect(folder,pat,keys,n):
    acc={k:[] for k in keys};ii=[]
    for file in sorted(folder.glob(pat)):
        with np.load(file,allow_pickle=False) as z:
            ii.extend(z["idx"].tolist())
            for k in keys:acc[k].append(z[k])
    assert sorted(ii)==list(range(n)),(folder,pat,len(ii),n)
    order=np.argsort(ii)
    return [np.concatenate(acc[k],axis=0)[order] for k in keys]

def publish(name,files):
    target=OUT/name;tmp=target.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name,path in files.items():z.write(path,name)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise RuntimeError("Corrupt archive")
    tmp.replace(target)
    print("CHECKPOINT READY — DOWNLOAD OR SAVE AS PERSISTENT INPUT:",target,flush=True)
    return target

def locate_zip(name,required=True):
    candidates=sorted(set([p for p in [OUT/name] if p.is_file()]+list(INPUT.rglob(name))))
    if not candidates:
        if required:raise FileNotFoundError(f"Attach {name} as a private Kaggle input or keep it in {OUT}")
        return None
    if len(candidates)>1 and len({sha(p) for p in candidates})!=1:raise RuntimeError(f"Conflicting checkpoints {name}: {candidates}")
    return candidates[0]

def extract_zip(path,dest):
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if Path(name).is_absolute() or ".." in Path(name).parts:raise ValueError("unsafe ZIP")
        z.extractall(dest)

def identity(meta):
    return hashlib.sha256(json.dumps(meta,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def verify_visual(path,cat):
    p=O/cat/"restored_visual";extract_zip(path,p)
    meta=read(p/"meta.json")
    assert meta["version"]==VERSION and meta["category"]==cat and meta["team_commit"]==TEAM_COMMIT
    assert meta["feature_sha"]==sha(p/"features.npz") and meta["ranks_sha"]==sha(p/"visual_ranks.csv")
    assert meta["weights_sha"]==sha(Path(__file__).parent/"weights.npz")
    return p,meta,identity(meta)

def evaluate(cat,G,M,ids,caps,scores,start,out):
    # Use the exact original fixed V6 penalty sorting and the handoff's frozen classifiers.
    torch.set_num_threads(4);w,U,RU=read_weights();ast=make_ast(G,ids,w)
    gg=transform(G,U);mm=transform(M,U);rg=transform(G,RU);rm=transform(M,RU)
    lookup={v:i for i,v in enumerate(ids)};target=np.array([lookup[c["target"]] for c in caps])
    cols={};aud=[]
    with threadpool_limits(limits=4):
        for i in range(0,len(caps),128):
            sl=slice(i,i+128);bt=target[sl];cc=caps[sl]
            def dot(x,y):return (torch.from_numpy(np.ascontiguousarray(x[sl]))@torch.from_numpy(np.ascontiguousarray(y)).T).numpy()
            plain,asml,rand=dot(M,G),dot(mm,gg),dot(rm,rg)
            mains={k:v[sl] for k,v in scores.items()}
            arms={"mix":plain,"asml":asml} if "i2w" in mains else {}
            for prefix,S in mains.items():
                arms[prefix]=S;arms[prefix+"_plain_mix"]=.9*S+.1*plain
                arms[prefix+"_random"]=.9*S+.1*rand;arms[prefix+"_asml"]=.9*S+.1*asml
                for lam in (.05,.15,.25):arms[f"{prefix}_asml_w{lam:g}"]=(1-lam)*S+lam*asml
            for name,S in arms.items():
                if name in mains or any(name==k+"_asml" for k in mains):
                    rr,rp,a=rank_penalty(S,bt,cc,ids,ast)
                    cols.setdefault(name+"_ast",[]).extend(rp.tolist())
                    for j,row in enumerate(a):aud.append({"category":cat,"query_index":start+i+j,"arm":name,**row})
                else:rr=rank_only(S,bt)
                cols.setdefault(name,[]).extend(rr.tolist())
    out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame({"query_index":np.arange(start,start+len(caps)),"reference_id":[c["candidate"] for c in caps],"target_id":[c["target"] for c in caps],"captions":[json.dumps(c["captions"],ensure_ascii=False) for c in caps],**cols})
    frame.to_csv(out/"ranks.csv",index=False);pd.DataFrame(aud).to_csv(out/"ast_audit.csv",index=False)
    report=pd.DataFrame([{"category":cat,"start":start,"end":start+len(caps),"arm":k,**metrics(v)} for k,v in cols.items()])
    report.to_csv(out/"metrics.csv",index=False);print(report[["arm","n","R@10","R@50"]].round(4).to_string(index=False),flush=True)
    return frame,report

def launch(phase,cat,gpus,start=0,end=0):
    ps=[];p=O/cat;p.mkdir(exist_ok=True)
    try:
        for shard in (0,1):
            env=os.environ.copy();env.update({"CUDA_VISIBLE_DEVICES":gpus[shard%len(gpus)],"OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","TOKENIZERS_PARALLELISM":"false","PYTHONUNBUFFERED":"1"})
            log=p/f"{phase}_{start}_{end}_shard{shard}.log";fh=log.open("a",buffering=1)
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"_worker",phase,cat,str(shard),str(start),str(end)],env=env,stdout=fh,stderr=subprocess.STDOUT)
            ps.append((proc,fh,log))
            if len(gpus)==1 and proc.wait()!=0:raise RuntimeError(log.read_text(errors="replace")[-4000:])
        while True:
            status=[x[0].poll() for x in ps]
            if any(x is not None and x!=0 for x in status):
                raise RuntimeError("\n".join(str(log)+"\n"+log.read_text(errors="replace")[-3000:] for _,_,log in ps))
            if all(x==0 for x in status):break
            for _,_,log in ps:
                print(log.name,log.read_text(errors="replace").splitlines()[-1:],flush=True)
            time.sleep(20)
    finally:
        for proc,fh,log in ps:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            fh.close()

def gpus():
    n=torch.cuda.device_count()
    if not n:raise RuntimeError("Enable GPU T4 x2")
    visible=os.getenv("CUDA_VISIBLE_DEVICES")
    return (visible.split(",") if visible and visible!="-1" else list(map(str,range(n))))[:min(n,2)]

def visual(cat):
    name=f"visual_{cat}.zip";existing=locate_zip(name,False)
    if existing:
        verify_visual(existing,cat);print("Already saved:",existing,flush=True);return existing
    ids,caps,stored=metadata(cat);ck,ckhash=checkpoint();repo_ready()
    paths,src=fetch_images(W,set(ids),None,True)
    meta={"version":VERSION,"category":cat,"team_commit":TEAM_COMMIT,"clip_commit":COMMIT,"checkpoint_sha":ckhash,"weights_sha":sha(Path(__file__).parent/"weights.npz"),"ids":ids,"caps":caps,"image_source":src}
    p=O/cat;sig=identity(meta)
    sp=p/"vision_signature.json"
    if sp.exists() and read(sp)!=sig:raise RuntimeError("Visual cache configuration changed; preserve then move stale cache.")
    write(sp,sig);write(p/"runtime.json",{"ids":ids,"caps":caps,"images":{k:str(v) for k,v in paths.items()},"checkpoint":str(ck)})
    launch("visual",cat,gpus())
    gg,L,C=collect(p/"vision","g_*.npz",["g","local","crop"],len(ids))
    P,T=collect(p/"vision","q_*.npz",["prompts","text"],len(caps))
    if cat=="dress":
        G=np.load(p/"source/dress_gallery_features.npy").astype(np.float32);Q=np.load(p/"source/dress_query_features.npy").astype(np.float32)
        cos=(G*gg).sum(1);assert cos.mean()>.99 and np.quantile(cos,.01)>.98,"Image/checkpoint mismatch"
        meta["gallery_cosine_mean"]=float(cos.mean())
    else:
        G=gg;Q,=collect(p/"vision","q_*.npz",["q"],len(caps))
    lookup={v:i for i,v in enumerate(ids)};ref=np.array([lookup[c["candidate"]] for c in caps]);targets=np.array([lookup[c["target"]] for c in caps])
    M=unit(G[ref]+T)
    base=[];ee=[];vv=[]
    torch.set_num_threads(4)
    g=torch.tensor(G);l=torch.tensor(L);c=torch.tensor(C).reshape(len(ids)*3,768)
    with torch.inference_mode():
        for i in range(0,len(caps),64):
            j=min(i+64,len(caps));q=torch.tensor(Q[i:j]);sg=q@g.T
            sl=torch.einsum("qkd,nld->qknl",l[ref[i:j]],l).max(-1).values.max(1).values
            e=.75*sg+.25*sl
            cr=torch.maximum(sg,(q@c.T).reshape(j-i,len(ids),3).max(-1).values)
            at=(torch.tensor(P[i:j]).reshape(-1,768)@c.T).reshape(j-i,3,len(ids),3).max(1).values.max(-1).values
            base.append(sg.numpy());ee.append(e.numpy());vv.append((.65*e+.25*cr+.10*at).numpy())
    S,E,V=map(np.concatenate,(base,ee,vv))
    # Baseline reproduction against the same pinned target rank files; not used in scoring.
    r=np.concatenate([rank_only(S[i:i+128],targets[i:i+128]) for i in range(0,len(caps),128)])
    diff=max(abs(metrics(r)[f"R@{k}"]-metrics(stored)[f"R@{k}"]) for k in (10,50,100))
    meta["baseline_check"]={"reproduced":metrics(r),"stored":metrics(stored),"max_gap_pp":diff}
    assert diff<=.5,f"Baseline mismatch {diff:.3f} pp"
    out=p/"visual_result";fr,report=evaluate(cat,G,M,ids,caps,{"i2w":S,"visual":V},0,out)
    assert np.array_equal(fr["i2w"].to_numpy(),r)
    meta["visual_report_gap_pp"]=max(abs(metrics(fr.visual)[f"R@{k}"]-v) for k,v in zip((10,50),REPORT[cat]["visual"]))
    # Only matrices needed for all future VLM segments, not raw tokens or crops.
    atomic_npz(out/"features.npz",G=G,Q=Q,M=M,e1a=E,visual=V)
    meta["feature_sha"]=sha(out/"features.npz");meta["ranks_sha"]=sha(out/"ranks.csv");write(out/"meta.json",meta)
    return publish(name,{"meta.json":out/"meta.json","features.npz":out/"features.npz","visual_ranks.csv":out/"ranks.csv","visual_metrics.csv":out/"metrics.csv","visual_ast_audit.csv":out/"ast_audit.csv"})

def vlm_worker(cat,shard,start,end):
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    torch.set_num_threads(2);cfg=cfg_read(cat);caps=cfg["caps"];paths=cfg["images"];src=cfg["vlm_snapshot"]
    p=O/cat/f"raw_{start:04d}_{end:04d}";p.mkdir(exist_ok=True)
    jobs=[i for lo,hi in ranges(start,end,shard,1) for i in range(lo,hi) if not (p/f"{i:05d}.json").exists()]
    if not jobs:return
    proc=AutoProcessor.from_pretrained(src,min_pixels=4*28*28,max_pixels=512*28*28,local_files_only=True);proc.tokenizer.padding_side="left"
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(src,torch_dtype=torch.float16,attn_implementation="sdpa",local_files_only=True).to("cuda:0").eval()
    for count,i in enumerate(jobs,1):
        r=caps[i]
        with Image.open(paths[r["candidate"]]) as im:img=im.convert("RGB").copy()
        instruction=" and ".join(str(s).strip() for s in r["captions"])
        msgs=[{"role":"user","content":[{"type":"image","image":img},{"type":"text","text":PROMPT+"\n\nModification instruction: "+instruction}]}]
        text=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        batch=proc(text=[text],images=[img],padding=True,return_tensors="pt").to("cuda:0")
        with torch.inference_mode():out=model.generate(**batch,max_new_tokens=192,do_sample=False,use_cache=True)
        answer=proc.batch_decode(out[:,batch["input_ids"].shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        js=parse_json(answer);write(p/f"{i:05d}.json",{"index":i,"candidate":r["candidate"],"captions":r["captions"],"raw":answer,"json":js,"parsed":js is not None,"description":describe(js,cat)})
        if count==1 or count%10==0 or count==len(jobs):print(f"{cat} [{start}:{end}] GPU{shard}: {count}/{len(jobs)}",flush=True)

def segment_name(cat,start,end):return f"vlm_{cat}_{start:04d}_{end:04d}.zip"
def blocks(cat):
    n=EXPECTED[cat][0];return [(i,min(i+BLOCK,n)) for i in range(0,n,BLOCK)]

def generation_signature(revision,transformers_version):
    return {"model":VLM_ID,"revision":revision,"transformers_version":transformers_version,"torch_version":str(torch.__version__),"prompt_sha":hashlib.sha256(PROMPT.encode()).hexdigest(),"precision":"float16","attention":"sdpa","min_pixels":4*28*28,"max_pixels":512*28*28,"max_new_tokens":192,"do_sample":False,"batch_size":1}

def known_generation():
    result=None
    for cat in CATS:
        for start,end in blocks(cat):
            path=locate_zip(segment_name(cat,start,end),False)
            if path:
                with zipfile.ZipFile(path) as z:m=json.loads(z.read("meta.json"))
                assert m["version"]==VERSION and m["category"]==cat and (m["start"],m["end"])==(start,end)
                g=m["generation"]
                if result is not None and g!=result:raise RuntimeError("Existing VLM blocks use different generation configs. Do not mix.")
                result=g
    return result

def vlm(cat,index):
    start,end=blocks(cat)[index];name=segment_name(cat,start,end)
    vp,meta,vid=verify_visual(locate_zip(f"visual_{cat}.zip"),cat)
    saved=locate_zip(name,False)
    if saved:
        with zipfile.ZipFile(saved) as z:smeta=json.loads(z.read("meta.json"))
        assert smeta["visual_identity"]==vid and (smeta["start"],smeta["end"])==(start,end)
        print("Already saved:",saved,flush=True);return saved
    ck,ckhash=checkpoint();assert ckhash==meta["checkpoint_sha"]
    ids,caps=meta["ids"],meta["caps"]
    paths,src=fetch_images(W,{r["candidate"] for r in caps[start:end]},None,True)
    from huggingface_hub import snapshot_download
    import transformers
    prior=known_generation();revision=prior["revision"] if prior else os.getenv("TEAM_VLM_REVISION")
    if prior:
        assert prior["transformers_version"]==transformers.__version__ and prior["torch_version"]==str(torch.__version__),"Match prior transformers/torch versions before resuming"
    local=os.getenv("TEAM_VLM_LOCAL")
    if local:
        if not revision:raise ValueError("For local Qwen set TEAM_VLM_REVISION to its actual snapshot commit")
        snap=local
    else:
        snap=snapshot_download(VLM_ID,revision=revision,allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
        actual=Path(snap).name
        if revision and len(revision)==40:assert actual==revision
        revision=actual
    gen=generation_signature(revision,transformers.__version__)
    if prior and prior!=gen:raise RuntimeError("VLM config changed")
    p=O/cat;sp=p/f"raw_{start:04d}_{end:04d}_signature.json";sig=identity({"visual":vid,"generation":gen,"start":start,"end":end})
    if sp.exists() and read(sp)!=sig:raise RuntimeError("VLM local checkpoint configuration mismatch")
    write(sp,sig);write(p/"runtime.json",{"ids":ids,"caps":caps,"images":{k:str(v) for k,v in paths.items()},"checkpoint":str(ck),"vlm_snapshot":str(snap)})
    launch("vlm",cat,gpus(),start,end)
    raw=p/f"raw_{start:04d}_{end:04d}"
    ds=[read(raw/f"{i:05d}.json") for i in range(start,end)]
    assert all(r["index"]==i and r["candidate"]==caps[i]["candidate"] and r["captions"]==caps[i]["captions"] for i,r in enumerate(ds,start))
    # CLIP encoding follows previous implementation; no extra VLM calls after generation.
    repo_ready();model,adapter,prep,_,_=clip_load(ck)
    from third_party.open_clip.simple_tokenizer import SimpleTokenizer
    tok=SimpleTokenizer()
    def token(s):
        a=[tok.encoder["<|startoftext|>"]]+tok.encode(s)[:75]+[tok.encoder["<|endoftext|>"]]
        x=torch.zeros(77,dtype=torch.long);x[:len(a)]=torch.tensor(a);return x
    q=[]
    with torch.inference_mode():
        for i in range(0,len(ds),64):
            x=torch.stack([token(r["description"]) for r in ds[i:i+64]]).to("cuda:0")
            q.append(F.normalize(model.encode_text(x).float(),dim=-1).cpu().numpy())
    q=np.concatenate(q);del model,adapter;gc.collect();torch.cuda.empty_cache()
    with np.load(vp/"features.npz",allow_pickle=False) as z:
        G=z["G"];M=z["M"][start:end];E=z["e1a"][start:end];V=z["visual"][start:end]
    # S_visual = .65 E + .25 crop + .10 attr; S_team = S_visual - .15 E + .15 S_vlm.
    # Equivalent algebra, floating point round-off may affect ties.
    sv=(torch.from_numpy(q)@torch.from_numpy(G).T).numpy()
    S=V-.15*E+.15*sv
    out=p/f"segment_{start:04d}_{end:04d}";fr,report=evaluate(cat,G,M,ids,caps[start:end],{"team":S},start,out)
    write(out/"descriptions.json",ds);atomic_npz(out/"vlm_features.npz",idx=np.arange(start,end),q=q)
    smeta={"version":VERSION,"category":cat,"start":start,"end":end,"visual_identity":vid,"generation":gen,"parsed":sum(r["parsed"] for r in ds),"n":len(ds),"ranks_sha":sha(out/"ranks.csv"),"descriptions_sha":sha(out/"descriptions.json"),"vlm_features_sha":sha(out/"vlm_features.npz")}
    write(out/"meta.json",smeta)
    return publish(name,{n:out/n for n in ("meta.json","ranks.csv","metrics.csv","ast_audit.csv","descriptions.json","vlm_features.npz")})

def summary():
    out=O/"summary";out.mkdir(exist_ok=True);status=[];rows=[];frames={};generation=known_generation()
    for cat in CATS:
        path=locate_zip(f"visual_{cat}.zip",False)
        if not path:
            status.append({"category":cat,"visual":False,"vlm_done":0,"vlm_total":EXPECTED[cat][0]});continue
        vp,meta,vid=verify_visual(path,cat)
        vr=pd.read_csv(vp/"visual_ranks.csv",dtype={"reference_id":str,"target_id":str})
        n=EXPECTED[cat][0];assert vr.query_index.tolist()==list(range(n))
        parts=[]
        for start,end in blocks(cat):
            path=locate_zip(segment_name(cat,start,end),False)
            if not path:continue
            dest=out/cat/f"{start:04d}";extract_zip(path,dest);sm=read(dest/"meta.json")
            assert sm["visual_identity"]==vid and sm["category"]==cat and (sm["start"],sm["end"])==(start,end) and sm["generation"]==generation
            for file,key in [("ranks.csv","ranks_sha"),("descriptions.json","descriptions_sha"),("vlm_features.npz","vlm_features_sha")]:assert sha(dest/file)==sm[key]
            fr=pd.read_csv(dest/"ranks.csv",dtype={"reference_id":str,"target_id":str})
            assert fr.query_index.tolist()==list(range(start,end))
            assert fr[["reference_id","target_id","captions"]].reset_index(drop=True).equals(vr.iloc[start:end][["reference_id","target_id","captions"]].reset_index(drop=True))
            parts.append(fr)
        vl=pd.concat(parts,ignore_index=True).sort_values("query_index") if parts else None
        done=0 if vl is None else len(vl);assert done<=n
        status.append({"category":cat,"visual":True,"vlm_done":done,"vlm_total":n,"visual_gap_vs_report_pp":meta["visual_report_gap_pp"]})
        no={"query_index","reference_id","target_id","captions"}
        for name in vr.columns:
            if name not in no:rows.append({"category":cat,"scope":"full_category","arm":name,**metrics(vr[name])})
        vr.to_csv(out/f"{cat}_visual_ranks.csv",index=False)
        if vl is not None:
            vl.to_csv(out/f"{cat}_team_ranks.csv",index=False)
            scope="full_category" if done==n else "partial_vlm_only"
            if done==n:assert vl.query_index.tolist()==list(range(n));frames[cat]=vr.merge(vl,on=["query_index","reference_id","target_id","captions"],validate="one_to_one")
            for name in vl.columns:
                if name not in no:rows.append({"category":cat,"scope":scope,"arm":name,**metrics(vl[name])})
            # Matched visual results for the same subset, not the whole category.
            for name in ["i2w","visual","visual_asml","visual_asml_ast"]:
                rows.append({"category":cat,"scope":"matched_vlm_rows","arm":name,**metrics(vr.iloc[vl.query_index.to_numpy()][name])})
    st=pd.DataFrame(status);st.to_csv(out/"progress.csv",index=False);print(st.to_string(index=False),flush=True)
    if not rows:return
    df=pd.DataFrame(rows);df.to_csv(out/"category_metrics.csv",index=False)
    full=df[df.scope=="full_category"];macro=full.groupby("arm").filter(lambda x:x.category.nunique()==3).groupby("arm",as_index=False)[["R@1","R@5","R@10","R@50","R@100","MRR"]].mean()
    macro.to_csv(out/"macro_metrics.csv",index=False)
    cis=[]
    if len(frames)==3:
        for prefix in ("i2w","visual","team"):
            for arm,b in [(prefix+"_plain_mix",prefix),(prefix+"_asml",prefix),(prefix+"_asml",prefix+"_plain_mix"),(prefix+"_asml",prefix+"_random"),(prefix+"_ast",prefix),(prefix+"_asml_ast",prefix+"_asml"),(prefix+"_asml_ast",prefix)]:
                for k in (10,50,100):
                    parts=[(frames[c].reference_id.to_numpy(),frames[c][arm].to_numpy(),frames[c][b].to_numpy()) for c in CATS]
                    d,lo,hi=grouped_ci(parts,k);cis.append({"main":prefix,"arm":arm,"comparison":b,"k":k,"delta_pp":d,"lo_pp":lo,"hi_pp":hi})
    pd.DataFrame(cis,columns=["main","arm","comparison","k","delta_pp","lo_pp","hi_pp"]).to_csv(out/"bootstrap.csv",index=False)
    write(out/"status.json",{"version":VERSION,"full_team_complete":len(frames)==3,"status":status,"generation":generation,"limitations":["Independent reconstruction; original Qwen descriptions and exact generation settings unavailable.","Partial blocks are not full-category results; team macro only when all categories complete.","No re-training; ASML/AST use frozen external weights. All FashionIQ categories previously explored. Sensitivity descriptive only.","Team score uses algebraically equivalent visual - .15 e1a + .15 VLM; float rounding may differ."]})
    files={p.name:p for p in out.iterdir() if p.is_file() and p.suffix in (".csv",".json")}
    return publish("staged_team_summary.zip",files)

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["visual","vlm","summary","status"]);p.add_argument("--category",choices=CATS,default="dress");p.add_argument("--block",type=int,default=-1);p.add_argument("--blocks-per-run",type=int,default=1)
    a=p.parse_args()
    if a.stage=="visual":visual(a.category)
    elif a.stage=="vlm":
        assert 1<=a.blocks_per_run<=3
        bb=blocks(a.category)
        missing=[i for i,(s,e) in enumerate(bb) if locate_zip(segment_name(a.category,s,e),False) is None]
        chosen=missing[:a.blocks_per_run] if a.block<0 else list(range(a.block,min(len(bb),a.block+a.blocks_per_run)))
        if not chosen:print("Category VLM already complete");return
        for index in chosen:vlm(a.category,index)
    else:summary()

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="_worker":
        _,_,phase,cat,shard,start,end=sys.argv
        if phase=="visual":visual_worker(cat,int(shard))
        else:vlm_worker(cat,int(shard),int(start),int(end))
    else:main()
