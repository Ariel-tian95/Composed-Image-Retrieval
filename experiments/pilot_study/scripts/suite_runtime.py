"""Frozen real inference, shared image features and six-head probability cache."""
import gc
import hashlib
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, pil_load, resolve_image, write_json, write_csv
from feature_cache import digest, stable_transform_repr, validate, image_cache
from memberb_adapter import MemberB
from suite_protocol import fingerprint, PROMPTS3, PROMPTS4

CHECKPOINT_SHA='155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4'


def image_metadata(ids, paths, transform, checkpoint):
    return dict(checkpoint=checkpoint,ids=list(ids),images=[digest(p) for p in paths],
                transform=stable_transform_repr(transform),encoder='Context-I2W encode_image float32 L2',
                source=digest(ROOT/'model/model.py'))


def persist_images(directory, metadata, features):
    bundle=dict(metadata=metadata,features=features)
    validate(bundle,metadata)
    key=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
    p=Path(directory)/('images_'+key+'.pt'); p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.tmp');torch.save(bundle,temp);temp.replace(p)
    return p


def read_cache(file, loader, checker):
    if not file.exists():return None
    try:
        value=loader(file);checker(value);return value
    except (OSError,ValueError,KeyError,TypeError,AttributeError,RuntimeError,EOFError,pickle.UnpicklingError,zipfile.BadZipFile) as exc:
        rejected=file.with_name(file.name+'.rejected');index=1
        while rejected.exists():
            rejected=file.with_name(file.name+f'.rejected-{index}');index+=1
        file.rename(rejected)
        with (file.parent/'cache_rejections.jsonl').open('a',encoding='utf-8') as log:
            log.write(json.dumps(dict(path=str(file),retained_as=str(rejected),reason=str(exc)))+'\n')
        return None


def import_caches(candidates, destination, expected, source_variants=()):
    """Filter invalid/missing provenance. Never trust the old bare gallery tensor."""
    import shutil
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    audit=[]
    for path in sorted({Path(p).resolve() for p in candidates}):
        try:
            bundle=torch.load(path,map_location='cpu',weights_only=True)
            m=bundle['metadata'];validate(bundle,m)
            if len(m['ids'])!=len(set(m['ids'])) or len(m['images'])!=len(m['ids']):
                raise ValueError('Invalid cached image identities')
            normalized_source=False
            for k,v in expected.items():
                actual=stable_transform_repr(m[k]) if k=='transform' else m[k]
                if k=='source' and actual!=v and actual in source_variants and v in source_variants:
                    normalized_source=True;continue
                if actual!=v:raise ValueError('different '+k)
            if normalized_source:
                updated=dict(m,source=expected['source'],transform=stable_transform_repr(m['transform']))
                target=persist_images(destination,updated,bundle['features'])
            else:
                target=destination/path.name
                if target.resolve()!=path and not target.exists():shutil.copy2(path,target)
            audit.append(dict(path=str(path),status='provenance_verified',installed=str(target),
                              source_line_endings_normalized=normalized_source))
        except (OSError,ValueError,KeyError,TypeError,AttributeError,RuntimeError,EOFError,pickle.UnpicklingError) as exc:
            audit.append(dict(path=str(path),status='skipped',reason=str(exc)))
            if path.parent==destination.resolve():
                path.rename(path.with_suffix('.rejected'))
    return audit


@torch.inference_mode()
def batch_heads(backend, features, batch_size=256):
    """Use B's loaded frozen Linear modules; preserve its single/multi rules."""
    heads=backend.api._load_heads(); result={a:[] for a in heads}
    device=backend.api._device()
    for start in range(0,len(features),batch_size):
        x=features[start:start+batch_size].to(device)
        if x.dtype!=torch.float32 or x.shape[1:]!=(768,) or not torch.isfinite(x).all() or not torch.allclose(x.norm(dim=1),torch.ones(len(x),device=device),atol=1e-4):
            raise ValueError('B heads require unit-norm float32 [N,768] image features')
        for attr,(model,classes,cutoff) in heads.items():
            logits=model(x)
            result[attr].append((logits.softmax(-1) if cutoff is None else logits.sigmoid()).cpu().numpy())
    return {a:np.concatenate(values) for a,values in result.items()}


def format_heads(backend, probabilities, index):
    result={}
    for attr,(_model,classes,cutoff) in backend.api._load_heads().items():
        scores=probabilities[attr][index].tolist()
        if cutoff is None:
            best=int(np.argmax(scores));value=classes[best];confidence=scores[best];status='predicted'
        else:
            keep=sorted([i for i,s in enumerate(scores) if s>=cutoff[i]],key=lambda i:-scores[i])
            value=[classes[i] for i in keep];confidence=[scores[i] for i in keep]
            status='predicted' if keep else 'unknown'
        result[attr]=dict(value=value,confidence=confidence,status=status,probabilities=dict(zip(classes,scores)))
    return result


class Inference:
    def __init__(self, checkpoint, device, cache, package=None, batch_size=4):
        self.checkpoint=Path(checkpoint); self.device=torch.device(device)
        self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True);self.batch_size=batch_size
        self.sha=digest(checkpoint)
        if self.sha!=CHECKPOINT_SHA:raise ValueError('Official checkpoint hash mismatch')
        from model.model import build_model,IM2TEXT_OWM_Attn
        from model.clip import _transform
        from third_party.open_clip.clip import tokenize
        self.tokenize=tokenize
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
        state={k.removeprefix('module.'):v for k,v in saved['state_dict'].items()}
        self.model=build_model(state).float().to(self.device).eval().requires_grad_(False)
        self.adapter=IM2TEXT_OWM_Attn(transformer_width=self.model.transformer_width,
            vision_width=self.model.vision_width,embed_dim=self.model.embed_dim,middle_dim=512,
            output_dim=self.model.token_embedding.weight.shape[1],n_layer=2)
        self.adapter.load_state_dict({k.removeprefix('module.'):v for k,v in saved['state_dict_img2text'].items()})
        self.adapter.to(self.device).eval().requires_grad_(False)
        del saved,state;gc.collect()
        self.transform=_transform(self.model.visual.input_resolution,is_train=False)
        self.backend=MemberB(checkpoint,self.transform,str(self.device),package)
        self.encoder_sources={p:digest(ROOT/p) for p in self.backend.api.SOURCE_HASHES}
        self.image_root=None
        self.provenance=dict(self.backend.provenance,torch=torch.__version__,device=str(self.device),
                             image_encoder='Context-I2W encode_image float32 L2',
                             input_resolution=self.model.visual.input_resolution)

    @torch.inference_mode()
    def encode_query(self, q):
        path=resolve_image(self.image_root,q['reference_id'])
        metadata=dict(checkpoint=self.sha,sources=self.encoder_sources,transform=stable_transform_repr(self.transform),
                      text=q['composed_text'],reference_id=q['reference_id'],reference_sha=digest(path),
                      query_encoding_source=digest(__file__),tokenize_source=digest(ROOT/'third_party/open_clip/clip.py'))
        p=self.cache/('query_'+fingerprint(metadata)+'.pt')
        def reader(file):
            saved=torch.load(file,map_location='cpu',weights_only=True)
            if saved['metadata']!=metadata:raise ValueError('Query provenance mismatch')
            return saved['features']
        def check(vector):
            if vector.dtype!=torch.float32 or vector.shape!=(1,768) or not torch.isfinite(vector).all() or not torch.allclose(vector.norm(dim=-1),torch.ones(1),atol=1e-4):
                raise ValueError('Invalid composed query vector')
        vector=read_cache(p,reader,check)
        if vector is None:
            text=self.tokenize([q['composed_text']]).to(self.device)
            pixels=self.transform(pil_load(path)).unsqueeze(0).to(self.device)
            pseudo=self.adapter(self.model.encode_text(text),self.model.encode_image_tokens(pixels))
            split=int(self.tokenize(['<|replace|>'])[0,1])
            vector=F.normalize(self.model.encode_text_img_retrieval(text,pseudo,split_ind=split,repeat=False).float(),dim=-1).cpu()
            check(vector)
            torch.save(dict(metadata=metadata,features=vector),p)
        return vector

    @torch.inference_mode()
    def clip_probabilities(self,features,prompts):
        text=F.normalize(self.model.encode_text(self.tokenize(prompts).to(self.device)).float(),dim=-1)
        scale=self.model.logit_scale.exp().clamp(max=100)
        return torch.cat([torch.softmax(scale*(part.to(self.device)@text.T),-1).cpu()
                          for part in features.split(256)]).numpy()

    def all_probabilities(self,features,metadata):
        classes={a:list(h[1]) for a,h in self.backend.api._load_heads().items()}
        key=dict(image_metadata=metadata,encoder_sources=self.encoder_sources,
                 memberb=self.backend.provenance,prompts3=PROMPTS3,prompts4=PROMPTS4,
                 inference_source=digest(__file__),class_order=classes,score_calibrated=False,
                 decision_thresholds={a:list(h[2]) if h[2] is not None else None for a,h in self.backend.api._load_heads().items()})
        # Exclude runtime hardware from the cache key: float32 source/weights fixed.
        file=self.cache/('attributes_'+fingerprint(key)+'.npz')
        def reader(path):
            with np.load(path,allow_pickle=False) as b:
                if json.loads(str(b['metadata']))!=key:raise ValueError('Attribute source mismatch')
                return {k:b[k].copy() for k in b.files if k!='metadata'}
        expected={'B':3,'B4':4,**{'memberb_'+k:len(v) for k,v in classes.items()}}
        def check(arrays):
            if set(arrays)!=set(expected):raise ValueError('Incomplete attribute cache')
            for k,width in expected.items():
                p=arrays[k]
                if p.shape!=(len(features),width) or not np.issubdtype(p.dtype,np.floating) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
                    raise ValueError('Invalid probability array: '+k)
                if k in ('B','B4','memberb_category','memberb_sleeve_length','memberb_neckline') and not np.allclose(p.sum(1),1,atol=1e-5):
                    raise ValueError('Invalid single-class normalization')
        arrays=read_cache(file,reader,check)
        if arrays is None:
            six=batch_heads(self.backend,features)
            arrays={'B':self.clip_probabilities(features,PROMPTS3),'B4':self.clip_probabilities(features,PROMPTS4),
                    **{'memberb_'+k:v for k,v in six.items()}}
            check(arrays)
            np.savez_compressed(file,metadata=json.dumps(key,sort_keys=True),**arrays)
        # Map native B order to sleeveless, short, long without inventing a class.
        arrays['C']=arrays['memberb_sleeve_length'][:,[classes['sleeve_length'].index(k) for k in ['Sleeveless','Short Sleeves','Long Sleeved']]]
        return arrays

    @torch.inference_mode()
    def real_image_smoke(self, queries, gallery_ids, out):
        from suite_protocol import rank_groups
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        ids=list(dict.fromkeys([q['reference_id'] for q in queries[:2]]+gallery_ids[:3]))[:3]
        paths=[resolve_image(self.image_root,i) for i in ids]
        pixels=torch.stack([self.transform(pil_load(p)) for p in paths]).to(self.device)
        if pixels.shape!=(len(ids),3,224,224) or not torch.isfinite(pixels).all():
            raise ValueError('Official preprocessing must produce finite [N,3,224,224] pixels')
        raw=self.model.encode_image(pixels)
        f=F.normalize(raw.float(),dim=-1).cpu()
        metadata=image_metadata(ids,paths,self.transform,self.sha)
        persist_images(self.cache,metadata,f)
        probs=batch_heads(self.backend,f)
        checks=[]
        from attribute_recognition.verify_delivery import validate_output
        for index,image_id in enumerate(ids):
            public=self.backend.api.predict_from_features(f[index].numpy())
            validate_output(public,self.backend.package)
            batched=format_heads(self.backend,probs,index)
            error=max(abs(public[a]['probabilities'][k]-batched[a]['probabilities'][k]) for a in public for k in public[a]['probabilities'])
            if error>2e-5:raise AssertionError('B batch/public API numerical mismatch')
            if any(public[a]['value']!=batched[a]['value'] or public[a]['status']!=batched[a]['status'] for a in public):
                raise AssertionError('B batch/public API decisions differ')
            checks.append(dict(image_id=image_id,path=str(paths[index]),sha256=digest(paths[index]),
                feature_shape=list(f[index].shape),dtype=str(f.dtype),l2_norm=float(f[index].norm()),
                max_batch_public_probability_error=error,predictions=public))
        distributions=self.all_probabilities(f,metadata)
        q=queries[0];ref_index=ids.index(q['reference_id']);vector=self.encode_query(q)
        ranked,feedback,evidence=rank_groups((vector@f.T)[0].numpy(),q['constraint'],
                {m:distributions[m][ref_index] for m in ('B','B4','C')},
                {m:distributions[m] for m in ('B','B4','C')},q['source_index'])
        write_csv(out/'functional_rankings.csv',[dict(query_id=q['query_id'],method=m,rank=i,candidate_id=ids[int(j)])
                   for m,order in ranked.items() for i,j in enumerate(order,1)])
        report=dict(status='real_image_forward_passed',images=len(ids),raw_feature_shape=list(raw.shape),
                    normalized_feature_shape=list(f.shape),pixel_shape=list(pixels.shape),
                    records=checks,provenance=self.provenance,
                    classification_accuracy='not measured: no manually verified attribute labels',
                    retrieval='functional 3-image candidate test only; no retrieval metrics or target use')
        write_json(out/'real_image_smoke.json',report)
        return report
