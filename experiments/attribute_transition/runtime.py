"""Single frozen encoder, verified shared global features and cached query tokens.

Reuses suite_runtime.Inference @ 1f50f28 for checkpoint/source verification,
memberb_adapter.MemberB and suite_runtime.batch_heads for six native heads.
No CLIP surrogate heads and no target-image encoding in the query path.
"""
import bootstrap
import json
import numpy as np
import torch
import torch.nn.functional as F
from common import resolve_image,pil_load,ROOT
from feature_cache import digest,stable_transform_repr,image_cache
from suite_runtime import Inference,batch_heads,image_metadata,import_caches,read_cache
from protocol import fingerprint


class Runtime(Inference):
    def prepare(self,queries):
        q=queries
        path=resolve_image(self.image_root,q['reference_id'])
        metadata=dict(checkpoint=self.sha,sources=self.encoder_sources,
            source=digest(__file__),text=q['composed_text'],reference=digest(path),
            transform=stable_transform_repr(self.transform))
        file=self.cache/('transition_tokens_'+fingerprint(metadata)+'.pt')
        def reader(p):
            b=torch.load(p,map_location='cpu',weights_only=True)
            if b['metadata']!=metadata:raise ValueError('Token metadata mismatch')
            return b
        def check(b):
            if set(b)!={'metadata','tokens','context','image_tokens'}:raise ValueError('Token cache fields')
            if b['tokens'].shape!=(1,77) or b['tokens'].dtype!=torch.int64:raise ValueError('Token shape/type')
            if b['context'].shape!=(1,self.model.transformer_width):raise ValueError('Context shape')
            if b['image_tokens'].ndim!=3 or b['image_tokens'].shape[0]!=1 or b['image_tokens'].shape[-1]!=self.model.vision_width:raise ValueError('Image token shape')
            for k in ('context','image_tokens'):
                if not torch.isfinite(b[k]).all() or b[k].dtype!=torch.float32:raise ValueError('Invalid frozen token cache')
        saved=read_cache(file,reader,check)
        if saved is None:
            with torch.no_grad():
                tokens=self.tokenize([q['composed_text']]).long().to(self.device)
                pixels=self.transform(pil_load(path)).unsqueeze(0).to(self.device)
                saved=dict(metadata=metadata,tokens=tokens.cpu(),context=self.model.encode_text(tokens).float().cpu(),
                           image_tokens=self.model.encode_image_tokens(pixels).float().cpu())
            check(saved);temp=file.with_suffix('.tmp');torch.save(saved,temp);temp.replace(file)
        tokens=saved['tokens'].to(self.device);context=saved['context'].to(self.device);image=saved['image_tokens'].to(self.device)
        split=int(self.tokenize(['<|replace|>'])[0,1])
        def compose():
            # Frozen text encoder MUST remain in autograd here: pseudo-words
            # carry the feedback gradient from retrieval loss back into W_R.
            pseudo=self.adapter(context,image)
            return self.model.encode_text_img_retrieval(tokens,pseudo,split_ind=split,repeat=False)
        return compose

    def gallery(self,ids,cache_inputs):
        paths=[resolve_image(self.image_root,i) for i in ids]
        expected=dict(checkpoint=self.sha,transform=stable_transform_repr(self.transform),
            source=digest(ROOT/'model/model.py'),encoder='Context-I2W encode_image float32 L2')
        candidates=list(self.cache.glob('images_*.pt'))
        for root in cache_inputs:
            candidates.extend(root.rglob('images_*.pt'));candidates.extend(root.rglob('gallery_features_*.pt'))
        variants=[self.backend.api.SOURCE_HASHES['model/model.py'],self.backend.api.SOURCE_LF_HASHES['model/model.py']]
        audit=import_caches(candidates,self.cache,expected,variants)
        features,reused=image_cache(self.model,ids,paths,self.transform,self.device,self.batch_size,self.checkpoint,self.cache)
        meta=image_metadata(ids,paths,self.transform,self.sha)
        heads=self.backend.api._load_heads()
        self.vocabulary={a:dict(classes=list(h[1]),type='single' if h[2] is None else 'multi') for a,h in heads.items()}
        self.thresholds={a:list(h[2]) if h[2] is not None else None for a,h in heads.items()}
        key=dict(images=meta,heads=self.backend.provenance,classes=self.vocabulary,thresholds=self.thresholds,
            source=digest(__file__),batch_heads_source=digest(ROOT/'experiments/pilot_study/scripts/suite_runtime.py'))
        file=self.cache/('transition_attributes_'+fingerprint(key)+'.npz')
        def reader(p):
            with np.load(p,allow_pickle=False) as b:
                if json.loads(str(b['metadata']))!=key:raise ValueError('Attribute cache provenance')
                return {a:b[a].copy() for a in heads}
        def check(arrays):
            for a,values in arrays.items():
                if values.shape!=(len(ids),len(self.vocabulary[a]['classes'])) or not np.isfinite(values).all() or (values<0).any() or (values>1).any():raise ValueError('Invalid head scores')
                if self.vocabulary[a]['type']=='single' and not np.allclose(values.sum(1),1,atol=1e-5):raise ValueError('Invalid softmax')
        arrays=read_cache(file,reader,check)
        legacy_reuse=[]
        if arrays is None:
            # Reuse compatible six-head distributions from the sleeve delivery.
            # Reject missing provenance, changed weights/thresholds/classes and
            # stale image identities; do not rewrite historical artifacts.
            import suite_runtime
            found={}
            expected_classes={a:list(h[1]) for a,h in heads.items()}
            for root in cache_inputs:
                for old in sorted(root.rglob('attributes_*.npz')):
                    try:
                        with np.load(old,allow_pickle=False) as b:
                            m=json.loads(str(b['metadata']));im=m['image_metadata']
                            if m['memberb']!=self.backend.provenance or m['class_order']!=expected_classes or m['decision_thresholds']!=self.thresholds:raise ValueError('head contract differs')
                            if m['inference_source']!=digest(suite_runtime.__file__) or m['encoder_sources']!=self.encoder_sources:raise ValueError('head implementation differs')
                            if any(im[k]!=meta[k] for k in ('checkpoint','transform','encoder','source')):raise ValueError('image encoder differs')
                            if len(im['ids'])!=len(set(im['ids'])):raise ValueError('duplicate cached IDs')
                            six={a:b['memberb_'+a].copy() for a in heads}
                            for a,p in six.items():
                                if p.shape!=(len(im['ids']),len(expected_classes[a])) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('invalid old head array')
                            for j,(image_id,sha) in enumerate(zip(im['ids'],im['images'])):
                                found[(image_id,sha)]={a:p[j] for a,p in six.items()}
                            legacy_reuse.append(dict(path=str(old),status='verified'))
                    except (ValueError,KeyError,OSError,EOFError) as exc:
                        legacy_reuse.append(dict(path=str(old),status='skipped',reason=str(exc)))
            matches=[found.get((image_id,sha)) for image_id,sha in zip(ids,meta['images'])]
            if matches and all(r is not None for r in matches):
                arrays={a:np.stack([r[a] for r in matches]) for a in heads};check(arrays)
        if arrays is None:
            arrays=batch_heads(self.backend,features);check(arrays)
            temp=file.with_suffix('.tmp')
            with temp.open('wb') as stream:np.savez_compressed(stream,metadata=json.dumps(key,sort_keys=True),**arrays)
            temp.replace(file)
        return features,arrays,dict(image_cache_reused=reused,imports=audit,legacy_attribute_imports=legacy_reuse,attribute_cache=str(file),
            class_order=self.vocabulary,thresholds=self.thresholds,score_calibrated=False)
