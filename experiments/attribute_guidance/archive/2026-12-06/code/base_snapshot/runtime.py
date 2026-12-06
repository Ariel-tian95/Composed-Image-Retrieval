"""Frozen real Context-I2W interface; projected local tokens are not VTE latents."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import bootstrap
from experiments.attribute_transition.runtime import Runtime as TransitionRuntime
from common import pil_load,resolve_image
from feature_cache import digest,stable_transform_repr
from protocol import fingerprint
from suite_runtime import read_cache

class Runtime(TransitionRuntime):
    def text(self,prompt):
        key=dict(text=prompt,checkpoint=self.sha,source=self.encoder_sources)
        p=self.cache/('amgm_text_'+fingerprint(key)+'.pt')
        def reader(p):
            b=torch.load(p,weights_only=True,map_location='cpu')
            if b['metadata']!=key:raise ValueError('Text cache source mismatch')
            return b['feature']
        def check(f):
            if f.shape!=(768,) or f.dtype!=torch.float32 or not torch.isfinite(f).all() or abs(float(f.norm())-1)>1e-4:raise ValueError('Text feature contract')
        f=read_cache(p,reader,check)
        if f is None:
            with torch.no_grad():f=F.normalize(self.model.encode_text(self.tokenize([prompt]).to(self.device)).float(),dim=-1)[0].cpu()
            check(f);torch.save(dict(metadata=key,feature=f),p)
        return f.to(self.device).clone().detach()

    def local(self,query):
        path=resolve_image(self.image_root,query['reference_id'])
        key=dict(checkpoint=self.sha,sources=self.encoder_sources,image=digest(path),transform=stable_transform_repr(self.transform),
                 projection='encode_image_tokens -> exclude CLS -> visual.ln_post -> visual.proj -> L2',implementation=digest(__file__))
        p=self.cache/('amgm_patches_'+fingerprint(key)+'.pt')
        def reader(p):
            b=torch.load(p,weights_only=True,map_location='cpu')
            if b['metadata']!=key:raise ValueError('Patch provenance mismatch')
            return b['features']
        def check(f):
            if f.shape!=(1,256,768) or f.dtype!=torch.float32 or not torch.isfinite(f).all() or not torch.allclose(f.norm(dim=-1),torch.ones(1,256),atol=1e-4):raise ValueError('Patch contract')
        f=read_cache(p,reader,check)
        if f is None:
            with torch.no_grad():
                pixels=self.transform(pil_load(path)).unsqueeze(0).to(self.device)
                raw=self.model.encode_image_tokens(pixels)[:,1:,:]
                f=F.normalize(self.model.visual.ln_post(raw)@self.model.visual.proj,dim=-1).float().cpu()
            check(f);torch.save(dict(metadata=key,features=f),p)
        return f.to(self.device).clone().detach()

    def frozen_versions(self):
        models=dict(clip=self.model,context=self.adapter,**{a:h[0] for a,h in self.backend.api._load_heads().items()})
        return {m+':'+n:(p._version,p.requires_grad) for m,model in models.items() for n,p in model.named_parameters()}
