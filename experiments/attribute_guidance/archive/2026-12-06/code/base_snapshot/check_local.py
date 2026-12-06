"""Real frozen weights + SYNTHETIC pixels, and historical real global features.

No real local grounding, labels, or FashionIQ Recall is measured.
"""
import argparse
import json
import time
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import bootstrap
from runtime import Runtime
from module import AMGM,parameters_report
from operations import rule_operations,build_tokens
from optimize import adapt
from feature_cache import digest

def checksum(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(20261206);started=time.perf_counter()
    engine=Runtime(a.checkpoint,'cpu',a.output.parent/'cache_local',a.package,1)
    # Exact streamed byte hashes: avoids duplicating 2.5GB parameters in memory.
    before=dict(clip=checksum(engine.model),context=checksum(engine.adapter))
    heads=engine.backend.api._load_heads();before.update({k:checksum(h[0]) for k,h in heads.items()})
    saved=torch.load(a.features,weights_only=True,map_location='cpu');features=saved['features'][:100].clone().float()
    vocabulary={k:dict(classes=list(h[1]),type='single' if h[2] is None else 'multi') for k,h in heads.items()}
    ops=rule_operations('from long sleeves to short sleeves; keep red; remove stripes',vocabulary)
    tokens,rows=build_tokens(ops,engine.text,vocabulary=vocabulary)
    # Real checkpoint interfaces; image is deliberately synthetic, not a FashionIQ photo.
    with torch.no_grad():
        pixels=torch.zeros(1,3,224,224);raw=engine.model.encode_image_tokens(pixels)
        patches=F.normalize(engine.model.visual.ln_post(raw[:,1:])@engine.model.visual.proj,dim=-1).float()
        text=engine.tokenize(['a photo of <|replace|> , short sleeves and red']).long()
        pseudo=engine.adapter(engine.model.encode_text(text),raw)
        base=F.normalize(engine.model.encode_text_img_retrieval(text,pseudo,split_ind=int(engine.tokenize(['<|replace|>'])[0,1]),repeat=False).float(),dim=-1)
    module=AMGM();cfg=dict(min_candidates=5)
    # Historical real-feature head feedback, without target IDs. Attribute scores
    # do not establish semantic relevance to this synthetic reference.
    from suite_runtime import batch_heads
    arrays=batch_heads(engine.backend,features)
    sleeve=arrays['sleeve_length'];classes=vocabulary['sleeve_length']['classes'];j=classes.index('Short Sleeves')
    feedback=torch.tensor(sleeve[:,j]-np.max(np.delete(sleeve,j,axis=1),axis=1));sorted_scores=np.sort(sleeve,axis=1)
    reliability=torch.tensor(((sorted_scores[:,-1]>=.35)&(sorted_scores[:,-1]-sorted_scores[:,-2]>=.06)).astype(np.float32))
    updated,diag=adapt(module,base,patches,tokens,features,feedback,reliability,cfg)
    with torch.no_grad():global_only,info=module(features[:1],features[:1,None,:],tokens)
    after=dict(clip=checksum(engine.model),context=checksum(engine.adapter));after.update({k:checksum(h[0]) for k,h in heads.items()})
    if before!=after:raise AssertionError('Frozen originals changed')
    r=dict(kind='real_checkpoint_synthetic_pixels_and_legacy_real_global_features',checkpoint=digest(a.checkpoint),historical_features=digest(a.features),
           feature_provenance_limit='legacy cache lacks pixel/preprocess/source hashes; not trusted for formal evaluation',
           raw_token_shape=list(raw.shape),projected_synthetic_patch_shape=list(patches.shape),global_features_shape=list(features.shape),
           base_shape=list(base.shape),parameters=parameters_report(module),original_hashes_before=before,original_hashes_after=after,
           originals_exactly_unchanged=True,optimization=diag,global_only_shift=float((global_only-features[:1]).norm()),
           operations=rows,seconds=time.perf_counter()-started,real_pixels_used=False,real_retrieval_metrics=None,
           local_grounding_verified=False,torch=torch.__version__)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2),encoding='utf-8');print(json.dumps({k:r[k] for k in ('kind','seconds','originals_exactly_unchanged','optimization')},indent=2))

if __name__=='__main__':main()
