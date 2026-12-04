"""Lightweight real-checkpoint autograd validation using SYNTHETIC pixels.

No original FashionIQ images available locally: this is execution/gradient
evidence only, NOT retrieval/attribute accuracy or a real-query experiment.
"""
import bootstrap
import argparse
import copy
import json
import tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from runtime import Runtime
from adaptation import IVSAdapter
from protocol import DEFAULTS
from suite_runtime import batch_heads
from common import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(DEFAULTS['seed'])
    engine=Runtime(a.checkpoint,'cpu',bootstrap.ROOT/'local_assets/checkpoint-smoke-cache')
    ivs=IVSAdapter(engine.model,engine.adapter,DEFAULTS)
    tokens=engine.tokenize(['a photo of <|replace|> , blue short sleeves and keep stripes'])
    pixels=torch.randn(1,3,224,224)
    with torch.no_grad():
        context=engine.model.encode_text(tokens);image=engine.model.encode_image_tokens(pixels)
        image_features=F.normalize(engine.model.encode_image(pixels).float(),dim=-1)
    head_scores=batch_heads(engine.backend,image_features)
    # Exercise the actual token/global-feature/head-cache paths using explicitly
    # synthetic PNGs. This is not a substitute for original FashionIQ pixels.
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        engine.image_root=Path(tmp)
        Image.fromarray(torch.randint(0,256,(224,224,3),dtype=torch.uint8).numpy()).save(Path(tmp)/'synthetic.png')
        ff,aa,audit=engine.gallery(['synthetic'],[])
        ff2,aa2,audit2=engine.gallery(['synthetic'],[])
        assert audit2['image_cache_reused'] and torch.equal(ff,ff2)
        assert all(__import__('numpy').array_equal(aa[k],aa2[k]) for k in aa)
        q=dict(reference_id='synthetic',composed_text='a photo of <|replace|> , blue short sleeves and keep stripes')
        prepared=engine.prepare(q)
        with torch.no_grad():before=prepared().clone()
        with torch.no_grad():after=engine.prepare(q)()
        assert torch.equal(before,after),'token-cache miss/hit mismatch'
    split=int(engine.tokenize(['<|replace|>'])[0,1])
    def compose():return engine.model.encode_text_img_retrieval(tokens,engine.adapter(context,image),split_ind=split,repeat=False)
    features=F.normalize(torch.randn(100,768),dim=-1)
    base=F.normalize(compose().detach(),dim=-1)
    vectors,diag=ivs.run(compose,features,torch.linspace(-1,1,100),torch.ones(100))
    assert diag['status']=='updated',diag
    assert all(torch.equal(p,ivs.original[n]) for n,p in ivs.params.items())
    assert all(not p.requires_grad for p in engine.model.parameters())
    assert all(not p.requires_grad for p in engine.adapter.parameters())
    assert all(not p.requires_grad for h in engine.backend.api._load_heads().values() for p in h[0].parameters())
    again,d2=ivs.run(compose,features,torch.linspace(-1,1,100),torch.ones(100))
    assert torch.equal(vectors,again),'cross-query reset not repeatable'
    report=dict(status='passed',input='synthetic random pixels and synthetic candidate features',
        real_checkpoint=True,real_six_heads=True,real_queries=False,classification_accuracy='not measured',
        retrieval_metrics='not measured',diagnostics=diag,query_delta=float((vectors-base).norm()),
        independent_repeat_equal=True,all_parameters_restored=True,
        synthetic_png_global_head_and_token_caches_verified=True,
        image_token_shape=list(image.shape),head_shapes={k:list(v.shape) for k,v in head_scores.items()},
        provenance=engine.provenance,torch=torch.__version__,device='cpu')
    write_json(a.output,report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
