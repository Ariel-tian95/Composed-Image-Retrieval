"""Fixed-weight, text-selected sleeve pilot. Targets opened only after ranking."""
import argparse
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from common import (RESULTS, ROOT, expected_data_paths, load_json, read_fashion_queries,
                    resolve_image, load_context_model, write_csv, write_json, pil_load)
from parse_attributes import parse_one
from feature_cache import image_cache, digest, stable_transform_repr, load_probability_cache

SEED = 20261203
WEIGHT = .02
VALUES = ['sleeveless', 'short', 'three_quarter', 'long']

def select(rows):
    eligible = []
    for q in rows:
        c = parse_one('sleeve_length', q['caption_1'] + ' ' + q['caption_2'])
        if c['parse_status'] == 'parsed' and c['operation'] in ('modify', 'exclude', 'preserve'):
            eligible.append(({k:v for k,v in q.items() if k != 'target_id'}, c))
    random.Random(SEED).shuffle(eligible)
    if len(eligible) < 32: raise ValueError('Fewer than 32 eligible queries')
    return eligible[:32]

def feedback(c, ref, cand):
    # Confidence gates are predeclared exploratory scores, not calibrated probabilities.
    def enough(p):
        s = np.sort(p); return s[-1] >= .35 and s[-1] - s[-2] >= .06
    if not enough(cand): return 0., 'insufficient', None
    requested = c['requested_value']
    if c['operation'] == 'preserve' and not requested:
        if not enough(ref): return 0., 'insufficient', None
        p = float(ref @ cand)
    elif c['operation'] == 'exclude':
        p = 1 - sum(float(cand[VALUES.index(v)]) for v in c['exclude_values'].split('|') if v in VALUES)
    elif requested in VALUES: p = float(cand[VALUES.index(requested)])
    else: return 0., 'no_constraint', None
    return 2*p-1, 'satisfied' if p >= .5 else 'violation', p

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint'); ap.add_argument('--prepare-only', action='store_true'); ap.add_argument('--queries', type=int, choices=[2,32], default=2); ap.add_argument('--batch-size', type=int, default=4); ap.add_argument('--max-gallery-seconds', type=float, default=3600); ap.add_argument('--attribute-backend', choices=['clip', 'memberb'], default='clip'); ap.add_argument('--memberb-package', type=Path); args=ap.parse_args()
    if args.attribute_backend == 'memberb' and (RESULTS/'metrics.json').exists():
        raise FileExistsError('Use a separate CIR_RESULTS directory for memberb; preserve original metrics')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    paths=expected_data_paths('shirt'); raw=read_fashion_queries('shirt'); chosen=select(raw)
    write_csv(RESULTS/'sample32.csv', [dict(q, **{k:v for k,v in c.items() if k != 'attribute'}) for q,c in chosen])
    write_json(RESULTS/'config.json', dict(seed=SEED, weight=WEIGHT, confidence=.35, margin=.06, gallery='full shirt validation', selection='text only', values=VALUES, queries=args.queries, attribute_backend=args.attribute_backend))
    if args.prepare_only: return
    if not torch.cuda.is_available(): raise RuntimeError('GPU required for execution; manifest prepared')
    checkpoint=Path(args.checkpoint); sha=digest(checkpoint)
    if sha != '155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4': raise ValueError('Checkpoint fingerprint mismatch')
    model, adapter, bundle=load_context_model(checkpoint, torch.device('cuda')); del bundle
    model.requires_grad_(False); adapter.requires_grad_(False)
    from model.clip import _transform
    from third_party.open_clip.clip import tokenize
    transform=_transform(model.visual.input_resolution, is_train=False)
    memberb = None
    if args.attribute_backend == 'memberb':
        from memberb_adapter import MemberB, sleeve_distribution, sleeve_supported
        memberb = MemberB(checkpoint, transform, 'cuda', args.memberb_package)
    ids=load_json(paths['gallery_split']); assert len(ids)==len(set(ids))==6346
    files=[resolve_image(paths['images'], i) for i in ids]
    chosen=chosen[:args.queries]
    # Benchmark missing-gallery execution before committing to the full encode.
    started=time.perf_counter()
    bench, reused=image_cache(model, ids[:64], files[:64], transform, 'cuda', args.batch_size, checkpoint, RESULTS/'cache')
    torch.cuda.synchronize(); elapsed=time.perf_counter()-started
    write_json(RESULTS/'benchmark.json', dict(images=64, seconds=elapsed, cached=reused, conservative_gallery_seconds=None if reused else elapsed*len(ids)/64))
    if not reused and elapsed*len(ids)/64 > args.max_gallery_seconds: raise RuntimeError('64-image estimate exceeds time budget; benchmark saved')
    gallery,_=image_cache(model, ids, files, transform, 'cuda', args.batch_size, checkpoint, RESULTS/'cache')
    if memberb is not None:
        gallery_attributes = memberb.predict_features(gallery)
        probs = np.stack([sleeve_distribution(p) for p in gallery_attributes])
        write_json(RESULTS/'memberb_gallery_attributes.json', dict(ids=ids, predictions=gallery_attributes, provenance=memberb.provenance))
    else:
        prompts=['a photo of a sleeveless shirt','a photo of a short-sleeved shirt','a photo of a three-quarter-sleeved shirt','a photo of a long-sleeved shirt']
        with torch.inference_mode():
            tf=torch.nn.functional.normalize(model.encode_text(tokenize(prompts).cuda()).float(),dim=-1)
            attr_file=RESULTS/'cache'/('sleeve_probs_'+sha[:12]+'.npz')
            attr_key=json.dumps(dict(ids=ids, checkpoint=sha, transform=stable_transform_repr(transform), source=digest(ROOT/'model/model.py'), prompts=prompts),sort_keys=True)
            if attr_file.exists():
                probs=load_probability_cache(attr_file, json.loads(attr_key), (len(ids),4))
            else:
                probs=torch.softmax(model.logit_scale.exp().clamp(max=100)*(gallery.cuda()@tf.T),-1).cpu().numpy()
                np.savez_compressed(attr_file,key=attr_key,probs=probs)
    write_csv(RESULTS/'attribute_predictions.csv', [dict(image_id=i, **{v:float(x) for v,x in zip(VALUES,p)}) for i,p in zip(ids,probs)])
    outputs=[]; evidence=[]; query_vectors=[]; ranked={}; index={i:n for n,i in enumerate(ids)}
    for q,c in chosen:
        ref,_=image_cache(model,[q['reference_id']],[resolve_image(paths['images'],q['reference_id'])],transform,'cuda',1,checkpoint,RESULTS/'cache')
        with torch.inference_mode():
            if memberb is None:
                rp=torch.softmax(model.logit_scale.exp().clamp(max=100)*(ref.cuda()@tf.T),-1)[0].cpu().numpy()
            else:
                attributes=memberb.predict_features(ref)[0]
                rp=sleeve_distribution(attributes)
                write_json(RESULTS/'memberb_references'/(q['query_id']+'.json'), attributes)
            text=tokenize([q['composed_text']]).cuda(); pixels=transform(pil_load(resolve_image(paths['images'],q['reference_id']))).unsqueeze(0).cuda()
            pseudo=adapter(model.encode_text(text),model.encode_image_tokens(pixels))
            vector=torch.nn.functional.normalize(model.encode_text_img_retrieval(text,pseudo,split_ind=int(tokenize(['<|replace|>'])[0,1]),repeat=False).float(),dim=-1).cpu()
        query_vectors.append(vector[0]); scores=(vector@gallery.T)[0].numpy(); order=np.argsort(-scores,kind='stable')[:100]; fb=[]
        for i in order:
            value,status,p=((0., 'unsupported', None) if memberb is not None and not sleeve_supported(c) else feedback(c,rp,probs[i])); fb.append(value); evidence.append(dict(query_id=q['query_id'],candidate_id=ids[i],status=status,satisfaction_probability=p,feedback=value))
        shuffled=list(fb); random.Random(SEED+int(q['source_index'])).shuffle(shuffled)
        orders={'A':order,'B':order[np.argsort(-(scores[order]+WEIGHT*np.array(fb)),kind='stable')],'C':order[np.argsort(-(scores[order]+WEIGHT*np.array(shuffled)),kind='stable')]}
        ranked[q['query_id']]=orders
        for method, ranking in orders.items():
            for rank,i in enumerate(ranking,1): outputs.append(dict(query_id=q['query_id'],method=method,rank=rank,candidate_id=ids[i],cosine=float(scores[i])))
    # Persist target-free results before opening target labels for evaluation.
    write_csv(RESULTS/'rankings.csv',outputs); write_csv(RESULTS/'constraint_evidence.csv',evidence)
    torch.save(dict(query_ids=[q['query_id'] for q,c in chosen],texts=[q['composed_text'] for q,c in chosen],features=torch.stack(query_vectors),checkpoint=sha),RESULTS/'query_features.pt')
    truth={r['query_id']:r['target_id'] for r in read_fashion_queries('shirt')}; ranks=[]; summary={}
    for method in ('A','B','C'):
        values=[]; deltas=[]
        for q,c in chosen:
            qid=q['query_id']; target=index[truth[qid]]; base=list(ranked[qid]['A']); current=list(ranked[qid][method]); before=base.index(target)+1 if target in base else 101; after=current.index(target)+1 if target in current else 101
            values.append(after); deltas.append(before-after); ranks.append(dict(query_id=qid,method=method,target_id=truth[qid],before=before,after=after,delta=before-after,rank_101_means='outside_top100'))
        summary[method]=dict(queries=len(values),**{f'R@{k}':100*sum(v<=k for v in values)/len(values) for k in (10,50,100)},improved=sum(d>0 for d in deltas),degraded=sum(d<0 for d in deltas),unchanged=sum(d==0 for d in deltas))
    write_csv(RESULTS/'evaluation_private/target_rank_changes.csv',ranks)
    write_json(RESULTS/'metrics.json',dict(status='real_execution',methods=summary,checkpoint=sha,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),ivs=False, attribute_backend=args.attribute_backend))
    cases=sorted([r for r in ranks if r['method']=='B'],key=lambda r:r['delta'])
    write_json(RESULTS/'evaluation_private/cases.json',dict(degraded_or_least_improved=cases[:3],improved_or_least_degraded=cases[-3:]))
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
