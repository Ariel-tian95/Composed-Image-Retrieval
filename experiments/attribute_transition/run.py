"""A-G end-to-end: fixed Top100 reranking vs IVS full-gallery retrieval."""
import bootstrap
import argparse
import json
import time
import traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from common import write_json,write_csv,set_seed
from protocol import verify,fingerprint
from scoring import evaluate
from adaptation import IVSAdapter


def rank(scores,reference_index):
    scores=np.asarray(scores).copy()
    if not np.isfinite(scores).all():raise FloatingPointError('Invalid full-gallery scores')
    order=np.argsort(-scores,kind='stable')
    # Same reference exclusion for EVERY method, before selecting Top100.
    return order[order!=reference_index]


def infer_query(engine,ivs,q,ids,features,arrays,count,cfg):
    start=time.perf_counter();lookup={v:i for i,v in enumerate(ids)}
    ref=lookup[q['reference_id']];compose=engine.prepare(q)
    with torch.no_grad():base=F.normalize(compose().float(),dim=-1).detach()
    gallery=features[:count]
    scores=(base.cpu()@gallery.T)[0].numpy();order=rank(scores,ref);top=order[:cfg['topk']]
    candidate={a:p[top] for a,p in arrays.items()};reference={a:p[ref] for a,p in arrays.items()}
    feedback_start=time.perf_counter()
    normal=evaluate(q['constraints'],reference,candidate,engine.vocabulary,engine.thresholds,cfg)
    soft=evaluate(q['constraints'],reference,candidate,engine.vocabulary,engine.thresholds,cfg,transition=False)
    no_gate=evaluate(q['constraints'],reference,candidate,engine.vocabulary,engine.thresholds,cfg,gate=False)
    feedback_seconds=time.perf_counter()-feedback_start
    orders={'A':order};diagnostics={};evidence=[];proxies=[]
    for name,ev in [('B',normal),('C',soft)]:
        rerank=top[np.argsort(-(scores[top]+cfg['weight']*ev['score']),kind='stable')]
        orders[name]=np.concatenate([rerank,order[len(top):]])
    for j,index in enumerate(top):
        evidence.append(dict(query_id=q['query_id'],candidate_id=ids[index],baseline_rank=j+1,
            score=float(normal['score'][j]),reliability=float(normal['reliability'][j]),coverage=float(normal['coverage'][j]),
            details=normal['details'][j]))
    candidate_tensor=gallery[top].to(engine.device).clone()
    for method in cfg['methods']:
        t=time.perf_counter()
        if method in ('A','B','C'):
            diagnostics[method]=dict(status='not_applicable',seconds=0.)
        else:
            ev=no_gate if method=='E' else normal
            values=ev['score'].copy();rel=ev['reliability'].copy()
            if method=='G':
                # Shuffle values only within the reliable subset. Keep evidence
                # mask, values' multiset and overall original relevance fixed.
                seed=int(fingerprint([cfg['seed'],q['query_id']])[:8],16)
                good=np.flatnonzero(rel>0);rng=np.random.default_rng(seed)
                values[good]=values[rng.permutation(good)]
            adapted,diag=ivs.run(compose,candidate_tensor,
                torch.as_tensor(values,dtype=torch.float32,device=engine.device),
                torch.as_tensor(rel,dtype=torch.float32,device=engine.device),no_anchor=method=='F')
            # Critical: recompute cosine scores against the ENTIRE gallery.
            orders[method]=rank((adapted.cpu()@gallery.T)[0].numpy(),ref)
            diag['retrieval_seconds']=time.perf_counter()-t;diagnostics[method]=diag
    # Output attribute proxies for actual final Top10, including newly retrieved
    # D candidates outside the original Top100. This is NOT accuracy evidence.
    for method in cfg['methods']:
        selected=orders[method][:10]
        ev=evaluate(q['constraints'],reference,{a:p[selected] for a,p in arrays.items()},engine.vocabulary,engine.thresholds,cfg)
        proxies.append(dict(method=method,proxy_score_at10=float(ev['score'].mean()),
            feedback_coverage_at10=float(ev['coverage'].mean()),reliable_candidates=int((normal['reliability']>0).sum()),
            proxy_is_independent_accuracy=False))
    return orders,dict(query_id=q['query_id'],diagnostics=diagnostics,proxies=proxies,
        feedback_seconds=feedback_seconds,total_seconds=time.perf_counter()-start,
        parameter_restored=True,targets_read=False),evidence


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','checkpoint','protocol','output','cache'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--images',type=Path);p.add_argument('--memberb-package',type=Path)
    p.add_argument('--cache-input',type=Path,action='append',default=[])
    p.add_argument('--device',default='cuda');p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--phases',nargs='+');p.add_argument('--preflight-only',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args();protocol=json.loads(a.protocol.read_text(encoding='utf-8'));verify(protocol,a.data)
    cfg=protocol['parameters'];phases=a.phases or list(protocol['phases'])
    if set(phases)-protocol['phases'].keys():raise ValueError('Unknown phase')
    if a.output.resolve()==a.cache.resolve() or a.output.resolve().is_relative_to(a.cache.resolve()) or a.cache.resolve().is_relative_to(a.output.resolve()):raise ValueError('Use separate sibling analysis/cache directories')
    a.output.mkdir(parents=True,exist_ok=True);old=a.output/'protocol.json'
    if old.exists():
        if not a.resume:raise FileExistsError('Use new output directory or --resume')
        if json.loads(old.read_text(encoding='utf-8'))!=protocol:raise ValueError('Cannot resume with changed protocol')
    else:write_json(old,protocol)
    write_json(a.output/'preflight.json',dict(status='passed',phases=phases,protocol_sha256=protocol['protocol_sha256'],targets_read=False))
    if a.preflight_only:return
    if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: use Kaggle GPU')
    set_seed(cfg['seed']);torch.use_deterministic_algorithms(True,warn_only=True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from runtime import Runtime
    engine=Runtime(a.checkpoint,a.device,a.cache,a.memberb_package,a.batch_size)
    engine.image_root=a.images or a.data/'images';ivs=IVSAdapter(engine.model,engine.adapter,cfg)
    signature=fingerprint(dict(protocol=protocol['protocol_sha256'],sources={f.name:__import__('feature_cache').digest(f) for f in Path(__file__).parent.glob('*.py')},backend=engine.provenance))
    runtime=a.output/'runtime.json'
    if runtime.exists() and json.loads(runtime.read_text(encoding='utf-8'))['signature']!=signature:raise ValueError('Resume source/model signature mismatch')
    write_json(runtime,dict(signature=signature,provenance=engine.provenance,parameters=cfg))
    # Run functional smoke phases before formal phases, without parameter tuning.
    phases=sorted(phases,key=lambda s:(not s.startswith('smoke'),list(protocol['phases']).index(s)))
    failures=[]
    for phase in phases:
        out=a.output/phase;out.mkdir(parents=True,exist_ok=True)
        try:
            queries=protocol['phases'][phase];cat=queries[0]['category']
            gallery=json.loads((a.data/'image_splits'/f'split.{cat}.val.json').read_text(encoding='utf-8'))
            ids=gallery+sorted({q['reference_id'] for q in queries}-set(gallery))
            features,arrays,audit=engine.gallery(ids,a.cache_input)
            write_json(out/'cache_audit.json',audit)
            # Full distributions, predictions, decision thresholds and uncertainty
            # are exported once per phase, using native head class orders.
            predicted=[]
            for i,image_id in enumerate(ids):
                for attr,values in arrays.items():
                    classes=engine.vocabulary[attr]['classes'];multi=engine.vocabulary[attr]['type']=='multi'
                    indexes=np.flatnonzero(values[i]>=engine.thresholds[attr]) if multi else [int(values[i].argmax())]
                    known=bool(len(indexes)) if multi else __import__('scoring').single_reliability(values[i],cfg['confidence'],cfg['margin'],True)>0
                    predicted.append(dict(image_id=image_id,attribute=attr,scores=values[i].tolist(),class_order=classes,
                        prediction=[classes[j] for j in indexes],status='predicted' if known else 'uncertain',score_calibrated=False))
            with (out/'attributes.jsonl').open('w',encoding='utf-8') as stream:
                for r in predicted:stream.write(json.dumps(r,ensure_ascii=False)+'\n')
            del predicted
            records=[]
            for i,q in enumerate(queries):
                path=out/'queries'/q['query_id'];path.parent.mkdir(exist_ok=True)
                done=path.with_suffix('.json');packed=path.with_suffix('.npz')
                if not (a.resume and done.exists() and packed.exists()):
                    orders,diagnostic,evidence=infer_query(engine,ivs,q,ids,features,arrays,len(gallery),cfg)
                    temp=path.with_suffix('.tmp')
                    with temp.open('wb') as stream:np.savez_compressed(stream,gallery_ids=np.array(gallery),**orders)
                    temp.replace(packed)
                    write_json(path.with_suffix('.evidence.json'),evidence)
                    write_json(done,dict(diagnostic,signature=signature))
                record=json.loads(done.read_text(encoding='utf-8'))
                if record['signature']!=signature:raise ValueError('Stale completed query')
                records.append(record)
                print(f'{phase} {i+1}/{len(queries)} '+str({m:d['status'] for m,d in record['diagnostics'].items()}),flush=True)
            write_json(out/'completion.json',dict(query_ids=[q['query_id'] for q in queries],signature=signature))
            summaries={}
            for m in cfg['methods']:
                ds=[r['diagnostics'][m] for r in records]
                summaries[m]=dict(queries=len(ds),**{s+'_rate':sum(d['status']==s for d in ds)/len(ds) for s in ('updated','skipped','reverted')},
                    mean_seconds=float(np.mean([d['seconds'] for d in ds])))
            write_json(out/'update_summary.json',summaries)
            write_csv(out/'proxy_metrics.csv',[dict(query_id=r['query_id'],**p) for r in records for p in r['proxies']])
            from evaluation import evaluate_phase
            print(phase,evaluate_phase(a.output,protocol,phase,a.data),flush=True)
            del features,arrays
        except Exception as exc:
            ivs.restore();failures.append(dict(phase=phase,error=str(exc)))
            write_json(out/'failure.json',dict(error=str(exc),traceback=traceback.format_exc()))
            print('FAILED',phase,str(exc),flush=True)
            # Preserve per-query results, continue other independent phases.
    write_json(a.output/'completion.json',dict(status='partial_failure' if failures else 'completed',failures=failures))
    if failures:raise RuntimeError('Some phases failed; preserved completed results and per-phase failure.json')


if __name__=='__main__':main()
