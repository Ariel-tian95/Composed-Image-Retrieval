"""Run real-image smoke then frozen 2/32/64-query comparison on one encoder."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
import torch

from common import load_json, resolve_image, set_seed, write_csv, write_json
from feature_cache import image_cache, digest, stable_transform_repr
from suite_protocol import (PARAMETERS, inputs_from_captions, verify_protocol,
                            rank_groups, fingerprint)
from suite_runtime import Inference, image_metadata, import_caches


def save_predictions(engine, ids, arrays, out):
    from suite_runtime import format_heads
    six={k.removeprefix('memberb_'):v for k,v in arrays.items() if k.startswith('memberb_')}
    rows=[];sleeve=[]
    for i,image_id in enumerate(ids):
        prediction=format_heads(engine.backend,six,i)
        for attr,record in prediction.items():
            rows.append(dict(image_id=image_id,attribute=attr,value=json.dumps(record['value'],ensure_ascii=False),
                             confidence=json.dumps(record['confidence']),status=record['status'],
                             score_calibrated=False))
        for method in ('B','B4','C'):
            sleeve.append(dict(image_id=image_id,method=method,probabilities=json.dumps(arrays[method][i].tolist()),
                               value_order='sleeveless|short|three_quarter|long' if method=='B4' else 'sleeveless|short|long'))
    write_csv(out/'image_attributes.csv',rows)
    write_csv(out/'sleeve_distributions.csv',sleeve)


def run_phase(engine, phase, records, ids, features, arrays, gallery_count, output, captions):
    from suite_evaluation import evaluate
    out=output/phase;out.mkdir(parents=True,exist_ok=True)
    by_id={image_id:i for i,image_id in enumerate(ids)}
    rankings={};rows=[];ev=[];vectors=[];coverage={m:Counter() for m in ('B','B4','C','D')}
    for q in records:
        vector=engine.encode_query(q);vectors.append(vector[0]);scores=(vector@features[:gallery_count].T)[0].numpy()
        ref=by_id[q['reference_id']]
        ordered,feedback,evidence=rank_groups(scores,q['constraint'],
                 {m:arrays[m][ref] for m in ('B','B4','C')},
                 {m:arrays[m][:gallery_count] for m in ('B','B4','C')},q['source_index'])
        rankings[q['query_id']]={m:[ids[int(i)] for i in order] for m,order in ordered.items()}
        base=ordered['A'];base_rank={int(index):i for i,index in enumerate(base,1)}
        # B/C/D feedback arrays align with the original A candidate order.
        position={int(index):i for i,index in enumerate(base)}
        for method,order in ordered.items():
            for rank,index in enumerate(order,1):
                fb=0. if method=='A' else float(feedback[method][position[int(index)]])
                rows.append(dict(query_id=q['query_id'],method=method,rank=rank,candidate_id=ids[int(index)],
                                 baseline_rank=base_rank[int(index)],cosine=float(scores[index]),feedback=fb,
                                 final_score=float(scores[index])+PARAMETERS['weight']*fb))
        for method,entries in evidence.items():
            for index,(value,status,probability) in zip(base,entries):
                coverage[method][status]+=1
                ev.append(dict(query_id=q['query_id'],candidate_id=ids[int(index)],method=method,status=status,
                               feedback=value,satisfaction_probability=probability,
                               evidence_assignment='permuted C, not evidence for this image' if method=='D' else 'candidate attribute prediction'))
        if len(vectors)%8==0 or len(vectors)==len(records):
            print(f'{phase}: ranked {len(vectors)}/{len(records)} queries',flush=True)
    # Persist all target-free inference artifacts before opening labels.
    write_csv(out/'rankings.csv',rows);write_csv(out/'constraint_evidence.csv',ev)
    write_json(out/'query_inputs.json',records)
    torch.save(dict(query_ids=[q['query_id'] for q in records],features=torch.stack(vectors),
                    checkpoint=engine.sha,source=engine.encoder_sources),engine.cache/(phase+'_query_features.pt'))
    candidate_total=len(records)*100
    coverage_rows=[]
    for method,counts in coverage.items():
        by_query=Counter()
        for r in ev:
            if r['method']==method and r['status'] in ('satisfied','violation'):by_query[r['query_id']]+=1
        coverage_rows.append(dict(method=method,candidate_pairs=candidate_total,
            reliable_pairs=counts['satisfied']+counts['violation'],
            feedback_coverage=(counts['satisfied']+counts['violation'])/candidate_total,
            queries_with_feedback=len(by_query),query_coverage=len(by_query)/len(records),
            nonzero_feedback_pairs=sum(r['feedback']!=0 for r in ev if r['method']==method),
            status_counts=json.dumps(counts,sort_keys=True)))
    write_csv(out/'feedback_coverage.csv',coverage_rows)
    # Only here read targets, for offline statistics after ranking output exists.
    raw=load_json(captions)
    truth={q['query_id']:str(raw[q['source_index']]['target']) for q in records}
    gallery_set=set(ids[:gallery_count])
    if not set(truth.values()).issubset(gallery_set):raise ValueError('Evaluation target outside gallery; do not filter queries')
    metrics,changes,paired=evaluate(rankings,[q['query_id'] for q in records],truth,phase,
                                    {q['query_id']:q['reference_id'] for q in records})
    metrics.update(provenance=engine.provenance,parameters=PARAMETERS)
    write_json(out/'metrics.json',metrics)
    write_csv(out/'evaluation_private/target_rank_changes.csv',changes)
    write_csv(out/'paired_statistics.csv',paired)
    print(phase,json.dumps(metrics['methods']),flush=True)
    return metrics


def make_archives(output, cache, destination=None):
    output=Path(output);cache=Path(cache);destination=Path(destination or output.parent)
    destination.mkdir(parents=True,exist_ok=True)
    analysis=destination/'sleeve_suite_analysis.zip'; features=destination/'sleeve_suite_features.zip'
    # Full six-head distributions are compressed npz in the feature package.
    for path,root in [(analysis,output),(features,cache)]:
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
            for p in sorted(root.rglob('*')):
                if p.is_file() and p!=path and p.suffix!='.tmp' and '.rejected' not in p.name:
                    z.write(p,p.relative_to(root))
    return [analysis,features]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','checkpoint','protocol','output','cache'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--images',type=Path);p.add_argument('--memberb-package',type=Path)
    p.add_argument('--device',default='cuda');p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--cache-input',type=Path,action='append',default=[])
    p.add_argument('--preflight-only',action='store_true')
    args=p.parse_args()
    if args.batch_size<1:raise ValueError('Batch size must be positive')
    if args.output.resolve()==args.cache.resolve() or args.cache.resolve().is_relative_to(args.output.resolve()) or args.output.resolve().is_relative_to(args.cache.resolve()):
        raise ValueError('Analysis and cache directories must be separate siblings')
    protocol=load_json(args.protocol)
    captions=next((args.data/f/f'cap.shirt.val.json' for f in ('json','captions') if (args.data/f/'cap.shirt.val.json').is_file()),None)
    if captions is None:raise FileNotFoundError('cap.shirt.val.json not found')
    rows=inputs_from_captions(captions);gallery=load_json(args.data/'image_splits/split.shirt.val.json')
    verify_protocol(protocol,rows,gallery)
    if len(gallery)!=6346 or len(set(gallery))!=6346:raise ValueError('Expected original 6346-image shirt validation gallery')
    args.output.mkdir(parents=True,exist_ok=True);args.cache.mkdir(parents=True,exist_ok=True)
    if (args.output/'runtime.json').exists() or (args.output/'completion.json').exists() or list(args.output.glob('*/metrics.json')):
        raise FileExistsError('Use a new analysis output directory; keep shared cache to resume efficiently')
    old=args.output/'protocol.json'
    if old.exists() and load_json(old)!=protocol:raise ValueError('Existing run has a different protocol; use a new output folder')
    write_json(old,protocol)
    if args.preflight_only:
        print('Frozen protocol and 2/32/64 phases verified; no inference performed');return
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA GPU unavailable; full experiment belongs on Kaggle GPU')
    set_seed(PARAMETERS['seed'])
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    print('Frozen protocol verified. Loading one official encoder and six frozen heads...',flush=True)
    engine=Inference(args.checkpoint,args.device,args.cache,args.memberb_package,args.batch_size)
    engine.image_root=args.images or args.data/'images'
    records=[*protocol['phases']['regression32'],*protocol['phases']['independent64']]
    ids=list(gallery)+sorted({r['reference_id'] for r in records}-set(gallery))
    paths=[resolve_image(engine.image_root,image_id) for image_id in ids]
    expected=dict(checkpoint=engine.sha,transform=stable_transform_repr(engine.transform),
                  source=digest(__import__('common').ROOT/'model/model.py'),encoder='Context-I2W encode_image float32 L2')
    candidates=list(args.cache.glob('images_*.pt'))
    for root in args.cache_input:
        candidates.extend(root.rglob('images_*.pt'))
        candidates.extend(root.rglob('gallery_features_*.pt'))
    api=engine.backend.api
    source_variants=[api.SOURCE_HASHES['model/model.py'],api.SOURCE_LF_HASHES['model/model.py']]
    cache_audit=import_caches(candidates,args.cache,expected,source_variants)
    for root in args.cache_input:
        for pattern in ('query_*.pt','attributes_*.npz'):
            for source in root.rglob(pattern):
                target=args.cache/source.name
                if not target.exists():
                    shutil.copy2(source,target)
                    cache_audit.append(dict(path=str(source),status='copied; content and metadata checked on use'))
    write_json(args.output/'cache_import_audit.json',cache_audit)
    started=time.perf_counter()
    print('Running actual three-image encoder/head/reranking smoke...',flush=True)
    engine.real_image_smoke(protocol['phases']['smoke2'],gallery,args.output/'real_image_smoke')
    print('Real-image smoke passed. Preparing shared gallery/reference feature union...',flush=True)
    # A single union of gallery and all reference images is prepared once.
    features,reused=image_cache(engine.model,ids,paths,engine.transform,engine.device,args.batch_size,args.checkpoint,args.cache)
    metadata=image_metadata(ids,paths,engine.transform,engine.sha)
    arrays=engine.all_probabilities(features,metadata)
    save_predictions(engine,ids,arrays,args.output)
    write_json(args.output/'feature_provenance.json',dict(metadata=metadata,all_images_reused=reused,
               unique_images=len(ids),gallery_count=len(gallery),gallery_prepare_calls=1,
               seconds=time.perf_counter()-started))
    write_json(args.output/'runtime.json',dict(engine.provenance,protocol_sha256=protocol['protocol_sha256'],
               source_files={p.name:digest(p) for p in Path(__file__).parent.glob('suite_*.py')},
               runner_source=digest(__file__),no_parameter_updates=True))
    for phase in ('smoke2','regression32','independent64'):
        # No early exit on good/bad recall, and never tune between phases.
        run_phase(engine,phase,protocol['phases'][phase],ids,features,arrays,len(gallery),args.output,captions)
    write_json(args.output/'completion.json',dict(status='completed',phases=['smoke2','regression32','independent64'],
        protocol_sha256=protocol['protocol_sha256'],classification_accuracy='not measured',
        independent_validation='64 previously unexposed queries relative to recorded exposure list',
        historical_training_encoder_equivalence='still unverified'))


if __name__=='__main__':
    main()
