"""A/D/E/F/G full-gallery evaluation. No target IDs are optimization inputs."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import bootstrap
from runtime import Runtime
from module import AMGM,parameters_report
from operations import rule_operations,validate,build_tokens,legacy_constraints
from optimize import adapt,DEFAULTS
from protocol import verify,fingerprint
from scoring import evaluate
from common import write_json,write_csv
from feature_cache import digest
from suite_runtime import image_metadata

def rank(scores,ref):
    if not np.isfinite(scores).all():raise FloatingPointError('Nonfinite scores')
    order=np.argsort(-scores,kind='stable');return order[order!=ref]

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--images',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--package',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--protocol',type=Path,default=Path(__file__).parents[1]/'attribute_transition/protocol_frozen.json');p.add_argument('--phases',nargs='+',default=['smoke_shirt']);p.add_argument('--device',default='cuda');p.add_argument('--resume',action='store_true');p.add_argument('--operations-json',type=Path);p.add_argument('--config',type=Path,default=Path(__file__).parent/'configs/default.json');a=p.parse_args()
    cfg=json.loads(a.config.read_text(encoding='utf-8'));torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
    protocol=json.loads(a.protocol.read_text(encoding='utf-8'));verify(protocol,a.data)
    requested=set(a.phases)
    if requested-set(protocol['phases']):raise ValueError('Unknown phase')
    impl={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    signature=fingerprint(dict(config=cfg,protocol=protocol['protocol_sha256'],implementation=impl,checkpoint=digest(a.checkpoint),
                                operations=digest(a.operations_json) if a.operations_json else None))
    a.output.mkdir(parents=True,exist_ok=True);receipt=a.output/'run_config.json'
    if receipt.exists():
        if not a.resume or json.loads(receipt.read_text(encoding='utf-8'))['signature']!=signature:raise ValueError('Existing output or incompatible resume')
    elif any(a.output.iterdir()):raise ValueError('Nonempty unversioned output')
    write_json(receipt,dict(signature=signature,config=cfg,protocol=protocol['protocol_sha256'],kind='episodic_test_time_AMGM',source=impl))
    imported=json.loads(a.operations_json.read_text(encoding='utf-8')) if a.operations_json else {}
    if not isinstance(imported,dict):raise ValueError('Imported operations must map query IDs to lists')
    engine=Runtime(a.checkpoint,a.device,a.cache,a.package,4);engine.image_root=a.images
    frozen=engine.frozen_versions()
    module=AMGM(**cfg['model']).to(engine.device);write_json(a.output/'parameters.json',parameters_report(module))
    for phase in a.phases:
        rows=protocol['phases'][phase];category=rows[0]['category'];ids=json.loads((a.data/'image_splits'/f'split.{category}.val.json').read_text(encoding='utf-8'))
        union=ids+sorted({q['reference_id'] for q in rows}-set(ids));features,arrays,audit=engine.gallery(union,[]);features=features.clone()
        if hasattr(engine,'sha'):
            from common import resolve_image
            provenance=image_metadata(union,[resolve_image(a.images,i) for i in union],engine.transform,engine.sha)
            phase_source=fingerprint(dict(images=provenance,heads=engine.backend.provenance,signature=signature))
            stamp=a.output/phase/'input_signature.json'
            if stamp.exists() and json.loads(stamp.read_text(encoding='utf-8'))['signature']!=phase_source:raise ValueError('Resume image/head provenance changed')
            write_json(stamp,dict(signature=phase_source))
        write_json(a.output/phase/'cache_audit.json',audit)
        index={v:i for i,v in enumerate(union)}
        for query in rows:
            qid=query['query_id'];dest=a.output/phase/'queries'/qid
            if a.resume and dest.with_suffix('.npz').exists() and dest.with_suffix('.json').exists():continue
            started=time.perf_counter();ref=index[query['reference_id']]
            base=engine.encode_query(query).to(engine.device).clone();patches=engine.local(query)
            records=validate(imported[qid],engine.vocabulary) if qid in imported else rule_operations(query['caption_2']+'; '+query['caption_1'],engine.vocabulary)
            reference={}
            for attr,definition in engine.vocabulary.items():
                values=arrays[attr][ref];j=int(values.argmax());order=np.sort(values)
                reliable=definition['type']=='single' and order[-1]>=.35 and order[-1]-order[-2]>=.06
                reference[attr]=dict(value=definition['classes'][j] if reliable else None,reliability=float(values[j]) if reliable else 0.)
            tokens,semantics=build_tokens(records,engine.text,reference,engine.vocabulary)
            global_feature=features[ref:ref+1].to(engine.device).clone()
            gallery=features[:len(ids)].to(engine.device).clone();scores=(base@gallery.T)[0].cpu().numpy();initial=rank(scores,ref);top=initial[:100]
            ev=evaluate(legacy_constraints(records),{k:v[ref] for k,v in arrays.items()},{k:v[top] for k,v in arrays.items()},engine.vocabulary,engine.thresholds,dict(confidence=.35,margin=.06))
            reward=torch.tensor(ev['score'],device=engine.device,dtype=torch.float32);reliability=torch.tensor(ev['reliability'],device=engine.device,dtype=torch.float32)
            candidates=gallery[top].clone();vectors={'A':base};diag={};att={}
            with torch.no_grad():vectors['D'],att['D']=module(base,patches,tokens,global_feature=global_feature)
            for method in ('E','F','G'):
                value=reward
                if method=='G':
                    value=reward.clone();idx=torch.where(reliability>0)[0]
                    generator=torch.Generator(device=engine.device).manual_seed(cfg['seed']+query['source_index'])
                    value[idx]=value[idx[torch.randperm(len(idx),generator=generator,device=engine.device)]]
                vectors[method],diag[method]=adapt(module,base,patches,tokens,candidates,value,reliability,cfg['optimization'],attention=method!='F',global_feature=global_feature)
            orders={method:rank((v@gallery.T)[0].detach().cpu().numpy(),ref) for method,v in vectors.items()}
            for method,v in vectors.items():diag.setdefault(method,{}).update(drift=float((v-base).norm()))
            if engine.frozen_versions()!=frozen:raise AssertionError('Original parameter mutation')
            dest.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest.with_suffix('.attention.npz'),attention=att['D']['attention'].detach().cpu().numpy(),contributions=att['D']['contributions'].detach().cpu().numpy())
            write_json(dest.with_suffix('.json'),dict(query_id=qid,semantics=semantics,operations=records,diagnostics=diag,seconds=time.perf_counter()-started,base_parameters_unchanged=True,feedback_coverage=float(np.mean(ev['reliability']>0)),parser='imported_json' if qid in imported else 'rules',source_signature=signature))
            temp=dest.with_suffix('.tmp.npz');np.savez_compressed(temp,**orders);temp.replace(dest.with_suffix('.npz'))
        # Ground-truth access is isolated here, AFTER every phase ranking exists.
        cap=next(a.data/d/f'cap.{category}.val.json' for d in ('json','captions') if (a.data/d/f'cap.{category}.val.json').exists())
        truth=json.loads(cap.read_text(encoding='utf-8'));metrics={};changes=[];all_ranks={};review=[]
        for method in ('A','D','E','F','G'):
            ranks=[];base_ranks=[]
            for q in rows:
                with np.load(a.output/phase/'queries'/f"{q['query_id']}.npz",allow_pickle=False) as saved:
                    target=ids.index(truth[q['source_index']]['target']);r=int(np.where(saved[method]==target)[0][0])+1;b=int(np.where(saved['A']==target)[0][0])+1
                ranks.append(r);base_ranks.append(b);changes.append(dict(query_id=q['query_id'],reference_id=q['reference_id'],method=method,target_rank=r,baseline_rank=b,delta=b-r))
            metrics[method]=dict(queries=len(rows),**{f'R@{k}':100*float(np.mean(np.array(ranks)<=k)) for k in (10,50,100)},MRR100=float(np.mean([1/r if r<=100 else 0 for r in ranks])),improved=sum(r<b for r,b in zip(ranks,base_ranks)),degraded=sum(r>b for r,b in zip(ranks,base_ranks)),unchanged=sum(r==b for r,b in zip(ranks,base_ranks)))
            all_ranks[method]=ranks
        from evaluation import paired
        write_csv(a.output/phase/'paired_statistics.csv',paired(all_ranks,[q['reference_id'] for q in rows]))
        write_json(a.output/phase/'gallery_ids.json',ids)
        for q in rows:
            with np.load(a.output/phase/'queries'/f"{q['query_id']}.npz",allow_pickle=False) as saved:
                for method in ('A','D','E','F','G'):
                    review.append(dict(query_id=q['query_id'],method=method,text=q['composed_text'],reference_id=q['reference_id'],target_id=truth[q['source_index']]['target'],top5=[ids[int(i)] for i in saved[method][:5]],human_satisfied=None))
        write_json(a.output/phase/'evaluation_private/cases.json',review)
        write_csv(a.output/phase/'evaluation_private/rank_changes.csv',changes);write_json(a.output/phase/'metrics.json',metrics)
        print(phase,json.dumps(metrics),flush=True)

if __name__=='__main__':main()
