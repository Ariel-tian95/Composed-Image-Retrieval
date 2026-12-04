"""Text-only deterministic sampling, with complete input/protocol fingerprints."""
import bootstrap
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from common import write_json
from constraints import parse, load_vocabulary

DEFAULTS = dict(seed=20261204, topk=100, weight=.02, confidence=.35, margin=.06,
    temperature=.07, feedback_strength=2., steps=1, lr=1e-4, min_candidates=5,
    anchor_weight=10., magnitude_weight=1., max_update_ratio=.005,
    max_query_drift=.05, min_query_drift=1e-9, grad_clip=.1, max_backtracks=6,
    methods=['A','B','C','D','E','F','G'], bootstrap_draws=2000, permutation_draws=10000)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def inputs(path, category):
    # Label fields are intentionally dropped immediately; no rank/target selection.
    records = json.loads(Path(path).read_text(encoding='utf-8'))
    return [dict(query_id=f'{category}-val-{i:05d}',category=category,source_index=i,
                 reference_id=str(r['candidate']),caption_1=str(r['captions'][0]),caption_2=str(r['captions'][1]),
                 composed_text=f"a photo of <|replace|> , {r['captions'][1].strip()} and {r['captions'][0].strip()}")
            for i,r in enumerate(records)]


def annotations(data, category):
    return next(data/f/f'cap.{category}.val.json' for f in ('json','captions') if (data/f/f'cap.{category}.val.json').is_file())


def freeze(data, count=64, categories=('shirt','dress','toptee')):
    vocab=load_vocabulary(bootstrap.ROOT/'attribute_recognition/vocabulary.json')
    phases={}; sources={}; rng=np.random.default_rng(DEFAULTS['seed'])
    for category in categories:
        rows=inputs(annotations(data,category),category)
        ids=json.loads((data/'image_splits'/f'split.{category}.val.json').read_text(encoding='utf-8'))
        if len(ids)!=len(set(ids)): raise ValueError('Duplicate gallery IDs')
        sources[category]=dict(inputs_sha256=fingerprint(rows),gallery_ids_sha256=fingerprint(ids))
        # Uniform sample, including parsing failures, NOT chosen by target ranks.
        if len(rows)<count: raise ValueError('Requested sample exceeds queries')
        selected=[rows[int(i)] for i in rng.permutation(len(rows))[:count]]
        for q in selected: q['constraints']=parse(q['caption_2']+'; '+q['caption_1'],vocab)
        phases[f'multi_{category}']=selected
        phases[f'smoke_{category}']=selected[:2]
    legacy=json.loads((bootstrap.ROOT/'experiments/pilot_study/configs/sleeve_suite_frozen.json').read_text(encoding='utf-8'))
    if 'shirt' in categories:
        by_id={q['query_id']:q for q in inputs(annotations(data,'shirt'),'shirt')}
        for name in ('regression32','independent64'):
            selected=[]
            for old in legacy['phases'][name]:
                q=dict(by_id[old['query_id']])
                if q['reference_id']!=old['reference_id'] or q['composed_text']!=old['composed_text']:
                    raise ValueError('Historical frozen query changed')
                q['constraints']=parse(q['caption_2']+'; '+q['caption_1'],vocab);selected.append(q)
            phases[name]=selected
    result=dict(schema=1,parameters=DEFAULTS,sources=sources,phases=phases,
        selection='uniform seeded text-only sample; retain all parser failures; no target/rank access',
        interpretation='new multi samples exploratory: prior exposure not ruled out; legacy independent64 inherits previous exclusions; no tuning',
        historical_protocol_sha256=legacy['protocol_sha256'],
        labels_used_for_parameters=False)
    result['protocol_sha256']=fingerprint(result)
    return result


def verify(protocol,data):
    copy=dict(protocol);expected=copy.pop('protocol_sha256')
    if fingerprint(copy)!=expected: raise ValueError('Protocol fingerprint mismatch')
    for cat,source in protocol['sources'].items():
        if fingerprint(inputs(annotations(data,cat),cat))!=source['inputs_sha256']: raise ValueError('Changed query inputs')
        ids=json.loads((data/'image_splits'/f'split.{cat}.val.json').read_text(encoding='utf-8'))
        if fingerprint(ids)!=source['gallery_ids_sha256']: raise ValueError('Changed gallery')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,default=64);p.add_argument('--categories',nargs='+',default=['shirt','dress','toptee'])
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError('Never replace a frozen protocol')
    result=freeze(a.data,a.count,a.categories);write_json(a.output,result)
    print(result['protocol_sha256'],{k:len(v) for k,v in result['phases'].items()})
