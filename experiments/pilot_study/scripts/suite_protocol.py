"""Frozen text-only sampling and common scoring for the sleeve comparison."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from parse_attributes import parse_one
from sleeve_pilot import select

SEED = 20261204
VALUES3 = ['sleeveless', 'short', 'long']
VALUES4 = ['sleeveless', 'short', 'three_quarter', 'long']
PROMPTS4 = ['a photo of a sleeveless shirt', 'a photo of a short-sleeved shirt',
            'a photo of a three-quarter-sleeved shirt', 'a photo of a long-sleeved shirt']
PROMPTS3 = [PROMPTS4[i] for i in (0, 1, 3)]
PARAMETERS = dict(seed=SEED, original_selection_seed=20261203, weight=.02,
                  confidence=.35, margin=.06, top_k=100, bootstrap_draws=10000,
                  permutation_draws=20000, ivs=False, vte=False, soft=False,
                  methods={'A':'Context-I2W', 'B':'CLIP sleeve 3 classes',
                           'B4':'CLIP sleeve 4 classes (historical vocabulary)',
                           'C':'member B sleeve 3 classes', 'D':'shuffled C feedback'},
                  primary_contrasts=[['C','A'], ['C','B'], ['C','D']],
                  metrics=['R@10','R@50','R@100','MRR@100'])


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                     separators=(',',':')).encode()).hexdigest()


def inputs_from_captions(path):
    """Do not expose targets to inference or selection, even in returned rows."""
    raw=json.loads(Path(path).read_text(encoding='utf-8'))
    return [dict(query_id=f'shirt-val-{i:05d}',source_index=i,reference_id=str(q['candidate']),
                 caption_1=str(q['captions'][0]).strip(),caption_2=str(q['captions'][1]).strip(),
                 composed_text=f"a photo of <|replace|> , {str(q['captions'][1]).strip()} and {str(q['captions'][0]).strip()}")
            for i,q in enumerate(raw) if len(q.get('captions',[]))==2]


def text_identity(q):
    return (q['reference_id'], ' '.join((q['caption_1']+' '+q['caption_2']).lower().split()))


def freeze_protocol(rows, gallery, exposed_ids, exposure_sources):
    original=select(rows)
    excluded=set(exposed_ids)|{q['query_id'] for q,c in original}
    exposed=[q for q in rows if q['query_id'] in excluded]
    identities={text_identity(q) for q in exposed}
    references={q['reference_id'] for q in exposed}
    eligible=[]
    for q in rows:
        c=parse_one('sleeve_length',q['caption_1']+' '+q['caption_2'])
        if (q['query_id'] not in excluded and text_identity(q) not in identities
                and q['reference_id'] not in references and c['parse_status']=='parsed'
                and c['operation'] in ('modify','exclude','preserve')):
            eligible.append((q,c))
    random.Random(SEED).shuffle(eligible)
    # Distinct queries may share a reference; evaluation clusters by reference.
    holdout=eligible[:64]
    if len(holdout)!=64:raise ValueError('Fewer than 64 independent eligible queries')
    def records(values):return [dict(q,constraint=c) for q,c in values]
    protocol=dict(schema_version=1,parameters=PARAMETERS,inputs_sha256=fingerprint(rows),
                  gallery_ids_sha256=fingerprint(gallery),gallery_count=len(gallery),
                  phases={'smoke2':records(original[:2]),'regression32':records(original),
                          'independent64':records(holdout)},
                  excluded_query_ids=sorted(excluded),exposure_sources=exposure_sources,
                  independence='Disjoint query IDs, normalized reference/text and reference IDs from known prior exposed queries; shared references within holdout are handled by cluster resampling; undocumented exposure cannot be ruled out',
                  independent_reference_clusters=len({q['reference_id'] for q,c in holdout}),
                  selection='text only; no target filtering, training, or tuning',
                  stage_role={'smoke2':'functional check','regression32':'previously exposed regression',
                              'independent64':'prespecified validation; never tune after viewing it'})
    protocol['protocol_sha256']=fingerprint(protocol)
    return protocol


def verify_protocol(protocol, rows, gallery):
    expected=dict(protocol); expected.pop('protocol_sha256')
    if fingerprint(expected)!=protocol['protocol_sha256']:
        raise ValueError('Frozen protocol hash mismatch')
    if protocol['parameters']!=PARAMETERS:
        raise ValueError('Parameters differ from the frozen experiment')
    if fingerprint(rows)!=protocol['inputs_sha256'] or fingerprint(gallery)!=protocol['gallery_ids_sha256']:
        raise ValueError('Mounted FashionIQ inputs differ from frozen local manifest')
    for name,count in [('smoke2',2),('regression32',32),('independent64',64)]:
        if len(protocol['phases'][name])!=count:raise ValueError('Invalid phase size')
    return True


def safe_feedback(c, ref, candidate, values):
    """Identical evidence gates for the two matched three-class backends."""
    requested=c.get('requested_value',''); excluded=[v for v in c.get('exclude_values','').split('|') if v]
    if c.get('parse_status')!='parsed':return 0.,'unknown_constraint',None
    if '|' in requested or requested in excluded or len(excluded)!=len(set(excluded)):
        return 0.,'attribute_conflict',None
    if (requested and requested not in values) or any(v not in values for v in excluded):
        return 0.,'unsupported',None
    if c['operation'] not in ('modify','exclude','preserve'):return 0.,'no_constraint',None
    def enough(p):
        p=np.asarray(p)
        if p.shape!=(len(values),) or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1,atol=1e-5):
            raise ValueError('Invalid sleeve distribution')
        s=np.sort(p);return s[-1]>=PARAMETERS['confidence'] and s[-1]-s[-2]>=PARAMETERS['margin']
    if not enough(candidate):return 0.,'insufficient_candidate',None
    if c['operation']=='preserve' and not requested:
        if not enough(ref):return 0.,'insufficient_reference',None
        p=float(np.dot(ref,candidate))
    elif c['operation']=='exclude' and excluded:
        p=1-sum(float(candidate[values.index(v)]) for v in excluded)
    elif requested:
        p=float(candidate[values.index(requested)])
        # Mixed desired/excluded states must not silently drop the exclusion.
        if excluded:return 0.,'mixed_constraint_unsupported',None
    else:return 0.,'no_constraint',None
    return float(2*p-1),'satisfied' if p>=.5 else 'violation',p


def rank_groups(scores, c, reference, candidate, source_index):
    order=np.argsort(-scores,kind='stable')[:100]
    feedback={}; evidence={}
    for method in ('B','B4','C'):
        values=VALUES4 if method=='B4' else VALUES3
        entries=[safe_feedback(c,reference[method],candidate[method][i],values) for i in order]
        feedback[method]=np.array([e[0] for e in entries])
        evidence[method]=entries
    shuffled=list(range(len(order))); random.Random(SEED+int(source_index)).shuffle(shuffled)
    feedback['D']=feedback['C'][shuffled]
    evidence['D']=[evidence['C'][i] for i in shuffled]
    ranked={'A':order}
    for method in ('B','B4','C','D'):
        ranked[method]=order[np.argsort(-(scores[order]+PARAMETERS['weight']*feedback[method]),kind='stable')]
        if set(ranked[method])!=set(order):raise AssertionError('Candidate set changed')
    return ranked,feedback,evidence
