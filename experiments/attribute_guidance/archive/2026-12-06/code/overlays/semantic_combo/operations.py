"""Validated target-free operations. Imported JSON never implies an API call."""
import re
import torch
import bootstrap
from constraints import parse, load_vocabulary

OPS = ('modify', 'keep', 'add', 'remove', 'relative', 'unknown')

def validate(records, vocabulary):
    if not isinstance(records, list): raise ValueError('Expected operation list')
    result = []
    for item in records:
        if not isinstance(item, dict): raise ValueError('Operation must be an object')
        if any(k in item for k in ('target_id','target_rank','answer')): raise ValueError('Target leakage field')
        required = {'attribute','operation','source_value','target_value','excluded_values','explicit','confidence','status'}
        if not required.issubset(item): raise ValueError('Missing operation fields')
        r = dict(item); a = r['attribute']
        if a not in vocabulary or r['operation'] not in OPS: raise ValueError('Unknown attribute/operation')
        if r['status'] not in ('parsed','unknown','conflict','unsupported'): raise ValueError('Bad status')
        if type(r['explicit']) is not bool or not isinstance(r['excluded_values'],list): raise ValueError('Bad field type')
        if r['confidence'] is not None and (isinstance(r['confidence'],bool) or not isinstance(r['confidence'],(int,float)) or not 0<=r['confidence']<=1): raise ValueError('Invalid parser confidence')
        values = vocabulary[a]['classes']
        for v in [r['source_value'],r['target_value']]+r['excluded_values']:
            if v is not None and v not in values: raise ValueError('Value outside native vocabulary')
        if r['target_value'] in r['excluded_values'] and r['target_value'] is not None:r['status']='conflict'
        if r['operation']=='relative':r['status']='unknown'
        result.append(r)
    for a in vocabulary:
        group=[r for r in result if r['attribute']==a and r['status']=='parsed']
        targets={r['target_value'] for r in group if r['operation'] in ('modify','keep','add') and r['target_value']}
        negatives={v for r in group for v in r['excluded_values']}
        if targets & negatives or (vocabulary[a]['type']=='single' and len(targets)>1):
            for r in group:r['status']='conflict'
    expanded=[]
    for r in result:
        if r['operation']=='remove' and len(r['excluded_values'])>1:
            expanded.extend(dict(r,excluded_values=[v]) for v in r['excluded_values'])
        else:expanded.append(r)
    return expanded

def rule_operations(text, vocabulary):
    legacy=parse(text,vocabulary); result=[]
    for c in legacy:
        a=c['attribute']
        if a not in vocabulary or c['status']=='unspecified':continue
        relative=bool(re.search(r'longer|shorter|lighter|darker|more|less|更|较',c['text']))
        r=dict(attribute=a,operation='relative' if relative else c['operation'],source_value=None,
               target_value=None if c['operation']=='remove' else c['value'],
               excluded_values=[c['value']] if c['operation']=='remove' and c['value'] else [],
               explicit=True,confidence=None,status=c['status'] if c['status'] in ('parsed','conflict') else 'unknown',
               parser='rules',text=c['text'])
        result.append(r)
    # Explicit from-X-to-Y generates remove/modify clauses in the audited parser.
    if re.search(r'\bfrom\b.+\bto\b|从.+改[为成]',text,re.I):
        for r in result:
            previous=[x for x in result if x['attribute']==r['attribute'] and x['operation']=='remove' and x['excluded_values']]
            if r['operation']=='modify' and len(previous)==1:r['source_value']=previous[0]['excluded_values'][0]
        # An exclusive from-X-to-Y direction already subtracts X; do not count
        # the parser's generated Remove-X as a second identical suppression.
        folded={(r['attribute'],r['source_value']) for r in result if r['operation']=='modify' and r['source_value'] and r['attribute'] in ('sleeve_length','neckline')}
        result=[r for r in result if not (r['operation']=='remove' and r['excluded_values'] and (r['attribute'],r['excluded_values'][0]) in folded)]
    return validate(result,vocabulary)

def legacy_constraints(records):
    out=[]
    for r in records:
        value=r['target_value']
        if r['operation']=='remove':value=next(iter(r['excluded_values']),None)
        out.append(dict(attribute=r['attribute'],operation=r['operation'],value=value,status=r['status'],text=r.get('text','')))
    return out

def build_tokens(records, encode, reference=None, vocabulary=None, trained=None):
    """Encode named type/source/target/positive exclusion; retain missing-source mask."""
    rows=[]; meanings=[]; directions=[]; masks=[]; opids=[]; reliability=[]; evidence=[]
    for r in records:
        a=r['attribute']; op=r['operation']; target=r['target_value']; source=r['source_value']
        rel=1.; valid=r['status']=='parsed' and r['explicit'] and op in OPS[:4]
        # Implicit Keep needs independently reliable reference evidence.
        if op == 'keep' and target is None:
            ref_evidence = (reference or {}).get(a, {})
            target = ref_evidence.get('value')
            rel = float(ref_evidence.get('reliability', 0.))
        labels=([target] if target else [])+r['excluded_values']+([source] if source else [])
        if trained is not None and any(not trained.get((a,v),False) for v in labels):valid=False
        if r['confidence'] is not None:rel*=r['confidence']
        positive=(r['excluded_values'][0] if op=='remove' and r['excluded_values'] else target)
        valid=valid and positive is not None and rel>0
        # Remove uses a POSITIVE concept and reverses its direction, not a negation prompt.
        concept=encode('a photo of a garment with '+str(positive)) if positive else encode('garment')
        src=encode('a photo of a garment with '+source) if source else torch.zeros_like(concept)
        exclusive=a in ('sleeve_length','neckline') and vocabulary and vocabulary[a]['type']=='single'
        direction=-concept if op=='remove' else concept-src if op=='modify' and source and exclusive else concept
        typ=encode(a.replace('_',' '))
        meanings.append((concept+typ)*.5);directions.append(direction);evidence.append(src if source else concept)
        masks.append(bool(valid));opids.append(OPS.index(op));reliability.append(rel)
        rows.append(dict(r,effective_target=positive,source_known=source is not None,valid=bool(valid),semantic_approximation='frozen CLIP text direction; not validated linear edit'))
    if not rows:
        z=encode('garment');meanings=[z*0];directions=[z*0];evidence=[z*0];masks=[False];opids=[5];reliability=[0.]
    return dict(evidence=torch.stack(evidence).unsqueeze(0),meaning=torch.stack(meanings).unsqueeze(0),direction=torch.stack(directions).unsqueeze(0),
                valid=torch.tensor([masks],device=meanings[0].device),operation=torch.tensor([opids],device=meanings[0].device),
                reliability=torch.tensor([reliability],device=meanings[0].device)),rows


# AUTO-SUITE: collapse repeated identical semantic operations, preserve first record.
_original_rule_operations = rule_operations
def rule_operations(text, vocabulary):
    records = _original_rule_operations(text, vocabulary)
    seen = set(); result = []
    for r in records:
        key = (r['attribute'], r['operation'], r['source_value'], r['target_value'], tuple(sorted(r['excluded_values'])), r['status'], r['explicit'])
        if key not in seen:
            seen.add(key); result.append(r)
    return result


# AUTO-SUITE: infer source only for the two audited mutually exclusive attributes.
_original_build_tokens = build_tokens
def build_tokens(records, encode, reference=None, vocabulary=None, trained=None):
    enriched = []
    for record in records:
        r = dict(record)
        evidence = (reference or {}).get(r['attribute'], {})
        a = r['attribute']; v = evidence.get('value'); rel = float(evidence.get('reliability', 0.0))
        if (r['operation'] == 'modify' and r['status'] == 'parsed' and r['explicit']
            and r['source_value'] is None and r['target_value'] is not None
            and a in ('sleeve_length', 'neckline') and vocabulary[a]['type'] == 'single'
            and v in vocabulary[a]['classes'] and v != r['target_value'] and rel >= 0.7):
            if trained is None or trained.get((a, v), False):
                r['source_value'] = v; r['source_origin'] = 'reference_head'
                r['source_reliability'] = rel
                r['confidence'] = rel * (r['confidence'] if r['confidence'] is not None else 1.0)
        enriched.append(r)
    return _original_build_tokens(enriched, encode, reference, vocabulary, trained)
