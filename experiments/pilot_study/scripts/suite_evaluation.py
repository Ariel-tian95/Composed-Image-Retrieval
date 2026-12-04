"""Offline paired evaluation; this module alone joins target IDs."""
import math

import numpy as np

from suite_protocol import PARAMETERS, SEED


def measures(ranks):
    ranks=np.asarray(ranks)
    return {**{f'R@{k}':(ranks<=k).astype(float) for k in (10,50,100)},
            'MRR@100':np.where(ranks<=100,1./ranks,0.)}


def exact_discordance_p(wins,losses):
    n=wins+losses
    return min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n) if n else 1.


def permutation_p(difference, rng):
    d=np.asarray(difference); d=d[d!=0]
    if not len(d):return 1.
    observed=abs(d.sum())
    if len(d)<=16:
        indices=np.arange(2**len(d),dtype=np.uint32)[:,None]
        signs=2*((indices >> np.arange(len(d)))&1).astype(float)-1
        return float(np.mean(np.abs(signs@d)>=observed-1e-12))
    signs=rng.choice([-1.,1.],size=(PARAMETERS['permutation_draws'],len(d)))
    return float((1+np.sum(np.abs(signs@d)>=observed-1e-12))/(len(signs)+1))


def holm(values):
    order=np.argsort(values); result=np.zeros(len(values)); previous=0.
    for i,index in enumerate(order):
        previous=max(previous,min(1.,(len(values)-i)*values[index]));result[index]=previous
    return result.tolist()


def evaluate(rankings, query_ids, truth, phase, reference_ids=None):
    if not query_ids:raise ValueError('Empty evaluation')
    ranks={}; changes=[]; summaries={}
    for method in PARAMETERS['methods']:
        values=[]
        for qid in query_ids:
            ordered=rankings[qid][method]
            if len(ordered)!=100 or len(set(ordered))!=100:
                raise ValueError('Evaluation requires exactly 100 distinct candidates')
            target=truth[qid]
            rank=ordered.index(target)+1 if target in ordered else 101
            values.append(rank)
        ranks[method]=np.array(values)
    for method,current in ranks.items():
        base=ranks['A']; stats=measures(current)
        summaries[method]=dict(queries=len(query_ids),
            **{k:float(v.mean()*(100 if k.startswith('R@') else 1)) for k,v in stats.items()},
            improved=int(np.sum(current<base)),degraded=int(np.sum(current>base)),
            unchanged=int(np.sum(current==base)))
        for qid,before,after in zip(query_ids,base,current):
            changes.append(dict(query_id=qid,method=method,target_id=truth[qid],before=int(before),after=int(after),
                                delta=int(before-after),rank_101_means='outside_top100',
                                reciprocal_rank=1./int(after) if after<=100 else 0.))
        if not np.array_equal(stats['R@100'],measures(base)['R@100']):
            raise AssertionError('R@100 changed within fixed candidate set')
    paired=[]; rng=np.random.default_rng(SEED)
    cluster_labels=[(reference_ids or {}).get(q,q) for q in query_ids]
    clusters=list(dict.fromkeys(cluster_labels))
    groups=[np.array([i for i,c in enumerate(cluster_labels) if c==name]) for name in clusters]
    counts=np.array([len(g) for g in groups])
    for method,control in PARAMETERS['primary_contrasts']:
        a=measures(ranks[method]); b=measures(ranks[control])
        for metric in PARAMETERS['metrics']:
            d=a[metric]-b[metric]
            sums=np.array([d[g].sum() for g in groups])
            draws=rng.integers(0,len(groups),size=(PARAMETERS['bootstrap_draws'],len(groups)))
            samples=sums[draws].sum(1)/counts[draws].sum(1)
            multiplier=100 if metric.startswith('R@') else 1
            wins=int(np.sum(d>0));losses=int(np.sum(d<0))
            p=permutation_p(sums,rng);test='paired reference-cluster sign-flip permutation, two-sided'
            low,high=np.quantile(samples,[.025,.975])
            paired.append(dict(phase=phase,comparison=f'{method}-{control}',metric=metric,n=len(d),
                               difference=float(d.mean()*multiplier),ci95_low=float(low*multiplier),
                               ci95_high=float(high*multiplier),units='percentage points' if multiplier==100 else 'reciprocal rank',
                               wins=wins,losses=losses,ties=int(np.sum(d==0)),p_raw=p,test=test,
                               reference_clusters=len(groups),
                               query_mcnemar_descriptive_p=exact_discordance_p(wins,losses) if metric.startswith('R@') else None,
                               confidence_interval='paired reference-cluster bootstrap percentile; descriptive, unadjusted',
                               interpretation='prespecified independent validation' if phase=='independent64' else 'exposed/functional sample, exploratory'))
    for row,p in zip(paired,holm([r['p_raw'] for r in paired])):
        row['p_holm']=p;row['multiplicity_family']='12 primary contrast/metric tests within this phase'
    return dict(status='real_execution',methods=summaries,rank_101_means='outside_top100',
                metrics_definition='Recall in percent; MRR@100 in [0,1], misses contribute zero',
                target_use='offline evaluation after all phase rankings persisted',
                phase_role='independent validation' if phase=='independent64' else 'regression or functional only'),changes,paired
