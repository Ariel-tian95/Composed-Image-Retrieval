"""Cluster-paired tests with AMGM-specific prespecified comparisons."""
import numpy as np
import bootstrap
from suite_evaluation import holm

def paired(ranks, references, seed=20261206, draws=2000, permutations=10000):
    rng=np.random.default_rng(seed);groups=[np.where(np.array(references)==v)[0] for v in dict.fromkeys(references)]
    counts=np.array([len(g) for g in groups]);result=[]
    def metrics(r):
        r=np.array(r,dtype=float)
        return {**{f'R@{k}':100*(r<=k) for k in (10,50,100)},'MRR@100':np.where(r<=100,1/r,0)}
    for m,c in [('E','A'),('E','D'),('E','F'),('E','G')]:
        for key,x in metrics(ranks[m]).items():
            delta=x-metrics(ranks[c])[key];sums=np.array([delta[g].sum() for g in groups])
            selected=rng.integers(0,len(groups),(draws,len(groups)));sample=sums[selected].sum(1)/counts[selected].sum(1)
            hits=0
            for start in range(0,permutations,256):
                signs=rng.choice([-1.,1.],(min(256,permutations-start),len(groups)));hits+=int((abs(signs@sums)>=abs(sums.sum())-1e-12).sum())
            lo,hi=np.quantile(sample,[.025,.975]);result.append(dict(comparison=m+'-'+c,metric=key,difference=float(delta.mean()),ci95_low=float(lo),ci95_high=float(hi),p_raw=(hits+1)/(permutations+1),clusters=len(groups)))
    for row,p in zip(result,holm([x['p_raw'] for x in result])):row['p_holm']=p
    return result
