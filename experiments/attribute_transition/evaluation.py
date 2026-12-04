"""Offline-only label join; full ranks, all queries, reference-cluster statistics."""
import bootstrap
import argparse
import json
from pathlib import Path
import numpy as np
from common import write_json,write_csv
from protocol import annotations,verify
from suite_evaluation import holm


def measures(ranks):
    ranks=np.asarray(ranks,dtype=float)
    return {**{f'R@{k}':(ranks<=k).astype(float)*100 for k in (10,50,100)},
            'MRR@100':np.where(ranks<=100,1/ranks,0.)}


def summarize(ranks,refs,cfg):
    stats={m:measures(v) for m,v in ranks.items()}; base=np.asarray(ranks['A'])
    metrics={m:dict(queries=len(v),**{k:float(x.mean()) for k,x in stats[m].items()},
        improved=int((np.asarray(v)<base).sum()),degraded=int((np.asarray(v)>base).sum()),
        unchanged=int((np.asarray(v)==base).sum())) for m,v in ranks.items()}
    rng=np.random.default_rng(cfg['seed']); groups=[np.where(np.array(refs)==r)[0] for r in dict.fromkeys(refs)]
    counts=np.array([len(g) for g in groups]); rows=[]
    contrasts=[(m,c) for m,c in [('B','A'),('D','A'),('D','B'),('D','G'),('D','C'),('D','E'),('D','F')] if m in ranks and c in ranks]
    for m,c in contrasts:
        for metric in stats[m]:
            d=stats[m][metric]-stats[c][metric]; sums=np.array([d[g].sum() for g in groups])
            draw=rng.integers(0,len(groups),size=(cfg['bootstrap_draws'],len(groups)))
            samples=sums[draw].sum(1)/counts[draw].sum(1); lo,hi=np.quantile(samples,[.025,.975])
            observed=abs(sums.sum()); hits=0; total=cfg['permutation_draws']
            for start in range(0,total,256):
                signs=rng.choice([-1,1],size=(min(256,total-start),len(groups)))
                hits+=int((np.abs(signs@sums)>=observed-1e-12).sum())
            rows.append(dict(comparison=f'{m}-{c}',metric=metric,difference=float(d.mean()),ci95_low=float(lo),ci95_high=float(hi),
                p_raw=(hits+1)/(total+1),reference_clusters=len(groups),
                test='paired reference-cluster sign-flip; percentile cluster bootstrap CI',
                units='percentage points' if metric.startswith('R@') else 'reciprocal rank'))
    for r,p in zip(rows,holm([r['p_raw'] for r in rows])):r['p_holm']=p
    return metrics,rows


def evaluate_phase(output,protocol,phase,data):
    queries=protocol['phases'][phase];methods=protocol['parameters']['methods']
    completed=json.loads((output/phase/'completion.json').read_text(encoding='utf-8'))
    if completed['query_ids']!=[q['query_id'] for q in queries]:raise ValueError('Incomplete phase; no reduced-denominator metrics allowed')
    # Correct IDs are first accessed here, after every inference result persisted.
    labels={cat:json.loads(annotations(data,cat).read_text(encoding='utf-8')) for cat in {q['category'] for q in queries}}
    ranks={m:[] for m in methods};changes=[];review=[]
    for q in queries:
        target=str(labels[q['category']][q['source_index']]['target'])
        path=output/phase/'queries'/q['query_id']
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as result:
            ids=result['gallery_ids'].tolist()
            if target not in ids:raise ValueError('Target absent from gallery; retain query and investigate data')
            for method in methods:
                order=result[method].tolist();index=ids.index(target)
                rank=order.index(index)+1;ranks[method].append(rank)
            for method in methods:
                changes.append(dict(query_id=q['query_id'],method=method,target_id=target,
                    before=ranks['A'][-1],after=ranks[method][-1],delta=ranks['A'][-1]-ranks[method][-1]))
            if q in queries[:8]:
                for method in methods:
                    for rank,index in enumerate(result[method][:5],1):
                        review.append(dict(query_id=q['query_id'],reference_id=q['reference_id'],target_id=target,
                            text=q['composed_text'],method=method,rank=rank,candidate_id=ids[index],
                            human_satisfied='',human_notes=''))
    metrics,paired=summarize(ranks,[q['reference_id'] for q in queries],protocol['parameters'])
    write_json(output/phase/'metrics.json',dict(methods=metrics,protocol_sha256=protocol['protocol_sha256'],
        rank_scope='full gallery; B/C preserve original Top100 membership, D/E/F/G rescore full gallery',
        interpretation=protocol['interpretation'],targets='offline only after phase completion'))
    write_csv(output/phase/'evaluation_private/target_rank_changes.csv',changes)
    write_csv(output/phase/'evaluation_private/manual_review.csv',review)
    write_csv(output/phase/'paired_statistics.csv',paired)
    return metrics


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();protocol=json.loads((a.output/'protocol.json').read_text(encoding='utf-8'));verify(protocol,a.data)
    for phase in protocol['phases']:
        if (a.output/phase/'completion.json').exists(): print(phase,evaluate_phase(a.output,protocol,phase,a.data))
