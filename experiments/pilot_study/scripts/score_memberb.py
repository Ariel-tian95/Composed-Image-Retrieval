"""Six-attribute feedback on an existing, target-free Top100 and image cache.

Constraints use B's native labels, including neckline/material_texture. Supply
reviewed constraints explicitly; the legacy four-attribute parser is unchanged.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import read_csv, write_csv, write_json
from memberb_adapter import MemberB, constraint_feedback, read_verified_bundle
from sleeve_pilot import SEED, WEIGHT


def score(queries, rankings, constraints, predictions):
    refs = {r['query_id']: r['reference_id'] for r in queries}
    by_query = defaultdict(list)
    for c in constraints:
        if c['query_id'] not in refs:
            raise ValueError('Constraint query is absent from inputs')
        by_query[c['query_id']].append(c)
    evidence, scores = [], []
    for row in rankings:
        qid, cid = row['query_id'], row['candidate_id']
        entries = by_query[qid]
        values, states = [], []
        for c in entries:
            value, status, probability = constraint_feedback(c, predictions[refs[qid]], predictions[cid])
            values.append(value); states.append(status)
            evidence.append(dict(query_id=qid, candidate_id=cid, attribute=c['attribute'],
                                 operation=c['operation'], feedback=value, status=status,
                                 satisfaction_probability=probability))
        scores.append(dict(query_id=qid, candidate_id=cid, original_rank=row['rank'],
                           cosine_similarity=row['cosine_similarity'],
                           explicit_constraint_count=len(entries),
                           reliable_constraint_count=sum(s in ('satisfied', 'violation') for s in states),
                           violation_count=states.count('violation'),
                           feedback_score=float(np.mean(values)) if values else 0.))
    return evidence, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('features', 'queries', 'rankings', 'constraints', 'checkpoint', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--memberb-package', type=Path)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Use a new output directory to preserve existing experiments')
    queries, rankings, constraints = [read_csv(path) for path in (args.queries, args.rankings, args.constraints)]
    if not queries or not rankings:
        raise ValueError('Empty query or ranking input')
    if any('target' in key.lower() for rows in (queries, rankings, constraints) for r in rows for key in r):
        raise ValueError('Target columns are forbidden in scoring inputs')
    grouped = defaultdict(list)
    for row in rankings:
        grouped[row['query_id']].append(row)
    if set(grouped) != {r['query_id'] for r in queries}:
        raise ValueError('Rankings must cover every query')
    for group in grouped.values():
        if len(group) != 100 or len({r['candidate_id'] for r in group}) != 100 or sorted(int(r['rank']) for r in group) != list(range(1,101)):
            raise ValueError('Expected exactly 100 unique, ranked candidates per query')
    rankings = [r for group in grouped.values() for r in sorted(group, key=lambda r:int(r['rank']))]
    if not all(np.isfinite(float(r['cosine_similarity'])) for r in rankings):
        raise ValueError('Non-finite retrieval score')
    from model.clip import _transform
    transform = _transform(224, is_train=False)
    ids, features = read_verified_bundle(args.features, args.checkpoint, transform)
    required = {r['reference_id'] for r in queries} | {r['candidate_id'] for r in rankings}
    if not required.issubset(ids):
        raise ValueError('Verified feature bundle must cover references and all candidates')
    backend = MemberB(args.checkpoint, transform, args.device, args.memberb_package)
    predictions = dict(zip(ids, backend.predict_features(features)))
    evidence, scores = score(queries, rankings, constraints, predictions)
    from compare_reranking import make_orders
    ev = {(r['query_id'], r['candidate_id']):r for r in scores}
    rows = []
    for name, weight, shuffle in (('A',0.,None), ('B',WEIGHT,None), ('C',WEIGHT,SEED)):
        orders = make_orders(rankings, ev, weight, shuffle)
        for qid, items in orders.items():
            rows.extend(dict(query_id=qid,method=name,rank=i,candidate_id=cid,score=s)
                        for i,(cid,s) in enumerate(items,1))
    write_json(args.output/'image_attributes.json', predictions)
    write_json(args.output/'provenance.json', dict(backend.provenance, seed=SEED, weight=WEIGHT,
               target_ids_read=False, metrics='not evaluated', constraint_vocabulary='B native labels'))
    write_csv(args.output/'attribute_evidence.csv', evidence)
    write_csv(args.output/'constraint_scores.csv', scores)
    write_csv(args.output/'rankings.csv', rows)


if __name__ == '__main__':
    main()
