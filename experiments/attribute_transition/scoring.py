"""Bounded evidence scores; uncalibrated head scores are never probabilities of truth."""
import numpy as np


def single_reliability(scores, confidence, margin, gate):
    p = np.asarray(scores, dtype=float)
    if not np.isfinite(p).all():
        return 0.
    top = np.sort(p)[-2:]
    gap = top[-1] - (top[-2] if len(top) > 1 else 0.)
    if gate and (top[-1] < confidence or gap < margin):
        return 0.
    return float(top[-1]) if gate else 1.


def evaluate(constraints, reference, candidates, vocabulary, thresholds, cfg, gate=True, transition=True):
    """Arrays retain full native label order. Multi-label missing != absent.

    B includes reference-relative gain for Modify/Add. C is a stateless,
    SoFT-inspired reward/penalty control using the same heads and rules.
    Only declared single-class sleeve/neckline states are treated as exclusive;
    hierarchical garment categories and multi-label colors are not exclusive.
    """
    n = len(next(iter(candidates.values())))
    terms = [[] for _ in range(n)]
    active = [c for c in constraints if c['status'] != 'unspecified']
    score = np.zeros(n); reliability = np.zeros(n); coverage = np.zeros(n)
    for i in range(n):
        grouped = {}
        for c in active:
            a = c['attribute']; value = c['value']; op = c['operation']
            ev = dict(c, score=0., reliability=0., status='evidence_insufficient', reference_score=None, candidate_score=None)
            terms[i].append(ev)
            if c['status'] != 'parsed' or a not in candidates:
                ev['status'] = c['status']; continue
            classes = vocabulary[a]['classes']; multi = vocabulary[a]['type'] == 'multi'
            ref = np.asarray(reference[a]); cand = np.asarray(candidates[a][i])
            ref_rel = single_reliability(ref, cfg['confidence'], cfg['margin'], gate) if not multi else 0.
            cand_rel = single_reliability(cand, cfg['confidence'], cfg['margin'], gate) if not multi else 0.
            if op == 'keep' and value is None:
                if multi:
                    values = [j for j,p in enumerate(ref) if p >= thresholds[a][j]]
                    if not values: continue
                    # Evaluate every confidently detected reference value.
                else:
                    if not ref_rel: continue
                    values = [int(np.argmax(ref))]
            elif value in classes:
                values = [classes.index(value)]
            else:
                ev['status'] = 'unsupported'; continue
            contributions = []; rels = []; raw = []
            for j in values:
                r = float(ref[j]); p = float(cand[j]); raw.append((r,p))
                if multi:
                    if op == 'keep' and value is None and r < thresholds[a][j]: continue
                    # Even the no-gate ablation cannot invent confirmed negatives.
                    if gate and p < thresholds[a][j]: continue
                    if p < thresholds[a][j] and op == 'remove': continue
                    rel = p if gate else 1.
                    if op == 'keep' and value is None: rel *= r
                    term = -p if op == 'remove' else p
                else:
                    if not cand_rel: continue
                    rel = cand_rel * (ref_rel if op == 'keep' and value is None else 1.)
                    term = -p if op == 'remove' else p
                    # An explicit exclusive target excludes a reliably detected
                    # incompatible candidate state; category hierarchy abstains.
                    if op != 'remove' and a in ('sleeve_length','neckline'):
                        term = p - float(np.max(np.delete(cand,j)))
                if transition and op in ('modify','add'):
                    # Reference evidence affects gain only when reliable; absence
                    # in a multi-label head is not treated as a negative label.
                    if (not multi and ref_rel) or (multi and r >= thresholds[a][j]):
                        term = .75 * term + .25 * (p-r)
                contributions.append(float(term)); rels.append(float(rel))
            ev['reference_score'] = [r for r,p in raw]; ev['candidate_score'] = [p for r,p in raw]
            if contributions:
                ev.update(score=float(np.mean(contributions)), reliability=float(np.mean(rels)), status='reliable')
                grouped.setdefault(a, []).append(ev)
        if grouped:
            # Equal weighting per attribute avoids many color clauses dominating.
            score[i] = np.mean([np.mean([e['score']*e['reliability'] for e in es]) for es in grouped.values()])
            reliability[i] = np.mean([np.mean([e['reliability'] for e in es]) for es in grouped.values()])
            coverage[i] = sum(e['status']=='reliable' for e in terms[i])/max(1,len(active))
    return dict(score=score, reliability=reliability, coverage=coverage, details=terms,
                score_calibrated=False)
