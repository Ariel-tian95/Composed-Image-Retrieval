"""FashionIQ 分组召回、iMaterialist 属性满足/Oracle 及只读项目审计的统一入口。

规则版本在看排名前固定；核心函数不含本地/Kaggle绝对路径，不训练模型。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .data_interface import (cache_directory, CONDITIONAL_SLEEVE_ATTRIBUTE_IDS as CORE, explicit_core_modify_target,
                             load_conditional_contrast_states, read_csv_rows, sha256_file)
from .diagnosis import ALPHAS, load_gallery, ranking_report, rule_scores
from .training import CachedQueryDataset, collate_cached_queries, schema_from_cache

RULE_VERSION = 'fashioniq_attribute_scope_v1'
# 复用 attribute_transition/constraints.py 已核验的原生词表别名；新规则区分提及与明确修改，
# 不沿用旧 parser 将每个描述默认视作 Modify 的做法。额外扩展只覆盖词表原生属性。
ALIASES = {
 'Long Sleeved':['long sleeve','long sleeves','long sleeved'],
 'Short Sleeves':['short sleeve','short sleeves','short sleeved'], 'Sleeveless':['sleeveless'],
 'Stripes':['striped','stripes'], 'Floral':['floral','flower print'],
 'Checkered':['checkered','checked'], 'Plaid':['plaid'], 'Polka Dot':['polka dot','polka dots'],
 'V-Necks':['v neck','v neckline'], 'Round Neck':['round neck','crew neck'],
 'Collared':['collared','collar'], 'Turtlenecks':['turtleneck'], 'Gray':['gray','grey'],
 'Maroon':['maroon','burgundy'], 'Knit':['knit','knitted'], 'Lace':['lace'],
}
FIELDS = {
 'sleeve_length':r'\bsleeves?\b', 'color':r'\bcolou?rs?\b',
 'neckline':r'\b(neckline|collar|neck)\b', 'material':r'\b(material|fabric)\b',
 'pattern':r'\b(pattern|print|printed)\b', 'texture':r'\b(texture|textured)\b',
 'garment_length':r'\b(length|hem|hemline)\b', 'decorative_details':r'\b(detail|decoration|embellishment|buttons?|pockets?)\b',
 'fit':r'\b(fit|fitted|loose|tight)\b', 'sleeve_style':r'\bsleeve style\b', 'strap_style':r'\bstraps?\b',
}
EDIT = r'\b(change|make|turn|replace|switch|add|remove|without|instead|rather|no|not)\b|\bfrom\b.+\bto\b'
RELATIVE = r'\b(more|less|longer|shorter|lighter|darker|looser|tighter|higher|lower)\b'
KEEP = r'\b(keep|same|retain|unchanged|preserve)\b'


def normalize(text):
    return re.sub(r'[-_]', ' ', str(text).lower()).replace("doesn't", 'does not')


def attribute_lexicon(vocabulary):
    payload = json.loads(Path(vocabulary).read_text(encoding='utf-8'))
    lexicon = defaultdict(dict)
    if isinstance(payload.get('attributes'), list):
        for record in payload['attributes']:
            if record['dimension'] != 'category':
                lexicon[record['dimension']][record['value']] = ALIASES.get(record['value'], [record['value']])
    else:
        for dimension, record in payload['attributes'].items():
            if dimension == 'category':continue
            dimension = 'material' if dimension == 'material_texture' else dimension
            for value in record['classes']:
                lexicon[dimension][value] = ALIASES.get(value, [value])
    return dict(lexicon)


def classify_captions(captions, lexicon):
    """两条 caption 分别解析并保留证据，避免把第一句的否定/比较串到第二句。"""
    if len(captions) != 2 or any(not isinstance(cap, str) for cap in captions):
        raise ValueError('FashionIQ 每个实际查询必须恰好两条 caption')
    evidence = []
    for caption_index, raw in enumerate(captions):
        for clause in re.split(r'[;,.]|\bbut\b|\band\b', normalize(raw)):
            clause = clause.strip()
            if not clause:continue
            spans = []
            for dimension, values in lexicon.items():
                for value, aliases in values.items():
                    for alias in aliases:
                        for match in re.finditer(r'(?<![a-z])' + re.escape(normalize(alias)) + r'(?![a-z])', clause):
                            spans.append((match.start(), match.end(), dimension, value, match.group()))
            # 同一跨度允许 material/texture 等不同头共现，但不把长词中的短词重复算作值。
            selected = []
            for span in sorted(set(spans), key=lambda s: (-(s[1]-s[0]), s[2])):
                if not any(span[2] == s[2] and span[0] < s[1] and s[0] < span[1] for s in selected):
                    selected.append(span)
            mentioned = set(s[2] for s in selected)
            for dimension, pattern in FIELDS.items():
                if re.search(pattern, clause):mentioned.add(dimension)
            # 长短/长短袖对比歧义：仅出现 longer/shorter 且未出现袖词，不据此推为袖长。
            if not mentioned and re.search(r'\b(longer|shorter)\b', clause):mentioned.add('garment_length')
            for dimension in sorted(mentioned):
                values = sorted({span[3] for span in selected if span[2] == dimension})
                matches = sorted({span[4] for span in selected if span[2] == dimension})
                relative = bool(re.search(RELATIVE, clause))
                edit = bool(re.search(EDIT, clause))
                keep = bool(re.search(KEEP, clause))
                # 比较词只作用于当前 clause；颜色+袖长等跨属性句仍需人工抽查。
                status = 'mention'
                kind = 'specific_state' if values else 'generic'
                if keep:
                    kind = 'keep_or_comparison_ambiguous' if relative or edit else 'keep'
                    status = 'undetermined' if relative or edit else 'mention'
                elif relative or edit:
                    status = 'explicit_modify'
                    kind = 'relative' if relative else 'specific_state' if values else 'generic'
                elif not values:
                    status = 'undetermined'
                evidence.append({'caption_index':caption_index,'raw_caption':raw,'clause':clause,
                                 'dimension':dimension,'matched_values':values,'matched_words':matches,
                                 'status':status,'request_kind':kind,'rule':RULE_VERSION})
    dimensions = sorted({e['dimension'] for e in evidence})
    modified = sorted({e['dimension'] for e in evidence if e['status'] == 'explicit_modify'})
    return {'mentioned_dimensions':dimensions,'modified_dimensions':modified,
            'modification_count':len(modified),'evidence':evidence,
            'unrecognized_caption_indices':[i for i in range(2) if not any(e['caption_index']==i for e in evidence)]}


def load_fashioniq_queries(annotation_files, lexicon):
    queries = []
    for category, filename in annotation_files.items():
        payload = json.loads(Path(filename).read_text(encoding='utf-8'))
        for index, record in enumerate(payload):
            captions = record['captions']
            parsed = classify_captions(captions, lexicon)
            queries.append({'dataset':'FashionIQ','query_id':f'{category}-val-{index:05d}',
                            'category':category,'reference_id':str(record['candidate']),'target_id':str(record['target']),
                            'caption1':captions[0],'caption2':captions[1],
                            'text_length':len(re.findall(r'\b\w+\b',' '.join(captions))),**parsed})
    return queries


def load_baseline_ranks(paths, queries, method='A'):
    official = {q['query_id']:q for q in queries}
    ranks, origins = {}, defaultdict(list)
    for filename in paths:
        for row in read_csv_rows(filename):
            if row.get('method') and row['method'] != method:continue
            qid = row['query_id']
            if qid not in official:raise ValueError(f'排名没有对应官方查询：{qid}')
            query = official[qid]
            if row.get('reference_id',query['reference_id']) != query['reference_id']:
                raise ValueError(f'参考 ID 不匹配：{qid}')
            if row.get('target_id',query['target_id']) != query['target_id']:
                raise ValueError(f'目标 ID 不匹配：{qid}')
            # 被截断的 Top-K 缺失不能冒充精确全库 rank 或 MRR=0。
            if row.get('rank_is_exact','true').lower() not in ('1','true'):
                raise ValueError('分组 MRR/中位排名需要精确全库排名；不把截断排名当作精确值')
            value = float(row.get('baseline_rank') or row['target_rank'])
            if not math.isfinite(value) or value < 1 or value != int(value):raise ValueError(f'非法 1-based rank：{qid}')
            if qid in ranks and ranks[qid] != value:raise ValueError(f'重复查询的 baseline rank 冲突：{qid}')
            ranks[qid] = int(value);origins[qid].append(str(filename))
    return ranks, dict(origins)


def cluster_weights(clusters, repeats, seed):
    unique, inverse = np.unique(np.asarray(clusters),return_inverse=True)
    rng = np.random.default_rng(seed)
    # 对共享参考图的所有查询赋相同重采样次数。
    draws = rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=repeats)
    return draws[:, inverse].astype(float)


def _weighted_mean(values, weights):
    numerator = weights @ values
    denominator = weights.sum(axis=-1)
    return np.divide(numerator,denominator,out=np.full_like(numerator,np.nan,dtype=float),where=denominator>0)


def interval(samples, level=.95):
    samples = np.asarray(samples,dtype=float);samples=samples[np.isfinite(samples)]
    if not len(samples):return [None,None]
    return np.quantile(samples,[(1-level)/2,(1+level)/2]).tolist()


@lru_cache(maxsize=256)
def _log_combinations(n):
    return np.array([math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1) for i in range(n+1)])


def binomial_interval(successes, total, level=.95):
    """Clopper-Pearson exact interval, including zero/all hits; no scipy dependency."""
    if not total:return [None,None]
    tail=(1-level)/2
    def cdf(k,p):
        if p<=0:return 1.
        if p>=1:return float(k>=total)
        j=np.arange(k+1)
        logs=_log_combinations(total)[:k+1]+j*np.log(p)+(total-j)*np.log1p(-p)
        largest=logs.max()
        return min(1.,float(np.exp(largest)*np.exp(logs-largest).sum()))
    lo=0.
    if successes:
        a,b=0.,1.
        for _ in range(55):
            mid=(a+b)/2
            if 1-cdf(successes-1,mid)<tail:a=mid
            else:b=mid
        lo=(a+b)/2
    hi=1.
    if successes<total:
        a,b=0.,1.
        for _ in range(55):
            mid=(a+b)/2
            if cdf(successes,mid)>tail:a=mid
            else:b=mid
        hi=(a+b)/2
    return [lo,hi]


def _binomial_difference_interval(y, exposed, level):
    a=binomial_interval(int(y[exposed].sum()),int(exposed.sum()),1-(1-level)/2)
    b=binomial_interval(int(y[~exposed].sum()),int((~exposed).sum()),1-(1-level)/2)
    return [a[0]-b[1],a[1]-b[0]]


def rank_statistics(ranks, weights):
    ranks=np.asarray(ranks,dtype=float)
    order=np.argsort(ranks,kind='stable');w=weights[:,order];totals=w.sum(1)
    # 加权离散 bootstrap 中位数；偶数样本取上下两个中央位置的平均。
    lower_index=(np.cumsum(w,axis=1) >= np.ceil(totals[:,None]/2)).argmax(1)
    upper_index=(np.cumsum(w,axis=1) >= np.floor(totals[:,None]/2)+1).argmax(1)
    medians=(ranks[order][lower_index]+ranks[order][upper_index])/2
    medians[totals==0]=np.nan
    return {**{f'recall_at_{k}':_weighted_mean((ranks<=k).astype(float),weights) for k in (10,50,100)},
            'mrr':_weighted_mean(1/ranks,weights),'median_rank':medians}


def fashioniq_group_analysis(queries, ranks, *, repeats=2000, seed=20261211):
    if repeats < 100:raise ValueError('Bootstrap 至少 100 次；正式建议 >=2000')
    available=[q for q in queries if q['query_id'] in ranks]
    if not available:return [], {'status':'annotations_only','official_queries':len(queries),'ranked_queries':0}
    n=len(available);rank=np.array([ranks[q['query_id']] for q in available])
    clusters=[q['category']+'::'+q['reference_id'] for q in available]
    weights=cluster_weights(clusters,repeats,seed)
    dimensions=sorted(FIELDS)
    definitions={'all':np.ones(n,dtype=bool),
       'sleeve_modified':np.array(['sleeve_length' in q['modified_dimensions'] for q in available]),
       'sleeve_modification_not_detected':np.array(['sleeve_length' not in q['modified_dimensions'] for q in available]),
       'single_attribute_modify':np.array([q['modification_count']==1 for q in available]),
       'multiple_attribute_modify':np.array([q['modification_count']>1 for q in available]),
       'no_modification_detected':np.array([q['modification_count']==0 for q in available])}
    for dim in dimensions:
        definitions[f'modify:{dim}']=np.array([dim in q['modified_dimensions'] for q in available])
        definitions[f'mention:{dim}']=np.array([dim in q['mentioned_dimensions'] for q in available])
    for kind in ('specific_state','relative','generic'):
        definitions['modify_kind:'+kind]=np.array([any(e['status']=='explicit_modify' and e['request_kind']==kind for e in q['evidence']) for q in available])
    for category in sorted({q['category'] for q in available}):
        cm=np.array([q['category']==category for q in available])
        definitions['category:'+category]=cm
        definitions['category:'+category+':sleeve_modified']=cm & definitions['sleeve_modified']
        definitions['category:'+category+':sleeve_not_detected']=cm & ~definitions['sleeve_modified']
    groups=[]
    for name,mask in definitions.items():
        if not mask.any():continue
        stats=rank_statistics(rank[mask],weights[:,mask]);point=rank_statistics(rank[mask],np.ones((1,int(mask.sum()))))
        record={'dataset':'FashionIQ','method':'Baseline','group':name,'query_count':int(mask.sum()),
                'reference_cluster_count':len(set(np.asarray(clusters)[mask]))}
        for metric,values in stats.items():
            record[metric]=float(point[metric][0]);record[metric+'_ci95']=interval(values)
            if record['reference_cluster_count']<2:
                record[metric+'_ci95']=[None,None]
            if metric.startswith('recall_at_') and (record[metric] in (0.,1.)):
                record[metric+'_raw_bootstrap_interval']=interval(values)
                independent=record['reference_cluster_count']==record['query_count']
                record[metric+'_ci95']=binomial_interval(int(record[metric]*mask.sum()),int(mask.sum())) if independent else [0.,1.]
                record[metric+'_interval_note']='boundary: exact binomial interval for unique references; [0,1] if clustered boundary is unidentified'
        groups.append(record)
    # 预先固定对比家族：每个属性“明确修改 vs 未检测到该修改”，3 个 Recall；Bonferroni 同时区间。
    family_size=len(dimensions)*3
    comparisons=[]
    strata=np.array([q['category']+':'+str(min(q['text_length']//10,3)) for q in available])
    for dim in dimensions:
        exposed=np.array([dim in q['modified_dimensions'] for q in available]);other=~exposed
        if not exposed.any() or not other.any():continue
        for k in (10,50,100):
            y=(rank<=k).astype(float)
            delta=float(y[exposed].mean()-y[other].mean())
            samples=_weighted_mean(y[exposed],weights[:,exposed])-_weighted_mean(y[other],weights[:,other])
            supported=[s for s in np.unique(strata) if (exposed & (strata==s)).any() and (other & (strata==s)).any()]
            adjusted_n=np.zeros(repeats);adjusted_d=np.zeros(repeats);point_n=point_d=0.
            overlap=0
            for stratum in supported:
                a=exposed & (strata==stratum);b=other & (strata==stratum);pool=a|b
                differences=_weighted_mean(y[a],weights[:,a])-_weighted_mean(y[b],weights[:,b])
                size=weights[:,pool].sum(1);ok=np.isfinite(differences)
                adjusted_n[ok]+=differences[ok]*size[ok];adjusted_d[ok]+=size[ok]
                point_n+=(y[a].mean()-y[b].mean())*pool.sum();point_d+=pool.sum();overlap+=int(pool.sum())
            adjusted=np.divide(adjusted_n,adjusted_d,out=np.full(repeats,np.nan),where=adjusted_d>0)
            boundary=bool(y[exposed].min()==y[exposed].max() or y[other].min()==y[other].max())
            raw_ci=interval(samples);raw_family=interval(samples,1-.05/family_size)
            adjusted_ci=interval(adjusted);adjusted_family=interval(adjusted,1-.05/family_size)
            ci,family_ci=raw_ci,raw_family
            if boundary:
                # Empirical bootstrap cannot invent unseen hits when n is small and all misses.
                # Avoid spuriously narrow significance; keep raw bootstrap values for inspection.
                if len(set(clusters))==n:
                    ci=_binomial_difference_interval(y,exposed,.95)
                    family_ci=_binomial_difference_interval(y,exposed,1-.05/family_size)
                    def adjusted_bounds(level):
                        low=high=0.
                        if not supported:return [None,None]
                        for st in supported:
                            pool=strata==st;bound=_binomial_difference_interval(y[pool],exposed[pool],1-(1-level)/len(supported))
                            low+=bound[0]*pool.sum()/overlap;high+=bound[1]*pool.sum()/overlap
                        return [low,high]
                    adjusted_ci=adjusted_bounds(.95);adjusted_family=adjusted_bounds(1-.05/family_size)
                else:
                    ci=family_ci=[-1.,1.];adjusted_ci=adjusted_family=[-1.,1.]
            comparisons.append({'dimension':dim,'k':k,'exposed_queries':int(exposed.sum()),'comparison_queries':int(other.sum()),
                                'recall_difference':delta,'difference_ci95':ci,
                                'difference_familywise_ci95':family_ci,
                                'raw_bootstrap_ci95':raw_ci,'boundary_outcomes':boundary,
                                'interval_note':'boundary safeguard: conservative binomial union-bound if references unique; uninformative bounds if shared; otherwise reference-cluster percentile bootstrap',
                                'adjusted_category_length_difference':point_n/point_d if point_d else None,
                                'adjusted_ci95':adjusted_ci,'adjusted_familywise_ci95':adjusted_family,
                                'adjusted_common_support_queries':overlap,'adjusted_common_support_share':overlap/n,
                                'valid_bootstrap_replicates':int(np.isfinite(samples).sum())})
    return groups, {'status':'ranked','official_queries':len(queries),'ranked_queries':n,'rank_coverage':n/len(queries),
                    'categories_covered':sorted({q['category'] for q in available}),
                    'candidate_set_recall_upper_bound_at_100':float((rank<=100).mean()),
                    'bootstrap':{'unit':'category + reference image cluster','repeats':repeats,'seed':seed,
                      'family_size':family_size,'interval':'reference-cluster percentile, with exact-binomial union-bound boundary safeguard; pointwise and Bonferroni familywise 95%',
                      'adjustment':'category x combined caption word-count bins [0,10),[10,20),[20,30),[30,infinity); common support only'},
                    'comparisons':comparisons,'scope_notice':'Keyword detection is a rule-based proxy, not ground-truth granularity or causal difficulty.'}


def _json_value(value):
    if isinstance(value,(dict,list,tuple)):return json.dumps(value,ensure_ascii=False,allow_nan=False)
    return value


def write_csv(path, rows):
    if not rows:return
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:_json_value(v) for k,v in row.items()} for row in rows)


def _no_success_probability(total, successes, k):
    if k>total-successes:return 0.
    if k==0:return 1.
    return math.prod((total-successes-i)/(total-i) for i in range(k))


def satisfaction_per_query(scores, supervision, valid, query_ids, *, ks=(1,5,10,20,50,100)):
    """Satisfaction@K=已知满足/已知候选，coverage=已知/有效 Top-K；未知不算违反。"""
    scores=scores.detach().cpu();valid=valid.detach().cpu().bool()
    labels=supervision['candidate_satisfied'].detach().cpu()
    known=supervision['candidate_supervision_mask'].detach().cpu().bool() & valid & ((labels==0)|(labels==1))
    results=[]
    for qi,qid in enumerate(query_ids):
        indices=torch.nonzero(valid[qi]).flatten()
        order=indices[torch.argsort(scores[qi,indices],descending=True,stable=True)]
        states=np.where(known[qi,order].numpy(),labels[qi,order].numpy(),-1)
        total=len(order)
        if not total:raise ValueError('查询没有有效候选，不能输出空池满足率')
        s=int((states==1).sum());v=int((states==0).sum());u=total-s-v
        first=np.flatnonzero(states==1)
        row={'dataset':'iMaterialist','query_id':qid,'candidate_count':total,'satisfied_count':s,'violated_count':v,'unknown_count':u,
             'first_satisfied_rank':int(first[0]+1) if len(first) else None,'no_known_satisfied':not len(first),
             'random_expected_first_satisfied_rank':(total+1)/(s+1) if s else None}
        for k in ks:
            count=min(k,total);top=states[:count];ns=int((top==1).sum());nv=int((top==0).sum());nk=ns+nv
            row.update({f'actual_k_{k}':count,f'satisfied_at_{k}':ns,f'violated_at_{k}':nv,f'unknown_at_{k}':count-nk,
                        f'satisfaction_at_{k}':ns/nk if nk else None,f'coverage_at_{k}':nk/count if count else None,
                        f'any_satisfied_at_{k}':bool(ns),
                        f'random_expected_satisfaction_given_known_at_{k}':s/(s+v) if s+v else None,
                        f'random_expected_coverage_at_{k}':(s+v)/total if total else None,
                        f'random_probability_any_satisfied_at_{k}':1-_no_success_probability(total,s,count) if total else None,
                        f'random_probability_any_known_at_{k}':1-_no_success_probability(total,s+v,count) if total else None})
        results.append(row)
    return results


def summarize_satisfaction(rows, *, repeats=2000, seed=20261211):
    if not rows:return None
    clusters=[row.get('reference_id',row['query_id']) for row in rows]
    weights=cluster_weights(clusters,repeats,seed)
    output={'query_count':len(rows),'reference_cluster_count':len(set(clusters)),
            'satisfied_candidates':sum(r['satisfied_count'] for r in rows),
            'violated_candidates':sum(r['violated_count'] for r in rows),
            'unknown_candidates':sum(r['unknown_count'] for r in rows),
            'no_known_satisfied_query_rate':np.mean([r['no_known_satisfied'] for r in rows]).item(),
            'first_satisfied_rank_median_conditional_on_found':float(np.median([r['first_satisfied_rank'] for r in rows if r['first_satisfied_rank'] is not None])) if any(not r['no_known_satisfied'] for r in rows) else None,
            'attribute_pool_at_least_one_known_satisfied_upper_bound':np.mean([not r['no_known_satisfied'] for r in rows]).item(), 'at_k':{}}
    for k in (1,5,10,20,50,100):
        s=np.array([r[f'satisfied_at_{k}'] for r in rows],dtype=float)
        known=s+np.array([r[f'violated_at_{k}'] for r in rows],dtype=float)
        actual=np.array([r[f'actual_k_{k}'] for r in rows],dtype=float)
        precision=np.array([r[f'satisfaction_at_{k}'] if r[f'satisfaction_at_{k}'] is not None else 0. for r in rows]);has=known>0
        boot_known=weights@known;boot_valid=weights@actual
        micro=np.divide(weights@s,boot_known,out=np.full(repeats,np.nan),where=boot_known>0)
        macro=np.divide(weights@(precision*has),weights@has,out=np.full(repeats,np.nan),where=(weights@has)>0)
        coverage=np.divide(boot_known,boot_valid,out=np.full(repeats,np.nan),where=boot_valid>0)
        output['at_k'][str(k)]={'micro_satisfaction':float(s.sum()/known.sum()) if known.sum() else None,
                    'macro_satisfaction':float(precision[has].mean()) if has.any() else None,
                    'known_label_coverage':float(known.sum()/actual.sum()) if actual.sum() else None,
                    'micro_ci95':interval(micro),'macro_ci95':interval(macro),'coverage_ci95':interval(coverage),
                    'satisfied':int(s.sum()),'violated':int(known.sum()-s.sum()),'unknown':int(actual.sum()-known.sum()),
                    'queries_with_known_topk':int(has.sum()),'query_any_satisfied_rate':float((s>0).mean())}
    return output


def random_pool_expectation(rows, *, repeats=2000, seed=20261211):
    """对相同池做随机排列；精度均值用 Monte Carlo，coverage/any-hit 另有精确公式。"""
    rng=np.random.default_rng(seed);ks=(1,5,10,20,50,100)
    sums=np.zeros((repeats,len(ks)));known=np.zeros_like(sums);totals=np.zeros_like(sums)
    macro=np.zeros_like(sums);eligible=np.zeros_like(sums)
    for row in rows:
        states=np.array([1]*row['satisfied_count']+[0]*row['violated_count']+[-1]*row['unknown_count'])
        if not len(states):continue
        samples=rng.permuted(np.broadcast_to(states,(repeats,len(states))).copy(),axis=1)
        cs=np.cumsum(samples==1,axis=1);ck=np.cumsum(samples>=0,axis=1)
        columns=np.minimum(ks,len(states))-1
        sk,nk=cs[:,columns],ck[:,columns]
        sums+=sk;known+=nk;totals+=np.minimum(ks,len(states))
        macro+=np.divide(sk,nk,out=np.zeros_like(sk,dtype=float),where=nk>0);eligible+=nk>0
    result={}
    for j,k in enumerate(ks):
        micro=np.divide(sums[:,j],known[:,j],out=np.full(repeats,np.nan),where=known[:,j]>0)
        macro_values=np.divide(macro[:,j],eligible[:,j],out=np.full(repeats,np.nan),where=eligible[:,j]>0)
        result[str(k)]={'expected_micro_satisfaction_mc':float(np.nanmean(micro)) if np.isfinite(micro).any() else None,
                       'expected_macro_satisfaction_mc':float(np.nanmean(macro_values)) if np.isfinite(macro_values).any() else None,
                       'micro_mc_standard_error':float(np.nanstd(micro)/math.sqrt(np.isfinite(micro).sum())) if np.isfinite(micro).any() else None,
                       'expected_coverage_exact':sum(min(k,r['candidate_count'])*(r['satisfied_count']+r['violated_count'])/r['candidate_count'] for r in rows if r['candidate_count'])/sum(min(k,r['candidate_count']) for r in rows),
                       'expected_query_any_satisfied_exact':float(np.mean([r[f'random_probability_any_satisfied_at_{k}'] for r in rows]))}
    pairwise=.5 if any(r['satisfied_count'] and r['violated_count'] for r in rows) else None
    return {'at_k':result,'permutations':repeats,'seed':seed,'micro_pairwise_accuracy':pairwise,'macro_pairwise_accuracy':pairwise,
            'notice':'MC standard error describes numerical approximation, not a population confidence interval; comparison uses each actual candidate pool, not a universal 50% satisfaction prior.'}


def oracle_gt_scores(original, supervision, valid):
    """诊断专用 GT oracle：满足 > 未知 > 违反；每组保留原始排序，未知不视为负例。"""
    labels=supervision['candidate_satisfied'];known=supervision['candidate_supervision_mask'].bool() & valid & ((labels==0)|(labels==1))
    result=torch.full_like(original,-torch.inf)
    for qi in range(len(original)):
        ids=torch.nonzero(valid[qi]).flatten();order=ids[torch.argsort(original[qi,ids],descending=True,stable=True)]
        satisfied=order[known[qi,order] & (labels[qi,order]==1)]
        unknown=order[~known[qi,order]]
        violated=order[known[qi,order] & (labels[qi,order]==0)]
        ranked=torch.cat((satisfied,unknown,violated))
        result[qi,ranked]=torch.arange(len(ranked),0,-1,dtype=original.dtype)
    return result


def imaterialist_analysis(cache, queries_file, *, contrast_path=None, repeats=2000, seed=20261211, run_oracles=True, alphas=ALPHAS):
    dataset=CachedQueryDataset(cache,'validation');schema=schema_from_cache(cache)
    batch=collate_cached_queries([dataset[i] for i in range(len(dataset))]);inputs=batch['inputs'];sup=batch['supervision']
    metadata=json.loads((Path(cache)/'metadata.json').read_text(encoding='utf-8'))
    label_sources=metadata.get('supervision_label_source_types',[])
    trusted_labels=bool(label_sources) and set(label_sources).issubset({'real','deterministic_derived'})
    if metadata.get('query_annotations_sha256') not in (None,sha256_file(queries_file)):
        raise ValueError('查询标注与缓存哈希不一致')
    annotations=defaultdict(list)
    for row in read_csv_rows(queries_file):annotations[row['query_id']].append(row)
    selected=[]
    for qid in batch['query_ids']:
        rows=annotations[qid]
        if len(rows)!=1 or rows[0]['split']!='validation' or explicit_core_modify_target(rows[0]) is None:
            raise ValueError('iMaterialist 本轮只支持 validation 核心三类单目标 Modify')
        selected.append(rows[0])
    row_mapping=json.loads((Path(cache)/'row_mapping.json').read_text(encoding='utf-8'))
    states={}
    if contrast_path and Path(contrast_path).is_file():
        states,_=load_conditional_contrast_states(contrast_path,schema,row_mapping['item_ID'],row_mapping['split_by_item_id'],
                       feature_rows=dict(zip(row_mapping['item_ID'],map(int,row_mapping['feature_row']))))
    references=[]
    for qid,row in zip(batch['query_ids'],selected):
        reference=row['reference_item_ID']
        if row_mapping['split_by_item_id'].get(reference)!='validation':raise ValueError('参考图跨集合')
        reference_states=states.get(reference,{})
        source=next((name for name,value in reference_states.items() if value),None)
        target=explicit_core_modify_target(row)
        references.append({'reference_id':reference,'target_state':target,'reference_state':source,
                           'transition':f'{source or "unknown"} -> {target}'})
    original=inputs['original_scores'];valid=inputs['candidate_valid_mask']
    rows=satisfaction_per_query(original,sup,valid,batch['query_ids'])
    for row,meta in zip(rows,references):row.update(meta);row['method']='Baseline'
    base=summarize_satisfaction(rows,repeats=repeats,seed=seed)
    base.update(ranking_report(original,original,sup,valid));base['random_same_pool']=random_pool_expectation(rows,repeats=repeats,seed=seed)
    groups=[]
    for field in ('target_state','reference_state','transition'):
        for value in sorted({str(r[field]) for r in rows}):
            subset=[r for r in rows if str(r[field])==value]
            mask=torch.tensor([str(r[field])==value for r in rows])
            report=summarize_satisfaction(subset,repeats=repeats,seed=seed)
            pair=ranking_report(original[mask],original[mask],{k:v[mask] for k,v in sup.items()},valid[mask])
            groups.append({'dataset':'iMaterialist','method':'Baseline','group':f'{field}:{value}',**pair,'satisfaction':report})
    summary={'status':'complete','split':'validation','baseline':base,'oracle_notice':'Oracle-GT directly sorts using evaluation labels. Satisfaction improvement is circular diagnostic headroom, not independent evidence of FashionIQ target-recall improvement.',
             'candidate_label_sources':label_sources,
             'oracle_gt_status':'trusted real/deterministic labels' if trusted_labels else 'skipped: label-source provenance missing or includes pseudo labels',
             'reference_group_status':'trusted conditional labels' if states else 'conditional labels unavailable; reference states unknown',
             'oracle_gt_policy':'known satisfied, then unknown, then known violated; original order within partitions',
             'fashioniq_oracle_gt_status':'unavailable: no trusted FashionIQ candidate attribute labels supplied',
             'scope_notice':'simulated iMaterialist constraint satisfaction does not measure FashionIQ target Recall', 'methods':{}}
    all_rows=list(rows)
    if run_oracles:
        methods={'Oracle-GT':[(None,oracle_gt_scores(original,sup,valid))]} if trusted_labels else {}
        try:
            gallery,masks,mapping=load_gallery(cache);index={item:i for i,item in enumerate(mapping['item_ID'])}
            mapping_by_query={}
            for path in sorted(cache_directory(cache, 'mapping').glob('part-*.pt')):
                m=torch.load(path,map_location='cpu',weights_only=False)
                for i,qid in enumerate(m['query_ids']):mapping_by_query[str(qid)]=(str(m['reference_item_ids'][i]),[str(x) for x in m['candidate_item_ids'][i]])
            refs=torch.tensor([index[mapping_by_query[qid][0]] for qid in batch['query_ids']])
            candidates=torch.tensor([[index[item] for item in mapping_by_query[qid][1]] for qid in batch['query_ids']])
            if [mapping_by_query[qid][0] for qid in batch['query_ids']] != [r['reference_id'] for r in references]:raise ValueError('查询参考 ID 与 mapping 不一致')
            chosen=metadata.get('memberb_selected_experiment','B')
            if not torch.equal(inputs['candidate_attributes'],gallery[chosen][candidates]):raise ValueError('gallery 与 model_inputs 候选属性/索引不一致')
            targets=torch.tensor([schema.attribute_ids.index(r['target_state']) for r in references])
            for experiment in ('A','B'):
                if not masks[experiment][targets].all():raise ValueError(f'{experiment} 未训练目标类')
                methods['Oracle-Text-'+experiment]=[(float(alpha),rule_scores(original,gallery[experiment][refs],gallery[experiment][candidates],targets,alpha)) for alpha in alphas]
        except FileNotFoundError as exc:
            summary['oracle_text_status']='missing resource: '+str(exc)
        for method,variants in methods.items():
            values=[]
            for alpha,scores in variants:
                result_rows=satisfaction_per_query(scores,sup,valid,batch['query_ids'])
                for row,meta in zip(result_rows,references):row.update(meta);row.update(method=method,alpha=alpha)
                all_rows.extend(result_rows)
                metric=summarize_satisfaction(result_rows,repeats=repeats,seed=seed)
                metric.update(ranking_report(scores,original,sup,valid));metric['alpha']=alpha
                values.append(metric)
            summary['methods'][method]=values
        summary['validation_selected_alpha']={name:max(values,key=lambda r:(r['micro_pairwise_accuracy'] if r['micro_pairwise_accuracy'] is not None else -1,-(r['alpha'] or 0)))['alpha'] for name,values in summary['methods'].items() if name.startswith('Oracle-Text')}
    return all_rows,groups,summary


def feature_rank_export(queries, gallery_features, gallery_ids, query_features, *, top_k=100, batch_size=32):
    """完整图库排序后才读取目标 ID；参考图排除；并列按 gallery 原顺序稳定排序。"""
    gallery=torch.as_tensor(gallery_features).float();features=torch.as_tensor(query_features).float()
    if gallery.ndim!=2 or features.ndim!=2 or gallery.shape[1]!=features.shape[1] or len(features)!=len(queries) or len(gallery)!=len(gallery_ids):
        raise ValueError('图库/查询特征维度或 ID 数量不匹配')
    if len(set(gallery_ids))!=len(gallery_ids) or not torch.isfinite(gallery).all() or not torch.isfinite(features).all():
        raise ValueError('图库 ID 重复或特征不是有限值')
    if (gallery.norm(dim=1)==0).any() or (features.norm(dim=1)==0).any():raise ValueError('零向量特征不可用于余弦排名')
    gallery=torch.nn.functional.normalize(gallery,dim=-1);features=torch.nn.functional.normalize(features,dim=-1)
    ids={str(item):i for i,item in enumerate(gallery_ids)};output=[]
    for start in range(0,len(queries),batch_size):
        scores=features[start:start+batch_size] @ gallery.T
        # target_id 不进入模型特征/检索排序。
        for local,query in enumerate(queries[start:start+batch_size]):
            if query['reference_id'] not in ids:raise ValueError('参考图不在图库 ID 中')
            scores[local,ids[query['reference_id']]]=-torch.inf
        order=torch.argsort(scores,descending=True,stable=True,dim=1)
        for local,query in enumerate(queries[start:start+batch_size]):
            ranked=order[local][order[local]!=ids[query['reference_id']]]
            target=ids.get(query['target_id'])
            if target is None or query['target_id']==query['reference_id']:raise ValueError('官方 target 不在合法图库或等于 reference')
            rank=int(torch.nonzero(ranked==target).item()+1)
            top=ranked[:top_k]
            output.append({'query_id':query['query_id'],'reference_id':query['reference_id'],'target_id':query['target_id'],
                           'category':query['category'],'target_rank':rank,'rank_is_exact':True,'gallery_candidates':len(ranked),
                           'topk_candidate_ids':[str(gallery_ids[i]) for i in top.tolist()], 'topk_scores':scores[local,top].tolist()})
    return output


def export_fashioniq_ranks(config, output, *, allow_inference=False):
    """显式调用才做完整排名。复用已有图库特征；缺查询特征时需额外允许官方模型推理。"""
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    fiq=config['fashioniq'];lexicon=attribute_lexicon(config['vocabulary'])
    queries=load_fashioniq_queries(fiq['annotations'],lexicon);rows=[]
    for category,resources in fiq.get('feature_resources',{}).items():
        selected=[q for q in queries if q['category']==category]
        gallery=np.load(resources['gallery_features'],allow_pickle=False)
        gallery_ids=json.loads(Path(resources['gallery_ids']).read_text(encoding='utf-8'))
        if resources.get('query_features'):
            features=np.load(resources['query_features'],allow_pickle=False)
            query_ids=json.loads(Path(resources['query_ids']).read_text(encoding='utf-8'))
            if query_ids!=[q['query_id'] for q in selected]:raise ValueError('查询特征 ID/顺序与官方查询不一致')
        else:
            if not allow_inference:raise ValueError('缺少查询特征。默认关闭大规模推理；显式 --allow-inference 才加载官方模型')
            from .frozen_runtime import FrozenContextI2W
            from PIL import Image
            context=config['context_i2w']
            runtime=FrozenContextI2W.load(context_root=context['root'],checkpoint_path=context['checkpoint_path'],device=config.get('device','cpu'),
                                        **{k:context[k] for k in ('model_name','middle_dim','n_layer') if k in context})
            features=[]
            for start in range(0,len(selected),int(resources.get('batch_size',8))):
                part=selected[start:start+int(resources.get('batch_size',8))];images=[]
                for q in part:
                    path=Path(resources['image_root'])/resources.get('image_filename_template','{reference_id}.jpg').format(**q)
                    with Image.open(path) as image:images.append(runtime.preprocess(image.convert('RGB')))
                result=runtime.compose_queries(torch.stack(images),[q['caption1'] for q in part],[q['caption2'] for q in part])
                features.append(result['composed_features'].cpu())
            features=torch.cat(features).numpy();runtime.assert_frozen_eval()
        rows.extend(feature_rank_export(selected,gallery,gallery_ids,features))
    if not rows:raise FileNotFoundError('没有配置可用 feature_resources；不会重建或伪造全量特征')
    output.parent.mkdir(parents=True,exist_ok=True);write_csv(output,rows)
    sidecar={'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).parents[2],text=True,encoding='utf-8').strip(),
             'analysis_source_sha256':sha256_file(__file__),'inputs':_source_fingerprints(config),
             'query_unit':'two captions per official validation query','ranking_policy':'full gallery, reference excluded, stable gallery-ID order for ties',
             'rank_csv_sha256':sha256_file(output),'allow_model_inference':allow_inference}
    output.with_suffix('.provenance.json').write_text(json.dumps(sidecar,ensure_ascii=False,indent=2),encoding='utf-8')
    return output


def audit_project(config):
    """只读目录审计。跳过 venv/.git/pycache；同大小资源才作有限大小的哈希重复检查。"""
    repo=Path(config.get('repo_root',Path(__file__).parents[2])).resolve()
    roots=[Path(p).resolve() for p in config.get('roots',[repo])]
    files=[]
    for root in roots:
        if not root.exists():continue
        for base,dirs,names in os.walk(root):
            dirs[:]=[d for d in dirs if d not in ('.git','__pycache__','node_modules') and not d.startswith('.venv')]
            for name in names:
                p=Path(base)/name
                if not p.is_symlink():files.append(p)
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=repo,text=True,encoding="utf-8").strip()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True,encoding="utf-8").strip()
    worktrees=subprocess.check_output(['git','worktree','list','--porcelain'],cwd=repo,text=True,encoding="utf-8")
    tracked=[]
    for line in subprocess.check_output(['git','ls-tree','-r','-l','HEAD'],cwd=repo,text=True,encoding="utf-8").splitlines():
        meta,name=line.split('\t',1);parts=meta.split()
        if parts[1]=='blob' and int(parts[3])>=10*1024**2:tracked.append({'path':name,'bytes':int(parts[3])})
    candidates=defaultdict(list)
    for p in files:
        if p.suffix.lower() in ('.py','.pt','.pth','.npy','.npz','.zip') and p.stat().st_size<=16*1024**2:
            candidates[p.stat().st_size].append(p)
    duplicates=[]
    script_versions=defaultdict(list)
    for p in files:
        if p.suffix=='.py' and p.stat().st_size<=1024**2:
            script_versions[p.name].append({'path':str(p),'sha256':sha256_file(p)})
    for size,paths in candidates.items():
        if len(paths)<2:continue
        hashed=defaultdict(list)
        for p in paths:hashed[sha256_file(p)].append(str(p))
        for digest,paths in hashed.items():
            if len(paths)>1:duplicates.append({'bytes_each':size,'sha256':digest,'paths':paths})
    hardcoded=[];notebooks=[];unattributed=[]
    for p in files:
        if p.suffix in ('.py','.ipynb') and p.stat().st_size<1024**2:
            text=p.read_text(encoding='utf-8-sig',errors='replace')
            matches=sorted(set(re.findall(r'[A-Z]:[\\/][^\s\"\']+',text)))
            if matches:hardcoded.append({'path':str(p),'windows_literals':matches[:8]})
            if p.suffix=='.ipynb':
                try:
                    nb=json.loads(text);code='\n'.join(''.join(c.get('source',[])) for c in nb['cells'] if c['cell_type']=='code')
                    issue=[]
                    if 'git' in code and 'EXPECTED_COMMIT' not in code:issue.append('未见显式 EXPECTED_COMMIT 核验')
                    if '**CONFIG[' in code and 'context_i2w' in code:issue.append('可能直接解包不兼容的模型配置')
                    notebooks.append({'path':str(p),'static_issues':issue,'runtime_status':'未连接 Kaggle；静态检查不等于失效确认'})
                except (ValueError,KeyError):notebooks.append({'path':str(p),'static_issues':['Notebook JSON 无法读取']})
        if p.name in ('metrics.json','summary.json') and 'results' in p.parts:
            if not any((p.parent/name).exists() for name in ('provenance.json','run_config.json','config.json','input_signature.json','cache_audit.json')):
                try:
                    data=json.loads(p.read_text(encoding='utf-8-sig'))
                    if not any(k in data for k in ('source_commit','record_type','provenance','code_commit')):unattributed.append(str(p))
                except ValueError:unattributed.append(str(p))
    remote=[]
    branches=config.get('branches',[])
    for branch_name in branches:
        ref='origin/'+branch_name
        try:
            sha=subprocess.check_output(['git','rev-parse',ref],cwd=repo,text=True,encoding="utf-8",stderr=subprocess.DEVNULL).strip()
            names=subprocess.check_output(['git','ls-tree','-r','--name-only',ref],cwd=repo,text=True,encoding="utf-8").splitlines()
            matches=[name for name in names if any(term in name.lower() for term in ('rank_changes','e6_metrics','e6_full_gallery','team_e6_report','cap.','feature_cache'))]
            remote.append({'branch':branch_name,'local_remote_tracking_sha':sha,'candidates':matches,'status':'GitHub 可获取的已存在 tracking 快照；实时 tip 单独核验'})
        except subprocess.CalledProcessError:remote.append({'branch':branch_name,'status':'本地无该远端引用，未据此断言资源不存在'})
    rank_files=[str(p) for p in files if p.name=='rank_changes.csv']
    return {'repo_root':str(repo),'branch':branch,'commit':commit,'worktrees':worktrees,
            'file_count_scanned':len(files),'roots':[str(p) for p in roots],
            'duplicate_small_code_or_resources':duplicates,'tracked_files_over_10MiB':tracked,
            'same_name_script_version_candidates':[{'basename':name,'files':records} for name,records in script_versions.items()
                                                   if len({r['sha256'] for r in records})>1],
            'resource_status_catalog':config.get('resource_catalog',[]),
            'hardcoded_windows_path_candidates':hardcoded,'notebook_static_audit':notebooks,
            'results_without_adjacent_provenance_candidates':unattributed,'rank_files':rank_files,
            'remote_branch_inventory':remote,
            'limits':'未哈希 >16MiB 大文件；重复源码可能是刻意的 Git worktree/交付快照。静态路径/来源候选只记录，不删除、不迁移历史目录。',
            'recommendations':['当前研究仅在主 context-i2w/experiments/learned_attribute_reranker 开发。',
              '保留历史 worktree；用清单引用原资源，确认后再单独规划清理。',
              '重复权重和源码交付包保留来源指纹；今后按 Dataset/配置引用，避免重复下载。',
              'Git 仅提交源码及轻量分析结果，二进制资源存 Kaggle Dataset 或独立本地目录。']}


def _source_fingerprints(config):
    paths=[]
    def walk(value):
        if isinstance(value,dict):
            for item in value.values():walk(item)
        elif isinstance(value,list):
            for item in value:walk(item)
        elif isinstance(value,str):
            p=Path(value)
            if p.is_file():paths.append(p)
    walk(config)
    return [{'path':str(p.resolve()),'size':p.stat().st_size,'sha256':sha256_file(p) if p.stat().st_size<=32*1024**2 else None,
             'hash_status':'computed' if p.stat().st_size<=32*1024**2 else 'large external resource; not hashed in lightweight analysis'} for p in sorted(set(paths))]


def plot_results(out, group_rows, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);figures=[]
    fiq=[r for r in group_rows if r.get('dataset')=='FashionIQ' and r['group'] in ('all','sleeve_modified','sleeve_modification_not_detected','single_attribute_modify','multiple_attribute_modify')]
    if fiq:
        fig,ax=plt.subplots(figsize=(9,4.8));positions=np.arange(len(fiq))
        means=np.array([r['recall_at_10'] for r in fiq])*100
        bounds=np.array([r['recall_at_10_ci95'] for r in fiq],dtype=float)*100
        ax.errorbar(means,positions,xerr=np.abs(np.stack((means-bounds[:,0],bounds[:,1]-means))),fmt='o',capsize=4)
        ax.set(yticks=positions,yticklabels=[r['group']+' (n='+str(r['query_count'])+')' for r in fiq],xlabel='Recall@10 (%)',title='Exploratory FashionIQ groups: 95% CI with boundary safeguard',xlim=(0,100));ax.grid(axis='x',alpha=.25)
        fig.tight_layout();path=out/'figures'/'fashioniq_recall10.png';path.parent.mkdir(exist_ok=True);fig.savefig(path,dpi=160);plt.close(fig);figures.append(path.relative_to(out).as_posix())
    imat=summary.get('imaterialist',{})
    if imat.get('status')=='complete':
        baseline=imat['baseline'];ks=list(map(int,baseline['at_k']))
        fig,ax=plt.subplots(figsize=(8,4.5))
        for label,records in [('Baseline',baseline),*[(name,values[0]) for name,values in imat['methods'].items() if name=='Oracle-GT']]:
            ax.plot(ks,[records['at_k'][str(k)]['micro_satisfaction'] for k in ks],marker='o',label=label)
        ax.plot(ks,[baseline['random_same_pool']['at_k'][str(k)]['expected_micro_satisfaction_mc'] for k in ks],marker='x',linestyle='--',label='Same-pool random expectation')
        ax.set(xlabel='K',ylabel='Satisfaction among known labels',ylim=(0,1),title='iMaterialist validation: attribute satisfaction (read with coverage)');ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        path=out/'figures'/'imaterialist_satisfaction.png';path.parent.mkdir(exist_ok=True);fig.savefig(path,dpi=160);plt.close(fig);figures.append(path.relative_to(out).as_posix())
    return figures


def render_report(summary, groups):
    lines=['# 基线细粒度属性瓶颈验证','', '本报告仅汇总本次实际可读资源；属性规则固定，不根据排序结果调整。','']
    fiq=summary.get('fashioniq',{})
    lines+=['## FashionIQ', '', f"状态：{fiq.get('status','not_requested')}。官方查询 {fiq.get('official_queries',0)}，有真实精确排名 {fiq.get('ranked_queries',0)}。",'']
    if fiq.get('ranked_queries'):
        lines+=['| 分组 | n | R@10 | R@50 | R@100 | MRR | 中位排名 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in groups:
            if r.get('dataset')=='FashionIQ' and r['group'] in ('all','sleeve_modified','sleeve_modification_not_detected','single_attribute_modify','multiple_attribute_modify'):
                lines.append(f"| {r['group']} | {r['query_count']} | {100*r['recall_at_10']:.2f}% | {100*r['recall_at_50']:.2f}% | {100*r['recall_at_100']:.2f}% | {r['mrr']:.4f} | {r['median_rank']:.1f} |")
        lines+=['',f"原始 Top-100 目标覆盖上限：{100*fiq['candidate_set_recall_upper_bound_at_100']:.2f}%；固定该候选池的重排序无法找回池外目标。",'']
        comparisons=[r for r in fiq['comparisons'] if r['dimension']=='sleeve_length']
        for row in comparisons:
            ci=row['difference_ci95'];adjust=row['adjusted_category_length_difference']
            lines.append(f"袖长明确修改 vs 未检测到修改，R@{row['k']} 差值 {100*row['recall_difference']:.2f} pp，95%参考图聚类区间 [{100*ci[0]:.2f}, {100*ci[1]:.2f}] pp；控制类别和文本长度的共同支持查询数 {row['adjusted_common_support_queries']}，调整后差值 {100*adjust:.2f} pp。" if adjust is not None else f"R@{row['k']} 的类别×文本长度调整缺少共同支持，不能给出调整后差值。")
        lines+=['','以上是统计关联，不是属性修改造成检索困难的因果证明。全中/全未中小组的经验 Bootstrap 会退化：参考图独立时改用保守 Clopper-Pearson 联合区间，存在共享参考图时给无信息范围；保留 raw_bootstrap 供核验。完整 pointwise/多重比较校正区间见 summary.json 和 group_metrics.csv。',
                '实际有排名的衣类：'+', '.join(fiq['categories_covered'])+'；只有 shirt 时不能据此验证跨衣类差异。']
    else:lines+=['缺少逐查询排名，未计算或补造 Recall/MRR。已有官方文本可用于规则计数及人工抽查。']
    lines+=['', '样本范围：'+fiq.get('sampling_note','未提供样本选择机制；不能自动视为全量代表。'),
            '检测到属性词不等于细粒度难度。具体状态、相对修改、笼统修改及单纯提及分别记录；“未检测到修改”不表示真实没有修改。','',
            '## iMaterialist 与 Oracle','']
    imat=summary.get('imaterialist',{})
    if imat.get('status')=='complete':
        base=imat['baseline'];lines += [f"实际读取 validation {base['query_count']} 条查询。Micro/Macro pairwise={base['micro_pairwise_accuracy']}/{base['macro_pairwise_accuracy']}。",
           f"候选满足/违反/未知={base['satisfied_candidates']}/{base['violated_candidates']}/{base['unknown_candidates']}。",
           '各 K 满足率与已知覆盖、First Satisfied Rank、随机池期望和各袖长转换组见 query_metrics/group_metrics/summary。']
    else:lines.append('状态：'+imat.get('status','not_requested')+'。未操作用户 Kaggle 网页，也未把本地缺失视为 Kaggle 数据不存在。')
    lines+=['','Oracle-GT 使用可信评价标签排序，满足率提升有循环性，只说明理想属性信息的候选池内诊断空间；不能证明 FashionIQ 真实目标 Recall 必然提高。没有可信 FashionIQ 候选真标签时不做该 GT 推断。Oracle-Text-A/B 使用已知文本目标和冻结分类器分数；只在 validation 选择 alpha。',
            '', '## 资源与复现','', '配置、文件来源/哈希和代码提交分别见 config.json、provenance.json；资源可用性和只读目录审计见 resource_inventory.json（如已执行）。',
            '仅提交轻量结果。大模型/图片/缓存留在 Dataset 或本地资源目录。没有正式训练，也没有开发用 test 评价。']
    for figure in summary.get('figures',[]):lines+=['',f'![分析图]({figure})']
    return '\n'.join(lines)+'\n'


def run_analysis(config, output_dir):
    """各数据集资源独立；缺一种资源不阻塞另一种。数据冲突抛错，缺资源明确报告。"""
    out=Path(output_dir)
    if out.exists():raise FileExistsError('结果目录已存在；使用新的日期/运行 ID，禁止覆盖历史结果')
    repeats=int(config.get('bootstrap_repeats',2000));seed=int(config.get('seed',20261211))
    if repeats<100:raise ValueError('Bootstrap/随机排列至少100次，正式建议>=2000')
    if config.get('split','validation')!='validation':raise ValueError('本轮仅分析 validation；test 默认禁用且无开发入口')
    summary={'run_time':datetime.now(timezone(timedelta(hours=8))).isoformat(),'rule_version':RULE_VERSION,
             'environment':'local or explicitly configured runtime; no automatic Kaggle access', 'test_evaluated':False}
    all_rows=[];groups=[];review=[];inventory=None
    fiq=config.get('fashioniq',{})
    if fiq:
        try:
            lexicon=attribute_lexicon(config['vocabulary']);queries=load_fashioniq_queries(fiq['annotations'],lexicon)
            existing=[p for p in fiq.get('rank_files',[]) if Path(p).is_file()]
            ranks,origins=load_baseline_ranks(existing,queries,fiq.get('method','A'))
            group_rows,status=fashioniq_group_analysis(queries,ranks,repeats=repeats,seed=seed)
            status['sampling_note']=fiq.get('sampling_note','未提供选择机制；不足以代表全量 FashionIQ')
            status['missing_rank_files']=[p for p in fiq.get('rank_files',[]) if not Path(p).is_file()]
            status['annotation_rule_counts']={'mentioned_dimensions':dict(Counter(d for q in queries for d in q['mentioned_dimensions'])),
                                             'explicit_modify_dimensions':dict(Counter(d for q in queries for d in q['modified_dimensions']))}
            summary['fashioniq']=status;groups.extend(group_rows)
            for q in queries:
                all_rows.append({**q,'target_rank':ranks.get(q['query_id']),'rank_available':q['query_id'] in ranks,
                                 'rank_sources':origins.get(q['query_id'],[])})
            rng=np.random.default_rng(seed)
            for status_name in ('explicit_modify','mention','undetermined'):
                candidates=[q for q in queries if any(e['status']==status_name for e in q['evidence'])]
                if candidates:
                    for index in rng.choice(len(candidates),min(10,len(candidates)),replace=False):
                        q=candidates[int(index)];review.append({'query_id':q['query_id'],'category':q['category'],'caption1':q['caption1'],'caption2':q['caption2'],
                             'sample_stratum':status_name,'evidence':q['evidence'],'human_dimensions':'','human_explicit_modification':'','human_request_kind':'','review_notes':''})
        except FileNotFoundError as exc:summary['fashioniq']={'status':'missing resource: '+str(exc)}
    imat=config.get('imaterialist',{})
    if imat:
        try:
            rows,gs,status=imaterialist_analysis(imat['cache'],imat['queries'],contrast_path=imat.get('contrast'),repeats=repeats,seed=seed,
                                               run_oracles=bool(imat.get('run_oracles',True)),alphas=imat.get('alphas',ALPHAS))
            summary['imaterialist']=status;all_rows.extend(rows);groups.extend(gs)
        except FileNotFoundError as exc:summary['imaterialist']={'status':'missing resource: '+str(exc)}
    if config.get('project_audit'):inventory=audit_project(config['project_audit'])
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    repo=Path(__file__).parents[2]
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True,encoding="utf-8").strip()
    provenance={'code_commit':commit,'analysis_source_sha256':sha256_file(__file__),'rule_version':RULE_VERSION,
                'inputs':_source_fingerprints(config),'runtime':'CPU statistics; model inference only via separate explicit export command'}
    (out/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    write_csv(out/'query_metrics.csv',all_rows);write_csv(out/'group_metrics.csv',groups);write_csv(out/'manual_review.csv',review)
    if inventory is not None:(out/'resource_inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    summary['figures']=plot_results(out,groups,summary) if config.get('make_figures',True) else []
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (out/'report.md').write_text(render_report(summary,groups),encoding='utf-8')
    return summary


def export_light_results(source, archive):
    """仅导出分析结果白名单，不将 gallery、原图或模型误打包；附文件完整性清单。"""
    import zipfile
    from .resources import ensure_disk_space
    source,archive=Path(source),Path(archive)
    allowed={'.json','.csv','.md','.png','.svg','.pdf'}
    files=[p for p in source.rglob('*') if p.is_file() and p.suffix in allowed]
    if not files:raise FileNotFoundError('没有轻量分析结果')
    if archive.exists() or archive.with_suffix(archive.suffix+'.tmp').exists():raise FileExistsError(archive)
    for p in files:
        if p.stat().st_size>32*1024**2:raise ValueError('轻量结果单文件超过32MiB，需人工确认资源范围')
    archive.parent.mkdir(parents=True,exist_ok=True)
    ensure_disk_space(archive.parent,sum(p.stat().st_size for p in files)+1024**2,operation='轻量结果导出')
    manifest=[{'path':p.relative_to(source).as_posix(),'size':p.stat().st_size,'sha256':sha256_file(p)} for p in files]
    temporary=archive.with_suffix(archive.suffix+'.tmp')
    try:
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr('analysis_manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
            for p in files:bundle.write(p,p.relative_to(source).as_posix())
        temporary.replace(archive)
    except BaseException:
        temporary.unlink(missing_ok=True);raise
    archive.with_suffix(archive.suffix+'.sha256').write_text(sha256_file(archive),encoding='ascii')
    return archive


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--output')
    parser.add_argument('--export-feature-ranks',help='显式全库打分导出路径，默认不执行')
    parser.add_argument('--allow-inference',action='store_true')
    parser.add_argument('--export-zip')
    args=parser.parse_args();config=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    if args.export_feature_ranks:
        print(export_fashioniq_ranks(config,args.export_feature_ranks,allow_inference=args.allow_inference));return
    if not args.output:parser.error('需要 --output（全新的日期或运行ID目录）')
    summary=run_analysis(config,args.output)
    if args.export_zip:export_light_results(args.output,args.export_zip)
    print(json.dumps({key:value.get('status') for key,value in summary.items() if isinstance(value,dict)},ensure_ascii=False))


if __name__=='__main__':
    main()
