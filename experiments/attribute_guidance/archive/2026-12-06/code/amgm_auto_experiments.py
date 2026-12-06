# Kaggle cell: paste this entire file into a NEW code cell after the existing five cells.
# Requires the successful AMGM setup/asset cells (repo, data, images, checkpoint, cache).
# Does not change original files, model weights, frozen protocol, or existing smoke outputs.
from pathlib import Path
import copy, csv, hashlib, json, shutil, subprocess, sys, time, traceback
from collections import Counter
import numpy as np

# Change only if a completely new suite is intended. Re-running resumes this suite.
SUITE = Path('/kaggle/working/amgm-auto-suite-v1')
RUN_CROSS_CATEGORY = True
# One-factor variants and two predeclared combinations; no adaptive grid expansion.
# Do not edit these after inspecting independent64.
DEVELOPMENT = ['regression32', 'multi_shirt']
HOLDOUT = 'independent64'
CROSS = ['multi_dress', 'multi_toptee']
GROUPS = ('A', 'D', 'E', 'F', 'G')

# Isolated experimental source overlays, NOT patches to the mounted/original code.
DEDUP = '''\n\n# AUTO-SUITE: collapse repeated identical semantic operations, preserve first record.\n_original_rule_operations = rule_operations\ndef rule_operations(text, vocabulary):\n    records = _original_rule_operations(text, vocabulary)\n    seen = set(); result = []\n    for r in records:\n        key = (r['attribute'], r['operation'], r['source_value'], r['target_value'], tuple(sorted(r['excluded_values'])), r['status'], r['explicit'])\n        if key not in seen:\n            seen.add(key); result.append(r)\n    return result\n'''
SOURCE_FILL = '''\n\n# AUTO-SUITE: infer source only for the two audited mutually exclusive attributes.\n_original_build_tokens = build_tokens\ndef build_tokens(records, encode, reference=None, vocabulary=None, trained=None):\n    enriched = []\n    for record in records:\n        r = dict(record)\n        evidence = (reference or {}).get(r['attribute'], {})\n        a = r['attribute']; v = evidence.get('value'); rel = float(evidence.get('reliability', 0.0))\n        if (r['operation'] == 'modify' and r['status'] == 'parsed' and r['explicit']\n            and r['source_value'] is None and r['target_value'] is not None\n            and a in ('sleeve_length', 'neckline') and vocabulary[a]['type'] == 'single'\n            and v in vocabulary[a]['classes'] and v != r['target_value'] and rel >= 0.7):\n            if trained is None or trained.get((a, v), False):\n                r['source_value'] = v; r['source_origin'] = 'reference_head'\n                r['source_reliability'] = rel\n                r['confidence'] = rel * (r['confidence'] if r['confidence'] is not None else 1.0)\n        enriched.append(r)\n    return _original_build_tokens(enriched, encode, reference, vocabulary, trained)\n'''


def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def csvout(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        if fields:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def variants(default):
    # (name, model overrides, optimizer overrides, optional isolated source change, eligible)
    specs = [
        ('original', {}, {}, '', True),
        ('alpha_002', {'alpha': .02}, {}, '', True),
        ('alpha_004', {'alpha': .04}, {}, '', True),
        ('alpha_012', {'alpha': .12}, {}, '', True),
        ('anchor_1', {}, {'anchor_weight': 1.0}, '', True),
        ('anchor_01', {}, {'anchor_weight': .1}, '', True),
        ('anchor_0', {}, {'anchor_weight': 0.0}, '', True),
        ('lr_001', {}, {'lr': .001}, '', True),
        ('steps_10', {}, {'steps': 10}, '', True),
        ('feedback_5', {}, {'feedback_strength': 5.0}, '', True),
        ('fixed_control', {}, {'lr': 0.0}, '', False),
        ('full768', {'hidden': 768}, {}, '', True),
        ('margin_005', {}, {}, 'margin_005', True),
        ('dedup', {}, {}, 'dedup', True),
        ('source_fill', {}, {}, 'source_fill', True),
        ('balanced_combo', {}, {'anchor_weight': .1, 'lr': .001, 'steps': 10}, '', True),
        ('semantic_combo', {'alpha': .04}, {'anchor_weight': .1, 'lr': .001}, 'semantic_combo', True),
    ]
    result = []
    for name, m, o, overlay, eligible in specs:
        cfg = copy.deepcopy(default); cfg['model'].update(m); cfg['optimization'].update(o)
        result.append(dict(name=name, config=cfg, overlay=overlay, eligible=eligible))
    return result


def prepare_code(root, variant, suite):
    overlay = variant['overlay']
    if not overlay:
        return root
    # Copy only the original verified source/resource tree, never images or checkpoint.
    dst = suite / 'isolated_code' / variant['name']
    if not dst.exists():
        shutil.copytree(root, dst, ignore=shutil.ignore_patterns('__pycache__', '.git'))
        code = dst / 'experiments/attribute_guidance'
        if overlay in ('dedup', 'source_fill', 'semantic_combo'):
            p = code / 'operations.py'
            p.write_text(p.read_text(encoding='utf-8') +
                         (DEDUP if overlay in ('dedup', 'semantic_combo') else '') +
                         (SOURCE_FILL if overlay in ('source_fill', 'semantic_combo') else ''), encoding='utf-8')
        if overlay in ('margin_005', 'semantic_combo'):
            p = code / 'optimize.py'; s = p.read_text(encoding='utf-8')
            old = 'F.relu(.01-progress)'
            assert s.count(old) == 1, 'Unexpected operation loss source; stop overlay'
            p.write_text(s.replace(old, 'F.relu(.05-progress)'), encoding='utf-8')
        for name in ('operations.py', 'optimize.py'):
            p = code / name; compile(p.read_text(encoding='utf-8'), str(p), 'exec')
        dump(dst / 'auto_overlay_receipt.json', {name: sha256(code / name) for name in ('operations.py', 'optimize.py')})
    code = dst / 'experiments/attribute_guidance'
    receipt = read(dst / 'auto_overlay_receipt.json')
    assert all(sha256(code / n) == h for n, h in receipt.items()), 'Experimental overlay changed'
    return dst


def phase_status(out, phase, rows):
    p = out / phase
    if not (p / 'metrics.json').is_file(): return False
    m = read(p / 'metrics.json')
    return (set(m) == set(GROUPS) and all(m[g]['queries'] == len(rows) for g in GROUPS)
            and all((p / 'queries' / (q['query_id'] + ext)).is_file() for q in rows for ext in ('.json', '.npz'))
            and (p / 'evaluation_private/rank_changes.csv').is_file())


def rank_rows(out, phases):
    """Deduplicate a query repeated between phases; require identical ranking of target."""
    result = {}
    for phase in phases:
        p = out / phase / 'evaluation_private/rank_changes.csv'
        with p.open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                key = (r['query_id'], r['method']); value = int(r['target_rank'])
                if key in result and result[key]['rank'] != value:
                    raise ValueError('Duplicate query has different rank: ' + str(key))
                result[key] = dict(query_id=key[0], method=key[1], rank=value, reference_id=r['reference_id'])
    return list(result.values())


def metrics(rows):
    by = {g: {r['query_id']: r['rank'] for r in rows if r['method'] == g} for g in GROUPS}
    assert all(set(by[g]) == set(by['A']) for g in GROUPS)
    ids = sorted(by['A']); base = np.array([by['A'][q] for q in ids]); result = {}
    for g in GROUPS:
        r = np.array([by[g][q] for q in ids]); assert len(r) and (r > 0).all()
        result[g] = dict(n=len(r), R10=float(100*np.mean(r<=10)), R50=float(100*np.mean(r<=50)), R100=float(100*np.mean(r<=100)), MRR100=float(np.mean(np.where(r<=100,1/r,0))), mean_rank=float(r.mean()), improved=int((r<base).sum()), degraded=int((r>base).sum()), unchanged=int((r==base).sum()))
    return result


def diagnostics(out, phases):
    result = {}; seen = set()
    for phase in phases:
        p = out / phase / 'queries'
        for file in sorted(p.glob('*.json')):
            d = read(file); q = d['query_id']
            if q in seen: continue
            seen.add(q); sem = d['semantics']; valid = [s for s in sem if s['valid']]
            keyset = {(s['attribute'], s['operation'], s.get('source_value'), s.get('effective_target')) for s in valid}
            row = dict(query_id=q, phase=phase, valid_ops=len(valid), repeated_ops=len(valid)-len(keyset), attributes=';'.join(sorted({s['attribute'] for s in valid})), operations=';'.join(sorted({s['operation'] for s in valid})), source_inferred=sum(s.get('source_origin')=='reference_head' for s in valid), feedback_coverage=d['feedback_coverage'], seconds=d['seconds'])
            for group in ('E','F','G'):
                info=d['diagnostics'][group]; row[group+'_status']=info['status']; row[group+'_fallback']=info.get('fallback',''); row[group+'_drift']=info.get('drift'); row[group+'_param_delta']=info.get('parameter_delta'); row[group+'_restored']=info.get('restored')
            e=d['diagnostics']['E']; steps=e.get('steps',[])
            if steps:
                g=steps[0]['loss_gradient_norms']; c=e['config']; row['feedback_grad_weighted']=g['feedback']*c['feedback_weight']; row['preservation_grad_weighted']=g['preservation']*c['anchor_weight']; row['operation_grad_weighted']=g['operation']*c['operation_weight']; row['operation_zero_all_steps']=all(s['loss_gradient_norms']['operation']==0 for s in steps)
                row['feedback_loss_first']=steps[0]['losses']['feedback']; row['feedback_loss_last_preupdate']=steps[-1]['losses']['feedback']
            with np.load(file.with_suffix('.npz'),allow_pickle=False) as z:
                row['E_G_order_diff_positions']=int(np.count_nonzero(z['E']!=z['G'])); row['E_D_order_diff_positions']=int(np.count_nonzero(z['E']!=z['D'])); row['E_F_order_diff_positions']=int(np.count_nonzero(z['E']!=z['F']))
            result[q]=row
    return list(result.values())


def diag_summary(rows):
    if not rows: return {}
    upd=[r for r in rows if r['E_status']=='updated']; grad=[r for r in rows if 'operation_zero_all_steps' in r]
    return dict(n=len(rows), valid_query_count=sum(r['valid_ops']>0 for r in rows), repeated_ops=sum(r['repeated_ops'] for r in rows), inferred_sources=sum(r['source_inferred'] for r in rows), mean_feedback_coverage=float(np.mean([r['feedback_coverage'] for r in rows])), updated_count=len(upd), skipped_count=sum(r['E_status']=='skipped' for r in rows), reverted_count=sum(r['E_status']=='reverted' for r in rows), operation_zero_all_steps_count=sum(r['operation_zero_all_steps'] for r in grad), gradient_diagnostic_n=len(grad), E_G_identical_order_count=sum(r['E_G_order_diff_positions']==0 for r in rows), E_D_identical_order_count=sum(r['E_D_order_diff_positions']==0 for r in rows), E_F_identical_order_count=sum(r['E_F_order_diff_positions']==0 for r in rows))


def main(repo, data, images, checkpoint, cache, suite=SUITE, cross=RUN_CROSS_CATEGORY):
    repo,data,images,checkpoint,cache,suite=map(Path,(repo,data,images,checkpoint,cache,suite))
    script=repo/'experiments/attribute_guidance'; protocol=read(repo/'experiments/attribute_transition/protocol_frozen.json'); phases=protocol['phases']
    default=read(script/'configs/default.json'); vv=variants(default); byname={v['name']:v for v in vv}
    suite.mkdir(parents=True,exist_ok=True)
    # Match exact validated v2 source and uploaded smoke. No destructive operation.
    required={'operations.py':'fb1e54a1a8dc155856ab250ec4177c57a2c82c981cd697da88e82fc29ac8330e','optimize.py':'268ecde1e9caed55028b3ed54cf600baf708eba5f7982b4babc2d75f48a7d36a','run.py':'1eaee1b052cfc7914f8d0e848690377d31765969ce0011416bb44a32ec6e8ca1'}
    for name,h in required.items(): assert sha256(script/name)==h, f'Unexpected v2 file: {name}'
    dev_ids={q['query_id'] for p in DEVELOPMENT for q in phases[p]}; hold_ids={q['query_id'] for q in phases[HOLDOUT]}
    dev_refs={q['reference_id'] for p in DEVELOPMENT for q in phases[p]}; hold_refs={q['reference_id'] for q in phases[HOLDOUT]}
    assert not dev_ids & hold_ids and not dev_refs & hold_refs
    plan=dict(version='amgm-auto-v1', protocol=protocol['protocol_sha256'], manifest=sha256(repo/'amgm_manifest.json'), sources={p.name:sha256(p) for p in script.glob('*.py')}, development=DEVELOPMENT, development_unique=len(dev_ids), holdout=HOLDOUT, cross=CROSS if cross else [], variants=vv, overlay_text_hash=hashlib.sha256((DEDUP+SOURCE_FILL).encode()).hexdigest(), selection='max development E R10, then MRR100, then R50; earlier declared variant wins ties; only complete runs with matching A; no holdout labels')
    if (suite/'plan.json').exists(): assert read(suite/'plan.json')==plan, 'Suite plan changed; use a different suite directory'
    else: dump(suite/'plan.json',plan)
    # Reuse existing symlinks. For cross-category, expand only if all requested pixels available.
    roots=[p for p in Path('/kaggle/input').rglob('images') if p.is_dir()]
    images.mkdir(exist_ok=True,parents=True)
    availability={}
    for phase in DEVELOPMENT+[HOLDOUT]+(CROSS if cross else []):
        category=phases[phase][0]['category']; ids=set(read(data/'image_splits'/f'split.{category}.val.json')) | {q['reference_id'] for q in phases[phase]}
        missing=[]; exts=('.png','.jpg','.jpeg')
        for i in sorted(ids):
            if any((images/(i+ext)).is_file() for ext in exts): continue
            found=next((d/(i+ext) for d in roots for ext in exts if (d/(i+ext)).is_file()),None)
            if found is None: missing.append(i)
            else:
                dest=images/found.name
                if not dest.exists(): dest.symlink_to(found)
        availability[phase]=dict(required=len(ids),missing=len(missing),missing_examples=missing[:20])
    dump(suite/'availability.json',availability)
    print('Image preflight:',availability,flush=True)
    assert all(availability[p]['missing']==0 for p in DEVELOPMENT+[HOLDOUT]), 'Missing Shirt pixels; check availability.json'
    statuses=[]; summary=[]; diagnostic_rows=[]; diagnostic_summary_rows=[]; paired_rows=[]; dev_scores=[]; baseline_map=None

    def run_variant(v, split, phase_list):
        name=v['name']; out=suite/'runs'/split/name; out.parent.mkdir(parents=True,exist_ok=True)
        cfgpath=suite/'configs'/(name+'.json'); dump(cfgpath,v['config'])
        root=prepare_code(repo,v,suite); runner=root/'experiments/attribute_guidance/run.py'
        if not all(phase_status(out,p,phases[p]) for p in phase_list):
            cmd=[sys.executable,'-B','-u',str(runner),'--data',str(data),'--images',str(images),'--checkpoint',str(checkpoint),'--package',str(repo/'attribute_recognition'),'--output',str(out),'--cache',str(cache),'--device','cuda','--config',str(cfgpath),'--phases',*phase_list]
            if (out/'run_config.json').exists(): cmd.append('--resume')
            log=suite/'logs'/f'{split}_{name}.log'; log.parent.mkdir(exist_ok=True)
            print(f'RUN {split}/{name}: {phase_list}',flush=True)
            with log.open('a',encoding='utf-8') as f:
                f.write('\nCOMMAND '+repr(cmd)+'\n'); f.flush()
                proc=subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
                for line in proc.stdout: f.write(line); f.flush(); print(line,end='',flush=True)
                rc=proc.wait()
            if rc: raise RuntimeError(f'Runner exit {rc}; {log}')
        assert all(phase_status(out,p,phases[p]) for p in phase_list), 'Incomplete phase outputs'
        return out

    def collect(v, split, phase_list):
        name=v['name']
        try:
            out=run_variant(v,split,phase_list); rows=rank_rows(out,phase_list); met=metrics(rows); dr=diagnostics(out,phase_list)
            expected=len({q['query_id'] for p in phase_list for q in phases[p]}); assert met['A']['n']==expected
            ds=diag_summary(dr)
            for g,m in met.items(): summary.append(dict(split=split,variant=name,method=g,**m))
            for r in dr: diagnostic_rows.append(dict(split=split,variant=name,**r))
            dump(suite/'diagnostics'/split/(name+'.json'),ds)
            diagnostic_summary_rows.append(dict(split=split,variant=name,**ds))
            for phase in phase_list:
                with (out/phase/'paired_statistics.csv').open(encoding='utf-8-sig', newline='') as f:
                    for r in csv.DictReader(f): paired_rows.append(dict(split=split,variant=name,phase=phase,**r))
            statuses.append(dict(split=split,variant=name,status='complete',phases=','.join(phase_list)))
            return met,{r['query_id']:r['rank'] for r in rows if r['method']=='A'}
        except Exception as exc:
            statuses.append(dict(split=split,variant=name,status='failed',phases=','.join(phase_list),reason=str(exc)))
            print(f'FAILED {split}/{name}: {exc}',flush=True)
            log=suite/'logs'/f'{split}_{name}_error.txt'; log.parent.mkdir(exist_ok=True); log.write_text(traceback.format_exc(),encoding='utf-8')
            return None,None
        finally:
            csvout(suite/'metrics_all.csv',summary); csvout(suite/'diagnostics_all.csv',diagnostic_rows); csvout(suite/'diagnostics_summary.csv',diagnostic_summary_rows); csvout(suite/'paired_statistics_all.csv',paired_rows); csvout(suite/'status.csv',statuses)

    for i,v in enumerate(vv):
        m,a=collect(v,'development',DEVELOPMENT)
        if m is None: continue
        if v['name']=='original': baseline_map=a
        if a!=baseline_map:
            statuses.append(dict(split='development',variant=v['name'],status='excluded_baseline_mismatch')); csvout(suite/'status.csv',statuses); continue
        if v['eligible']: dev_scores.append(dict(variant=v['name'],order=i,**m['E']))
    csvout(suite/'development_selection.csv',dev_scores)
    if baseline_map is None or not dev_scores:
        print('No valid development baseline/config; no holdout run.',flush=True); return
    chosen=max(dev_scores,key=lambda x:(x['R10'],x['MRR100'],x['R50'],-x['order']))['variant']
    lock=dict(selected=chosen,selection_rule=plan['selection'],development_scores=dev_scores,failed=[r for r in statuses if r['status']!='complete'])
    lockpath=suite/'selection_locked.json'
    if lockpath.exists():
        # Never reselect after holdout has been opened, even if a failed development run later succeeds.
        old=read(lockpath); chosen=old['selected']; print('Using existing locked selection:',chosen,flush=True)
    else: dump(lockpath,lock)
    print('LOCKED CONFIG:',chosen,flush=True)
    finalists=list(dict.fromkeys(['original',chosen]))
    for phase in [HOLDOUT]+(CROSS if cross else []):
        if availability[phase]['missing']:
            statuses.append(dict(split=phase,variant='all',status='skipped_missing_images',reason=str(availability[phase]))); csvout(suite/'status.csv',statuses); continue
        refmap=None
        for name in finalists:
            m,a=collect(byname[name],phase,[phase])
            if name=='original': refmap=a
            elif a is not None and a!=refmap: statuses.append(dict(split=phase,variant=name,status='baseline_mismatch')); csvout(suite/'status.csv',statuses)
    # Human-readable report, including failed configurations and no fabricated metrics.
    report=['# AMGM 自动实验报告','',f'- 开发样本去重后：{len(dev_ids)}；独立样本：{len(hold_ids)}。',f'- 冻结选择：{chosen}；目标域验证标签用于开发集选参，非严格无目标域调参零样本。','- 所有原模型参数冻结；只对新增模块做逐查询优化并恢复。','- 六属性头的反馈是代理信号；属性准确率和真实视觉定位需要独立人工审查。','- 统计检验见各运行目录 paired_statistics.csv；开发集多配置比较仅用于探索，不报告为独立显著性。','- fixed_control 使用 lr=0：D 与 F 用于固定注意力/关闭局部门控比较；E/G 不代表有效参数学习。','- full768 是完整空间初始化与更大可训练投影的联合变化，D 可对比固定注意力，E 不宜解释成纯注意力维度因果效应。','- 语义组合变体包含去重、源状态补全、margin 及配置变化，不作为单因素消融。','','## 指标','', '|阶段|配置|方法|N|R@10|R@50|R@100|MRR@100|改善/下降|','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary: report.append(f"|{r['split']}|{r['variant']}|{r['method']}|{r['n']}|{r['R10']:.2f}|{r['R50']:.2f}|{r['R100']:.2f}|{r['MRR100']:.5f}|{r['improved']}/{r['degraded']}|")
    report+=['','## 诊断摘要（E 组）','','|阶段|配置|有效操作查询|更新/跳过/回退|操作损失全程零梯度/有梯度记录|E/G全库排序一致|','|---|---|---:|---:|---:|---:|']
    for r in diagnostic_summary_rows:
        report.append(f"|{r['split']}|{r['variant']}|{r['valid_query_count']}/{r['n']}|{r['updated_count']}/{r['skipped_count']}/{r['reverted_count']}|{r['operation_zero_all_steps_count']}/{r['gradient_diagnostic_n']}|{r['E_G_identical_order_count']}/{r['n']}|")
    report+=['','## 失败、排除与跳过','']+[f"- {r['split']}/{r['variant']}: {r['status']} {r.get('reason','')}" for r in statuses if r['status']!='complete']
    report+=['','## 文件说明','','- metrics_all.csv：各阶段所有方法的指标。','- development_selection.csv / selection_locked.json：开发集选择及冻结配置。','- diagnostics_all.csv / diagnostics_summary.csv / diagnostics：解析覆盖、反馈、梯度、恢复和排名数组差异。','- paired_statistics_all.csv / runs：各阶段配对统计，以及原始排名、注意力和人工审核模板。','- logs / status.csv / availability.json：失败及资源缺失记录。','- 本次不接入 LLM、十二头新后端或 E6，未验证的能力不宣称有效。']
    (suite/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')


def export_suite(suite=SUITE):
    # Small summary archive, plus all raw data archive; no cached model weights included.
    import zipfile
    suite=Path(suite)
    if not suite.exists(): return
    work=suite.parent
    if not (suite/'REPORT.md').exists():
        (suite/'REPORT.md').write_text('# AMGM 自动实验报告（未完成）\n\n实验中断或没有完整开发集基线，未完成独立验证。请检查 status.csv、availability.json 和 logs。不得将部分结果视为正式成绩。\n', encoding='utf-8')
    small=work/'amgm-auto-summary.zip'; full=work/'amgm-auto-full.zip'
    with zipfile.ZipFile(small,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(suite.rglob('*')):
            if not p.is_file(): continue
            rel=p.relative_to(suite)
            if rel.parts[0] in ('isolated_code',): continue
            if rel.parts[0]=='runs' and ('queries' in rel.parts or p.suffix not in ('.json','.csv')): continue
            z.write(p,str(rel))
    with zipfile.ZipFile(full,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(suite.rglob('*')):
            if p.is_file(): z.write(p,str(p.relative_to(suite)))
    print('SUMMARY:',small,small.stat().st_size,'bytes')
    print('FULL:',full,full.stat().st_size,'bytes')
    print('Download using Kaggle Output file panel (not FileLink).')


# Actual Kaggle invocation. Existing cell variables must be present.
if __name__ == '__main__':
    try:
        main(repo, data, images, checkpoint, cache)
    finally:
        export_suite()
