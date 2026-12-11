"""两个 Kaggle Notebook 共用的资源衔接、预检及可恢复执行阶段；不改变模型。"""
from __future__ import annotations
import copy
import json
import os
import subprocess
from pathlib import Path

import torch
from .data_interface import (TEXT_SUPERVISION_VERSION, CONDITIONAL_SLEEVE_ATTRIBUTE_IDS as CORE,
    cache_directory, cache_file_map, verify_shared_groups, read_csv_rows, sha256_file, explicit_core_modify_target)
from .diagnosis import diagnose_cache, load_gallery
from .experiments import make_experiment_configs
from .migrate_supervision import migrate_text_supervision
from .schema import AttributeSchema
from .training import CachedQueryDataset, schema_from_cache, train_from_config

MODEL_KEYS = {'text_dim','hidden_dim','alpha','dropout','enabled_heads','operation_threshold','target_threshold','soft_gate_temperature'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def check_device(value):
    device=torch.device(value)
    if device.type not in {'cpu','cuda'}:raise ValueError('本入口只支持 CPU/CUDA')
    if device.type=='cuda' and (not torch.cuda.is_available() or (device.index or 0)>=torch.cuda.device_count()):
        raise ValueError(f'设备不可用：{device}；请显式改为 cpu 或选择可用 GPU')
    return str(device)


def discover_resources(roots, selections=None):
    """扫描 working/input；同一角色出现多份即标 ambiguous，不按名称、日期或 hash 静默择优。"""
    candidates={key:set() for key in ('cache','queries','contrast','base_config','prepared','bundle','heads','context_checkpoint','features','image_root')}
    for root in map(Path,roots):
        if not root.exists():continue
        for base,dirs,files in os.walk(root):
            here=Path(base)
            # 仓库中的示例/历史副本不是运行资源；显式 selections 仍可指定这些路径。
            dirs[:]=[d for d in dirs if d not in {'.git','__pycache__','node_modules'} and not d.startswith('.venv')
                     and not (here/d/'.git').exists()]
            if len(here.relative_to(root).parts)>9:
                dirs[:]=[];continue
            names=set(files)
            if 'metadata.json' in names:
                try:
                    meta=read_json(here/'metadata.json')
                    if {'attribute_ids','head_indices','original_split_loaded'}<=meta.keys():candidates['cache'].add(str(here.resolve()))
                except (ValueError,OSError):pass
            if {'row_manifest.csv','split_assignments.json'}<=names:candidates['prepared'].add(str(here.resolve()))
            if 'original_split.csv' in names and (here/'resources/step1/valid_features.npy').is_file():candidates['bundle'].add(str(here.resolve()))
            if 'restored_reference_images.csv' in names or here.name.startswith('reference_images_sleeve'):
                candidates['image_root'].add(str(here.resolve()))
            for name in names:
                path=here/name
                if name in {'valid_features.npy','features.npy'}:candidates['features'].add(str(path.resolve()))
                if name=='epoch_30.pt':candidates['context_checkpoint'].add(str(path.resolve()))
                if name=='attribute_heads_A.pt' and (here/'attribute_heads_B.pt').is_file():candidates['heads'].add(str(here.parent.resolve()))
                if name=='conditional_contrast_supervision.json':candidates['contrast'].add(str(path.resolve()))
                if name in {'config.json','experiment_config.json'}:
                    try:
                        cfg=read_json(path)
                        if {'data','reranker','training'}<=cfg.keys():candidates['base_config'].add(str(path.resolve()))
                    except (ValueError,OSError):pass
                if name.endswith('.csv') and ('queries' in name or name=='queries.csv'):
                    with path.open(encoding='utf-8-sig') as stream:header=stream.readline()
                    if all(column in header for column in ('query_id','reference_item_ID','target_attribute_ids')):
                        candidates['queries'].add(str(path.resolve()))
    report={}
    for key,values in candidates.items():
        selected=(selections or {}).get(key)
        if selected:
            selected=str(Path(selected).resolve())
            if not Path(selected).exists():raise FileNotFoundError(f'显式 {key} 路径不存在：{selected}')
            values.add(selected)
        elif len(values)==1:selected=next(iter(values))
        report[key]={'candidates':sorted(values),'selected':selected,
                     'status':'selected' if selected else 'ambiguous' if values else 'missing',
                     'selection':'explicit' if (selections or {}).get(key) else 'unique candidate' if selected else None}
        if key=='cache':
            report[key]['versions']={path:{'cache_format_version':read_json(Path(path)/'metadata.json').get('cache_format_version',1),
                'text_supervision_version':read_json(Path(path)/'metadata.json').get('text_supervision_version','v1 positive-only'),
                'shared_frozen_groups':(Path(path)/'shared_groups.json').exists()} for path in values}
    return report


def require_resources(report, keys):
    errors=[f'{key}: {report[key]["status"]}; candidates={report[key]["candidates"]}' for key in keys if not report[key]['selected']]
    if errors:raise ValueError('请在 SELECTIONS 显式指定资源；不静默选择或重建：\n'+'\n'.join(errors))
    return {key:record['selected'] for key,record in report.items() if record['selected']}


def make_runtime_config(resources, work, repo, *, device='cpu', building=False):
    work,repo=Path(work),Path(repo)
    if resources.get('base_config'):cfg=read_json(resources['base_config'])
    elif building:cfg=read_json(repo/'experiments/learned_attribute_reranker/kaggle_stage3.example.json')
    else:raise FileNotFoundError('诊断/消融需要原实验 config.json 或明确选定的 experiment_config.json')
    cfg=copy.deepcopy(cfg);cfg['device']=check_device(device)
    if cfg.get('experiment',{}).get('variant') in {'V1','V2','V3'}:raise ValueError('请选择原始 config.json，而非某一消融配置')
    cfg.setdefault('training',{}).update(device=cfg['device'],evaluate_test=False)
    data=cfg.setdefault('data',{})
    if resources.get('prepared'):
        prepared=Path(resources['prepared'])
        data.update(row_manifest=str(prepared/'row_manifest.csv'),labels=str(prepared/'attribute_labels.npz'),
                    original_split=str(prepared/'split_assignments.json'),
                    conditional_contrast_supervision=str(prepared/'conditional_contrast_supervision.json'))
    if resources.get('queries'):data['query_annotations']=resources['queries']
    if resources.get('contrast'):data['conditional_contrast_supervision']=resources['contrast']
    if resources.get('image_root'):data['image_root']=resources['image_root']
    if resources.get('features'):data['features']=resources['features']
    if resources.get('heads'):
        heads=Path(resources['heads']);cfg['memberb'].update(root=str(heads),vocabulary_path=str(heads/'vocabulary/image_attribute_vocabulary.json'),
            inference_file=str(heads/'inference/inference_12_heads.py'),checkpoint_paths={x:str(heads/f'checkpoints/attribute_heads_{x}.pt') for x in ('A','B')})
    if 'context_i2w' in cfg:
        cfg['context_i2w']['root']=str(repo)
        if resources.get('context_checkpoint'):cfg['context_i2w']['checkpoint_path']=resources['context_checkpoint']
    if building:
        if cfg['memberb'].get('experiment','B')!='B' or not {'A','B'}<=set(cfg['memberb'].get('experiments',['A','B'])):
            raise ValueError('本轮构建必须保存 A/B 两组预测，并统一选 B 作为模型输入')
        cfg['cache_dir']=str(work/'cache_sleeve_modify_v2')
        if not resources.get('queries'):data['query_annotations']=str(work/'queries_sleeve_modify_v1.csv')
        data.update(query_annotations_output=data['query_annotations'],query_statistics_output=str(work/'query_statistics_sleeve_modify_v1.json'),
                    reference_manifest_output=str(work/'reference_images_sleeve_modify_v1.csv'))
        data.setdefault('image_filename_template','{item_ID}.jpg')
    else:cfg['cache_dir']=resources['cache']
    cfg['training_cache_dir']=cfg['cache_dir']
    return cfg


def accept_cache(cache, queries, destination, *, storage_mode='overlay'):
    cache=Path(cache).resolve();meta=read_json(cache/'metadata.json');version=meta.get('cache_format_version',1)
    if version==2:
        if meta.get('text_supervision_version')!=TEXT_SUPERVISION_VERSION:raise ValueError('v2 文本监督版本不受支持')
        return cache  # 原生 v2 无需 migration 字段，不建立伪造的 V0 缓存。
    if version!=1:raise ValueError(f'不支持缓存版本 {version}')
    if Path(destination).exists():
        saved=read_json(Path(destination)/'metadata.json');migration=saved.get('migration',{})
        if (saved.get('text_supervision_version')!=TEXT_SUPERVISION_VERSION or
            migration.get('source')!=str(cache) or migration.get('queries_sha256')!=sha256_file(queries) or
            migration.get('source_metadata_sha256')!=sha256_file(cache/'metadata.json')):
            raise ValueError('已有迁移目标来自另一源或查询；不覆盖')
        verify_shared_groups(destination)
        return Path(destination).resolve()
    return migrate_text_supervision(cache,destination,queries,storage_mode=storage_mode)


def cache_preflight(cache, queries, config, *, contrast=None, require_v2=True, full=True):
    check_device(config.get('training',{}).get('device',config.get('device','cpu')))
    if config.get('training',{}).get('evaluate_test',False):raise ValueError('工程验收/开发阶段禁止 test 评价')
    root=Path(cache);meta=read_json(root/'metadata.json');schema=schema_from_cache(root)
    if any(item.split('::',1)[0]!=dimension for item,dimension in zip(schema.attribute_ids,schema.attribute_dimensions)):
        raise ValueError('词表 ID 前缀与头索引对应关系错误')
    version=meta.get('cache_format_version',1)
    if version not in (1,2) or (require_v2 and version!=2):raise ValueError('该阶段需要已核验 v2 缓存')
    if version==2 and meta.get('text_supervision_version')!=TEXT_SUPERVISION_VERSION:raise ValueError('v2 监督版本错误')
    verify_shared_groups(root)
    if (root/'resource_manifest.json').exists():
        from .resources import verify_resources
        verify_resources(root)
    digest=sha256_file(queries)
    if meta.get('query_annotations_sha256') not in (None,digest):raise ValueError('queries 原始字节 SHA 与缓存不一致')
    if meta.get('migration',{}).get('queries_sha256') not in (None,digest):raise ValueError('queries 与迁移来源 SHA 不一致')
    rows=read_csv_rows(queries);ann={}
    for row in rows:
        qid=row['query_id']
        if qid in ann or explicit_core_modify_target(row) is None:raise ValueError('只接受唯一、显式三类单目标 Modify 查询')
        ann[qid]=row
    selected=meta.get('memberb_selected_experiment','B')
    if selected!='B' or config.get('memberb',{}).get('experiment','B')!=selected:raise ValueError('本轮 V0/V1/V2/V3 统一使用 B 分类头缓存')
    enabled=config.get('reranker',{}).get('enabled_heads',meta['enabled_heads'])
    if enabled!=meta['enabled_heads']:raise ValueError('enabled_heads 与缓存不一致')
    if config.get('training',{}).get('alpha',.2)!=config.get('reranker',{}).get('alpha',.2):raise ValueError('training/reranker alpha 不一致')
    for key in ('batch_size','epochs','patience'):
        if int(config.get('training',{}).get(key,1))<1:raise ValueError(f'training.{key} 必须为正')
    learning_rate=float(config.get('training',{}).get('learning_rate',.001))
    if not torch.isfinite(torch.tensor(learning_rate)) or learning_rate<=0:raise ValueError('学习率必须为有限正数')
    reranker=config.get('reranker',{})
    if not 0<=float(reranker.get('dropout',.1))<1 or int(reranker.get('hidden_dim',128))<1:raise ValueError('dropout/hidden_dim 配置无效')
    if any(not 0<=float(reranker.get(key,default))<=1 for key,default in (('operation_threshold',.45),('target_threshold',.5))):raise ValueError('解析门控阈值无效')
    temperature=float(reranker.get('soft_gate_temperature',.1))
    if not torch.isfinite(torch.tensor(temperature)) or temperature<=0:raise ValueError('门控温度必须为有限正数')
    alpha=float(reranker.get('alpha',.2))
    if not torch.isfinite(torch.tensor(alpha)) or alpha<0:raise ValueError('alpha 必须为有限非负数')
    if float(config.get('training',{}).get('lambda_text',1.))<=0:raise ValueError('当前消融需要正的文本监督权重')
    for key,default in (('lambda_text',1.),('lambda_attr',1.),('rank_margin',.2),('weight_decay',.0001)):
        value=float(config.get('training',{}).get(key,default))
        if not torch.isfinite(torch.tensor(value)) or value<0:raise ValueError(f'无效训练参数：{key}')
    if int(config.get('training',{}).get('num_workers',0))<0:raise ValueError('num_workers 不得为负')
    vocab=config.get('memberb',{}).get('vocabulary_path');external={}
    if vocab and Path(vocab).is_file():
        other=AttributeSchema.from_files(vocab)
        if other.attribute_ids!=schema.attribute_ids or other.head_indices!=schema.head_indices:raise ValueError('词表全局顺序/头边界与缓存不一致')
        external['vocabulary']='verified'
    else:external['vocabulary']='cache schema used; external vocabulary not required for cached training'
    for experiment,path in config.get('memberb',{}).get('checkpoint_paths',{}).items():
        if Path(path).is_file():
            expected=meta.get('memberb_checkpoint_sha256',{}).get(experiment)
            if expected and sha256_file(path)!=expected:raise ValueError(f'{experiment} 权重哈希与缓存不一致')
            external[experiment]='hash verified' if expected else 'mounted; original hash not recorded'
    gallery,masks,mapping=load_gallery(root)
    index={item:i for i,item in enumerate(mapping['item_ID'])};core=[schema.attribute_ids.index(x) for x in CORE]
    if masks[selected].tolist()!=meta['trained_class_mask']:raise ValueError('gallery B trained mask 与 metadata 不一致')
    for experiment in ('A','B'):
        values=gallery[experiment]
        if values.shape!=(len(index),schema.num_classes) or not torch.isfinite(values).all() or ((values<0)|(values>1)).any():raise ValueError(f'gallery {experiment} 分数范围/维度错误')
        if not masks[experiment][core].all():raise ValueError(f'{experiment} 未训练核心三类')
        weight=config.get('memberb',{}).get('checkpoint_paths',{}).get(experiment)
        if vocab and Path(vocab).is_file() and weight and Path(weight).is_file():
            from .memberb_adapter import MemberBAttributeAdapter
            adapter=MemberBAttributeAdapter.from_files(vocab,weight,experiment)
            if adapter.trained_class_mask.tolist()!=masks[experiment].tolist():raise ValueError(f'{experiment} 检查点 schema/mask 与 gallery 不一致')
    cached_ids=set();counts={};head=schema.dimensions.index('sleeve_length')
    maps={}
    for path in sorted(cache_directory(root,'mapping').glob('part-*.pt')):
        part=torch.load(path,map_location='cpu',weights_only=False)
        for i,qid in enumerate(part['query_ids']):
            qid=str(qid)
            if qid not in ann:raise ValueError(f'缺少 query 标注：{qid}')
            row=ann[qid]
            if row['reference_item_ID']!=str(part['reference_item_ids'][i]) or row['split']!=part['query_split'][i]:raise ValueError('查询参考图/顺序/split 不一致')
            if row['reference_item_ID'] in map(str,part['candidate_item_ids'][i]):raise ValueError('Top-K 意外包含参考图本身')
            maps[qid]=(row['reference_item_ID'],[str(x) for x in part['candidate_item_ids'][i]])
            cached_ids.add(qid)
    if cached_ids!=set(ann):raise ValueError('query 集合与缓存不完全一致')
    for split in ('train','validation'):
        dataset=CachedQueryDataset(root,split);counts[split]=len(dataset)
        if meta.get('split_query_counts',{}).get(split,len(dataset))!=len(dataset):raise ValueError('缓存查询数量与 metadata 不一致')
        pair_count=0
        for i in range(len(dataset)):
            sample=dataset[i];inputs,sup=sample['inputs'],sample['supervision'];qid=sample['query_id']
            if inputs['text_features'].shape!=(int(config.get('reranker',{}).get('text_dim',768)),):raise ValueError('文本特征维度错误')
            if any(not torch.isfinite(value).all() for value in inputs.values()):raise ValueError('缓存输入有 NaN/Inf')
            if inputs['attribute_valid_mask'].bool().tolist()!=meta['trained_class_mask']:raise ValueError('输入属性 mask 与 B 词表不一致')
            ref,candidates=maps[qid];indices=torch.tensor([index[item] for item in candidates])
            if not torch.equal(inputs['candidate_attributes'],gallery[selected][indices]) or not torch.equal(inputs['reference_attributes'],gallery[selected][index[ref]]):raise ValueError('候选/参考属性与 gallery B 索引不一致')
            target=schema.attribute_ids.index(explicit_core_modify_target(ann[qid]))
            if not sup['operation_mask'][head] or int(sup['operation_targets'][head])!=0:raise ValueError('Modify 操作监督错误')
            if any(bool(sup['operation_mask'][j]) for j in range(schema.num_heads) if j!=head):raise ValueError('单目标查询出现其他操作监督')
            if any(bool(sup['value_mask'][j]) for j in range(schema.num_classes) if j not in core):raise ValueError('核心袖长查询出现非核心文本选择监督')
            if version==2:
                if sup['value_mask'][core].tolist()!=[True]*3 or sup['value_targets'][core].tolist()!=[float(j==target) for j in core]:raise ValueError('v2 三类文本监督 mask/目标不完整')
            known=sup['candidate_supervision_mask'].bool() & inputs['candidate_valid_mask'].bool()
            if not torch.isin(sup['candidate_satisfied'][known],torch.tensor([0.,1.])).all():raise ValueError('已知候选标签不是 0/1')
            if (not sup['attribute_satisfaction_mask'][known,head].all() or
                not torch.equal(sup['attribute_satisfaction_targets'][known,head],sup['candidate_satisfied'][known])):
                raise ValueError('单目标候选满足标签与属性监督不一致')
            pairs=known[:,None] & known[None,:] & (sup['candidate_satisfied'][:,None]==1) & (sup['candidate_satisfied'][None,:]==0)
            if (sup['candidate_pair_mask'].bool() & ~pairs).any():raise ValueError('pair mask 正负方向/未知位置错误')
            pair_count+=int(sup['candidate_pair_mask'].sum())
        if config.get('training',{}).get('require_ranking_supervision',True) and not pair_count:raise ValueError(f'{split} 没有可比候选对，不能开展正式消融')
    if full:
        if not contrast or not Path(contrast).is_file():raise FileNotFoundError('完整 validation 诊断需要 prepared/conditional_contrast_supervision.json，不能跳过分类器评价冒充完整诊断')
        from .data_interface import load_conditional_contrast_states
        states,_=load_conditional_contrast_states(contrast,schema,mapping['item_ID'],mapping['split_by_item_id'],
            feature_rows=dict(zip(mapping['item_ID'],map(int,mapping['feature_row']))))
        if not any(mapping['split_by_item_id'][item]=='validation' for item in states):raise ValueError('条件标签没有独立 validation 记录')
    files=cache_file_map(root)
    return {'cache':str(root.resolve()),'cache_version':version,'text_supervision_version':meta.get('text_supervision_version','v1 positive-only'),
            'queries':str(Path(queries).resolve()),'queries_sha256':digest,'counts':counts,'test_metrics_accessed':False,
            'classifier_order_masks_indices':'verified A/B; selected B','external_resources':external,
            'integrity':'verified imported/shared hashes; otherwise snapshot of current files, not proof of historical origin',
            'cache_files_sha256':{key:sha256_file(path) for key,path in files.items()},
            'cache_physical_file_bytes':sum(path.stat().st_size for path in files.values())}


def _fingerprint(cache, queries, contrast, config, checkpoint=None):
    files=cache_file_map(cache)
    return {'cache':str(Path(cache).resolve()),'files':{key:sha256_file(p) for key,p in files.items()},
            'queries_sha256':sha256_file(queries),'contrast_sha256':sha256_file(contrast) if contrast else None,
            'config':config,'checkpoint_sha256':sha256_file(checkpoint) if checkpoint else None,
            'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).parents[2],text=True,encoding='utf-8').strip()}


def completed_stage(directory, request, operation):
    """阶段结果按输入指纹复用；后续阶段失败不会重跑已完成的上游阶段。"""
    directory=Path(directory);marker=directory/'completed.json';request_file=directory/'request.json'
    if request_file.exists() and read_json(request_file)!=request:
        raise ValueError(f'阶段输入/配置变化：{directory}；请使用新的 RUN_DIR，不覆盖已有实验')
    if marker.exists():
        done=read_json(marker)
        for relative,digest in done['artifacts'].items():
            if not (directory/relative).is_file() or sha256_file(directory/relative)!=digest:raise ValueError(f'已完成阶段输出完整性失败：{relative}')
        return done['result']
    directory.mkdir(parents=True,exist_ok=True);write_json(request_file,request)
    result=operation(directory)
    artifacts={p.relative_to(directory).as_posix():sha256_file(p) for p in directory.rglob('*') if p.is_file() and p.name not in {'completed.json'} }
    write_json(marker,{'request':request,'result':result,'artifacts':artifacts})
    return result


def run_preflight(cache, queries, config, run_dir, *, contrast=None):
    request=_fingerprint(cache,queries,contrast,config)
    return completed_stage(Path(run_dir)/'preflight',request,lambda _:cache_preflight(cache,queries,config,contrast=contrast,full=True))


def run_diagnosis(cache, queries, config, run_dir, *, contrast=None, checkpoint=None, phase='validation'):
    if phase not in {'smoke','validation'}:raise ValueError('只支持 smoke/validation，不评价 test')
    cache_preflight(cache,queries,config,contrast=contrast,full=phase=='validation')
    request=_fingerprint(cache,queries,contrast,config,checkpoint);request['phase']=phase
    def operation(directory):
        output=directory/'diagnosis'
        if (output/'diagnosis.json').is_file():return read_json(output/'diagnosis.json')
        result=diagnose_cache(cache,queries,output,checkpoint=checkpoint,
            model_config={k:v for k,v in config['reranker'].items() if k in MODEL_KEYS},
            contrast_path=contrast,device=config['training']['device'],max_queries=6 if phase=='smoke' else None)
        if phase=='validation' and (result['classifier_status']=='conditional labels not provided' or not result.get('classifiers')):
            raise RuntimeError('完整诊断没有产生 A/B 条件分类器结果')
        return result
    return completed_stage(Path(run_dir)/phase,request,operation)


def run_ablations(cache, queries, config, run_dir, *, contrast, variants=('V1','V2','V3'), old_cache=None, selection_metric='val_loss'):
    # 单独运行该阶段时读取同 RUN_DIR 下已完成的完整 validation，不重新做 Smoke 或诊断。
    if not (Path(run_dir)/'validation/completed.json').is_file():raise RuntimeError('正式消融前请先完成完整 validation 阶段；Smoke 不替代完整诊断')
    current=_fingerprint(cache,queries,contrast,config)
    validation=read_json(Path(run_dir)/'validation/request.json')
    completed_stage(Path(run_dir)/'validation',validation,lambda _:None)
    if any(validation.get(key)!=value for key,value in current.items() if key!='checkpoint_sha256'):
        raise ValueError('完整 validation 对应另一套数据/配置，请使用同一 RUN_DIR 和输入')
    cache_preflight(cache,queries,config,contrast=contrast,full=True)
    if old_cache and (not (Path(old_cache)/'metadata.json').is_file() or read_json(Path(old_cache)/'metadata.json').get('cache_format_version',1)!=1):
        old_cache=None  # 历史路径失效只保留 V0 记录，不用 v2 冒充旧缓存。
    configs=make_experiment_configs(config,old_cache,cache,Path(run_dir)/'ablations',selection_metric=selection_metric)
    write_json(Path(run_dir)/'ablation_configs.json',configs)
    historical=Path(__file__).parent/'results/first_real_run_v0/metrics.json'
    write_json(Path(run_dir)/'historical_V0.json',{'status':'historical real result; not rerun or selected in this run',
        'source':str(historical),'source_sha256':sha256_file(historical),'record':read_json(historical)})
    results={}
    for name in variants:
        if name not in ('V1','V2','V3'):raise ValueError('V0 仅历史记录；正式入口只运行 V1/V2/V3')
        cfg=configs[name];cfg['data']['query_annotations']=str(queries)
        cfg['data']['conditional_contrast_supervision']=str(contrast)
        request={**current,'variant_config':cfg}
        stage=Path(run_dir)/('train_'+name)
        cfg['training_output_dir']=str(stage/'weights')
        # request 使用最终路径，避免保存前后隐式修改输入。
        request['variant_config']=copy.deepcopy(cfg)
        def train(directory,cfg=cfg):
            last=Path(cfg['training_output_dir'])/'last.pt'
            return train_from_config(cfg,resume_from=last if last.is_file() else None)
        result=completed_stage(stage,request,train)
        results[name]={'training':result}
        # 后处理单独完成标记；即使失败，重跑也会复用训练完成阶段。
        results[name]['validation']=run_diagnosis(cache,queries,cfg,Path(run_dir)/('evaluate_'+name),
                         contrast=contrast,checkpoint=result['best_checkpoint'],phase='validation')
    return results


def restore_archives(entries):
    from .resources import import_resources,verify_resources
    import zipfile
    results=[]
    for archive,destination in entries:
        if Path(destination).exists():
            with zipfile.ZipFile(archive) as bundle:expected=json.loads(bundle.read('resource_manifest.json'))
            if verify_resources(destination)!=expected:raise ValueError('已有恢复目录不是同一归档；不覆盖')
            results.append({'path':str(destination),'status':'verified existing import'})
        else:results.append(import_resources(archive,destination))
    return results


def extract_bundle(archive, destination):
    """原始交接 ZIP 显式解压；仅重用同一 ZIP 的已完成解压，不猜测多份归档。"""
    import zipfile,stat
    from .resources import ensure_disk_space,cleanup_owned_temporary
    destination=Path(destination);receipt=destination/'bundle_import.json';digest=sha256_file(archive)
    if destination.exists():
        if receipt.is_file() and read_json(receipt)['archive_sha256']==digest:return Path(read_json(receipt)['bundle_root'])
        raise FileExistsError('已有原始解压目录，来源未确认；请换新目标或显式指定已有 bundle')
    temporary=destination.with_name(destination.name+'.extracting')
    if temporary.exists():raise FileExistsError(temporary)
    try:
        with zipfile.ZipFile(archive) as bundle:
            ensure_disk_space(destination.parent,sum(info.file_size for info in bundle.infolist()),operation='原始资源解压')
            for info in bundle.infolist():
                target=(temporary/info.filename).resolve()
                if temporary.resolve() not in target.parents or stat.S_ISLNK(info.external_attr>>16):raise ValueError('ZIP 包含不安全路径')
            bundle.extractall(temporary)
        roots=[p.parent for p in temporary.rglob('original_split.csv') if (p.parent/'resources/step1/valid_features.npy').is_file()]
        if len(roots)!=1:raise ValueError('ZIP 中没有唯一完整资源包')
        relative=roots[0].relative_to(temporary)
        write_json(temporary/'bundle_import.json',{'archive_sha256':digest,'bundle_root':str(destination/relative)})
        temporary.replace(destination)
    except BaseException:
        cleanup_owned_temporary(temporary,temporary);raise
    return destination/relative


def prepare_build_inputs(resources, config, work, repo):
    """只做原始资源转换和固定查询复制；没有模型推理或图片下载。"""
    from .prepare_data import prepare_from_config
    work,repo=Path(work),Path(repo)
    bundle=Path(resources['bundle']);heads=Path(resources['heads'])
    source_config=read_json(repo/'experiments/learned_attribute_reranker/prepare_config.example.json')
    relative={'features':'resources/step1/valid_features.npy','original_split':'original_split.csv','safe_split_indices':'resources/step3a/safe_split_indices.npz',
        'attribute_labels':'attribute_labels.npz','training_arrays':'resources/step6_clip_pseudo_multihead_training/training_arrays.npz',
        'training_script':'resources/step6_clip_pseudo_multihead_training/train_12_heads.py','derived_contrast_supervision':'resources/step6_clip_pseudo_multihead_training/derived_contrast_supervision.parquet'}
    source_config['data'].update(resource_bundle={key:str(bundle/value) for key,value in relative.items()},
           vocabulary_path=str(heads/'vocabulary/image_attribute_vocabulary.json'),prepared_output_dir=str(work/'prepared'))
    request={'config':source_config,'sources':{key:sha256_file(bundle/value) for key,value in relative.items()},
             'vocabulary_sha256':sha256_file(source_config['data']['vocabulary_path']),
             'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()}
    def prepare(_):
        if (work/'prepared/row_manifest.csv').exists():raise FileExistsError('prepared 已存在但无当前阶段记录；请在 SELECTIONS 指定已有 prepared，或使用新 WORK')
        path=work/'prepare_build.json';write_json(path,source_config)
        return {k:str(v) for k,v in prepare_from_config(path).items()}
    result=completed_stage(work/'build_stages/prepare',request,prepare)
    config['data'].update(features=result['features'],row_manifest=result['row_manifest'],labels=result['labels'],original_split=result['split'],
                          conditional_contrast_supervision=str(work/'prepared/conditional_contrast_supervision.json'))
    return config


def copy_fixed_queries(config, work, repo):
    import shutil
    work,repo=Path(work),Path(repo);work.mkdir(parents=True,exist_ok=True)
    fixed=repo/'experiments/learned_attribute_reranker/results/conditional_sleeve_modify_20261211'
    for name,key in (('queries.csv','query_annotations'),('query_statistics.json','query_statistics_output'),('reference_images.csv','reference_manifest_output')):
        source,target=fixed/name,Path(config['data'][key])
        if target.exists():
            same=(read_csv_rows(source)==read_csv_rows(target)) if target.suffix=='.csv' else read_json(source)==read_json(target)
            if not same:raise ValueError(f'已有固定查询资源不同，不覆盖：{target}')
        else:target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    return config


def build_request(config):
    from .kaggle_cache import _image_path
    data=config['data'];memberb=config.get('memberb',{})
    paths=[data.get(key) for key in ('features','labels','row_manifest','original_split','query_annotations','conditional_contrast_supervision','reference_token_features')]
    paths += [config.get('context_i2w',{}).get('checkpoint_path'),memberb.get('vocabulary_path'),memberb.get('inference_file'),*memberb.get('checkpoint_paths',{}).values()]
    if memberb.get('inference_file'):paths.append(str(Path(memberb['inference_file']).with_name('model_12_heads.py')))
    manifest=Path(config['data'].get('image_root',''))/'restored_reference_images.csv'
    if manifest.is_file():paths.append(str(manifest))
    sources={str(Path(p).resolve()):sha256_file(p) for p in paths if p and Path(p).is_file()}
    if not data.get('reference_token_features'):
        rows={row['item_ID']:row for row in read_csv_rows(data['row_manifest'])}
        recorded={row['item_ID']:row['sha256'] for row in read_csv_rows(manifest)} if manifest.is_file() else {}
        for item in sorted({row['reference_item_ID'] for row in read_csv_rows(data['query_annotations'])}):
            path=_image_path(rows[item],config);digest=sha256_file(path)
            if item in recorded and digest!=recorded[item]:raise ValueError(f'参考图 SHA 与恢复清单不一致：{item}')
            sources[path]=digest
    return {'config':config,'sources':sources,'code_commit':subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=Path(__file__).parents[2],text=True).strip()}


def _verified_export(source, archive, kind, expected):
    import zipfile
    from .resources import export_resources
    if archive.exists():
        checksum=archive.with_suffix('.zip.sha256')
        if not checksum.is_file() or checksum.read_text().strip()!=sha256_file(archive):raise ValueError('未完成阶段中已生成归档的 SHA 不匹配')
        with zipfile.ZipFile(archive) as bundle:manifest=json.loads(bundle.read('resource_manifest.json'))
        if {r['path']:r['sha256'] for r in manifest['files']}!=expected:raise ValueError('已有归档不是当前实验/缓存，不覆盖')
    else:export_resources(source,archive,kind=kind)
    return {'path':str(archive),'sha256':sha256_file(archive)}


def export_cache_archive(cache, destination):
    """Stage3 独立导出缓存；已完成时校验归档后复用，不重写或复制源。"""
    cache,destination=Path(cache).resolve(),Path(destination).resolve()
    if cache==destination or cache in destination.parents:raise ValueError('导出目标不能放在缓存内')
    request={key:sha256_file(path) for key,path in cache_file_map(cache).items()}
    return completed_stage(destination,request,lambda directory:_verified_export(cache,directory/'cache.zip','cache',request))


def export_outputs(cache, run_dir, destination, *, include_cache=False):
    """结果与缓存分别打包；缓存共享组直接流式展开，完成的归档只校验后复用。"""
    run_dir,destination=Path(run_dir).resolve(),Path(destination).resolve()
    if run_dir==destination or run_dir in destination.parents:raise ValueError('导出目标不能放在实验目录内')
    run_files={p.relative_to(run_dir).as_posix():p for p in run_dir.rglob('*') if p.is_file()}
    cache_files=cache_file_map(cache) if include_cache else {}
    request={'run_files':{k:sha256_file(p) for k,p in run_files.items()},'cache_files':{k:sha256_file(p) for k,p in cache_files.items()}}
    def export(directory):
        archives={}
        for name,source,kind,expected in [('results',run_dir,'experiment',request['run_files'])]+(
                  [('cache',Path(cache),'cache',request['cache_files'])] if include_cache else []):
            archive=directory/(name+'.zip')
            archives[name]=_verified_export(source,archive,kind,expected)
        return archives
    return completed_stage(destination,request,export)
