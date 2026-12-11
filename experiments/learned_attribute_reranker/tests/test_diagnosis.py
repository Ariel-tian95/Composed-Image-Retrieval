"""合成小样本模块集成回归；不代表 Kaggle GPU 或真实检索验收。"""
from __future__ import annotations
import csv
import inspect
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import nbformat
import numpy as np
import torch
from PIL import Image
from experiments.learned_attribute_reranker.tests import test_reranker as fixtures
from experiments.learned_attribute_reranker.data_interface import (
    CONDITIONAL_SLEEVE_ATTRIBUTE_IDS as CORE, CONDITIONAL_SLEEVE_SCOPE,
    TEXT_SUPERVISION_VERSION, build_constraint_supervision, load_imaterialist_bundle,
    read_csv_rows, sha256_file)
from experiments.learned_attribute_reranker.diagnosis import (
    ALPHAS, auc_binary, classifier_diagnostics, diagnose_cache, gradient_gate_diagnostics,
    parser_diagnostics, ranking_report, rule_scores)
from experiments.learned_attribute_reranker.experiments import make_experiment_configs
from experiments.learned_attribute_reranker.losses import compute_reranker_losses, pairwise_ranking_loss
from experiments.learned_attribute_reranker.migrate_supervision import migrate_text_supervision
from experiments.learned_attribute_reranker.model import AttributeTransitionReranker
from experiments.learned_attribute_reranker.prepare_data import convert_feature_shards, convert_original_split
from experiments.learned_attribute_reranker.resources import (export_resources, import_resources,
                                                             relocate_config, verify_resources)
from experiments.learned_attribute_reranker.restore_reference_images import restore_reference_images
from experiments.learned_attribute_reranker.training import (CachedQueryDataset, collate_cached_queries,
                                                            train_from_cache)
SCHEMA=fixtures.SCHEMA


def sleeve_cache(root):
    fixtures.make_synthetic_cache(root)
    metadata=json.loads((root/'metadata.json').read_text(encoding='utf-8'))
    metadata['supervision_label_source_types']=['deterministic_derived']
    (root/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
    core=[SCHEMA.attribute_ids.index(name) for name in CORE]
    mapping=json.loads((root/'row_mapping.json').read_text(encoding='utf-8'))
    rows, records=[],[]
    gallery=torch.zeros(len(mapping['item_ID']), SCHEMA.num_classes)
    head=SCHEMA.dimensions.index('sleeve_length')
    for shard,split in enumerate(('train','validation','test')):
        path=root/'model_inputs'/f'part-{shard:05d}.pt'
        # fixture 的分片命名遵循 ResumableCache。
        paths=sorted((root/'model_inputs').glob('part-*.pt'));path=paths[shard]
        inputs=torch.load(path,weights_only=False)
        maps=torch.load(root/'mapping'/path.name,weights_only=False)
        ref=shard*3
        for index,state in ((ref,0),(ref+1,1),(ref+2,2)):
            gallery[index,core]=torch.tensor([.05,.05,.05]);gallery[index,core[state]]=.9
            records.append({'feature_row':int(mapping['feature_row'][index]), 'item_ID':mapping['item_ID'][index],
                            'source_positive':CORE[state], 'reliable_contrast_classes':[x for x in CORE if x!=CORE[state]],
                            'scope':CONDITIONAL_SLEEVE_SCOPE,'safe_split':split})
        inputs['reference_attributes']=gallery[ref:ref+1].clone()
        inputs['candidate_attributes']=gallery[ref+1:ref+3][None].clone()
        torch.save(inputs,path)
        supervision=torch.load(root/'supervision'/path.name,weights_only=False)
        supervision['operation_targets'].fill_(-1);supervision['operation_mask'].zero_()
        supervision['operation_targets'][0,head]=0;supervision['operation_mask'][0,head]=True
        supervision['value_mask'].zero_();supervision['value_targets'].zero_()
        supervision['value_targets'][0,core[1]]=1;supervision['value_mask'][0,core[1]]=True
        supervision['attribute_satisfaction_mask'].zero_();supervision['attribute_satisfaction_mask'][0,:,head]=True
        supervision['attribute_satisfaction_targets'][0,:,head]=torch.tensor([1.,0.])
        torch.save(supervision,root/'supervision'/path.name)
        rows.append({'query_id':maps['query_ids'][0],'reference_item_ID':maps['reference_item_ids'][0],
                     'dimension':'sleeve_length','operation':'modify','target_attribute_ids':json.dumps([CORE[1]]),
                     'keep_attribute_ids':'[]','split':split})
    (root/'gallery').mkdir()
    torch.save({'cache_row':torch.arange(len(mapping['item_ID'])), 'item_ID':mapping['item_ID'],
                'attribute_scores':{'A':gallery*.95,'B':gallery},
                'trained_class_mask':{'A':torch.ones(SCHEMA.num_classes,dtype=torch.bool),'B':torch.ones(SCHEMA.num_classes,dtype=torch.bool)}},root/'gallery'/'part-00000.pt')
    queries=root.parent/'queries.csv'
    with queries.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    contrast=root.parent/'contrast.json'
    contrast.write_text(json.dumps({'format':'conditional_attribute_contrast_v1','record_count':len(records),'records':records}),encoding='utf-8')
    return queries,contrast


class DiagnosisIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(120)

    def test_text_three_masks_all_high_logits_have_large_loss_and_images_stay_unknown(self):
        core=[SCHEMA.attribute_ids.index(name) for name in CORE]
        for chosen in CORE:
            row={'query_id':'q','dimension':'sleeve_length','operation':'modify','target_attribute_ids':json.dumps([chosen]),'reference_item_ID':'r'}
            labels={item:torch.zeros(SCHEMA.num_classes) for item in ('r','c')}
            known={item:torch.zeros(SCHEMA.num_classes,dtype=torch.bool) for item in labels}
            before={item:value.clone() for item,value in known.items()}
            supervision=build_constraint_supervision([row],['q'],[['c']],labels,known,SCHEMA)
            self.assertEqual(supervision['value_mask'][0,core].tolist(),[True]*3)
            self.assertEqual(supervision['value_targets'][0,core].tolist(),[float(name==chosen) for name in CORE])
            self.assertEqual(int(supervision['value_mask'].sum()),3)
            self.assertFalse(supervision['candidate_supervision_mask'].any())
            for item in known:self.assertTrue(torch.equal(before[item],known[item]))
            model=AttributeTransitionReranker(SCHEMA,dropout=0)
            outputs=model(**fixtures.make_batch(1,1))
            outputs['value_logits']=torch.full((1,SCHEMA.num_classes),15.)
            losses=compute_reranker_losses(outputs,supervision,SCHEMA)
            self.assertGreater(float(losses['value_loss']),9.)
            legacy={k:v.clone() for k,v in supervision.items()}
            legacy['value_mask'].zero_();legacy['value_mask'][0,SCHEMA.attribute_ids.index(chosen)]=True
            self.assertLess(float(compute_reranker_losses(outputs,legacy,SCHEMA)['value_loss']),1e-5)

    def test_core_rule_does_not_expand_other_attributes_or_ambiguous_text(self):
        noncore=next(item for item,dimension in zip(SCHEMA.attribute_ids,SCHEMA.attribute_dimensions) if dimension=='sleeve_length' and item not in CORE)
        examples=[('sleeve_length','add',[CORE[0]]),('sleeve_length','modify',[CORE[0],CORE[1]]),
                  ('sleeve_length','modify',[noncore]),('color','modify',['color::Red'])]
        for dimension,operation,targets in examples:
            if not set(targets).issubset(SCHEMA.attribute_ids):continue
            sup=build_constraint_supervision([{'query_id':'q','dimension':dimension,'operation':operation,'target_attribute_ids':json.dumps(targets)}],['q'],[['c']],{}, {},SCHEMA)
            self.assertEqual(int(sup['value_mask'].sum()),len(targets))
        sup=build_constraint_supervision([{'query_id':'q','dimension':'sleeve_length','operation':'unspecified','target_attribute_ids':'[]','caption1':'make it different'}],['q'],[['c']],{},{},SCHEMA)
        self.assertFalse(sup['value_mask'].any())

    def test_prepare_output_loads_directly_without_gallery_image_paths_and_template_resolves(self):
        from experiments.learned_attribute_reranker.kaggle_cache import _image_path
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/'source.csv';source.write_text('idx,item_ID,feature_row\n9,10,0\n10,11,1\n11,12,2\n',encoding='utf-8')
            features=root/'source.npy';np.save(features,np.eye(3,768,dtype=np.float32))
            feature_out,manifest=convert_feature_shards([{'shard_id':'00000','features':str(features),'row_manifest':str(source)}],root/'prepared.npy',root/'prepared.csv',expected_effective_rows=3,expected_valid_shards=1)
            split=root/'split.json';split.write_text(json.dumps({'train':['10'],'validation':['11'],'test':['12']}),encoding='utf-8')
            canonical=convert_original_split(split,manifest,root/'canonical.json')
            cfg={'data':{'features':str(feature_out),'row_manifest':str(manifest),'original_split':str(canonical),'expected_effective_rows':3,
                         'image_root':str(root/'images'),'image_filename_template':'{item_ID}.jpg'}}
            # 模拟真实 handoff 输出没有 image_path 列，加载器不要求候选原图。
            lines=read_csv_rows(manifest)
            for row in lines:row.pop('image_path',None)
            with Path(manifest).open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(lines[0]));writer.writeheader();writer.writerows(lines)
            bundle=load_imaterialist_bundle(cfg,SCHEMA,include_labels=False)
            self.assertEqual(bundle.item_ids,('10','11','12'))
            with self.assertRaises(FileNotFoundError):_image_path(bundle.row_manifest[0],cfg)
            (root/'images').mkdir();Image.new('RGB',(2,2)).save(root/'images'/'10.jpg')
            self.assertEqual(Path(_image_path(bundle.row_manifest[0],cfg)).name,'10.jpg')
            self.assertFalse((root/'images'/'11.jpg').exists())

    def test_partial_viewer_saves_before_stream_and_resumes_original_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=root/'refs.csv';manifest.write_text('item_ID\n1\n2\n',encoding='utf-8')
            content=io.BytesIO();Image.new('RGB',(3,3),'red').save(content,format='PNG');raw=content.getvalue()
            class Response:
                def __init__(self,payload=None):self.payload=payload;self.content=raw
                def raise_for_status(self):pass
                def json(self):return self.payload
            class Session:
                def get(self,url,**kwargs):
                    return Response({'partial':True,'rows':[{'row_idx':12,'row':{'item_ID':1,'image':{'src':'https://huggingface.co/one'}}}]}) if url.endswith('/filter') else Response()
            def stream():
                self.assertEqual((root/'images'/'1.jpg').read_bytes(),raw)
                yield {'item_ID':999,'image':{'bytes':b'unused'}}
                yield {'item_ID':2,'image':{'bytes':raw}}
                raise AssertionError('应在所需 ID 全部恢复后停止')
            summary=restore_reference_images(manifest,root/'images',session=Session(),streaming_fallback=True,stream_factory=stream)
            self.assertEqual(summary['recovered_count'],2);self.assertEqual(summary['scanned_rows'],2)
            self.assertEqual((root/'images'/'2.jpg').read_bytes(),raw)
            self.assertEqual({r['source'] for r in read_csv_rows(summary['manifest'])},{'dataset_viewer','hf_original_stream'})
            with patch('requests.Session',side_effect=AssertionError('不应访问网络')):
                reused=restore_reference_images(manifest,root/'images',session=Session())
            self.assertEqual(reused['reused_count'],2)

    def test_migration_preserves_all_inference_bytes_and_candidate_labels_then_full_diagnosis(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old=root/'old';queries,contrast=sleeve_cache(old)
            before={p.relative_to(old):sha256_file(p) for p in old.rglob('*.pt')}
            new=migrate_text_supervision(old,root/'new',queries)
            meta=json.loads((new/'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['text_supervision_version'],TEXT_SUPERVISION_VERSION)
            self.assertEqual(meta['migration']['new_mask_positions'],6)
            for rel,digest in before.items():
                self.assertEqual(sha256_file(old/rel),digest)
                if rel.parts[0]!='supervision':self.assertEqual(sha256_file(new/rel),digest)
                else:
                    a,b=torch.load(old/rel,weights_only=False),torch.load(new/rel,weights_only=False)
                    for key in a:
                        if key not in ('value_targets','value_mask'):self.assertTrue(torch.equal(a[key],b[key]))
            result=diagnose_cache(new,queries,root/'diag',contrast_path=contrast)
            self.assertNotIn('parser',result)
            self.assertEqual(result['classifiers']['B']['full_split_conditional']['accuracy'],1.)
            baseline=result['methods']['Baseline'][0]
            for method,records in result['methods'].items():
                if method!='Baseline':self.assertEqual(records[0]['micro_pairwise_accuracy'],baseline['micro_pairwise_accuracy'])
            with self.assertRaisesRegex(ValueError,'默认关闭'):
                diagnose_cache(new,queries,root/'test',split='test')
            # 完整解析器/梯度/门控路径，不把随机合成预测当真实 Kaggle 结果。
            model=AttributeTransitionReranker(SCHEMA,dropout=0)
            checkpoint=root/'synthetic.pt';torch.save({'model_state_dict':model.state_dict()},checkpoint)
            learned=diagnose_cache(new,queries,root/'learned',checkpoint=checkpoint,model_config={'dropout':0},contrast_path=contrast)
            self.assertIn('weighted_gradient_cosines',learned['gradient_gate_diagnostics'])
            self.assertIn('Parsed-Text Fixed Rule-B (V3)',learned['methods'])

    def test_cache_export_restore_relocation_integrity_and_invalid_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old=root/'old';sleeve_cache(old)
            archive=root/'cache.zip';manifest=export_resources(old,archive,kind='cache')
            import_resources(archive,root/'restored')
            self.assertEqual(verify_resources(root/'restored')['files'],manifest['files'])
            reexport=root/'cache_reexport.zip'
            self.assertEqual(export_resources(root/'restored',reexport,kind='cache')['files'],manifest['files'])
            migrated=migrate_text_supervision(root/'restored',root/'restored_v2',root/'queries.csv')
            self.assertFalse((migrated/'resource_manifest.json').exists())
            export_resources(migrated,root/'cache_v2.zip',kind='cache')
            cfg={'data':{'features':'/kaggle/working/old/features.npy','item_ID':'12'},'other':'/kaggle/working/older/file'}
            relocated=relocate_config(cfg,{'/kaggle/working/old':'/kaggle/input/restored'})
            self.assertEqual(relocated['data']['features'],'/kaggle/input/restored/features.npy')
            self.assertEqual(relocated['other'],cfg['other']);self.assertEqual(relocated['data']['item_ID'],'12')
            (root/'restored'/'metadata.json').write_text('{}',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'完整性'):verify_resources(root/'restored')
            bad=root/'bad.zip'
            with zipfile.ZipFile(bad,'w') as stream:
                stream.writestr('resource_manifest.json',json.dumps({'format':'reranker_resources_v1','kind':'images','files':[{'path':'../escape','size':1,'sha256':'x'}]}))
                stream.writestr('../escape','x')
            with self.assertRaisesRegex(ValueError,'非法'):import_resources(bad,root/'bad')
            self.assertFalse((root/'escape').exists())

    def test_oracle_alpha_zero_and_label_free_api_and_pair_direction(self):
        self.assertNotIn('labels',inspect.signature(rule_scores).parameters)
        inputs=fixtures.make_batch(2,3);targets=[SCHEMA.attribute_ids.index(CORE[1])]*2
        for aware in (False,True):
            scores=rule_scores(inputs['original_scores'],inputs['reference_attributes'],inputs['candidate_attributes'],targets,0,reference_aware=aware)
            self.assertTrue(torch.equal(scores,inputs['original_scores']))
            self.assertTrue(torch.equal(scores.argsort(descending=True,stable=True),inputs['original_scores'].argsort(descending=True,stable=True)))
        labels=torch.tensor([[1.,0.]])
        better,_=pairwise_ranking_loss(torch.tensor([[1.,0.]]),labels,torch.ones_like(labels,dtype=torch.bool))
        worse,_=pairwise_ranking_loss(torch.tensor([[0.,1.]]),labels,torch.ones_like(labels,dtype=torch.bool))
        self.assertLess(float(better),float(worse))
        # 同一分数用于评价时标签可改变指标，却不改变推理函数输出。
        score1=rule_scores(inputs['original_scores'],inputs['reference_attributes'],inputs['candidate_attributes'],targets,.1)
        score2=rule_scores(inputs['original_scores'],inputs['reference_attributes'],inputs['candidate_attributes'],targets,.1)
        self.assertTrue(torch.equal(score1,score2))

    def test_parser_metrics_and_classifier_auc_ties(self):
        values=torch.zeros(3,SCHEMA.num_classes);core=[SCHEMA.attribute_ids.index(x) for x in CORE]
        values[:,core]=.999
        ops=torch.zeros(3,SCHEMA.num_heads,5);ops[:,:,0]=1
        result=parser_diagnostics(values,ops,[0,1,2],SCHEMA)
        self.assertEqual(result['multi_target_activation_rate'],1.)
        self.assertEqual(result['non_target_false_pass_rate'],1.)
        self.assertEqual(auc_binary([1,0,1,0],[.5]*4),.5)
        self.assertIsNone(auc_binary([1,1],[0,1]))
        perfect=classifier_diagnostics(torch.eye(3),[0,1,2])
        self.assertEqual(perfect['macro_f1'],1.)

    def test_minimal_training_never_opens_test_metrics_and_checkpoint_modes_and_v3(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old=root/'old';queries,contrast=sleeve_cache(old)
            new=migrate_text_supervision(old,root/'new',queries)
            original_init=CachedQueryDataset.__init__
            seen=[]
            def guarded_init(instance,cache_root,split):
                seen.append(split)
                if split=='test':raise AssertionError('默认训练访问了 test')
                original_init(instance,cache_root,split)
            with patch.object(CachedQueryDataset,'__init__',guarded_init):
                for metric in ('val_loss','pairwise_accuracy','macro_pairwise_accuracy'):
                    model=AttributeTransitionReranker(SCHEMA,hidden_dim=8,dropout=0)
                    result=train_from_cache(model,new,{'epochs':1,'batch_size':1,'patience':1,'selection_metric':metric},root/metric)
                    self.assertIsNone(result['test_metrics_after_selection'])
                    payload=torch.load(root/metric/'best.pt',weights_only=False)
                    self.assertEqual(payload['best_selection_score'],payload['validation_metrics'][metric])
                    self.assertTrue((root/metric/'last.pt').exists())
                    self.assertIn('sleeve_length::Short Sleeves',payload['validation_metrics']['by_target'])
                model=AttributeTransitionReranker(SCHEMA,hidden_dim=8,dropout=0)
                scales=model.operation_scales.detach().clone();bias=model.operation_biases.detach().clone()
                train_from_cache(model,new,{'epochs':1,'text_only':True,'lambda_attr':0,'selection_metric':'val_text_loss'},root/'V3')
                self.assertTrue(torch.equal(scales,model.operation_scales))
                self.assertTrue(torch.equal(bias,model.operation_biases))
            self.assertNotIn('test',seen)
            base={'training':{'seed':42,'alpha':.2,'lambda_attr':1.},'reranker':{}}
            configs=make_experiment_configs(base,old,new,root/'configs')
            self.assertEqual(configs['V1']['training']['lambda_attr'],1.)
            self.assertEqual(configs['V2']['training']['lambda_attr'],0.)
            self.assertTrue(configs['V3']['training']['text_only'])
            for cfg in configs.values():self.assertFalse(cfg['training']['evaluate_test'])

    def test_macro_pairwise_weights_queries_not_pairs(self):
        original=torch.tensor([[.2,.1,.0],[.2,.1,.0]])
        sup={'candidate_satisfied':torch.tensor([[1.,0.,0.],[0.,0.,1.]]),'candidate_supervision_mask':torch.tensor([[1,1,1],[0,1,1]],dtype=torch.bool)}
        report=ranking_report(original,original,sup,torch.ones(2,3,dtype=torch.bool))
        self.assertAlmostEqual(report['micro_pairwise_accuracy'],2/3)
        self.assertEqual(report['macro_pairwise_accuracy'],.5)

    def test_checkpoint_selection_distinguishes_falling_loss_from_falling_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=root/'cache';sleeve_cache(cache)
            validation=[{'val_loss':loss,'pairwise_accuracy':acc} for loss,acc in ((3.,.7),(2.,.6),(1.,.5))]
            for metric,expected in (('val_loss',2),('pairwise_accuracy',0)):
                model=AttributeTransitionReranker(SCHEMA,hidden_dim=8,dropout=0)
                with patch('experiments.learned_attribute_reranker.training.evaluate_cache',side_effect=validation):
                    result=train_from_cache(model,cache,{'epochs':3,'patience':4,'selection_metric':metric},root/metric)
                self.assertEqual(result['best_epoch'],expected)

    def test_cache_unknown_version_and_migration_failure_do_not_become_valid_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=root/'cache';queries,_=sleeve_cache(cache)
            rows=read_csv_rows(queries);rows[0]['reference_item_ID']='wrong-reference'
            bad=root/'bad_queries.csv'
            with bad.open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            with self.assertRaisesRegex(ValueError,'不匹配'):
                migrate_text_supervision(cache,root/'failed_migration',bad)
            self.assertFalse((root/'failed_migration').exists())
            metadata=json.loads((cache/'metadata.json').read_text(encoding='utf-8'))
            metadata['cache_format_version']=999
            (cache/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'版本'):
                CachedQueryDataset(cache,'train')

    def test_notebook_schema_code_prefixes_and_default_off(self):
        root=Path(__file__).parents[1]
        for filename in ('kaggle_stage3.ipynb','kaggle_reranker_diagnosis.ipynb'):
            nb=nbformat.read(root/filename,as_version=4);nbformat.validate(nb)
            code=[cell.source for cell in nb.cells if cell.cell_type=='code']
            for i,source in enumerate(code,1):
                self.assertTrue(source.startswith(f'# Cell {i}：'))
                compile(source,filename,'exec')
            joined='\n'.join(code)
            self.assertIn('EXPECTED_COMMIT',joined)
            self.assertNotIn('**CONFIG[\'context_i2w\']',joined)
        self.assertIn('RUN_TRAINING=False','\n'.join(c.source for c in nb.cells if c.cell_type=='code'))


if __name__=='__main__':
    unittest.main()
