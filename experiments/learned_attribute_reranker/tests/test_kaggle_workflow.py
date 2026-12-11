"""仅合成资源的 Kaggle 衔接验收；不是真实 Kaggle/GPU 成功记录。"""
from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import nbformat

from experiments.learned_attribute_reranker.tests.test_diagnosis import sleeve_cache, SCHEMA
from experiments.learned_attribute_reranker.data_interface import (
    cache_directory, sha256_file, CONDITIONAL_SLEEVE_ATTRIBUTE_IDS as CORE, TEXT_SUPERVISION_VERSION)
from experiments.learned_attribute_reranker.kaggle_workflow import (
    accept_cache, cache_preflight, check_device, completed_stage, discover_resources, require_resources,
    make_runtime_config, run_preflight, run_diagnosis, run_ablations, export_outputs, export_cache_archive, build_request)
from experiments.learned_attribute_reranker.experiments import make_experiment_configs
from experiments.learned_attribute_reranker.migrate_supervision import migrate_text_supervision
from experiments.learned_attribute_reranker.resources import export_resources, import_resources
from experiments.learned_attribute_reranker.training import CachedQueryDataset


def resources(root, *, native=False):
    old=root/'cache_sleeve_modify_v1';queries,contrast=sleeve_cache(old)
    cfg={'data':{'query_annotations':str(queries),'conditional_contrast_supervision':str(contrast)},
         'memberb':{'experiment':'B'},'device':'cpu','reranker':{'text_dim':768,'hidden_dim':8,'alpha':.2,'dropout':0.,'enabled_heads':list(SCHEMA.dimensions)},
         'training':{'epochs':1,'patience':1,'batch_size':1,'seed':20261211,'alpha':.2,'lambda_text':1.,'lambda_attr':1.,'evaluate_test':False,'device':'cpu'}}
    cfgpath=root/'config.json';cfgpath.write_text(json.dumps(cfg),encoding='utf-8')
    if native:
        # 模拟新构建的原生 v2 产物；不调用迁移，也不运行冻结编码器。
        cache=root/'cache_sleeve_modify_v2';old.rename(cache)
        core=[SCHEMA.attribute_ids.index(x) for x in CORE]
        for path in (cache/'supervision').glob('*.pt'):
            payload=torch.load(path,weights_only=False);payload['value_mask'][:,core]=True
            torch.save(payload,path)
        meta=json.loads((cache/'metadata.json').read_text())
        meta.update(cache_format_version=2,text_supervision_version=TEXT_SUPERVISION_VERSION,query_annotations_sha256=sha256_file(queries))
        (cache/'metadata.json').write_text(json.dumps(meta),encoding='utf-8')
    else:cache=old
    cfg['training_cache_dir']=cfg['cache_dir']=str(cache)
    return cache,queries,contrast,cfg


class KaggleWorkflowTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_inventory_missing_ambiguous_and_explicit_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            report=discover_resources([root]);self.assertEqual(report['cache']['status'],'missing')
            old,q,c,cfg=resources(root)
            first=discover_resources([root]);self.assertEqual(first['cache']['selected'],str(old.resolve()))
            migrate_text_supervision(old,root/'cache_v2',q)
            multiple=discover_resources([root]);self.assertEqual(multiple['cache']['status'],'ambiguous')
            with self.assertRaisesRegex(ValueError,'显式'):require_resources(multiple,['cache'])
            selected=discover_resources([root],{'cache':old,'queries':q,'base_config':root/'config.json','contrast':c})
            chosen=require_resources(selected,['cache','queries','base_config','contrast'])
            actual=make_runtime_config(chosen,root/'work',Path(__file__).parents[3],device='cpu')
            self.assertEqual(actual['training_cache_dir'],str(old.resolve()))
            self.assertEqual(actual['training']['learning_rate'] if 'learning_rate' in actual['training'] else .001,.001)
            # 挂载 prepared 时必须连同条件标签重定位，不能回落到旧 working。
            chosen['prepared']=str(root/'mounted_prepared');chosen.pop('contrast')
            actual=make_runtime_config(chosen,root/'work',Path(__file__).parents[3],device='cpu')
            self.assertEqual(actual['data']['conditional_contrast_supervision'],str(root/'mounted_prepared/conditional_contrast_supervision.json'))

    def test_native_v2_needs_no_v1_or_migration_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache,q,c,cfg=resources(root,native=True)
            self.assertFalse((root/'cache_sleeve_modify_v1').exists())
            with patch('experiments.learned_attribute_reranker.kaggle_workflow.migrate_text_supervision',side_effect=AssertionError('不应迁移原生 v2')):
                actual=accept_cache(cache,q,root/'unused')
            self.assertEqual(actual,cache.resolve());self.assertFalse((root/'unused').exists())
            report=cache_preflight(actual,q,cfg,contrast=c)
            self.assertEqual(report['cache_version'],2)
            configs=make_experiment_configs(cfg,None,cache,root/'runs')
            self.assertIsNone(configs['V0']['training_cache_dir']);self.assertTrue(configs['V0']['experiment']['history_only'])
            self.assertEqual(configs['V2']['training']['lambda_attr'],0.)
            self.assertTrue(configs['V3']['training']['text_only'])
            archive=export_cache_archive(cache,root/'cache_exports')
            self.assertEqual(export_cache_archive(cache,root/'cache_exports'),archive)

    def test_no_history_simulated_build_product_enters_all_three_ablations(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache,q,c,cfg=resources(root,native=True);run=root/'runs'
            # 没有 v1、迁移记录或 V0 checkpoint；只衔接模拟 v2 构建产物。
            self.assertNotIn('migration',json.loads((cache/'metadata.json').read_text()))
            run_preflight(cache,q,cfg,run,contrast=c)
            run_diagnosis(cache,q,cfg,run,contrast=c,phase='smoke')
            run_diagnosis(cache,q,cfg,run,contrast=c)
            results=run_ablations(cache,q,cfg,run,contrast=c)
            self.assertEqual(set(results),{'V1','V2','V3'})
            configs=json.loads((run/'ablation_configs.json').read_text())
            self.assertIsNone(configs['V0']['training_cache_dir'])
            historical=json.loads((run/'historical_V0.json').read_text())
            self.assertIn('historical real result',historical['status'])
            self.assertTrue(historical['record'])
            self.assertIn('results',export_outputs(cache,run,root/'exports'))

    def test_stage3_notebook_resumes_owned_incomplete_build_instead_of_accepting_partial_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache,q,c,cfg=resources(root,native=True)
            pending=root/'build_stages/cache_build';pending.mkdir(parents=True)
            (pending/'request.json').write_text('{}')
            repo=Path(__file__).parents[3]
            notebook=nbformat.read(repo/'experiments/learned_attribute_reranker/kaggle_stage3.ipynb',4)
            code=next(cell.source for cell in notebook.cells if cell.cell_type=='code' and '# Cell 4' in cell.source)
            namespace={'Path':Path,'WORK':root,'REPORT':discover_resources([root]),'RUN_CACHE_BUILD':True,
                       'RUN_REAL_SMOKE':False,'INSTALL_MISSING':False,'require_resources':require_resources}
            with patch('experiments.learned_attribute_reranker.runtime_checks.check_dependencies',return_value={'synthetic':True}):
                exec(compile(code,'stage3#4','exec'),namespace)
            self.assertTrue(namespace['resume_build']);self.assertIsNone(namespace['CACHE'])

    def test_build_fingerprint_checks_actual_reference_bytes_against_restore_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);image=root/'1.jpg';image.write_bytes(b'synthetic reference bytes')
            rows=root/'rows.csv';rows.write_text('item_ID,image_path\n1,1.jpg\n')
            queries=root/'queries.csv';queries.write_text('reference_item_ID\n1\n')
            manifest=root/'restored_reference_images.csv'
            manifest.write_text('item_ID,sha256\n1,'+sha256_file(image)+'\n')
            cfg={'data':{'row_manifest':str(rows),'query_annotations':str(queries),'image_root':str(root)}}
            request=build_request(cfg)
            self.assertEqual(request['sources'][str(image.resolve())],sha256_file(image))
            image.write_bytes(b'changed bytes')
            with self.assertRaisesRegex(ValueError,'参考图 SHA'):build_request(cfg)

    def test_v1_overlay_no_frozen_copy_roundtrip_export_is_self_contained(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old,q,c,cfg=resources(root)
            hashes={str(p.relative_to(old)):sha256_file(p) for p in old.rglob('*') if p.is_file()}
            cache=accept_cache(old,q,root/'v2')
            self.assertFalse((cache/'gallery').exists());self.assertFalse((cache/'model_inputs').exists())
            self.assertEqual(cache_directory(cache,'gallery'),old.resolve()/'gallery')
            self.assertEqual(accept_cache(old,q,cache),cache)
            cfg['training_cache_dir']=cfg['cache_dir']=str(cache)
            cache_preflight(cache,q,cfg,contrast=c)
            for relative,digest in hashes.items():self.assertEqual(sha256_file(old/relative),digest)
            export_resources(cache,root/'cache.zip',kind='cache')
            import_resources(root/'cache.zip',root/'imported')
            self.assertFalse((root/'imported/shared_groups.json').exists())
            # 临时样本中移走源，证明导入缓存不依赖绝对引用；不操作用户资源。
            old.rename(root/'source_moved')
            self.assertEqual(len(CachedQueryDataset(root/'imported','validation')),1)
            cfg['training_cache_dir']=str(root/'imported')
            cache_preflight(root/'imported',q,cfg,contrast=c)

    def test_mutated_shared_source_is_rejected_and_source_is_not_rewritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old,q,c,cfg=resources(root);cache=accept_cache(old,q,root/'v2')
            path=next((old/'model_inputs').glob('*.pt'));payload=torch.load(path,weights_only=False)
            payload['original_scores']+=.1;torch.save(payload,path);changed=sha256_file(path)
            with self.assertRaisesRegex(ValueError,'哈希变化'):CachedQueryDataset(cache,'train')
            self.assertEqual(sha256_file(path),changed)

    def test_invalid_masks_queries_devices_and_config_stop_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache,q,c,cfg=resources(root,native=True)
            path=sorted((cache/'supervision').glob('*.pt'))[0];payload=torch.load(path,weights_only=False)
            payload['value_mask'].zero_();torch.save(payload,path)
            with self.assertRaisesRegex(ValueError,'监督'):cache_preflight(cache,q,cfg,contrast=c)
            cfg['training']['evaluate_test']=True
            with self.assertRaisesRegex(ValueError,'test'):cache_preflight(cache,q,cfg,contrast=c)
            with patch('torch.cuda.is_available',return_value=False):
                with self.assertRaisesRegex(ValueError,'设备不可用'):check_device('cuda:0')

    def test_complete_synthetic_cache_to_smoke_validation_ablation_and_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old,q,c,cfg=resources(root);cache=accept_cache(old,q,root/'v2')
            cfg['training_cache_dir']=cfg['cache_dir']=str(cache);run=root/'runs'
            first=run_preflight(cache,q,cfg,run,contrast=c)
            self.assertFalse(first['test_metrics_accessed'])
            run_diagnosis(cache,q,cfg,run,contrast=c,phase='smoke')
            with self.assertRaisesRegex(RuntimeError,'完整'):run_ablations(cache,q,cfg,run,contrast=c)
            full=run_diagnosis(cache,q,cfg,run,contrast=c)
            for exp in ('A','B'):
                self.assertIn('auroc',full['classifiers'][exp]['full_split_conditional']['classes'][0])
                self.assertEqual(full['classifiers'][exp]['full_split_labelled_count'],3)
            results=run_ablations(cache,q,cfg,run,contrast=c,old_cache=old)
            for name,result in results.items():
                self.assertTrue(Path(result['training']['best_checkpoint']).is_file())
                self.assertIsNone(result['training']['test_metrics_after_selection'])
                self.assertIn('parser',result['validation']);self.assertIn('gradient_gate_diagnostics',result['validation'])
            with patch('experiments.learned_attribute_reranker.kaggle_workflow.train_from_config',side_effect=AssertionError('不应重训')):
                again=run_ablations(cache,q,cfg,run,contrast=c,old_cache=old)
                self.assertEqual(again['V1']['training']['best_checkpoint'],results['V1']['training']['best_checkpoint'])
            with patch('experiments.learned_attribute_reranker.kaggle_workflow.diagnose_cache',side_effect=AssertionError('不应重新诊断')):
                run_diagnosis(cache,q,cfg,run,contrast=c)
            output=export_outputs(cache,run,root/'exports',include_cache=True)
            self.assertIn('cache',output);self.assertTrue(Path(output['results']['path']).is_file())
            self.assertEqual(export_outputs(cache,run,root/'exports',include_cache=True),output)

    def test_later_stage_failure_retains_completed_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache,q,c,cfg=resources(root,native=True);run=root/'runs'
            run_diagnosis(cache,q,cfg,run,contrast=c)
            with patch('experiments.learned_attribute_reranker.kaggle_workflow.run_diagnosis',side_effect=RuntimeError('postprocess failed')):
                with self.assertRaisesRegex(RuntimeError,'postprocess'):run_ablations(cache,q,cfg,run,contrast=c,variants=['V1'])
            self.assertTrue((run/'train_V1/completed.json').exists())
            with patch('experiments.learned_attribute_reranker.kaggle_workflow.train_from_config',side_effect=AssertionError('不应重复训练')):
                result=run_ablations(cache,q,cfg,run,contrast=c,variants=['V1'])
            self.assertIn('validation',result['V1'])

    def test_completed_stages_reject_changed_config_and_corrupt_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);calls=[]
            def operation(folder):
                calls.append(1);(folder/'result.txt').write_text('ok');return {'ok':True}
            completed_stage(root,{'seed':1},operation);completed_stage(root,{'seed':1},operation)
            self.assertEqual(len(calls),1)
            with self.assertRaisesRegex(ValueError,'输入'):completed_stage(root,{'seed':2},operation)
            (root/'result.txt').write_text('bad')
            with self.assertRaisesRegex(ValueError,'完整性'):completed_stage(root,{'seed':1},operation)


if __name__=='__main__':unittest.main()
