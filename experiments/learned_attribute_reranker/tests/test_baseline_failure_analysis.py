"""基线统计、Oracle 边界、紧凑缓存及磁盘失败路径的轻量回归。"""
from __future__ import annotations
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nbformat
import numpy as np
import torch
from experiments.learned_attribute_reranker import baseline_failure_analysis as b
from experiments.learned_attribute_reranker.data_interface import ResumableCache, compact_tensor_payload, sha256_file
from experiments.learned_attribute_reranker.resources import compact_cache_file, ensure_disk_space, export_resources, import_resources
from experiments.learned_attribute_reranker.migrate_supervision import migrate_text_supervision
from experiments.learned_attribute_reranker.tests.test_diagnosis import sleeve_cache
from experiments.learned_attribute_reranker.training import CachedQueryDataset


class BaselineAnalysisTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.lexicon={'sleeve_length':{'Long Sleeved':['long sleeves'],'Short Sleeves':['short sleeves']},'color':{'Red':['red'],'Blue':['blue']}}

    def test_two_captions_scope_and_mentions_vs_modifications(self):
        result=b.classify_captions(['remove red','has short sleeves'],self.lexicon)
        self.assertEqual(result['modified_dimensions'],['color'])
        self.assertIn('sleeve_length',result['mentioned_dimensions'])
        sleeve=next(e for e in result['evidence'] if e['dimension']=='sleeve_length')
        self.assertEqual(sleeve['status'],'mention');self.assertEqual(sleeve['caption_index'],1)
        relative=b.classify_captions(['has longer sleeves','keep the same blue'],self.lexicon)
        self.assertEqual(relative['modified_dimensions'],['sleeve_length'])
        self.assertEqual(relative['evidence'][0]['request_kind'],'relative')
        self.assertNotIn('sleeve_length',b.classify_captions(['make it longer','red'],self.lexicon)['modified_dimensions'])
        with self.assertRaises(ValueError):b.classify_captions(['only one'],self.lexicon)

    def test_ranks_deduplicate_methods_but_reject_conflicts_and_wrong_ids(self):
        queries=[{'query_id':'q','reference_id':'r','target_id':'t'}]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'ranks.csv'
            path.write_text('query_id,reference_id,method,baseline_rank,target_rank\nq,r,A,12,12\nq,r,D,12,2\nq,r,A,12,12\n',encoding='utf-8')
            ranks,_=b.load_baseline_ranks([path],queries);self.assertEqual(ranks,{'q':12})
            path.write_text('query_id,reference_id,method,baseline_rank\nq,r,A,12\nq,r,A,13\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'冲突'):b.load_baseline_ranks([path],queries)
            path.write_text('query_id,reference_id,target_rank\nq,wrong,12\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'不匹配'):b.load_baseline_ranks([path],queries)

    def test_cluster_bootstrap_shared_reference_and_recall_calculation(self):
        weights=b.cluster_weights(['same','same','other'],300,12)
        np.testing.assert_array_equal(weights[:,0],weights[:,1])
        ranks=np.array([1,11,51,101])
        stats=b.rank_statistics(ranks,np.ones((1,4)))
        self.assertEqual(float(stats['recall_at_10'][0]),.25)
        self.assertEqual(float(stats['recall_at_50'][0]),.5)
        self.assertEqual(float(stats['recall_at_100'][0]),.75)
        self.assertEqual(float(stats['median_rank'][0]),31.)
        self.assertAlmostEqual(float(stats['mrr'][0]),np.mean(1/ranks))

    def test_adjustment_and_familywise_intervals_are_explicit(self):
        queries=[];ranks={}
        for i in range(16):
            queries.append({'query_id':str(i),'category':'shirt' if i<8 else 'dress','reference_id':'r'+str(i//2),
                            'modified_dimensions':['sleeve_length'] if i%2 else [],'mentioned_dimensions':['sleeve_length'],
                            'modification_count':int(i%2),'evidence':[],'text_length':10+i%2})
            ranks[str(i)]=5 if i%2 else 30
        _,summary=b.fashioniq_group_analysis(queries,ranks,repeats=300)
        comparison=next(row for row in summary['comparisons'] if row['dimension']=='sleeve_length' and row['k']==10)
        self.assertEqual(comparison['recall_difference'],1.)
        self.assertEqual(comparison['adjusted_common_support_queries'],16)
        self.assertEqual(comparison['adjusted_category_length_difference'],1.)
        self.assertIn('difference_familywise_ci95',comparison)
        bounds=b.binomial_interval(0,8)
        self.assertEqual(bounds[0],0.)
        self.assertAlmostEqual(bounds[1],1-.025**(1/8))
        # 8 条全未中时，经验 bootstrap 全零不能被解释为真实召回率确定为零。
        y=np.r_[np.zeros(8),np.ones(15),np.zeros(41)]
        exposed=np.r_[np.ones(8,dtype=bool),np.zeros(56,dtype=bool)]
        self.assertGreater(b._binomial_difference_interval(y,exposed,.95)[1],0.)

    def test_unknown_labels_coverage_first_satisfaction_and_pool_random(self):
        scores=torch.tensor([[4.,3.,2.,1.]])
        valid=torch.ones_like(scores,dtype=torch.bool)
        sup={'candidate_satisfied':torch.tensor([[0.,0.,1.,0.]]),'candidate_supervision_mask':torch.tensor([[0,0,1,0]],dtype=torch.bool)}
        rows=b.satisfaction_per_query(scores,sup,valid,['q'])
        row=rows[0];self.assertIsNone(row['satisfaction_at_1']);self.assertEqual(row['coverage_at_1'],0.)
        self.assertEqual(row['first_satisfied_rank'],3);self.assertEqual(row['violated_count'],0)
        self.assertEqual(row['random_probability_any_satisfied_at_1'],.25)
        expected=b.random_pool_expectation(rows,repeats=300)
        self.assertEqual(expected['at_k']['1']['expected_coverage_exact'],.25)
        self.assertEqual(expected['at_k']['1']['expected_micro_satisfaction_mc'],1.)
        self.assertEqual(rows[0]['random_expected_first_satisfied_rank'],2.5)

    def test_oracle_gt_partition_keeps_unknown_distinct_and_same_pool(self):
        original=torch.tensor([[4.,3.,2.,1.]])
        valid=torch.ones_like(original,dtype=torch.bool)
        sup={'candidate_satisfied':torch.tensor([[0.,0.,1.,0.]]),'candidate_supervision_mask':torch.tensor([[0,1,1,0]],dtype=torch.bool)}
        scores=b.oracle_gt_scores(original,sup,valid)
        self.assertEqual(scores.argsort(descending=True).tolist(),[[2,0,3,1]])
        self.assertEqual(set(scores.argsort(descending=True)[0].tolist()),{0,1,2,3})
        rows=b.satisfaction_per_query(scores,sup,valid,['q']);self.assertEqual(rows[0]['satisfaction_at_1'],1.)

    def test_existing_feature_export_excludes_reference_and_does_not_score_from_truth(self):
        queries=[{'query_id':'q','reference_id':'r','target_id':'t','category':'shirt'}]
        features=np.array([[1.,0.]])
        gallery=np.array([[1.,0.],[.8,.2],[0.,1.]])
        ranked=b.feature_rank_export(queries,gallery,['r','t','x'],features)
        self.assertEqual(ranked[0]['target_rank'],1);self.assertNotIn('r',ranked[0]['topk_candidate_ids'])
        swapped=[dict(queries[0],target_id='x')]
        other=b.feature_rank_export(swapped,gallery,['r','t','x'],features)
        self.assertEqual(ranked[0]['topk_candidate_ids'],other[0]['topk_candidate_ids'])
        self.assertEqual(other[0]['target_rank'],2)

    def test_serialized_views_are_compact_and_numerically_equal(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);large=torch.arange(10000*32,dtype=torch.float32).reshape(10000,32)
            view=large[10:14]
            self.assertGreater(view.untyped_storage().nbytes(),view.numel()*view.element_size()*100)
            original=root/'original.pt';torch.save({'features':view,'nested':[large[:2].expand(2,32)]},original)
            cache=ResumableCache(root/'cache',{'test':True})
            path=cache.save('gallery',0,{'features':view})
            loaded=torch.load(path,weights_only=False)
            self.assertTrue(torch.equal(loaded['features'],view))
            self.assertEqual(loaded['features'].untyped_storage().nbytes(),view.numel()*view.element_size())
            self.assertLess(path.stat().st_size,original.stat().st_size/50)
            receipt=compact_cache_file(original,destination=root/'compact.pt')
            self.assertTrue(receipt['tensor_values_verified_equal']);self.assertLess(receipt['after_bytes'],receipt['before_bytes']/50)

    def test_compact_old_cache_loads_without_model_or_metadata_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=root/'cache';sleeve_cache(cache)
            metadata_hash=sha256_file(cache/'metadata.json')
            path=next((cache/'model_inputs').glob('*.pt'));payload=torch.load(path,weights_only=False)
            oversized=torch.zeros(1000,*payload['candidate_attributes'].shape[1:]);oversized[0]=payload['candidate_attributes'][0]
            payload['candidate_attributes']=oversized[:1];torch.save(payload,path)
            before=CachedQueryDataset(cache,'train')[0]['inputs']['candidate_attributes'].clone()
            compact_cache_file(path,in_place=True)
            self.assertTrue(torch.equal(before,CachedQueryDataset(cache,'train')[0]['inputs']['candidate_attributes']))
            self.assertEqual(metadata_hash,sha256_file(cache/'metadata.json'))

    def test_space_preflight_and_failure_cleanup_preserve_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'images';source.mkdir();(source/'one.txt').write_text('resource')
            with patch('experiments.learned_attribute_reranker.resources.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(OSError,'磁盘空间不足'):export_resources(source,root/'out.zip',kind='images')
            self.assertFalse((root/'out.zip.tmp').exists());self.assertTrue((source/'one.txt').exists())
            with patch('zipfile.ZipFile.write',side_effect=OSError('simulated no space')):
                with self.assertRaises(OSError):export_resources(source,root/'out.zip',kind='images')
            self.assertFalse((root/'out.zip.tmp').exists())
            export_resources(source,root/'good.zip',kind='images')
            with patch('experiments.learned_attribute_reranker.resources.verify_resources',side_effect=ValueError('integrity')):
                with self.assertRaises(ValueError):import_resources(root/'good.zip',root/'restored')
            self.assertFalse((root/'restored.importing').exists())
            cache=root/'cache';queries,_=sleeve_cache(cache)
            with patch('experiments.learned_attribute_reranker.migrate_supervision.shutil.copytree',side_effect=OSError('copy failure')):
                with self.assertRaises(OSError):migrate_text_supervision(cache,root/'new',queries)
            self.assertFalse((root/'new.migrating').exists())

    def test_missing_one_dataset_does_not_block_other_and_no_test_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=root/'cache';queries,contrast=sleeve_cache(cache)
            cfg={'vocabulary':str(root/'missing.json'),'fashioniq':{'annotations':{'shirt':str(root/'missing_caps.json')}},
                 'imaterialist':{'cache':str(cache),'queries':str(queries),'contrast':str(contrast)},
                 'bootstrap_repeats':100,'make_figures':False}
            original=CachedQueryDataset.__init__
            def guarded(instance,path,split):
                if split!='validation':raise AssertionError('访问了非 validation Dataset')
                original(instance,path,split)
            with patch.object(CachedQueryDataset,'__init__',guarded):result=b.run_analysis(cfg,root/'results')
            self.assertTrue(result['fashioniq']['status'].startswith('missing'))
            self.assertEqual(result['imaterialist']['status'],'complete');self.assertFalse(result['test_evaluated'])
            self.assertIn('Oracle-GT',result['imaterialist']['methods'])
            b.export_light_results(root/'results',root/'analysis.zip')
            self.assertTrue((root/'analysis.zip.sha256').exists())
            with zipfile.ZipFile(root/'analysis.zip') as z:self.assertIn('analysis_manifest.json',z.namelist())

    def test_baseline_notebook_compiles_and_defaults_safe(self):
        path=Path(__file__).parents[1]/'kaggle_baseline_analysis.ipynb'
        if not path.exists():self.skipTest('Notebook 尚在开发')
        nb=nbformat.read(path,as_version=4);nbformat.validate(nb)
        cells=[c.source for c in nb.cells if c.cell_type=='code']
        self.assertEqual(len(cells),8)
        for i,source in enumerate(cells,1):
            self.assertTrue(source.startswith(f'# Cell {i}：'));compile(source,str(path),'exec')
        source='\n'.join(cells)
        self.assertIn("DEVICE = 'cpu'",source);self.assertIn('RUN_FULL_INFERENCE = False',source)
        self.assertNotIn('train_from_cache(',source)

    def test_oracle_gt_requires_trusted_source_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=root/'cache';queries,_=sleeve_cache(cache)
            metadata=json.loads((cache/'metadata.json').read_text(encoding='utf-8'))
            metadata['supervision_label_source_types']=['clip_pseudo']
            (cache/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
            _,_,summary=b.imaterialist_analysis(cache,queries,repeats=100)
            self.assertNotIn('Oracle-GT',summary['methods'])
            self.assertTrue(summary['oracle_gt_status'].startswith('skipped'))
            self.assertIn('Oracle-Text-B',summary['methods'])


if __name__=='__main__':unittest.main()
