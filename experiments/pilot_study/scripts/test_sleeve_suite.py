"""Lightweight tests for new protocol, grouped feedback, inference cache and metrics."""
import copy
from contextlib import ExitStack,redirect_stdout
import io
import json
import shutil
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import nbformat
import numpy as np
import torch

from common import ROOT,STUDY
from suite_protocol import (PARAMETERS,VALUES3,VALUES4,rank_groups,safe_feedback,
                            inputs_from_captions,verify_protocol,fingerprint)
from suite_evaluation import measures,evaluate,exact_discordance_p,permutation_p,holm
from suite_runtime import import_caches,image_metadata,batch_heads,format_heads,read_cache
from run_sleeve_suite import make_archives


class ProtocolTests(unittest.TestCase):
    def test_original32_B4_feedback_matches_historical_logic(self):
        from sleeve_pilot import feedback
        protocol=json.loads((STUDY/'configs/sleeve_suite_frozen.json').read_text(encoding='utf-8'))
        rng=np.random.default_rng(20261204)
        for row in protocol['phases']['regression32']:
            for _ in range(10):
                reference=rng.dirichlet(np.ones(4));candidate=rng.dirichlet(np.ones(4))
                historical=feedback(row['constraint'],reference,candidate)
                current=safe_feedback(row['constraint'],reference,candidate,VALUES4)
                self.assertEqual(current[0],historical[0]);self.assertEqual(current[2],historical[2])

    def test_frozen_samples_and_known_exposure(self):
        protocol=json.loads((STUDY/'configs/sleeve_suite_frozen.json').read_text(encoding='utf-8'))
        phases=protocol['phases'];reg=phases['regression32'];hold=phases['independent64']
        self.assertEqual(phases['smoke2'],reg[:2]);self.assertEqual(len(hold),64)
        self.assertFalse(set(q['query_id'] for q in hold)&set(protocol['excluded_query_ids']))
        self.assertFalse(set(q['reference_id'] for q in reg)&set(q['reference_id'] for q in hold))
        self.assertEqual(len({q['reference_id'] for q in hold}),protocol['independent_reference_clusters'])
        self.assertEqual(len({q['query_id'] for q in hold}),64)
        self.assertNotIn('target',json.dumps(phases).lower())
        # Target edits cannot alter the target-free inputs fingerprint.
        data=[dict(candidate='r',target='a',captions=['long sleeves','shirt'])]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cap.json';p.write_text(json.dumps(data));a=inputs_from_captions(p)
            data[0]['target']='different';p.write_text(json.dumps(data));b=inputs_from_captions(p)
            self.assertEqual(fingerprint(a),fingerprint(b))

    def test_evidence_conflicts_unsupported_and_reference_gates(self):
        c=dict(parse_status='parsed',operation='modify',requested_value='long',exclude_values='')
        confident=np.array([.05,.05,.9]);flat=np.ones(3)/3
        self.assertAlmostEqual(safe_feedback(c,confident,confident,VALUES3)[0],.8)
        self.assertEqual(safe_feedback(c,confident,flat,VALUES3)[1],'insufficient_candidate')
        for change,status in [(dict(requested_value='three_quarter'),'unsupported'),
                              (dict(requested_value='long|short'),'attribute_conflict'),
                              (dict(exclude_values='long'),'attribute_conflict'),
                              (dict(exclude_values='short'),'mixed_constraint_unsupported'),
                              (dict(parse_status='unknown'),'unknown_constraint')]:
            out=safe_feedback(dict(c,**change),confident,confident,VALUES3)
            self.assertEqual(out[:2],(0.,status))
        preserve=dict(c,operation='preserve',requested_value='')
        self.assertEqual(safe_feedback(preserve,flat,confident,VALUES3)[1],'insufficient_reference')

    def test_all_groups_share_top100_and_D_is_C_permutation(self):
        scores=np.linspace(.8,.2,130);x=np.tile([.05,.05,.9],(130,1));x[::2]=[.9,.05,.05]
        dist={'B':x,'C':x,'B4':np.insert(x,2,0,axis=1)}
        refs={m:v[0] for m,v in dist.items()};c=dict(parse_status='parsed',operation='modify',requested_value='long',exclude_values='')
        order,fb,ev=rank_groups(scores,c,refs,dist,10)
        for value in order.values():self.assertEqual(set(value),set(range(100)))
        np.testing.assert_equal(np.sort(fb['C']),np.sort(fb['D']))
        self.assertFalse(np.array_equal(fb['C'],fb['D']))
        c['parse_status']='unknown'
        order,_,_=rank_groups(scores,c,refs,dist,10)
        for value in order.values():np.testing.assert_equal(value,order['A'])


class MetricTests(unittest.TestCase):
    def test_mrr_and_recall_hand_calculation(self):
        ranks=np.array([1,10,11,50,51,100,101]);m=measures(ranks)
        self.assertAlmostEqual(m['R@10'].mean(),2/7)
        self.assertAlmostEqual(m['R@50'].mean(),4/7)
        self.assertAlmostEqual(m['R@100'].mean(),6/7)
        self.assertAlmostEqual(m['MRR@100'].mean(),sum(1/r for r in ranks[:6])/7)
        self.assertEqual(m['MRR@100'][-1],0)

    def test_paired_stats_are_clustered_and_top100_constant(self):
        rankings={};truth={}
        for q in ('q1','q2','q3'):
            base=[str(i) for i in range(100)];improved=[base[-1]]+base[:-1]
            rankings[q]={m:(improved if m=='C' else base) for m in PARAMETERS['methods']};truth[q]='99'
        metrics,changes,paired=evaluate(rankings,list(rankings),truth,'independent64',
                                       {'q1':'ref1','q2':'ref1','q3':'ref2'})
        self.assertEqual(metrics['methods']['C']['R@10'],100)
        self.assertEqual(metrics['methods']['A']['R@10'],0)
        self.assertEqual(len(changes),15);self.assertEqual(len(paired),12)
        self.assertTrue(all(r['reference_clusters']==2 for r in paired))
        self.assertTrue(all(r['p_holm']>=r['p_raw'] for r in paired))
        self.assertEqual(len({r['R@100'] for r in metrics['methods'].values()}),1)
        self.assertEqual(exact_discordance_p(0,0),1)
        self.assertEqual(permutation_p([1,1],np.random.default_rng(1)),.5)
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])


class DeliveryTests(unittest.TestCase):
    def test_notebook_extracts_package_and_discovers_separate_asset_mounts(self):
        notebook=nbformat.read(STUDY/'sleeve_comparison_kaggle.ipynb',as_version=4)
        code=[c.source for c in notebook.cells if c.cell_type=='code']
        protocol=json.loads((STUDY/'configs/sleeve_suite_frozen.json').read_text(encoding='utf-8'))
        resource=ROOT.parent/'memberb-assets/kaggle_sleeve_suite_upload/sleeve_suite_resources.zip'
        source=ROOT.parent/'context-i2w/data/fashion-iq'
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack,redirect_stdout(io.StringIO()):
            root=Path(tmp);inputs=root/'input';work=root/'working';inputs.mkdir();work.mkdir()
            shutil.copy2(resource,inputs/resource.name)
            cap=inputs/'annotations/captions';cap.mkdir(parents=True)
            shutil.copy2(source/'json/cap.shirt.val.json',cap/'cap.shirt.val.json')
            split=inputs/'separate-splits';split.mkdir()
            shutil.copy2(source/'image_splits/split.shirt.val.json',split/'split.shirt.val.json')
            images=inputs/'separate-images/images';images.mkdir(parents=True)
            gallery=json.loads((split/'split.shirt.val.json').read_text())
            for name in [protocol['phases']['smoke2'][0]['reference_id'],gallery[0],gallery[-1]]:
                (images/(name+'.png')).write_bytes(b'asset-discovery-only')
            checkpoint=inputs/'epoch_30.pt';checkpoint.write_bytes(b'x')
            stack.enter_context(patch.object(torch.cuda,'is_available',return_value=True))
            # Dependency bootstrap is simulated; unit tests never download.
            install=stack.enter_context(patch('subprocess.run'))
            saved_path=list(sys.path)
            try:
                namespace={}
                setup=code[0].replace("Path('/kaggle/input')",f'Path({str(inputs)!r})').replace("Path('/kaggle/working')",f'Path({str(work)!r})')
                exec(compile(setup,'<notebook-setup>','exec'),namespace)
                original_sha=namespace['sha']
                namespace['sha']=lambda p:('155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4' if Path(p)==checkpoint else original_sha(p))
                # Only the test fixture's checkpoint size/hash are substituted;
                # no real image/model/GPU execution is claimed by this test.
                exec(compile(code[1].replace('2532409369','1'),'<notebook-assets>','exec'),namespace)
                self.assertEqual(namespace['images'],images)
                self.assertEqual(namespace['checkpoint'],checkpoint)
                self.assertTrue((namespace['data']/'image_splits/split.shirt.val.json').exists())
                self.assertTrue((namespace['repo']/'attribute_recognition/heads/sleeve_head.pt').exists())
                for call in install.call_args_list:
                    self.assertIn('pip',call.args[0]);self.assertIn('install',call.args[0])
            finally:sys.path[:]=saved_path

    def test_notebook_compiles_and_resource_manifest_includes_real_heads(self):
        n=nbformat.read(STUDY/'sleeve_comparison_kaggle.ipynb',as_version=4);nbformat.validate(n)
        for c in n.cells:
            if c.cell_type=='code':
                compile(c.source,'<suite>','exec');self.assertFalse(c.outputs)
        resource=ROOT.parent/'memberb-assets/kaggle_sleeve_suite_upload/sleeve_suite_resources.zip'
        import hashlib
        with zipfile.ZipFile(resource) as z:
            manifest=json.loads(z.read('sleeve_suite_resource_manifest.json'))
            for r in manifest['files']:self.assertEqual(hashlib.sha256(z.read(r['path'])).hexdigest(),r['sha256'])
            for r in manifest['files']:
                self.assertEqual(z.read(r['path']),(ROOT/r['path']).read_bytes())
            heads=[r for r in manifest['files'] if r['path'].endswith('.pt')]
            self.assertEqual(len(heads),6)
            self.assertFalse(any('epoch_30.pt' in r['path'] for r in manifest['files']))

    def test_invalid_derived_cache_is_retained_and_recomputed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'query_corrupt.pt';p.write_bytes(b'invalid')
            value=read_cache(p,lambda f:torch.load(f,weights_only=True),lambda data:None)
            self.assertIsNone(value);self.assertFalse(p.exists())
            self.assertEqual((Path(tmp)/'query_corrupt.pt.rejected').read_bytes(),b'invalid')
            self.assertTrue((Path(tmp)/'cache_rejections.jsonl').exists())

    def test_archives_separate_cache_and_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'analysis';cache=root/'cache';out.mkdir();cache.mkdir()
            (out/'metrics.json').write_text('{}');(cache/'images_fake.pt').write_bytes(b'features')
            a,b=make_archives(out,cache,root)
            with zipfile.ZipFile(a) as z:self.assertEqual(z.namelist(),['metrics.json'])
            with zipfile.ZipFile(b) as z:self.assertEqual(z.namelist(),['images_fake.pt'])

    def test_legacy_incomplete_caches_rejected_and_verified_variants_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'cache';cache.mkdir();f=torch.zeros(1,768);f[0,0]=1
            raw=root/'gallery_features_old.pt';torch.save(dict(features=f,gallery_ids=['i']),raw)
            audit=import_caches([raw],cache,dict(source='lf'))
            self.assertEqual(audit[0]['status'],'skipped');self.assertFalse(list(cache.glob('*.pt')))
            old=root/'images_old.pt';metadata=dict(ids=['i'],images=['bytes'],source='crlf',checkpoint='cp',transform='resize')
            torch.save(dict(features=f,metadata=metadata),old)
            audit=import_caches([old],cache,dict(source='lf',checkpoint='cp',transform='resize'),['lf','crlf'])
            self.assertTrue(audit[0]['source_line_endings_normalized']);self.assertTrue(old.exists())
            saved=torch.load(next(cache.glob('images_*.pt')),weights_only=True)
            self.assertEqual(saved['metadata']['source'],'lf')

    def test_new_runner_executes_all_phases_with_one_gallery_preparation(self):
        import run_sleeve_suite as runner
        protocol=json.loads((STUDY/'configs/sleeve_suite_frozen.json').read_text(encoding='utf-8'))
        source_data=ROOT.parent/'context-i2w/data/fashion-iq'
        gallery=json.loads((source_data/'image_splits/split.shirt.val.json').read_text())
        class FakeAPI:
            SOURCE_HASHES={'model/model.py':'source'};SOURCE_LF_HASHES={'model/model.py':'source'}
        class FakeEngine:
            sha='synthetic';encoder_sources={};provenance={'test':'synthetic, not an experiment result'}
            def __init__(self,checkpoint,device,cache,package,bs):
                self.cache=cache;self.device='cpu';self.model=None;self.transform='fake';self.backend=type('B',(),{'api':FakeAPI()})();self.batch_size=bs
            def real_image_smoke(self,*args):pass
            def encode_query(self,q):return torch.nn.functional.normalize(torch.ones(1,768),dim=-1)
            def all_probabilities(self,f,metadata):
                return {'B':np.tile([.05,.05,.9],(len(f),1)),
                        'C':np.tile([.1,.1,.8],(len(f),1)),
                        'B4':np.tile([.05,.05,.05,.85],(len(f),1))}
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack,redirect_stdout(io.StringIO()):
            root=Path(tmp);out=root/'analysis';cache=root/'cache'
            # Keep validation truth unexposed: use only synthetic targets here.
            data=root/'data';(data/'json').mkdir(parents=True);(data/'image_splits').mkdir()
            annotations=json.loads((source_data/'json/cap.shirt.val.json').read_text())
            for record in annotations:record['target']=gallery[0]
            (data/'json/cap.shirt.val.json').write_text(json.dumps(annotations))
            (data/'image_splits/split.shirt.val.json').write_text(json.dumps(gallery))
            stack.enter_context(patch.object(runner,'Inference',FakeEngine))
            stack.enter_context(patch.object(runner,'resolve_image',lambda p,i:Path(i)))
            stack.enter_context(patch.object(runner,'image_metadata',return_value={'synthetic':True}))
            stack.enter_context(patch.object(runner,'digest',return_value='source'))
            stack.enter_context(patch.object(runner,'save_predictions'))
            features=torch.nn.functional.normalize(torch.ones(len(gallery)+200,768),dim=-1)
            prepare=stack.enter_context(patch.object(runner,'image_cache',side_effect=lambda model,ids,*a:(features[:len(ids)],False)))
            stack.enter_context(patch('sys.argv',['suite','--data',str(data),'--checkpoint','unused','--protocol',str(STUDY/'configs/sleeve_suite_frozen.json'),
                              '--output',str(out),'--cache',str(cache),'--device','cpu']))
            runner.main();self.assertEqual(prepare.call_count,1)
            for phase,n in [('smoke2',2),('regression32',32),('independent64',64)]:
                metrics=json.loads((out/phase/'metrics.json').read_text())
                self.assertTrue(all(r['queries']==n for r in metrics['methods'].values()))
            self.assertEqual(json.loads((out/'completion.json').read_text())['status'],'completed')


if __name__=='__main__':unittest.main()
