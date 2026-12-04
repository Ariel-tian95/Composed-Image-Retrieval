"""CPU regression tests. Synthetic B heads test contracts, not model accuracy."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from common import ROOT, STUDY
from feature_cache import (digest, image_cache, load_probability_cache,
                           stable_transform_repr, validate)
from memberb_adapter import load_api, constraint_feedback, sleeve_distribution, sleeve_supported
from score_memberb import score


class CacheTests(unittest.TestCase):
    def test_normalization_is_narrow(self):
        a='Resize(224) <function _convert_to_rgb at 0xABC123>'
        b='Resize(224) <function _convert_to_rgb at 0xdef456>'
        self.assertEqual(stable_transform_repr(a), stable_transform_repr(b))
        self.assertNotEqual(stable_transform_repr(a), stable_transform_repr(b.replace('224','336')))
        other='<function other at 0xABC123>'
        self.assertEqual(stable_transform_repr(other), other)

    def test_cross_process_cache_and_legacy_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); Image.new('RGB',(2,2)).save(root/'i.png'); (root/'cp').write_bytes(b'checkpoint')
            program='''
import sys,torch
from pathlib import Path
from feature_cache import image_cache
root=Path(sys.argv[1])
class Transform:
    def __repr__(self): return 'Compose('+repr(_convert_to_rgb)+')'
    def __call__(self,image): return torch.ones(3,2,2)
def _convert_to_rgb(image): return image.convert('RGB')
class Model:
    def encode_image(self,pixels):
        with (root/'calls').open('a') as out: out.write('encode\\n')
        return torch.ones(len(pixels),768)
image_cache(Model(),['i'],[root/'i.png'],Transform(),'cpu',1,root/'cp',root/'cache')
'''
            for _ in range(2):
                subprocess.run([sys.executable,'-c',program,tmp],cwd=STUDY/'scripts',check=True,capture_output=True,text=True)
            self.assertEqual((root/'calls').read_text().splitlines(),['encode'])
            file=next((root/'cache').glob('images_*.pt')); bundle=torch.load(file,weights_only=True)
            bundle['metadata']['transform']='Compose(<function _convert_to_rgb at 0x11111>)'
            torch.save(bundle,root/'cache/images_legacy.pt'); file.unlink()
            subprocess.run([sys.executable,'-c',program,tmp],cwd=STUDY/'scripts',check=True,capture_output=True,text=True)
            self.assertEqual((root/'calls').read_text().splitlines(),['encode'])
            self.assertTrue((root/'cache/images_legacy.pt').exists())

    def test_probability_cache_legacy_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'p.npz'
            meta=dict(ids=['i'],checkpoint='sha',transform='<function _convert_to_rgb at 0x123>')
            np.savez(path,key=json.dumps(meta),probs=np.array([[.1,.2,.3,.4]],dtype=np.float32))
            expected=dict(meta,transform='<function _convert_to_rgb>')
            np.testing.assert_allclose(load_probability_cache(path,expected,(1,4)),[[.1,.2,.3,.4]])
            for key,value in [('ids',['j']),('checkpoint','changed'),('transform','Resize(336)')]:
                with self.assertRaises(ValueError): load_probability_cache(path,dict(expected,**{key:value}),(1,4))
            for probs in [np.array([[np.nan,0,0,1]]),np.array([[-1,1,0,1]]),np.ones((1,3))]:
                np.savez(path,key=json.dumps(meta),probs=probs)
                with self.assertRaises(ValueError):load_probability_cache(path,expected,(1,4))

    def test_image_provenance_stays_strict(self):
        meta=dict(ids=['i'],images=['bytes'],checkpoint='sha',source='src',transform='Resize(224)')
        f=torch.zeros(1,768); f[0,0]=1
        bundle=dict(metadata=meta,features=f)
        for key,value in [('ids',['j']),('images',['new']),('source','new'),('checkpoint','new'),('transform','Resize(336)')]:
            with self.assertRaises(ValueError):validate(bundle,dict(meta,**{key:value}))


class MemberBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(); cls.package=Path(cls.temp.name)/'attribute_recognition'
        shutil.copytree(ROOT/'attribute_recognition',cls.package,ignore=shutil.ignore_patterns('__pycache__','heads'))
        api=load_api(cls.package)
        frozen=api._json('frozen_heads.json'); vocab=api._json('vocabulary.json')['attributes']
        for attr,record in frozen['models'].items():
            classes=vocab[attr]['classes']; path=cls.package/record['file']; path.parent.mkdir(exist_ok=True)
            torch.save(dict(attribute=attr,classes=classes,input_dim=768,state_dict=dict(
                weight=torch.zeros(len(classes),768),bias=torch.arange(len(classes),dtype=torch.float32)/4)),path)
            record['sha256']=digest(path)
        (cls.package/'frozen_heads.json').write_text(json.dumps(frozen))
        cls.api=load_api(cls.package); cls.feature=np.zeros(768,dtype=np.float32); cls.feature[0]=1
        cls.pred=cls.api.predict_from_features(cls.feature)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_actual_B_api_six_heads(self):
        from importlib.util import spec_from_file_location,module_from_spec
        spec=spec_from_file_location('b_verify',self.package/'verify_delivery.py'); v=module_from_spec(spec); spec.loader.exec_module(v)
        v.validate_output(self.pred,self.package)
        self.assertEqual(tuple(self.pred),self.api.ATTRIBUTES)
        for attr,record in self.pred.items():
            total=sum(record['probabilities'].values())
            if attr in self.api.MULTI: self.assertGreater(total,1.)
            else: self.assertAlmostEqual(total,1.,places=5)
        self.assertEqual(len(self.api._load_heads()),6)

    def test_B_rejects_bad_features_and_missing_heads(self):
        for feature in [np.zeros(768,dtype=np.float32),self.feature.astype(np.float64),self.feature[:10],np.full(768,np.nan,dtype=np.float32)]:
            with self.assertRaises(ValueError):self.api.predict_from_features(feature)
        with tempfile.TemporaryDirectory() as tmp:
            package=Path(tmp)/'package'
            shutil.copytree(self.package,package,ignore=shutil.ignore_patterns('heads','__pycache__'))
            with self.assertRaises(FileNotFoundError):load_api(package).initialize(include_encoder=False)

    def test_B_frozen_head_hash_is_enforced(self):
        api=load_api(self.package)
        path=self.package/api._json('frozen_heads.json')['models']['category']['file']; original=path.read_bytes()
        try:
            path.write_bytes(b'tampered')
            with self.assertRaises(ValueError):api.initialize(include_encoder=False)
        finally:path.write_bytes(original)

    def test_sleeve_mapping_does_not_invent_fourth_class(self):
        p=sleeve_distribution(self.pred)
        self.assertEqual(p[2],0.)
        self.assertAlmostEqual(float(p.sum()),1.,places=5)
        self.assertFalse(sleeve_supported(dict(requested_value='three_quarter',exclude_values='')))

    def test_six_attribute_feedback_unknown_and_multilabel(self):
        for attr in self.api.ATTRIBUTES:
            rec=self.pred[attr]; value=rec['value'][0] if isinstance(rec['value'],list) and rec['value'] else rec['value']
            c=dict(attribute=attr,operation='modify',requested_value=value,exclude_values='')
            result=constraint_feedback(c,self.pred,self.pred)
            self.assertTrue(np.isfinite(result[0]))
        unknown=dict(self.pred); unknown['color']=dict(self.pred['color'],status='unknown',value=[],confidence=[])
        c=dict(attribute='color',operation='exclude',requested_value='',exclude_values='Black')
        self.assertEqual(constraint_feedback(c,self.pred,unknown),(0.,'insufficient',None))
        c['exclude_values']='not a class'
        self.assertEqual(constraint_feedback(c,self.pred,self.pred),(0.,'unsupported',None))

    def test_six_attribute_scoring_keeps_all_queries(self):
        queries=[dict(query_id='q',reference_id='ref')]
        ranks=[dict(query_id='q',candidate_id='cand',rank='1',cosine_similarity='.5')]
        constraints=[dict(query_id='q',attribute=a,operation='preserve',requested_value='',exclude_values='') for a in self.api.ATTRIBUTES]
        evidence,scores=score(queries,ranks,constraints,{'ref':self.pred,'cand':self.pred})
        self.assertEqual(len(evidence),6); self.assertEqual(len(scores),1)
        self.assertEqual(scores[0]['explicit_constraint_count'],6)
        self.assertEqual(score(queries,ranks,[],{'ref':self.pred,'cand':self.pred})[1][0]['feedback_score'],0.)


if __name__=='__main__':unittest.main()
