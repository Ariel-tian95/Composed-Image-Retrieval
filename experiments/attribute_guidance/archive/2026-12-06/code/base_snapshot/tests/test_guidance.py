import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import copy
import torch
from module import AMGM, freeze
from operations import rule_operations,validate,build_tokens,load_vocabulary
from synthetic import fixture,experiment
from optimize import adapt

class GuidanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def setUp(self):
        self.vocab=load_vocabulary(Path(__file__).resolve().parents[3]/'attribute_recognition/vocabulary.json')
        self.base,self.patches,self.tokens=fixture();self.model=AMGM(16,16)
    def test_operations(self):
        r=rule_operations('modify short sleeves; remove stripes; keep red; add floral',self.vocab)
        self.assertEqual({x['operation'] for x in r},{'modify','remove','keep','add'})
    def test_chinese(self):
        r=rule_operations('改成短袖，去掉条纹，保留红色',self.vocab)
        self.assertEqual(len(r),3);self.assertTrue(all(x['status']=='parsed' for x in r))
    def test_source(self):
        r=rule_operations('from long sleeves to short sleeves',self.vocab)
        self.assertEqual(next(x for x in r if x['operation']=='modify')['source_value'],'Long Sleeved')
    def test_relative_conflict(self):
        self.assertTrue(all(x['status']!='parsed' for x in rule_operations('shorter sleeves',self.vocab)))
        self.assertTrue(all(x['status']=='conflict' for x in rule_operations('short sleeve and long sleeve',self.vocab)))
    def test_json_reject(self):
        r=rule_operations('short sleeves',self.vocab);r[0]['target_id']='bad'
        with self.assertRaises(ValueError):validate(r,self.vocab)
    def test_untrained(self):
        r=rule_operations('short sleeves',self.vocab)
        t,_=build_tokens(r,lambda _:torch.ones(16),vocabulary=self.vocab,trained={})
        self.assertFalse(t['valid'].any())
    def test_implicit_keep(self):
        records = rule_operations(
            'keep the color',
            self.vocab
        )

        tokens, rows = build_tokens(
            records,
            lambda _: torch.ones(16),
            reference={
                'color': {
                    'value': 'Red',
                    'reliability': 0.9
                }
            },
            vocabulary=self.vocab
        )

        self.assertTrue(tokens['valid'].any())
        self.assertEqual(
            rows[0]['effective_target'],
            'Red'
        )
    def test_unknown_source_no_subtract(self):
        r=rule_operations('add red',self.vocab);t,_=build_tokens(r,lambda _:torch.ones(16),vocabulary=self.vocab)
        self.assertTrue(torch.equal(t['direction'][0,0],torch.ones(16)))
    def test_strict_fallback(self):
        self.tokens['valid'][:]=False
        q,info=self.model(self.base,self.patches,self.tokens);self.assertTrue(torch.equal(q,self.base));self.assertEqual(float(info['attention'].sum()),0)
    def test_alpha_zero(self):
        q,_=self.model(self.base,self.patches,self.tokens,alpha=0);self.assertTrue(torch.equal(q,self.base))
    def test_mask_and_attention(self):
        self.tokens['valid'][0,1]=False
        q,i=self.model(self.base,self.patches,self.tokens,patch_mask=torch.tensor([[True,False,True,True]]))
        self.assertEqual(i['attention'].shape,(1,3,4));self.assertEqual(float(i['attention'][:,:,1].sum()),0)
        self.assertTrue(torch.allclose(i['attention'][0,[0,2]].sum(-1),torch.ones(2)));self.assertEqual(q.shape,(1,16))
    def test_freeze_restore_gradients(self):
        original=torch.nn.Linear(16,16);freeze(original);before=copy.deepcopy(original.state_dict());initial=copy.deepcopy(self.model.state_dict())
        gallery=torch.nn.functional.normalize(torch.randn(12,16),dim=-1)
        out,d=adapt(self.model,self.base,self.patches,self.tokens,gallery,torch.linspace(-1,1,12),torch.ones(12))
        self.assertEqual(d['status'],'updated');self.assertGreater(d['parameter_delta'],0);self.assertGreater(d['score_shift'],0)
        self.assertTrue(all(torch.equal(before[n],p) for n,p in original.state_dict().items()))
        self.assertTrue(all(torch.equal(initial[n],p) for n,p in self.model.state_dict().items()))
        again,_=adapt(self.model,self.base,self.patches,self.tokens,gallery,torch.linspace(-1,1,12),torch.ones(12));self.assertTrue(torch.equal(out,again))
        self.assertGreater(d['steps'][0]['loss_gradient_norms']['preservation'],0)
    def test_nan_fallback(self):
        self.patches[:]=float('nan');q,_=self.model(self.base,self.patches,self.tokens);self.assertTrue(torch.equal(q,self.base))
    def test_semantic_directions(self):
        r=experiment();self.assertGreater(r['short_gain'],0);self.assertLess(r['long_change'],0);self.assertLess(r['stripes_change'],0)
        self.assertLess(abs(r['red_change']),.03);self.assertGreater(r['interventions']['delete_high'],r['interventions']['delete_low'])
    def test_no_feedback(self):
        with torch.no_grad():
            expected, _ = self.model(
                self.base,
                self.patches,
                self.tokens
            )

        q, d = adapt(
            self.model,
            self.base,
            self.patches,
            self.tokens,
            torch.eye(16),
            torch.zeros(16),
            torch.zeros(16)
        )

        self.assertTrue(torch.equal(q, expected))
        self.assertEqual(d['status'], 'skipped')
        self.assertEqual(
            d['fallback'],
            'fixed_attribute_guidance'
        )
        self.assertTrue(d['restored'])
    def test_drift_reverts_and_uniform_ablation(self):
        q,info=self.model(self.base,self.patches,self.tokens,attention=False)
        self.assertTrue(torch.allclose(info['attention'],torch.ones(1,3,4)/4))
        gallery=torch.nn.functional.normalize(torch.randn(12,16),dim=-1)
        result,diag=adapt(self.model,self.base,self.patches,self.tokens,gallery,torch.linspace(-1,1,12),torch.ones(12),dict(max_drift=1e-12))
        self.assertEqual(diag['status'],'reverted');self.assertTrue(diag['restored']);self.assertTrue(torch.equal(result,self.base))
    def test_keep_only(self):
        self.tokens['operation'][:]=1
        q,info=self.model(self.base,self.patches,self.tokens);self.assertTrue(torch.equal(q,self.base))
    def test_constant_feedback_abstains(self):
        with torch.no_grad():
            expected, _ = self.model(
                self.base,
                self.patches,
                self.tokens
            )

        q, d = adapt(
            self.model,
            self.base,
            self.patches,
            self.tokens,
            torch.eye(16),
            torch.zeros(16),
            torch.ones(16)
        )

        self.assertTrue(torch.equal(q, expected))
        self.assertEqual(d['status'], 'skipped')
        self.assertEqual(
            d['fallback'],
            'fixed_attribute_guidance'
        )
        self.assertTrue(d['restored'])

if __name__=='__main__':unittest.main()
