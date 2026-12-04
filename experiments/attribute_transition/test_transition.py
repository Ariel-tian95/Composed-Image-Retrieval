"""CPU functional tests; synthetic tensors, never claimed as FashionIQ results."""
import bootstrap
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
from constraints import parse,load_vocabulary
from scoring import evaluate
from adaptation import IVSAdapter,feedback_target
from protocol import DEFAULTS,fingerprint,freeze,verify
from evaluation import measures,summarize,evaluate_phase
from run import rank,infer_query

class ParserTests(unittest.TestCase):
    def setUp(self):self.v=load_vocabulary(bootstrap.ROOT/'attribute_recognition/vocabulary.json')
    def parsed(self,text):return [r for r in parse(text,self.v) if r['status']=='parsed']
    def test_modify_keep_remove(self):
        rows=self.parsed('change to blue; short sleeves; keep stripes; remove red')
        self.assertEqual({(r['operation'],r['value']) for r in rows},{('modify','Blue'),('modify','Short Sleeves'),('keep','Stripes'),('remove','Red')})
    def test_no_implicit_keep(self):
        rows=parse('blue',self.v)
        self.assertFalse(any(r['operation']=='keep' for r in rows))
    def test_relative_abstains(self):self.assertEqual(self.parsed('longer sleeves'),[])
    def test_unsupported_three_quarter(self):self.assertEqual(self.parsed('three quarter sleeves'),[])
    def test_conflict(self):
        rows=parse('long sleeves and short sleeves',self.v)
        self.assertTrue(all(r['status']=='conflict' for r in rows if r['attribute']=='sleeve_length'))
    def test_multi_not_exclusive(self):
        self.assertEqual(len([r for r in self.parsed('red and blue') if r['attribute']=='color']),2)
    def test_from_to(self):
        rows=self.parsed('from red to blue')
        self.assertIn(('remove','Red'),[(r['operation'],r['value']) for r in rows])
    def test_reference_keep(self):self.assertTrue(any(r['value'] is None for r in self.parsed('keep color')))
    def test_chinese(self):self.assertEqual(len(self.parsed('改成蓝色短袖，保留条纹')),3)

class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.v={'color':dict(type='multi',classes=['Red','Blue']),
                'sleeve_length':dict(type='single',classes=['Long Sleeved','Short Sleeves','Sleeveless'])}
        self.ref={'color':np.array([.9,.1]),'sleeve_length':np.array([.9,.05,.05])}
        self.cand={'color':np.array([[.05,.9],[.9,.05],[.2,.2]]),
                   'sleeve_length':np.array([[.05,.9,.05],[.9,.05,.05],[.34,.33,.33]])}
        self.t={'color':[.8,.8],'sleeve_length':None}
    def ev(self,attribute,op,value,**kwargs):
        c=[dict(attribute=attribute,operation=op,value=value,status='parsed')]
        return evaluate(c,self.ref,self.cand,self.v,self.t,DEFAULTS,**kwargs)
    def test_exclusive_transition(self):
        s=self.ev('sleeve_length','modify','Short Sleeves')
        self.assertGreater(s['score'][0],0);self.assertLess(s['score'][1],0);self.assertEqual(s['score'][2],0)
    def test_multilabel_missing_neutral(self):
        s=self.ev('color','modify','Blue');self.assertEqual(s['score'][1],0)
    def test_remove_only_positive_presence(self):
        s=self.ev('color','remove','Red');self.assertEqual(s['score'][0],0);self.assertLess(s['score'][1],0)
    def test_keep_uses_reference(self):
        s=self.ev('color','keep',None);self.assertGreater(s['score'][1],0);self.assertEqual(s['score'][0],0)
    def test_no_gate_still_no_negative_absence(self):
        s=self.ev('color','remove','Red',gate=False);self.assertEqual(s['score'][0],0)
    def test_reference_effect_distinct_from_stateless(self):
        self.assertFalse(np.array_equal(self.ev('sleeve_length','modify','Short Sleeves')['score'],
                                       self.ev('sleeve_length','modify','Short Sleeves',transition=False)['score']))

class TinyAdapter(nn.Module):
    def __init__(self):
        super().__init__();self.W_R=nn.utils.weight_norm(nn.Linear(8,8,bias=False));self.other=nn.Linear(8,8)
    def forward(self,x):return self.other(torch.tanh(self.W_R(x)))

class AdaptTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12);self.model=nn.Linear(8,8);self.adapter=TinyAdapter()
        self.cfg=dict(DEFAULTS,min_candidates=2,min_query_drift=1e-12)
        self.ivs=IVSAdapter(self.model,self.adapter,self.cfg);self.x=torch.randn(1,8)
        self.compose=lambda:self.model(self.adapter(self.x))
        self.features=nn.functional.normalize(torch.randn(10,8),dim=-1)
        self.feedback=torch.linspace(-1,1,10);self.rel=torch.ones(10)
    def test_unknown_mass_and_relevance_preserved(self):
        s=torch.linspace(-.5,.5,10);rel=self.rel.clone();rel[:3]=0
        a,t,mask=feedback_target(s,self.feedback,rel,self.cfg)
        self.assertTrue(torch.equal(a[~mask],t[~mask]));self.assertAlmostEqual(float(t.sum()),1.,places=6)
        self.assertGreater(float(t[-1]),float(t[3]))
    def test_gradient_effect_restore_repeat(self):
        original=copy.deepcopy(self.adapter.state_dict());frozen=copy.deepcopy(self.model.state_dict())
        q,d=self.ivs.run(self.compose,self.features,self.feedback,self.rel)
        self.assertEqual(d['status'],'updated');self.assertGreater(d['query_drift'],0);self.assertGreater(d['gradient_norm'],0)
        self.assertLessEqual(d['update_ratio'],self.cfg['max_update_ratio']+1e-6)
        for k,v in self.adapter.state_dict().items():self.assertTrue(torch.equal(v,original[k]))
        for k,v in self.model.state_dict().items():self.assertTrue(torch.equal(v,frozen[k]))
        q2,d2=self.ivs.run(self.compose,self.features,self.feedback,self.rel);self.assertTrue(torch.equal(q,q2))
    def test_skip(self):
        q,d=self.ivs.run(self.compose,self.features,self.feedback,torch.zeros(10));self.assertEqual(d['status'],'skipped')
    def test_nonfinite_rollback(self):
        feedback=self.feedback.clone();feedback[0]=float('nan')
        q,d=self.ivs.run(self.compose,self.features,feedback,self.rel);self.assertEqual(d['status'],'reverted');self.assertTrue(torch.isfinite(q).all())
        for n,p in self.ivs.params.items():self.assertTrue(torch.equal(p,self.ivs.original[n]))
    def test_exception_finally_restores(self):
        call=[0]
        def broken():
            call[0]+=1
            if call[0]>1:raise ValueError('unexpected caller failure')
            return self.compose()
        with self.assertRaises(ValueError):self.ivs.run(broken,self.features,self.feedback,self.rel)
        for n,p in self.ivs.params.items():self.assertTrue(torch.equal(p,self.ivs.original[n]));self.assertFalse(p.requires_grad)

class EvalTests(unittest.TestCase):
    def test_metrics_misses_zero(self):
        m=measures([1,10,50,100,101,6000]);self.assertEqual(float(m['R@100'].mean()),100*4/6)
        self.assertEqual(m['MRR@100'][-1],0)
    def test_full_ranks_not_top100_censored(self):
        cfg=dict(DEFAULTS,bootstrap_draws=30,permutation_draws=40)
        m,p=summarize({'A':[1000,101,1],'D':[200,10,1]},['ref','ref','other'],cfg)
        self.assertEqual(m['D']['improved'],2);self.assertAlmostEqual(m['D']['R@10'],200/3)
        self.assertTrue(all(r['reference_clusters']==2 for r in p))
    def test_reference_exclusion_before_top100(self):
        o=rank(np.arange(105,dtype=float),104);self.assertEqual(len(o),104);self.assertNotIn(104,o[:100])
    def test_protocol_mutation_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp);(data/'json').mkdir();(data/'image_splits').mkdir()
            (data/'json/cap.dress.val.json').write_text(json.dumps([dict(candidate='r',target='SECRET',captions=['blue','short sleeves'])]),encoding='utf8')
            (data/'image_splits/split.dress.val.json').write_text('["r","t"]',encoding='utf8')
            p=freeze(data,1,['dress']);self.assertNotIn('SECRET',json.dumps(p));verify(p,data)
            p['parameters']=dict(p['parameters'],lr=99)
            with self.assertRaises(ValueError):verify(p,data)

class IntegrationTests(unittest.TestCase):
    def test_all_groups_full_gallery_and_fixed_rerank_boundary(self):
        from types import SimpleNamespace
        torch.manual_seed(7)
        model=nn.Linear(8,8);adapter=TinyAdapter();x=torch.randn(1,8)
        cfg=dict(DEFAULTS,min_query_drift=1e-12)
        ivs=IVSAdapter(model,adapter,cfg)
        compose=lambda:model(adapter(x))
        classes=['Long Sleeved','Short Sleeves','Sleeveless']
        engine=SimpleNamespace(device=torch.device('cpu'),prepare=lambda q:compose,
            vocabulary={'sleeve_length':dict(type='single',classes=classes)},thresholds={'sleeve_length':None})
        features=nn.functional.normalize(torch.randn(121,8),dim=-1)
        values=np.tile([.9,.05,.05],(121,1));values[::2]=[.05,.9,.05]
        query=dict(query_id='toy',reference_id='id0',constraints=[dict(attribute='sleeve_length',operation='modify',value='Short Sleeves',status='parsed')])
        orders,d,e=infer_query(engine,ivs,query,[f'id{i}' for i in range(121)],features,{'sleeve_length':values},121,cfg)
        self.assertEqual(set(orders),set('ABCDEFG'))
        for m,o in orders.items():
            self.assertEqual(len(o),120);self.assertEqual(set(o),set(range(1,121)))
        for m in ('B','C'):
            self.assertEqual(set(orders[m][:100]),set(orders['A'][:100]))
            self.assertTrue(np.array_equal(orders[m][100:],orders['A'][100:]))
        self.assertEqual(len(e),100);self.assertEqual(len(d['proxies']),7)
        self.assertFalse(d['targets_read'])
        for n,p in ivs.params.items():self.assertTrue(torch.equal(p,ivs.original[n]))

    def test_offline_retains_skipped_and_beyond100_rank_changes(self):
        from common import write_json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'output';data=root/'data';(data/'json').mkdir(parents=True)
            qs=[dict(query_id=f'q{i}',reference_id=f'r{i}',category='dress',source_index=i,composed_text='blue') for i in range(3)]
            labels=[dict(target='id109') for _ in qs]
            (data/'json/cap.dress.val.json').write_text(json.dumps(labels))
            cfg=dict(DEFAULTS,methods=['A','D'],bootstrap_draws=10,permutation_draws=10)
            protocol=dict(phases={'test':qs},parameters=cfg,protocol_sha256='test',interpretation='synthetic test only')
            (out/'test/queries').mkdir(parents=True)
            for i,q in enumerate(qs):
                order=np.arange(110);updated=order.copy()
                if i==0:updated=np.concatenate([[109],order[:109]])
                np.savez_compressed(out/'test/queries'/f'{q["query_id"]}.npz',gallery_ids=np.array([f'id{j}' for j in range(110)]),A=order,D=updated)
            write_json(out/'test/completion.json',dict(query_ids=['q0','q1','q2']))
            result=evaluate_phase(out,protocol,'test',data)
            self.assertEqual(result['D']['queries'],3);self.assertEqual(result['D']['improved'],1)
            self.assertAlmostEqual(result['D']['R@10'],100/3)
            write_json(out/'test/completion.json',dict(query_ids=['q0']))
            with self.assertRaises(ValueError):evaluate_phase(out,protocol,'test',data)

if __name__=='__main__':
    torch.set_num_threads(2);unittest.main(verbosity=2)
