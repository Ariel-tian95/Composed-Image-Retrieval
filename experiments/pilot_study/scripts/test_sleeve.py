"""Synthetic logic tests only: these are not retrieval experiment results."""
import unittest
import numpy as np
import torch
from parse_attributes import parse_one
from compare_reranking import metrics, make_orders
from feature_cache import validate
from sleeve_pilot import feedback, select

class Tests(unittest.TestCase):
    def test_spelling(self):
        for text,value in [('long-sleeved','long'),('short-sleeved','short'),('3/4 sleeves','three_quarter')]:
            self.assertEqual(parse_one('sleeve_length',text)['requested_value'],value)
    def test_ambiguous(self):
        for text in ['shorter sleeves','long sleeves or short sleeves']:
            self.assertEqual(parse_one('sleeve_length',text)['parse_status'],'unknown')
    def test_csv_metrics(self):
        result,_=metrics([],{'q':[('i',.5)]},{'q':'i'},{('q','i'):dict(reliable_constraint_count='1',violation_count='0',explicit_constraint_count='1')})
        self.assertEqual(result['R@10'],100)
    def test_no_feedback_preserves_order(self):
        ranking=[dict(query_id='q',candidate_id=i,cosine_similarity=str(s)) for i,s in [('x',.8),('y',.7)]]
        self.assertEqual(make_orders(ranking,{},0),make_orders(ranking,{},.02,123))
        self.assertEqual(feedback(parse_one('sleeve_length','long sleeve'),np.ones(4)/4,np.ones(4)/4)[0],0)
    def test_cache_rejects_bad_norm_or_ids(self):
        meta={'ids':['x']}; bundle={'metadata':meta,'features':torch.zeros(1,768)}
        with self.assertRaises(ValueError):validate(bundle,meta)
        bundle['features'][0,0]=1
        validate(bundle,meta)
        with self.assertRaises(ValueError):validate(bundle,{'ids':['y']})
    def test_selection_ignores_targets(self):
        rows=[dict(query_id=str(i),source_index=i,reference_id='r',caption_1='long sleeves',caption_2='',composed_text='text',target_id='a') for i in range(40)]
        first=select(rows)
        for q in rows:q['target_id']='different'
        self.assertEqual(first,select(rows))

if __name__=='__main__':unittest.main()
