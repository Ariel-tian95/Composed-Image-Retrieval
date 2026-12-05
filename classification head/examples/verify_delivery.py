"""Independent package verification, no original project imports or paths."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'inference'))
from inference_12_heads import Predictor,predict_from_features
def main():
    torch.set_num_threads(2)
    vocabulary=json.loads((ROOT/'vocabulary/image_attribute_vocabulary.json').read_text(encoding='utf-8'))
    unified=json.loads((ROOT/'vocabulary/unified_attribute_vocabulary.json').read_text(encoding='utf-8'))
    assert vocabulary['attributes']==unified['attributes']
    features=np.random.default_rng(123).normal(size=(7,768)).astype('float32');tests=[]
    for experiment,expected_trained in [('A',206),('B',256)]:
        predictor=Predictor(ROOT/'checkpoints'/f'attribute_heads_{experiment}.pt')
        assert predictor.schema['attributes']==vocabulary['attributes']
        assert predictor.schema['keys']==[a['attribute_id'] for a in vocabulary['attributes']]
        output=predictor.predict_from_features(features);tensoroutput=predictor.predict_from_features(torch.from_numpy(features))
        assert len(output)==12 and sum(v['scores'].shape[1] for v in output.values())==258
        assert sum(sum(v['trained_class_mask']) for v in output.values())==expected_trained
        for dimension,r in output.items():
            assert np.isfinite(r['scores']).all() and np.array_equal(r['scores'],tensoroutput[dimension]['scores'])
            js=predictor.schema['head_indices'][dimension]
            assert r['attribute_ids']==[vocabulary['attributes'][j]['attribute_id'] for j in js]
            for name,trained in zip(r['attribute_names'],r['trained_class_mask']):
                if name in ['Clear','Maternity']:assert not trained
        assert all(v['scores'].shape[0]==0 for v in predictor.predict_from_features(np.empty((0,768),dtype='float32')).values())
        for bad in [np.zeros((1,768),dtype='float32'),np.zeros((2,767),dtype='float32'),np.full((1,768),np.nan)]:
            try:predictor.predict_from_features(bad)
            except ValueError:pass
            else:raise AssertionError('Invalid input was accepted')
        tests.append({'model':experiment,'heads':12,'outputs':258,'trained_classes':expected_trained,'strict_load':True,'finite_scores':True,'numpy_and_torch_agree':True,'vocabulary_order_matches':True})
    assert len(predict_from_features(features))==12
    print(json.dumps({'status':'passed','tests':tests,'default_model':'B','test_features':'fixed-seed synthetic interface test, not accuracy evaluation','image_encoder_interface':'not shipped; external compatible frozen CLIP required'},ensure_ascii=False))
if __name__=='__main__':main()
