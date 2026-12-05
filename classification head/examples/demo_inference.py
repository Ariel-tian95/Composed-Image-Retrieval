"""Use --features your_features.npy; default synthetic input checks the interface only."""
import argparse,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'inference'))
from inference_12_heads import Predictor
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--features',type=Path);parser.add_argument('--model',choices=['A','B'],default='B');args=parser.parse_args()
    features=np.load(args.features,allow_pickle=False) if args.features else np.random.default_rng(42).normal(size=(4,768)).astype('float32')
    print('Input:',features.shape,'real features' if args.features else 'SYNTHETIC interface test; not a semantic example')
    model=Predictor(ROOT/'checkpoints'/('attribute_heads_'+args.model+'.pt'))
    output=model.predict_from_features(features)
    assert len(output)==12 and sum(v['scores'].shape[1] for v in output.values())==258
    for dimension,result in output.items():
        mask=np.asarray(result['trained_class_mask'],dtype=bool)
        assert np.isfinite(result['scores']).all()
        print(dimension,result['scores'].shape,'trained:',int(mask.sum()),'of',len(mask))
        if len(features) and mask.any():
            indices=np.flatnonzero(mask);top=indices[np.argsort(-result['scores'][0,indices])[:3]]
            print('  first-item top valid scores:',[(result['attribute_names'][j],round(float(result['scores'][0,j]),4)) for j in top])
if __name__=='__main__':main()
