"""Small local real-feature/real-head contract check, explicitly not a pixel forward."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import ROOT,write_json
from feature_cache import digest
from memberb_adapter import load_api
from suite_runtime import batch_heads,format_heads,CHECKPOINT_SHA


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2)
    saved=torch.load(args.features,map_location='cpu',weights_only=True)
    if saved['checkpoint_sha256']!=CHECKPOINT_SHA:raise ValueError('Historical cache checkpoint differs')
    ids=saved['gallery_ids'];features=saved['features'][:3].contiguous()
    api=load_api();api._verify_encoder_source(ROOT);api.initialize(include_encoder=False)
    backend=type('Backend',(),dict(api=api))()
    arrays=batch_heads(backend,features)
    from attribute_recognition.verify_delivery import validate_output
    records=[]
    for i,f in enumerate(features):
        public=api.predict_from_features(f.numpy());validate_output(public,Path(api.__file__).parent)
        batched=format_heads(backend,arrays,i)
        error=max(abs(public[a]['probabilities'][k]-batched[a]['probabilities'][k]) for a in public for k in public[a]['probabilities'])
        if error>2e-5:raise AssertionError('Batch/public API differs')
        if any(public[a]['value']!=batched[a]['value'] for a in public):raise AssertionError('Threshold decisions differ')
        records.append(dict(image_id=ids[i],feature_shape=list(f.shape),dtype=str(f.dtype),
                            l2_norm=float(f.norm()),max_probability_difference=error,predictions=public))
    report=dict(status='real_historical_feature_real_head_contract_passed',records=records,
        feature_file=str(args.features.resolve()),feature_file_sha256=digest(args.features),
        heads={a:dict(file=r['file'],sha256=digest(Path(api.__file__).parent/r['file'])) for a,r in api._json('frozen_heads.json')['models'].items()},
        limits=['No original FashionIQ pixels on this host: no image encoder forward performed',
                'Legacy feature metadata omits pixel/transform/source provenance; not accepted for full experiment reuse',
                'No manually verified attribute labels: classification accuracy is not measured',
                'Historical training-feature encoder equivalence remains unverified'])
    write_json(args.output,report)
    print(json.dumps(dict(status=report['status'],features=len(records),shape=list(features.shape),
                         max_probability_difference=max(r['max_probability_difference'] for r in records),
                         output=str(args.output.resolve())),indent=2))


if __name__=='__main__':main()
