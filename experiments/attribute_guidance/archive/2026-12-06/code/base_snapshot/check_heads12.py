"""Actual memberb A/B on legacy image features; no labels or accuracy claim."""
import argparse
import json
from pathlib import Path
import torch
from heads12 import Heads12

def main():
    p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2)
    features=torch.load(a.features,weights_only=True,map_location='cpu')['features'][:3].clone();result={}
    for variant in ('A','B'):
        out=Heads12(a.package,variant).predict(features)
        result[variant]=dict(heads=len(out),outputs=sum(len(r['attribute_names']) for r in out.values()),trained=sum(sum(r['trained_class_mask']) for r in out.values()),
                             reliable_without_new_cutoffs=sum(int(r['reliable_mask'].sum()) for r in out.values()),kind='real_frozen_heads_real_legacy_features_no_accuracy')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
