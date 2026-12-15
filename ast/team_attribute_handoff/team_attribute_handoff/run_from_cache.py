"""Run one category with existing full-gallery scores and features."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from attribute_fusion import run_category, team_scores, summarize, verify_checkpoint

def load(path):
    return np.load(path, allow_pickle=False).astype(np.float32, copy=False)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--category', choices=['dress','shirt','toptee'])
    p.add_argument('--gallery'); p.add_argument('--gallery-ids'); p.add_argument('--captions')
    p.add_argument('--checkpoint'); p.add_argument('--repo',help='Original Context-I2W source directory containing model/')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    for k in ['team-score','visual-score','e1a','crop','attr','vlm-query','mix','text']:
        p.add_argument('--'+k)
    p.add_argument('--out',default='attribute_fusion_results');p.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    if a.summarize:
        summarize(a.out);return
    if not all([a.category,a.gallery,a.gallery_ids,a.captions,a.checkpoint]):
        p.error('Provide category, gallery, gallery-ids, captions, checkpoint.')
    G=load(a.gallery);ids=read(a.gallery_ids);caps=read(a.captions);scores={}
    if a.team_score:scores['team']=load(a.team_score)
    if a.visual_score:scores['visual']=load(a.visual_score)
    if all([a.e1a,a.crop,a.attr]):
        for k,v in team_scores(load(a.e1a),load(a.crop),load(a.attr),G,load(a.vlm_query) if a.vlm_query else None).items():scores.setdefault(k,v)
    if not scores:p.error('Provide full team/visual score matrices, or all three component matrices (optionally VLM query features).')
    model=None;mix=load(a.mix) if a.mix else None;text=load(a.text) if a.text else None
    if mix is None and text is None:
        if not a.repo:p.error('Provide --repo for text encoding, or cached --mix / --text.')
        verify_checkpoint(a.checkpoint)
        sys.path.insert(0,str(Path(a.repo).resolve()))
        # Compatibility with the original repository's legacy pkg_resources import.
        import types,packaging,packaging.version
        try:import pkg_resources
        except ImportError:
            pkg_resources=types.ModuleType('pkg_resources');sys.modules['pkg_resources']=pkg_resources
        if not hasattr(pkg_resources,'packaging'):pkg_resources.packaging=packaging
        from model.model import build_model
        ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        model=build_model({k.removeprefix('module.'):v for k,v in ck['state_dict'].items()}).float().eval().to(a.device);del ck
    run_category(a.category,G,ids,caps,scores,model=model,mix_features=mix,text_features=text,checkpoint=a.checkpoint,out=a.out)

if __name__=='__main__':main()
