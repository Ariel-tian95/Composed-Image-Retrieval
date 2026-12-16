import json
import numpy as np
import pytest
from pathlib import Path
from experiments.continuous_semantic.io_utils import read,save,digest
from experiments.continuous_semantic.visual_alignment import load_cache,diagnose,match_pairs,labels_of


def config():
    cfg=read(Path(__file__).parents[1]/'configs/protocol.json')
    cfg.update(concepts={'color':['black','white']},bootstrap=60,visual_pair_cap=4,visual_candidate_cap=10)
    return cfg


def fixture(tmp_path):
    cfg=config();space={'dim':4,'projection':'CLIP-final-shared'}
    rows=[dict(idx=i,item_ID=str(i),labels={'category':['shirt'],'color':[c],'sleeve_length':[s]}) for i,(c,s) in enumerate([('black','short sleeves'),('white','short sleeves'),('black','long sleeves'),('white','long sleeves'),('white','short sleeves')])]
    p=tmp_path/'labels.jsonl';p.write_text('\n'.join(json.dumps(r) for r in rows));e=np.eye(4,dtype='f');g=e[[0,1,0,1,1]];np.save(tmp_path/'feats.npy',g)
    save(tmp_path/'provenance.json',{'space':space,'labels':'iMaterialist-ground-truth','count':len(rows),'sha256':{f.name:digest(f) for f in (p,tmp_path/'feats.npy')}})
    return cfg,space,g


def test_verified_alignment_and_random(tmp_path):
    cfg,space,g=fixture(tmp_path);ids,l,g,source=load_cache(tmp_path,space,cfg['concepts']);e=np.eye(4,dtype='f');direction=(e[1]-e[0])/np.sqrt(2);b={'color':direction[:,None]};x={'color':np.stack([e[:2],e[:2]])}
    pairs=match_pairs(l,'color','black','white',cfg);assert len(pairs)==2 and len({i for p in pairs for i in p[:2]})==4
    result=diagnose(l,g,b,x,cfg)['contrasts']['color/black -> white'];assert result['n']==2 and result['forward_cosine']>0.99 and result['reverse_cosine']<-.99 and result['visual_projected_energy']>.99
    assert result['paired_difference_ci95']['forward_vs_reverse'][0]>1.9 and source['manifest_sha']


def test_bad_provenance(tmp_path):
    cfg,space,_=fixture(tmp_path);p=tmp_path/'feats.npy';p.write_bytes(b'bad')
    with pytest.raises(ValueError,match='checksum'):load_cache(tmp_path,space,cfg['concepts'])


def test_unmapped_multicolor_and_no_match():
    cfg=config();l=labels_of({'labels':{'category':['shirt'],'color':['black','pink']}},cfg['concepts']);assert l['color']==('black','unmapped:pink')
    l=[{'category':('shirt',),'color':('black',)},{'category':('shirt',),'color':('white',)}]
    assert not match_pairs(l,'color','black','white',cfg)
