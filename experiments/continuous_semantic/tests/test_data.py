import json
import numpy as np
import pytest
from experiments.continuous_semantic.io_utils import metadata,split,verify_features,save
from experiments.continuous_semantic.evaluate import clustered,hits


def test_metadata_keeps_blank_clause_and_same_ref_split(tmp_path):
    cfg={'counts':{'dress':[4,5]},'seed':20261215,'selection_fraction':.4}
    names=[str(i) for i in range(200)];a=next(x for x in names if split(x,cfg)=='select');b=next(x for x in names if split(x,cfg)=='eval');other=[x for x in names if x not in (a,b)][:3]
    ids=[a,b,*other];caps=[dict(candidate=r,target=other[i%3],captions=['','more blue'] if i==0 else ['longer','more formal']) for i,r in enumerate([a,a,b,b])]
    save(tmp_path/'image_splits/split.dress.val.json',ids);save(tmp_path/'captions/cap.dress.val.json',caps)
    _,rows,targets=metadata(tmp_path,'dress',cfg)
    assert len(rows)==4 and rows[0]['captions'][0]=='' and rows[0]['split']==rows[1]['split']
    assert all('target' not in r for r in rows)
    caps[0]['captions']=['',''];save(tmp_path/'captions/cap.dress.val.json',caps)
    with pytest.raises(ValueError):metadata(tmp_path,'dress',cfg)


def test_bad_space_shape():
    with pytest.raises(ValueError):verify_features(np.ones((4,3)),(4,3))


def test_cluster_shared_references_and_percent():
    d={'dress':np.array([[100,0],[-100,0]]),'shirt':np.array([[-100,0],[100,0]]),'toptee':np.array([[0,0],[0,0]])};refs={k:['a','b'] for k in d}
    np.testing.assert_allclose(clustered(d,refs,17,100),[[0,0],[0,0]])
    np.testing.assert_allclose(hits(np.array([[1,100],[20,60]])),[[50,50],[0,50]])
