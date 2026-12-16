"""Mocked encoder integration with genuine staged cache contract, not actual CLIP inference."""
import sys
from types import ModuleType
import numpy as np
import pytest
from experiments.continuous_semantic.io_utils import CATS,CHECKPOINT,read,save,array_save,digest,split
from experiments.continuous_semantic.math_ops import unit
from experiments.continuous_semantic import prepare as prep


def fixture(tmp_path):
    root=tmp_path/'fashion';cfg=read(prep.Path(__file__).parents[1]/'configs/protocol.json');cfg['counts']={c:[4,6] for c in CATS}
    for c in CATS:
        allids=[f'{c}-x{i}' for i in range(200)];a=next(x for x in allids if split(x,cfg)=='select');b=next(x for x in allids if split(x,cfg)=='eval');ids=[a,b,*[x for x in allids if x not in [a,b]][:4]]
        caps=[dict(candidate=ids[i%2],target=ids[i+2],captions=['','more blue'] if i==0 else ['less formal','has white and long sleeves']) for i in range(4)]
        save(root/'image_splits'/f'split.{c}.val.json',ids);save(root/'captions'/f'cap.{c}.val.json',caps)
        p=root/'visual'/c;g=np.eye(768,dtype='f')[:6];q=g[:4];array_save(p/'features.npz',G=g,Q=q)
        save(p/'meta.json',dict(version='staged_team_v1',clip_commit='a81192007981bf547b5966e06c1d95e79628af1f',team_commit='c17af8ab538b634efe5a9c7f48cad6b0c645f6f6',checkpoint_sha=CHECKPOINT,category=c,ids=ids,caps=caps,feature_sha=digest(p/'features.npz')))
    return root,cfg


def test_staged_adapter_alignment(tmp_path):
    root,cfg=fixture(tmp_path);ids,rows,y=prep.metadata(root,'dress',cfg);g,q,src=prep.cache_arrays(root,'dress',ids,rows,y)
    assert g.shape==(6,768) and q.shape==(4,768)
    rows[0]['captions']=['changed','text']
    with pytest.raises(ValueError,match='metadata mismatch'):prep.cache_arrays(root,'dress',ids,rows,y)


@pytest.mark.parametrize("missing_imat", [False, True])
def test_prepare_no_images_no_heads(tmp_path,monkeypatch,missing_imat):
    root,cfg=fixture(tmp_path);ck=tmp_path/'fake.pt';ck.write_bytes(b'fake checkpoint')
    monkeypatch.setattr(prep,'upstream_check',lambda:None)
    monkeypatch.setattr(prep,'runtime_check',lambda device:{'device':device,'mock':True})
    real_digest=prep.digest;monkeypatch.setattr(prep,'digest',lambda p:CHECKPOINT if p==ck else real_digest(p))
    m=ModuleType('experiments.attribute_delta.prepare_features');core=ModuleType('experiments.attribute_delta.core');core.SPACE={'dim':768,'projection':'CLIP-final-shared','checkpoint':CHECKPOINT}
    called=[]
    class Fake:
        def __init__(self,*args):pass
        def text(self,strings):
            called.extend(strings)
            import hashlib
            return unit(np.stack([np.random.default_rng(int(hashlib.sha256(s.encode()).hexdigest()[:8],16)).normal(size=768) for s in strings]))
        def gallery(self,*args):raise AssertionError('image encoding not allowed')
        def context(self,*args):raise AssertionError('context encoding not allowed')
    m.Frozen=Fake;m.files=lambda *args: (_ for _ in ()).throw(AssertionError('unexpected image access'))
    monkeypatch.setitem(sys.modules,m.__name__,m);monkeypatch.setitem(sys.modules,core.__name__,core)
    out=tmp_path/'prepared';manifest=prep.prepare(root,root,ck,out,cfg,imat=tmp_path/'missing_imat' if missing_imat else None)
    assert manifest['kind']=='formal' and len(manifest['files'])==(9 if missing_imat else 8)
    if missing_imat:assert read(out/'visual_alignment.json')['status']=='NOT_EVALUATED'
    assert any('more blue' in x for x in called) and any('has white and long sleeves and less formal' in x for x in called)
    # Fake encoder bundle is created only in pytest temporary directory, never delivered.
    with np.load(out/'dress.npz') as z:assert z['d'].shape==(4,768)


def test_no_cache_no_automatic_encode(tmp_path,monkeypatch):
    root,cfg=fixture(tmp_path);ck=tmp_path/'fake.pt';ck.write_bytes(b'fake')
    monkeypatch.setattr(prep,'upstream_check',lambda:None);monkeypatch.setattr(prep,'digest',lambda p:CHECKPOINT)
    (root/'visual'/'dress'/'meta.json').unlink()
    with pytest.raises(ValueError,match='no automatic image encoding'):prep.preflight(root,root,ck,cfg)


def test_optional_e6_scores(tmp_path):
    root,cfg=fixture(tmp_path);p=root/'visual'/'dress';m=read(p/'meta.json');ids,rows,targets=prep.metadata(root,'dress',cfg)
    with np.load(p/'features.npz') as z:g=z['G'];q=z['Q']
    visual=np.zeros((4,6),dtype='f');visual[np.arange(4),targets]=1
    array_save(p/'features.npz',G=g,Q=q,visual=visual);m['feature_sha']=digest(p/'features.npz');save(p/'meta.json',m)
    _,_,_,rr=prep.cache_arrays(root,'dress',ids,rows,targets,with_e6=True)
    np.testing.assert_array_equal(rr,np.ones(4,dtype=int))


def test_prepare_rejects_nonempty_unsealed_output(tmp_path):
    out=tmp_path/'prepared';out.mkdir();save(out/'visual_alignment.json',{'status':'POSITIVE'})
    with pytest.raises(ValueError,match='not empty'):
        prep.prepare(tmp_path,tmp_path,tmp_path/'not-needed.pt',out,{})
