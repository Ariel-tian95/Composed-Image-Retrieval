from pathlib import Path
import numpy as np
import pytest
from experiments.continuous_semantic.io_utils import CATS,read,save,array_save,digest,source_files,split
from experiments.continuous_semantic.math_ops import unit
from experiments.continuous_semantic.evaluate import Experiment,report,load_bundle


def bundle(path,positive):
    path.mkdir();cfg=read(Path(__file__).parents[1]/'configs/protocol.json');cfg.update(bootstrap=60,rank_cap=2,concepts={'color':['a','b'],'sleeve':['c','d']},counts={c:[36,108] for c in CATS},lambda_grid=[0,.5,1],slerp_grid=[.5],fallback_lambda=.5)
    e=np.eye(12,dtype='f');array_save(path/'bases.npz',color=e[:,:1],sleeve=e[:,1:2]);save(path/'spectra.json',{})
    for c in CATS:
        rng=np.random.default_rng(17);n=36;ids=[f'{c}-{i}' for i in range(108)];v=unit(np.tile(e[2],(n,1))+.1*rng.normal(size=(n,12)));dt=np.tile(e[0],(n,1));t=unit(np.tile(e[3],(n,1)));q=v.copy()
        target=unit(v+dt) if positive else -v
        decoys=unit(v+.03*rng.normal(size=v.shape))
        g=np.concatenate([v,target,decoys]);rows=[dict(id=f'{c}-{i}',cat=c,ref=ids[i],index=i,captions=['more red',''],split=split(ids[i],cfg)) for i in range(n)]
        array_save(path/f'{c}.npz',g=g,q=q,t=t,d=dt.astype('f'),targets=np.arange(n,2*n),indices=np.arange(n));save(path/f'{c}.json',{'ids':ids,'rows':rows})
    save(path/'manifest.json',{'kind':'synthetic','space':{'dim':12},'config':cfg,'source':source_files(),'files':{p.name:digest(p) for p in path.iterdir()}})


@pytest.mark.parametrize('positive',[True,False])
def test_end_to_end(tmp_path,positive):
    p=tmp_path/'prepared';o=tmp_path/'out';bundle(p,positive)
    with pytest.raises(ValueError):load_bundle(p)
    e=Experiment(p,o,allow_simulated=True);e.run();r=report(o)
    assert r['status']=='COMPLETE' and r['kind']=='synthetic'
    assert r['decisions']['B_controls']['run']==positive
    if positive:assert 'B_semantic_vs_B_random' in r['metrics'] and r['metrics']['B_semantic']['gain_pp'][0]>0
    else:
        assert 'B_random' not in r['metrics'] and r['metrics']['B_semantic']['gain_pp'][0]<=0
        for route in ('A','B'):
            chosen=r['decisions']['frozen'][route+'_plain']
            assert chosen['weight']==chosen['selection_best_weight'] and not chosen['fallback']
    assert (o/'query_ranks.csv').exists()
    e=Experiment(p,o,allow_simulated=True);e.run();assert report(o)['metrics']==r['metrics']


def test_corruption(tmp_path):
    p=tmp_path/'prepared';bundle(p,True)
    with (p/'dress.npz').open('ab') as f:f.write(b'bad')
    with pytest.raises(ValueError,match='checksum'):load_bundle(p,True)


def test_smoke_and_source_identity(tmp_path):
    p=tmp_path/'prepared';o=tmp_path/'out';bundle(p,True)
    e=Experiment(p,o,allow_simulated=True);assert all(v['unit_norm'] for v in e.smoke().values())
    manifest=read(p/'manifest.json');manifest['source']={};save(p/'manifest.json',manifest)
    with pytest.raises(ValueError,match='source changed'):load_bundle(p,True)


def test_fixed_and_plain_comparators(tmp_path):
    p=tmp_path/'prepared';o=tmp_path/'out';bundle(p,True);e=Experiment(p,o,allow_simulated=True);e.run();r=report(o)
    assert 'A_plain' in r['search'] and 'A_semantic_vs_A_plain' in r['metrics']
    for route in ('A','B'):
        assert route+'_semantic_fixed_vs_'+route+'_plain_fixed' in r['metrics']
        assert r['conclusions'][route]['plain_comparison'] is not None
    assert r['decisions']['fixed_parameters']['lambda']==.25
    assert r['geometry']['visual_alignment']['status']=='NOT_EVALUATED'
    for name in ('A_plain','B_plain','A_semantic','B_semantic'):
        for c in CATS:np.testing.assert_array_equal(e.held[name+'_fixed'][c],e.trial(name,'eval',.25)[c])


def test_mechanism_requires_plain_interval(tmp_path):
    p=tmp_path/'prepared';o=tmp_path/'out';bundle(p,True);e=Experiment(p,o,allow_simulated=True);e.run()
    doc=read(o/'results.json');m=doc['metrics']['B_semantic_vs_B_plain'];m['gain_pp'][0]=1;m['ci95'][0]=[-1,3];save(o/'results.json',doc)
    r=report(o);assert r['conclusions']['B']['beats_independently_tuned_plain'] is False and r['conclusions']['B']['semantic_specificity'] is False


@pytest.mark.parametrize('route',['A','B'])
def test_plain_best_zero_semantic_confirmation(route):
    from experiments.continuous_semantic.evaluate import freeze_weight
    rows=[{'weight':0,'recall':[28,49],'gain_r10_pp':0},
          {'weight':.25,'recall':[27,50],'gain_r10_pp':-1},
          {'weight':.5,'recall':[26,51],'gain_r10_pp':-2}]
    cfg={'fallback_lambda':.25}
    plain=freeze_weight(route+'_plain',rows,cfg)
    sem=freeze_weight(route+'_semantic',rows,cfg)
    assert plain=={'weight':0,'selection_best_weight':0,'selection_positive':False,'fallback':False}
    assert sem=={'weight':.25,'selection_best_weight':0,'selection_positive':False,'fallback':True}


@pytest.mark.parametrize('route',['A','B'])
def test_plain_selection_tie_break(route):
    from experiments.continuous_semantic.evaluate import freeze_weight
    rows=[{'weight':0,'recall':[28,49],'gain_r10_pp':0},
          {'weight':.1,'recall':[28,50],'gain_r10_pp':0},
          {'weight':.25,'recall':[28,50],'gain_r10_pp':0}]
    assert freeze_weight(route+'_plain',rows,{'fallback_lambda':.25})['weight']==.1
    rows[1]['recall']=[29,48];rows[1]['gain_r10_pp']=1
    assert freeze_weight(route+'_plain',rows,{'fallback_lambda':.25})['weight']==.1


@pytest.mark.parametrize('case',['unlisted','missing','tampered','valid'])
def test_visual_diagnostic_manifest(tmp_path,case):
    p=tmp_path/'prepared';bundle(p,True)
    f=p/'visual_alignment.json';save(f,{'status':'NOT_EVALUATED','reason':'test'})
    m=read(p/'manifest.json')
    if case!='unlisted':
        m['files'][f.name]=digest(f);save(p/'manifest.json',m)
    if case=='missing':f.unlink()
    if case=='tampered':save(f,{'status':'POSITIVE'})
    if case=='valid':
        e=Experiment(p,tmp_path/'out',allow_simulated=True);e.stage_geometry()
        assert e.result['geometry']['visual_alignment']['reason']=='test'
    else:
        with pytest.raises(ValueError,match='visual alignment manifest mismatch|bundle checksum'):load_bundle(p,True)


def test_visual_diagnostic_added_after_load(tmp_path):
    p=tmp_path/'prepared';bundle(p,True);e=Experiment(p,tmp_path/'out',allow_simulated=True)
    save(p/'visual_alignment.json',{'status':'POSITIVE'})
    with pytest.raises(ValueError,match='visual alignment manifest mismatch'):e.stage_geometry()
