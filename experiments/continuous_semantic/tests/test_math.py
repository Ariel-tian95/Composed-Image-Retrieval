import numpy as np
import pytest
from experiments.continuous_semantic.math_ops import *


def test_basis_and_overlap():
    a=np.eye(6,dtype='f')[:3]
    encoded=np.stack([a,a])
    b,s=concept_basis(encoded,4,.05)
    assert b.shape==(6,2)
    np.testing.assert_allclose(b.T@b,np.eye(2),atol=1e-6)
    assert np.linalg.norm(b.T@np.ones(6))<1e-6


def test_soft_gating_changes_continuously():
    e=np.eye(6,dtype='f');b=[e[:,:2],e[:,2:4]]
    d=np.array([[1,0,0,0,0,0],[0,0,1,0,0,0],[1,0,1,0,0,0]],'f')
    out,w=soft_direction(d,b)
    np.testing.assert_allclose(w,[[1,0],[0,1],[.5,.5]])
    np.testing.assert_allclose(out[2],d[2]*.5)
    assert not np.allclose(out[0],out[1])


def test_zero_and_complement():
    e=np.eye(8,dtype='f');b=[e[:,:2],e[:,1:3]];v=unit(np.ones((4,8)));d=np.random.default_rng(1).normal(size=v.shape).astype('f');delta,_=soft_direction(d,b)
    assert np.all(delta[:,3:]==0)
    np.testing.assert_array_equal(edit_visual(v,delta,0),v)
    q=unit(np.roll(v,1,axis=0)+d*.05)
    np.testing.assert_array_equal(query_edit(v,v,q,delta,0,'B'),q)
    np.testing.assert_allclose(query_edit(v,v,q,delta,0,'A'),unit(v+v))
    np.testing.assert_allclose(np.linalg.norm(edit_visual(v,delta,.5),axis=1),1,atol=1e-6)
    np.testing.assert_allclose(query_edit(v,v,q,delta,.5,'B'),unit(q+edit_visual(v,delta,.5)-v),atol=1e-6)


def test_no_hard_attribute_gate():
    e=np.eye(6,dtype='f');d=np.zeros((3,6),'f');out,w=soft_direction(d,[e[:,:2],e[:,2:4]])
    assert out.shape==d.shape and np.all(out==0) and np.all(w==0)
    assert np.isfinite(out).all()


def test_random_preserves_overlap_and_norm():
    e=np.eye(8,dtype='f');b=[e[:,:3],e[:,2:5]];rb=random_bases(b,17)
    for a,z in zip(b,rb):np.testing.assert_allclose(a.T@a,z.T@z,atol=1e-6)
    np.testing.assert_allclose(b[0].T@b[1],rb[0].T@rb[1],atol=1e-6)
    d=np.random.default_rng(4).normal(size=(20,8)).astype('f');x,_=soft_direction(d,b);y,_=soft_direction(d,rb)
    np.testing.assert_allclose(np.linalg.norm(match_norm(y,x),axis=1),np.linalg.norm(x,axis=1),atol=1e-6)


def test_slerp_and_ranks():
    e=np.eye(3,dtype='f');v=e[[0,1]];t=e[[1,1]]
    np.testing.assert_allclose(slerp(v,t,.5),[[2**-.5,2**-.5,0],[0,1,0]],atol=1e-6)
    g=np.stack([e[0],e[0],e[1]]);np.testing.assert_array_equal(ranks(e[[0,1]],g,np.array([1,2]),1),[2,1])


def test_bad_values_fail():
    with pytest.raises(ValueError):unit(np.zeros((2,3)))
    with pytest.raises(ValueError):ranks(np.eye(3),np.eye(3),np.array([1,2,3]))
    with pytest.raises(ValueError):match_norm(np.zeros((1,2)),np.ones((1,2)))
