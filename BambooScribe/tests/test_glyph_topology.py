"""Topology conventions, graph induction and device-independent feature checks."""
import numpy as np
from PIL import Image
from skimage.measure import euler_number

from bambooscribe.glyph_topology import betti, describe, local_euler
from bambooscribe.topology_model import GraphProfile, transition


def test_complement_connectivity_and_cropped_euler():
    mask = np.zeros((64,64),bool)
    mask[12:52,12:52] = True
    mask[20:42,20:42] = False
    assert betti(mask) == (1,1)
    assert betti(np.eye(8,dtype=bool)) == (1,0)
    assert betti(np.zeros_like(mask)) == (0,0)
    for image in (mask,~mask,mask.T):
        last = local_euler(image)[-96:].reshape(12,8)
        assert np.argmax(last.sum(axis=1))-3 == euler_number(image,connectivity=2)


def test_ink_inversion_and_finite_walk(tmp_path):
    bitmap = np.full((224,224),255,np.uint8)
    bitmap[30:190,105:112]=0
    bitmap[62:70,33:188]=0
    paths = [tmp_path/"original.png",tmp_path/"inverse.png"]
    for image,path in zip((bitmap,255-bitmap),paths):
        Image.fromarray(image).save(path)
    for a,b in zip(describe(paths[0]),describe(paths[1])):
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a,b)


def test_inductive_graph_and_symmetric_conflict():
    rng=np.random.default_rng(11)
    raw=rng.normal(size=(15,20))
    matrix=transition(raw @ raw.T,3,exclude_self=True)
    np.testing.assert_allclose(matrix.sum(axis=1),1)
    assert not matrix.diagonal().any()
    config=dict(names=["x"],bandwidth=0,ridge=2,exponent=1,k=3,steps=3,mix=.2,conflict=4)
    pairs=(np.array([0,2,4,6,8,0]),np.array([1,3,5,7,9,2]),np.array([1,1,1,1,1,0]))
    model=GraphProfile(config).fit({"x":raw[:10]},pairs)
    assert model.forbidden.sum()==2 and model.forbidden[0,1]==1
    small=model.comparison({"x":raw[10:12]},[0],[1])
    large=model.comparison({"x":raw[10:]},[1],[0])
    np.testing.assert_allclose(small,large,atol=1e-7)
    assert 0<=small[0,2]<=1
