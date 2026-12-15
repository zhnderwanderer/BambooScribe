"""Tests for independent MDR-style approximation. No access to actual glyphs or test scores."""
import numpy as np
import torch
from torch.nn import functional as F

from bambooscribe.mdr_model import MDRApprox, angular_loss, DualSparseECA
from bambooscribe.mdr_train import pair_indices, score, as_input, augment, SIZE

def test_arc_margin_and_gradients():
    cos=torch.tensor([[.5,0.,-.5],[0.,.35,-.8]],requires_grad=True)
    y=torch.tensor([0,1])
    assert torch.allclose(angular_loss(cos,y,None,0),F.cross_entropy(20*cos,y))
    expected=cos.detach().clone()
    expected[range(2),y]=torch.cos(torch.acos(expected[range(2),y])+.25)
    loss=angular_loss(cos,y,None)
    torch.testing.assert_close(loss,F.cross_entropy(20*expected,y))
    loss.backward()
    assert torch.isfinite(cos.grad).all()

def test_sparse_gates_are_dual_and_local():
    layer=DualSparseECA(3)
    with torch.no_grad():
        layer.gates.weight.fill_(1.)
        layer.gates.bias.fill_(-.5)
    q=torch.tensor([[0.,0.,1.,0.,0.]])
    p=torch.zeros_like(q)
    assert layer(q,p)[0,0]==0
    assert torch.all(layer(q,p)[0,1:4]>0)
    torch.testing.assert_close(layer(q,p)+layer(p,q),layer(q,q))

def test_routing_and_control():
    torch.manual_seed(133)
    model=MDRApprox().eval()
    x=as_input(torch.randint(0,255,(3,SIZE,SIZE),dtype=torch.uint8))
    emb,cos,alpha,gates=model(x)
    torch.testing.assert_close(alpha.sum(1),torch.ones(3))
    torch.testing.assert_close(emb.norm(dim=1),torch.ones(3))
    assert not torch.allclose(alpha[0],alpha[1]) and len(gates)==3
    assert cos.shape==(3,11)
    emb.square().sum().backward()
    assert model.router[0].weight.grad is not None
    assert model.attn[0].gates.weight.grad is not None
    _,_,fixed,gates=model(x,False,False)
    assert not gates
    torch.testing.assert_close(fixed,torch.full_like(fixed,1/3))

def test_matchers_symmetric_and_partition_scoped():
    pairs=(np.array([2,4]),np.array([4,7]),np.array([0,1]))
    a,b,y=pair_indices(np.array([2,4,7]),pairs)
    z=np.array([[0,1],[1,0],[1,0]])
    v=np.array([[.3,.7],[.9,.1],[.1,.9]])
    s=score((z,v),(a,b,y))
    np.testing.assert_allclose(s['cosine'],[0,1])
    np.testing.assert_allclose(s['posterior'],[.34,.18])
    for key in s:np.testing.assert_allclose(s[key],score((z,v),(b,a,y))[key])
    with np.testing.assert_raises(AssertionError):
        pair_indices(np.array([2,3,7]),pairs)

def test_augmentation_does_not_modify_cached_input():
    pix=torch.full((20,SIZE,SIZE),200,dtype=torch.uint8)
    out=augment(pix,np.random.default_rng(41))
    assert out.shape==(20,1,SIZE,SIZE)
    assert (pix==200).all()
