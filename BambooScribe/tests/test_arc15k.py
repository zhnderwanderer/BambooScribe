"""ArcFace convention, label isolation, and background controls."""
import numpy as np
import pandas as pd
import torch
from bambooscribe.arc_head import arc_logits, SCALE, tasks, pair_features
from bambooscribe.arc_pairs import components
from bambooscribe.arc_search import merge
from bambooscribe.arc_views import view
from bambooscribe.arc_intervene import modify
from gpu4060.build import binary


def test_margin_changes_only_targets():
    v=torch.tensor([[.8,.2],[-.2,-.99]],requires_grad=True)
    y=torch.tensor([0,1])
    assert torch.equal(arc_logits(v,y,0),SCALE*v)
    out=arc_logits(v,y,.25)/SCALE
    torch.testing.assert_close(out[0,0],torch.cos(torch.acos(v[0,0])+.25))
    assert out[1,1]<v[1,1]
    torch.testing.assert_close(out[[0,1],[1,0]],v[[0,1],[1,0]])
    out.sum().backward()
    assert torch.isfinite(v.grad).all()


def test_fold_and_edge_isolation():
    fold=np.array([0,0,1,2,3,4,-1,-1])
    a=np.array([0,0,1,3,4])
    b=np.array([1,2,3,4,5])
    visited=[]
    for i,j,loc,fit in tasks(fold,a,b):
        visited.extend(loc)
        assert not set(fold[fit]) & {-1,i,j}
    assert sorted(visited)==list(range(len(a)))
    ids,y=components(len(fold),(a,b,np.ones_like(a)),np.array([0,2,3,4,5]))
    np.testing.assert_array_equal(ids,[0,2,3,4,5])
    assert y[0]==y[1] and y[0]!=y[2] and y[2]==y[3]==y[4]


def test_no_ink_in_background_and_ink_preserved():
    x=np.random.default_rng(45).integers(180,240,size=(224,224),dtype='uint8')
    x[60:160,90:100]=20
    m=binary(x)
    assert m.sum()==1000
    bg=view(x,'paper',0)
    assert bg.min()>=180
    np.testing.assert_array_equal(bg,view(x,'paper',0))
    np.testing.assert_array_equal(view(x,'binary',0)==0,m)
    for change in [view(x,'flat',0),modify(x,'median'),modify(x,'smooth')]:
        np.testing.assert_array_equal(change[m],x[m])
    assert np.all(view(x,'flat',0)[~m]==224)


def test_pair_symmetry_and_design():
    torch.manual_seed(1)
    x=torch.randn(5,3,4)
    state={'mean':torch.zeros(3,4),'proj':torch.randn(6,12),
           'centers':torch.nn.functional.normalize(torch.randn(3,6))}
    a=np.array([0,1,2])
    b=np.array([1,3,4])
    q=pair_features(state,x,a,b)
    np.testing.assert_allclose(q,pair_features(state,x,b,a))
    combined=merge(q,pd.DataFrame({'pixel_background':[.1]*3,'mix_cos':[.5]*3}))
    assert not any('background' in name for name in combined)
    np.testing.assert_allclose(combined.mix_cos,q.posterior)
    np.testing.assert_allclose(combined.mix_overlap,q.cos)
    np.testing.assert_allclose(combined.old_mix_cos,.5)
