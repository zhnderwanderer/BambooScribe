import numpy as np
import pandas as pd

from bambooscribe.efe15k_bank import assignments, response_bank
from bambooscribe.efe15k_search import design, expressions, forward, BASE
from scripts.summarize_efe15k import weights


def test_response_formulas_symmetric_finite():
    z=np.array([[.6,.8,0],[.8,0,.6],[0.,0.,0.],[1.,0.,0.]])
    a,b=np.array([0,1,2]),np.array([1,2,3])
    x,y=(pd.DataFrame(response_bank(z,i,j)).add_prefix('mix_') for i,j in [(a,b),(b,a)])
    cols=expressions(list(x))
    m=design(x,cols)
    assert np.isfinite(m).all()
    np.testing.assert_allclose(m,design(y,cols))
    np.testing.assert_allclose(x.mix_cos,[.48,0,0])


def test_slip_groups_are_held_out_together():
    d=pd.DataFrame(dict(slip_id=np.arange(8).repeat(4),scribe_id=['a']*32))
    f=assignments(d,np.arange(28))
    assert np.all(f[28:]==-1)
    for k in range(7):
        assert len(set(f[4*k:4*k+4]))==1
    assert set(f)=={-1,0,1,2,3,4}


def test_conditional_forward_rejects_redundant_predictor():
    x=np.eye(18)
    x[:,2]=x[:,0]
    y=10*x[:,0]+x[:,3]
    labels=BASE+[f't{i}' for i in range(2,18)]
    a,b=forward([x.T@x+.002*np.eye(18)]*3,[x.T@y]*3,labels)
    assert a[:3]==BASE+['t3']
    assert len(set(a))==16
    assert len(b)==14


def test_single_slip_draws_not_squared():
    imgs=pd.DataFrame(dict(slip_id=['A','A','B','C'],scribe_id=['s','s','s','t'],split=['test']*4))
    w=weights(imgs,np.array([0,1,0]),np.array([1,3,2]),200)
    assert np.array_equal(w[:,0],w[:,1])
    assert w[:,0].max()==2
    assert w[:,2].max()==1
