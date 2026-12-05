import numpy as np
import torch
from geometry import dihedral, wrap
from benchmark import Field, twrap, wrapped_score, metrics, sample


def test_wrap():
    x=np.array([-3.2,0,3.2]); np.testing.assert_allclose(wrap(x+2*np.pi),wrap(x))


def test_dihedral():
    x=np.array([[0,1,0],[0,0,0],[1,0,0],[1,0,1]],float)
    assert np.isclose(dihedral(x),np.pi/2)
    y=x.copy(); y[0]+=np.array([4,0,0])
    assert np.isclose(dihedral(y,np.eye(3)*4),dihedral(x))


def test_score_and_periodicity():
    d=torch.tensor([[0.3,-0.5]],dtype=torch.float64); s=torch.tensor([[0.2]],dtype=torch.float64)
    torch.testing.assert_close(wrapped_score(d,s),-d/s.square())
    torch.testing.assert_close(wrapped_score(d+2*np.pi,s),wrapped_score(d,s))
    m=Field(); t=torch.ones(1,1); d=d.float()
    torch.testing.assert_close(m(d,t),m(d+2*np.pi,t),atol=1e-6,rtol=1e-5)


def test_metrics():
    a=np.random.default_rng(1).uniform(-np.pi,np.pi,(200,2))
    assert max(metrics(a,a).values())<1e-10


def test_samplers():
    for method in ('flow','diffusion'):
        x=sample(Field(),method,10,5,7,'cpu')
        assert x.shape==(10,2) and np.isfinite(x).all()
        assert (x>=-np.pi).all() and (x<np.pi).all()
