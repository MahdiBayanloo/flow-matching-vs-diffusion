import math
import pytest
import torch
from src.data import load_2d
from src.models import MLP, UNet
from src.flow_matching import flow_matching_loss, sample_ode
from src.ddpm import DDPM
from src.metrics import sliced_wasserstein, mmd_gaussian
from src.train import train, set_seed


def test_data_split():
    x, y, mean, std = load_2d('moons', n_samples=500)
    assert x.shape == (450, 2) and y.shape == (50, 2)
    assert torch.allclose(x.mean(0), torch.zeros(2), atol=1e-6)
    assert torch.allclose(x.std(0, unbiased=False), torch.ones(2), atol=1e-6)


@pytest.mark.parametrize('model,x', [(MLP(2, 16, 2), torch.randn(4, 2)),
                                    (UNet(8), torch.randn(4, 1, 28, 28))])
def test_model_shapes(model, x):
    assert model(x, torch.rand(4)).shape == x.shape


@pytest.mark.parametrize('method', ['FM', 'DDPM'])
def test_train_and_sample(method):
    set_seed(3)
    model = MLP(2, 16, 2)
    ddpm = DDPM(1000)
    loss = flow_matching_loss if method == 'FM' else ddpm.loss
    history = train(model, torch.randn(64, 2), loss, epochs=2, batch_size=16)
    assert len(history) == 2 and all(math.isfinite(v) for v in history)
    frames = []
    sampler = sample_ode if method == 'FM' else ddpm.sample
    output = sampler(model, 12, (2,), n_steps=5, callback=lambda i, x: frames.append(x))
    assert len(frames) == 6 and torch.equal(frames[-1], output)
    assert output.shape == (12, 2) and torch.isfinite(output).all()
    with pytest.raises(ValueError):
        sampler(model, 12, (2,), n_steps=0)


def test_metrics():
    a = torch.randn(128, 2)
    assert sliced_wasserstein(a, a) == 0
    assert sliced_wasserstein(a, a + 3) > 1
    assert mmd_gaussian(a, a + 3) > mmd_gaussian(a, a)
    assert mmd_gaussian(torch.zeros(3, 2), torch.zeros(3, 2)) == 0


def test_schedule():
    ddpm = DDPM()
    assert torch.all(ddpm.alphabar[1:] < ddpm.alphabar[:-1])
    assert ddpm.alphabar[-1] < 0.001


def test_configuration_guard(tmp_path):
    from argparse import Namespace
    from src.run_utils import guard_run
    args = Namespace(outdir=str(tmp_path), seed=0, epochs=2, method='fm')
    guard_run(tmp_path, 'test', args, ignore=('method',))
    args.method = 'ddpm'
    guard_run(tmp_path, 'test', args, ignore=('method',))
    args.epochs = 3
    with pytest.raises(ValueError):
        guard_run(tmp_path, 'test', args, ignore=('method',))


def test_periodic_encoding():
    import numpy as np
    from experiments.periodic_angles import encode, decode, wrap, hist
    a = np.array([[np.pi-.01, -np.pi+.02], [0.2, 1.0]])
    assert np.max(np.abs(wrap(decode(encode(a))-a))) < 1e-6
    assert np.isclose(hist(a).sum(), 1)
