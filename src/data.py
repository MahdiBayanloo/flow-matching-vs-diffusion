"""
data.py -- Dataset loading for the generative-modeling project.

Three datasets, all returned as float32 torch tensors, standardized so that
training is stable and the same network hyperparameters work everywhere:

  1. "moons"       : sklearn two-moons, a classic 2D toy with curved structure.
  2. "double_well" : samples of Brownian dynamics dX = -grad V(X) dt + sqrt(2/beta) dW
                     in a 2D double-well potential (same construction as the
                     course notebooks 02_sde / 03_sde_sampling).
  3. "mnist"       : 28x28 grayscale digits, scaled to [-1, 1].

Standardization note:
  For the 2D sets we subtract the mean and divide by the std of the training
  split (computed on train only, applied to val -- this avoids information
  leaking from validation into training). For MNIST the conventional scaling
  x -> 2x - 1 maps pixels from [0,1] to [-1,1], which matches the range of the
  Gaussian prior the generative models start from.
"""

import numpy as np
import torch
from sklearn.datasets import make_moons


# ----------------------------------------------------------------------------
# 2D double-well: sample Brownian dynamics with Euler-Maruyama
# ----------------------------------------------------------------------------
def _double_well_potential_grad(x):
    """Gradient of V(x, y) = (x^2 - 1)^2 + 2 y^2.

    V has two minima at (-1, 0) and (+1, 0), so the invariant (Boltzmann)
    density exp(-beta V) has two well-separated modes -- a good stress test
    for generative models, which must learn to split probability mass.
    """
    dVdx = 4.0 * x[:, 0] * (x[:, 0] ** 2 - 1.0)
    dVdy = 4.0 * x[:, 1]
    return np.stack([dVdx, dVdy], axis=1)


def sample_double_well(n_samples, beta=3.0, dt=0.01, n_burnin=2000, seed=0):
    """Sample the invariant density of the SDE  dX = -grad V dt + sqrt(2/beta) dW.

    Euler-Maruyama scheme (course notebook 02_sde):
        X_{k+1} = X_k - grad V(X_k) * dt + sqrt(2 dt / beta) * xi_k,
    with xi_k ~ N(0, I). We run many independent walkers in parallel and take
    their positions after a burn-in period, by which time they are
    (approximately) distributed according to exp(-beta V)/Z.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_samples, 2)) * 0.5  # random initial positions
    coef = np.sqrt(2.0 * dt / beta)
    for _ in range(n_burnin):
        x = x - _double_well_potential_grad(x) * dt \
              + coef * rng.standard_normal(x.shape)
    return x.astype(np.float32)


# ----------------------------------------------------------------------------
# Public loader
# ----------------------------------------------------------------------------
def load_2d(name, n_samples=10000, seed=0, val_fraction=0.1):
    """Return (train, val, mean, std) for a 2D dataset.

    train/val are standardized torch tensors of shape (N, 2).
    mean/std are kept so generated samples can be mapped back to data units.
    """
    if name == "moons":
        x, _ = make_moons(n_samples=n_samples, noise=0.08, random_state=seed)
        x = x.astype(np.float32)
    elif name == "double_well":
        x = sample_double_well(n_samples, seed=seed)
    else:
        raise ValueError(f"unknown 2D dataset: {name}")

    # shuffle, then split BEFORE computing statistics (no leakage)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    x = x[perm]
    n_val = int(len(x) * val_fraction)
    x_val, x_train = x[:n_val], x[n_val:]

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std

    return (torch.from_numpy(x_train), torch.from_numpy(x_val),
            torch.from_numpy(mean), torch.from_numpy(std))


def load_mnist(root="./mnist_data", train=True, n_samples=None, seed=0):
    """Return MNIST images as a tensor of shape (N, 1, 28, 28) scaled to [-1, 1].

    n_samples=None loads the full split (60k train / 10k test);
    an integer subsamples uniformly at random (used for quick CPU runs).
    """
    from torchvision import datasets, transforms
    ds = datasets.MNIST(root=root, train=train, download=True,
                        transform=transforms.ToTensor())
    x = ds.data.float().unsqueeze(1) / 255.0   # (N,1,28,28) in [0,1]
    x = 2.0 * x - 1.0                          # -> [-1,1]
    y = ds.targets
    if n_samples is not None and n_samples < len(x):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(x), generator=g)[:n_samples]
        x, y = x[idx], y[idx]
    return x, y


if __name__ == "__main__":
    # quick self-check: load and plot all datasets
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, name in zip(axes[:2], ["moons", "double_well"]):
        tr, va, mu, sd = load_2d(name)
        ax.scatter(tr[:, 0], tr[:, 1], s=2, alpha=0.4)
        ax.set_title(f"{name}  (train n={len(tr)}, standardized)")
        ax.set_aspect("equal")
        print(f"{name}: train {tuple(tr.shape)}, val {tuple(va.shape)}, "
              f"mean~{tr.mean(0).numpy().round(3)}, std~{tr.std(0).numpy().round(3)}")
    try:
        x, y = load_mnist(n_samples=16)
        grid = x[:16].reshape(4, 4, 28, 28).permute(0, 2, 1, 3).reshape(112, 112)
        axes[2].imshow(grid, cmap="gray")
        axes[2].set_title(f"MNIST sample (range [{x.min():.1f},{x.max():.1f}])")
        print(f"mnist: {tuple(x.shape)}, range [{x.min():.2f}, {x.max():.2f}]")
    except Exception as e:
        axes[2].set_title(f"MNIST unavailable: {e}")
        print("MNIST load failed:", e)
    plt.tight_layout()
    plt.savefig("results/figures/data_check.png", dpi=120)
    print("saved results/figures/data_check.png")
