"""
metrics.py -- Quantitative evaluation of generated samples (research question 1).

Why we need this: "the samples look right" is not science. We want a NUMBER
that is small when generated samples follow the data distribution and large
when they don't. We use three complementary metrics:

1. Sliced Wasserstein distance (SWD)
   The Wasserstein (optimal transport) distance measures how much "work" it
   takes to move one distribution onto another. In 1D it is trivial to
   compute (sort both samples, average |x_(i) - y_(i)|^p). SWD projects the
   data onto many random directions and averages the 1D distances -- cheap,
   robust, well-defined even for disjoint supports.

2. MMD (maximum mean discrepancy) with a Gaussian kernel
   Compares all pairwise similarities within and across the two sample sets:
       MMD^2 = E k(x,x') + E k(y,y') - 2 E k(x,y).
   Zero iff the distributions are equal (for a characteristic kernel).
   Bandwidth is set by the median heuristic.

3. FID-style score for images
   FID = squared distance between Gaussian fits of FEATURES of real vs
   generated images: ||mu_r - mu_g||^2 + Tr(C_r + C_g - 2 (C_r C_g)^{1/2}).
   The standard version uses an ImageNet Inception net; for MNIST that is
   overkill and a black box -- we instead train our OWN small CNN classifier
   on MNIST and use its penultimate layer as the feature extractor.
   (We validate that it behaves sensibly: real-vs-real ~ 0, noise-vs-real huge.)

4. Nearest-neighbor memorization check
   A model that memorizes the training set gets perfect scores. We report the
   distance of each generated sample to its nearest training point; if these
   are much smaller than typical train-to-train nearest-neighbor distances,
   the model is copying, not generalizing.
"""

import numpy as np
import torch


# ----------------------------------------------------------------------------
# 1. Sliced Wasserstein distance
# ----------------------------------------------------------------------------
def sliced_wasserstein(x, y, n_projections=256, p=2, seed=0):
    """SWD_p between two sample sets x (N,D) and y (M,D). Returns a float.

    Implementation: project onto random unit vectors, sort, average the
    p-th power differences of the matched quantiles, then take the 1/p root.
    """
    x = torch.as_tensor(x, dtype=torch.float32).reshape(len(x), -1)
    y = torch.as_tensor(y, dtype=torch.float32).reshape(len(y), -1)
    n = min(len(x), len(y))
    d = x.shape[1]
    g = torch.Generator().manual_seed(seed)
    theta = torch.randn(d, n_projections, generator=g)
    theta = theta / theta.norm(dim=0, keepdim=True)    # unit directions
    xp = (x @ theta)                                   # (N, P) projections
    yp = (y @ theta)
    # matching quantiles = sorting; truncate to common size n
    xs, _ = torch.sort(xp[:n], dim=0)
    ys, _ = torch.sort(yp[:n], dim=0)
    swd = ((xs - ys).abs() ** p).mean() ** (1.0 / p)
    return float(swd)


# ----------------------------------------------------------------------------
# 2. MMD with Gaussian kernel (median-heuristic bandwidth)
# ----------------------------------------------------------------------------
def mmd_gaussian(x, y, max_samples=2000, seed=0):
    """Unbiased U-statistic MMD^2 estimate (may be negative). Subsamples for O(n^2) tractability."""
    g = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(x, dtype=torch.float32).reshape(len(x), -1)
    y = torch.as_tensor(y, dtype=torch.float32).reshape(len(y), -1)
    if len(x) > max_samples:
        x = x[torch.randperm(len(x), generator=g)[:max_samples]]
    if len(y) > max_samples:
        y = y[torch.randperm(len(y), generator=g)[:max_samples]]
    z = torch.cat([x, y], dim=0)
    d2 = torch.cdist(z, z) ** 2
    # median heuristic: bandwidth = median pairwise distance
    positive = d2[d2 > 0]
    if len(x) < 2 or len(y) < 2:
        raise ValueError("MMD requires at least two samples per set")
    if positive.numel() == 0:
        return 0.0
    sigma2 = positive.median()
    k = torch.exp(-d2 / (2 * sigma2))
    nx, ny = len(x), len(y)
    kxx = (k[:nx, :nx].sum() - nx) / (nx * (nx - 1))   # exclude diagonal
    kyy = (k[nx:, nx:].sum() - ny) / (ny * (ny - 1))
    kxy = k[:nx, nx:].mean()
    return float(kxx + kyy - 2 * kxy)


# ----------------------------------------------------------------------------
# 3. FID with a self-trained MNIST feature extractor
# ----------------------------------------------------------------------------
class MnistFeatureNet(torch.nn.Module):
    """Small CNN classifier; penultimate 64-d layer doubles as feature space."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(1, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(16, 32, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        )
        self.fc1 = torch.nn.Linear(32 * 7 * 7, 64)
        self.fc2 = torch.nn.Linear(64, 10)

    def features(self, x):
        h = self.conv(x).flatten(1)
        return torch.relu(self.fc1(h))

    def forward(self, x):
        return self.fc2(self.features(x))


def train_feature_net(x, y, epochs=2, batch_size=256, lr=1e-3, device="cpu", seed=0):
    """Train the classifier used as FID feature extractor. Returns the net."""
    torch.manual_seed(seed)
    net = MnistFeatureNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = torch.nn.CrossEntropyLoss()
    n = len(x)
    for ep in range(epochs):
        perm = torch.randperm(n)
        correct = 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x[idx].to(device), y[idx].to(device)
            logits = net(xb)
            loss = lossf(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            correct += (logits.argmax(1) == yb).sum().item()
        print(f"  feature-net epoch {ep + 1}: train acc {correct / n:.3f}")
    net.eval()
    return net


@torch.no_grad()
def fid_score(real, fake, feature_net, device="cpu", batch_size=512):
    """FID in the feature space of `feature_net` (Frechet distance formula)."""
    from scipy import linalg

    def feats(imgs):
        out = []
        for i in range(0, len(imgs), batch_size):
            out.append(feature_net.features(imgs[i:i + batch_size].to(device)).cpu())
        return torch.cat(out).numpy().astype(np.float64)

    fr, ff = feats(real), feats(fake)
    mu_r, mu_f = fr.mean(0), ff.mean(0)
    c_r = np.cov(fr, rowvar=False)
    c_f = np.cov(ff, rowvar=False)
    covmean = linalg.sqrtm(c_r @ c_f)
    covmean = covmean.real                       # numerical imaginary residue
    fid = ((mu_r - mu_f) ** 2).sum() + np.trace(c_r + c_f - 2 * covmean)
    return float(fid)


# ----------------------------------------------------------------------------
# 4. Nearest-neighbor memorization check
# ----------------------------------------------------------------------------
def nn_distance_check(train, generated, max_samples=1000, seed=0):
    """Return (median NN dist gen->train, median NN dist train->train).

    If the first is far BELOW the second, the model likely memorizes.
    Comparable values indicate healthy generalization.
    """
    g = torch.Generator().manual_seed(seed)
    tr = torch.as_tensor(train, dtype=torch.float32).reshape(len(train), -1)
    ge = torch.as_tensor(generated, dtype=torch.float32).reshape(len(generated), -1)
    if len(tr) > max_samples:
        tr = tr[torch.randperm(len(tr), generator=g)[:max_samples]]
    if len(ge) > max_samples:
        ge = ge[torch.randperm(len(ge), generator=g)[:max_samples]]
    d_gen = torch.cdist(ge, tr).min(dim=1).values.median()
    d_tt = torch.cdist(tr, tr)
    d_tt.fill_diagonal_(float("inf"))
    d_train = d_tt.min(dim=1).values.median()
    return float(d_gen), float(d_train)


if __name__ == "__main__":
    # SELF-TESTS -- the "done" criterion for this module
    torch.manual_seed(0)
    a = torch.randn(3000, 2)
    b = torch.randn(3000, 2)                    # same distribution
    c = torch.randn(3000, 2) + 3.0              # shifted distribution
    swd_same, swd_diff = sliced_wasserstein(a, b), sliced_wasserstein(a, c)
    mmd_same, mmd_diff = mmd_gaussian(a, b), mmd_gaussian(a, c)
    print(f"SWD same {swd_same:.4f}  vs diff {swd_diff:.4f}")
    print(f"MMD same {mmd_same:.5f}  vs diff {mmd_diff:.5f}")
    assert swd_same < 0.1 and swd_diff > 10 * swd_same
    assert mmd_same < 0.01 and mmd_diff > 10 * max(mmd_same, 1e-6)
    # cross-check SWD against the POT library if available
    try:
        import ot
        ref = ot.sliced_wasserstein_distance(a.numpy(), c.numpy(),
                                             n_projections=256, seed=0)
        print(f"POT reference SWD(a,c) = {ref:.4f}  (ours {swd_diff:.4f})")
        assert abs(ref - swd_diff) / ref < 0.15, "SWD disagrees with POT >15%"
    except ImportError:
        print("POT not installed; skipped cross-check")
    print("metrics self-tests passed")
