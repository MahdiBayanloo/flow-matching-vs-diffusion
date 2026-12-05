"""
ddpm.py -- Denoising Diffusion Probabilistic Model (Ho et al. 2020),
matching course notebook 11_ddpm.

THE IDEA
--------
Forward (fixed, no learning): gradually destroy data with Gaussian noise over
K discrete steps,
    x_k = sqrt(1 - beta_k) x_{k-1} + sqrt(beta_k) eps_k,   eps_k ~ N(0, I).
A convenient closed form lets us jump straight to any step k:
    x_k = sqrt(alphabar_k) x_0 + sqrt(1 - alphabar_k) eps,   eps ~ N(0, I),
where alpha_k = 1 - beta_k and alphabar_k = prod_{j<=k} alpha_j.
After K steps, x_K is (nearly) pure N(0, I) noise.

Learning: train eps_theta(x_k, k) to PREDICT THE NOISE eps that was added:
    L = E_{k, x0, eps} || eps_theta( sqrt(alphabar_k) x0
                                     + sqrt(1-alphabar_k) eps,  k ) - eps ||^2.
(This is the "simple" loss of Ho et al.; it is equivalent to score matching:
the score is  grad log p(x_k) = -eps / sqrt(1 - alphabar_k).)

Sampling (reverse process): start from x_K ~ N(0, I) and iterate the DDPM
posterior q(x_{k-1} | x_k, x0_hat), where x0_hat is the clean-sample estimate
implied by the predicted noise. No noise is added at the final step.

Interface note: our networks take t in [0,1], so we pass t = k / K.

Practical note (learned the hard way): the network must be able to REPRODUCE
the full-rank noise eps. An MLP whose hidden width is smaller than the data
dimension has a rank bottleneck and provably cannot do this at high noise
levels -- training stalls and samples stay pure noise. Use width > data dim
(or an architecture with skip connections, like a U-Net).
"""

import torch


class DDPM:
    """Holds the noise schedule; stateless w.r.t. the network."""

    def __init__(self, n_steps=1000, beta_min=1e-4, beta_max=0.02, device="cpu"):
        if n_steps < 1 or not 0 < beta_min <= beta_max < 1:
            raise ValueError("invalid diffusion schedule")
        self.n_steps = n_steps
        # linear schedule (Ho et al. 2020)
        self.beta = torch.linspace(beta_min, beta_max, n_steps, device=device)
        self.alpha = 1.0 - self.beta
        self.alphabar = torch.cumprod(self.alpha, dim=0)

    def loss(self, model, x0):
        """Noise-prediction loss on one minibatch of real data x0."""
        b = x0.shape[0]
        device = x0.device
        # random step k in {0, ..., K-1} for each sample
        k = torch.randint(0, self.n_steps, (b,), device=device)
        eps = torch.randn_like(x0)
        ab = self.alphabar[k].reshape(b, *([1] * (x0.dim() - 1)))
        xk = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps
        t = (k.float() + 1.0) / self.n_steps          # map step index -> [0,1]
        pred = model(xk, t)
        return ((pred - eps) ** 2).mean()

    @torch.no_grad()
    def sample(self, model, n_samples, shape, device="cpu", n_steps=None,
               clip_x0=5.0, *, callback=None):
        """Reverse diffusion from pure noise.

        n_steps < self.n_steps runs a STRIDED sampler (DDPM with a subsequence
        of steps) -- used in the sampling-steps-vs-quality experiment.
        clip_x0 bounds the intermediate clean-sample estimate; for image data
        in [-1,1] pass clip_x0=1.0 (standard practice, improves stability).
        """
        if n_samples < 1 or (n_steps is not None and n_steps < 1):
            raise ValueError("positive n_steps and n_samples required")
        model.eval()
        K = self.n_steps
        if n_steps is None or n_steps >= K:
            ks = list(range(K - 1, -1, -1))            # K-1, ..., 0
        else:
            # evenly spaced subsequence of step indices, descending
            ks = torch.linspace(K - 1, 0, n_steps).long().tolist()

        x = torch.randn(n_samples, *shape, device=device)
        if callback is not None:
            callback(0, x.detach().clone())
        for i, k in enumerate(ks):
            t = torch.full((n_samples,), (k + 1) / K, device=device)
            eps_hat = model(x, t)
            ab_k = self.alphabar[k]
            # estimate of the clean sample implied by the noise prediction
            x0_hat = (x - torch.sqrt(1.0 - ab_k) * eps_hat) / torch.sqrt(ab_k)
            x0_hat = x0_hat.clamp(-clip_x0, clip_x0)   # numerical safety
            if i + 1 < len(ks):
                k_prev = ks[i + 1]
                ab_prev = self.alphabar[k_prev]
                # effective one-step alpha/beta when striding from k to k_prev
                alpha_eff = ab_k / ab_prev
                beta_eff = 1.0 - alpha_eff
                # DDPM posterior q(x_{k_prev} | x_k, x0_hat):
                #   mean = sqrt(ab_prev)*beta_eff/(1-ab_k) * x0
                #        + sqrt(alpha_eff)*(1-ab_prev)/(1-ab_k) * x_k
                #   var  = (1-ab_prev)/(1-ab_k) * beta_eff      (called beta_tilde)
                beta_tilde = (1 - ab_prev) / (1 - ab_k) * beta_eff
                mean = (torch.sqrt(ab_prev) * beta_eff / (1 - ab_k) * x0_hat
                        + torch.sqrt(alpha_eff) * (1 - ab_prev) / (1 - ab_k) * x)
                x = mean + torch.sqrt(beta_tilde) * torch.randn_like(x)
            else:
                x = x0_hat                              # final step: no noise
            if callback is not None:
                callback(i + 1, x.detach().clone())
        return x
