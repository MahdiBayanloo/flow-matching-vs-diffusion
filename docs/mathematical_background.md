# Mathematical background

## Flow matching
Let X0 ~ N(0,I), X1 ~ p_data independently and Xt = (1-t) X0 + t X1. Minimize E||u_theta(Xt,t) - (X1-X0)||². The population regression optimum is the conditional mean velocity, satisfying the continuity equation under suitable regularity. At inference integrate dy/dt = u_theta(y,t) from 0 to 1 with Heun: evaluate the slope at the current state and an Euler predictor, then average the two. One step costs two network evaluations (NFE).

## DDPM
Let alpha_k=1-beta_k and A_k=product(alpha_j). The forward marginal is x_k=sqrt(A_k)x_0+sqrt(1-A_k)epsilon. Train a time-conditioned network to predict epsilon by MSE. The reverse transition plugs the resulting clean estimate into the Gaussian conditional posterior. For a stride k to j, alpha_eff=A_k/A_j, beta_eff=1-alpha_eff, posterior variance beta_eff(1-A_j)/(1-A_k). Plugging in the conditional mean of x_0 neglects its posterior uncertainty. The resulting under-dispersion can be pronounced at large strides; even full-length finite-step sampling is an approximation. This does not imply all diffusion samplers are inefficient. DDIM, higher-order solvers and alternative variance choices are not benchmarked here.

## Evaluation
SWD uses random projection directions and equal-sized sample subsets, followed by sorting and averaging powered differences. It is not a strict lower-bound comparison when the real-vs-real reference is estimated from finite samples. The Gaussian-kernel MMD² U-statistic can be negative at finite sample sizes. The nearest-neighbor statistic is diagnostic, not proof of no memorization. MNIST Fréchet distance uses a custom trained classifier, not standard Inception FID.

A narrow final linear layer input limits output variation to an affine subspace with dimension at most its width. This is a plausible explanation for the observed narrow-MLP DDPM failure; it is not a universal necessary width bound for diffusion architectures or a proof that FM avoids bottlenecks.

## References
- Lipman et al. (2023), Flow Matching for Generative Modeling, https://arxiv.org/abs/2210.02747
- Ho et al. (2020), Denoising Diffusion Probabilistic Models, https://arxiv.org/abs/2006.11239
- Song et al. (2021), Denoising Diffusion Implicit Models, https://arxiv.org/abs/2010.02502
- Course notebooks: https://github.com/zwpku/course-FUB-summer2026
