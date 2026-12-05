# Benchmark results

**SYNTHETIC SOFTWARE TEST — NOT molecular results.**

| Method | JS divergence | Total variation | Free-energy RMSE (kJ/mol) |
|---|---:|---:|---:|
| empirical | 0.1464 ± 0.0025 | 0.4077 ± 0.0026 | 8.1484 ± 0.6645 |
| flow | 0.2196 ± 0.0172 | 0.5112 ± 0.0241 | 5.5516 ± 1.1631 |
| diffusion | 0.2190 ± 0.0256 | 0.5111 ± 0.0365 | 4.3724 ± 0.2166 |

Means ± sample standard deviations across model/sampling seeds, not confidence intervals.
Both learned models use the same MLP and training updates; each sampler uses one network evaluation per step. The diffusion baseline is a wrapped Brownian score model, not the original Euclidean DDPM.
Histogram free energies are descriptive estimates, not evidence of equilibrium. A held-out MD replica reduces frame leakage but can differ in basin coverage; correlated frames and undersampled transitions limit conclusions.
