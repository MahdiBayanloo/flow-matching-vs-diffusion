# Reproducibility and audit

The historical CSV and PNG files in `results/tables` and `results/figures` are byte-for-byte copies of the supplied course archive. They were not regenerated in this preparation. New demo inference and synthetic periodic results are separately identified. Original PNG sampling-step axis incorrectly equates step count with network calls; use the corrected NFE plot for compute comparisons.

Changes: sampler trajectory callbacks, positive step/schedule checks, model embedding validation, degenerate MMD handling, modern SciPy sqrtm call, checkpoint device mapping and GPU optimizer initialization, explicit configuration guard for all four original experiment CLIs, distinct output paths, and small MNIST grid handling. Original objectives and ordinary sampler updates are unchanged. Cache loading uses weights_only=True. Configuration changes require a fresh output directory. Original resume behavior is not bitwise deterministic; seeded random draws do not guarantee identical CPU/GPU results. Fresh MNIST runs may train a different feature extractor from the archived one. The archived results should be treated as historical observations, not newly replicated benchmarks.

The original scripts still require sufficient runtime and storage; MNIST needs an external dataset download. Full-scale retraining, CUDA execution, and CI on GitHub were not performed here. The original rank bottleneck explanation is qualified in `mathematical_background.md`. Same architecture and epochs do not imply equal sampling compute; compare NFE and separately measure wall time where appropriate.

## Local verification for this package

- 12 pytest tests passed on CPU, including the three original analytic Gaussian tests.
- Both notebooks executed successfully via nbclient.
- Original 2D experiment CLI completed a two-epoch smoke run, including training, generation, metrics, tables and figures.
- New demo export and synthetic periodic benchmark executed successfully; demo JavaScript and controls exercised with a mock DOM. Full browser rendering and deployed GitHub Pages remain unverified (Chromium was unavailable).
- SHA-256 checks confirmed all 28 original result CSV/PNG files are unchanged; see `results/historical_sha256.json`.
