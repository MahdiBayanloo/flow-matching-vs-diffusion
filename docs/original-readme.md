# Generative Modeling: Flow Matching vs. Denoising Diffusion (DDPM)

Course project for *Topics in Stochastic Processes and Machine Learning*,
Summer 2026, FU Berlin — **Topic 5: Generative modeling**.

We implement two generative methods sharing one codebase and compare them on
2D toy data and MNIST:

- **Flow matching (FM)** — learn a velocity field `u(x,t)`, generate by solving an ODE.
- **DDPM** — learn a noise predictor `eps(x,k)`, generate by reversing a diffusion.

Both methods train the *same* network signature `net(x, t) -> like x`, so a
single MLP/U-Net backbone serves both — the comparison uses identical
architectures and training budgets.

## Setup

```bash
pip install torch torchvision scikit-learn matplotlib scipy pot
```

## Reproduce all results

Every script fixes its random seeds. Long jobs are resumable: finished runs
are recorded in CSVs and skipped on re-run; `--epochs_per_call N` additionally
checkpoints training every N epochs (useful on time-limited machines — on a
normal machine simply omit it).

```bash
# 0. self-tests (data loading, model shapes, metric sanity, sampler math)
python src/data.py
python src/models.py
python src/metrics.py
python tests/test_samplers.py

# 1. qualitative results + metrics on 2D data (Fig. 1, Table 1)
python experiments/run_2d.py --dataset moons        --epochs 500
python experiments/run_2d.py --dataset double_well  --epochs 500

# 2. RQ2: network size sweep, 3 seeds (Fig. 2)
python experiments/rq2_size_sweep.py --dataset moons --epochs 150

# 3. RQ3/5: sampling-steps vs quality, FM vs DDPM (Fig. 3)
python experiments/rq35_steps_vs_quality.py --dataset moons --epochs 150

# 4. MNIST: MLP vs U-Net for both methods (Fig. 4-5, Table 2)  [GPU recommended]
python experiments/run_mnist.py --arch unet --epochs 30
python experiments/run_mnist.py --arch mlp --hidden 1024 --epochs 30
```

All figures land in `results/figures/`, all tables in `results/tables/`.

CPU-only reduced-scale variants (what we used for development):

```bash
python experiments/run_mnist.py --arch mlp --hidden 1024 --tag _w1024 \
    --epochs 150 --lr 1e-3 --n_train 8000 --n_gen 512 --ddpm_sample_steps 200
python experiments/run_mnist.py --arch unet --tag _cpu --epochs 10 --lr 1e-3 \
    --n_train 4000 --n_gen 256 --fm_sample_steps 50 --ddpm_sample_steps 100
```

## Layout

```
src/            reusable modules (data, models, methods, metrics, training loop)
experiments/    one script per experiment / research question
tests/          analytic sampler tests (no training involved)
results/        generated figures and CSV tables
report/         project report
CHEATSHEET.md   plain-language summary and Q&A
```

## Research questions

1. **Can sample quality be measured quantitatively?** Sliced Wasserstein
   distance + MMD on 2D data (validated against the POT library and against
   real-vs-real baselines); FID with a self-trained feature network on MNIST;
   nearest-neighbor check against memorization. Lesson learned: single
   numbers can flatter — always pair metrics with visual inspection and a
   real-vs-real reference value.
2. **How large must the network be?** Width/depth sweep on 2D data.
   Finding: tiny MLPs suffice in 2D; oversized networks get *worse* at a
   fixed training budget. On MNIST, DDPM has a hard width floor: an MLP
   narrower than the data dimension (784) has a rank bottleneck, cannot
   represent the full-rank noise target, and produces pure noise forever —
   while FM still works (its velocity target lives near the data manifold).
3. **Are CNNs necessary on images, and how do the methods compare?**
   A small U-Net beats much larger MLPs after 15x fewer epochs (FID 42 vs
   941 at CPU scale). FM reaches its quality plateau with ~10 sampling steps;
   DDPM needs ~50+ and under-disperses when strided (we prove the mechanism
   analytically in `tests/test_samplers.py`).
