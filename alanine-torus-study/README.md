# Generative modelling of alanine dipeptide on the angle torus

**Status: AI-assisted research extension / executable protocol, not a completed molecular benchmark.**

This standalone extension to [Flow Matching vs. Diffusion](https://github.com/MahdiBayanloo/flow-matching-vs-diffusion) tests whether periodic generative models recover the conformational distribution of capped alanine (ACE–ALA–NME) from all-atom OpenMM simulations in explicit water. The proposed study is separate from the original FU Berlin course research by Ceren Ayeri and Mahdi Bayanloo. Do not attribute this extension or its results to that course or to ZIB. Review the code, rerun it, and disclose AI assistance in the repository.

## Experiment

1. Download the OpenMM 8.4.0 alanine-dipeptide starting geometry (not a trajectory).
2. Add explicit TIP3P water with 1.2 nm padding; parameterize with Amber14 protein parameters. Minimize, equilibrate for 500 ps, then simulate at 300 K and 1 atm using Langevin-middle dynamics (2 fs timestep, HBonds constraints, PME with 1.0 nm cutoff, Monte Carlo barostat every 25 steps).
3. Run four independently seeded replicas (11, 22, 33, 44), initially 5 ns each; store φ and ψ every 1 ps and full-system DCD every 10 ps, as well as thermodynamic logs, serialized system, topology, checkpoint and final state. The times in `angles.npz` are relative to production, while OpenMM thermodynamic time can include equilibration.
4. Use replicas 11/22/33 for training and replica 44 exclusively for testing. Inspect replica-specific traces and basin coverage. Independent velocity seeds do not guarantee independently equilibrated conformational ensembles; all runs start from the same solute geometry.
5. Fit two periodic neural vector fields with the same MLP (3 hidden layers, width 128), batch size 256, 6,000 updates and model seeds 1/2/3. Compare 256 network evaluations per sample for each model, plus an empirical resampling baseline. Report mean and sample SD across model/sampling seeds.

### Why a torus?

φ and ψ are angles in radians with -π and +π representing the same point. Inputs use sine and cosine features and outputs are wrapped after every sampler step. Flow matching uses a uniform base distribution and shortest-angle interpolation with a velocity target. The wrapped diffusion baseline uses Brownian motion on the torus, variance 16t, with a wrapped-normal conditional score obtained by summing Gaussian images. It predicts sigma-scaled scores and uses reverse-time Euler–Maruyama from an approximately uniform terminal distribution (first Fourier mode exp(-8)). This is an intrinsic score-diffusion baseline, **not the original Euclidean discrete DDPM**. It is not a reproduction of the original course baseline; it is a topology-aware extension. Both models use one network evaluation per Euler step. Different objective scales mean losses should not be compared directly.

## Run on your Mac/Linux workstation

From this directory, with Python 3.11 or 3.12 installed:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python prepare.py
```

First run a **real OpenMM integration pilot**, not a scientific equilibrium experiment:

```bash
python simulate.py --seed 7 --ns 0.02 --equil-ps 20 --stride-ps 0.2 --platform CPU --out pilot
```

Then run the initial scientific benchmark (four 5 ns trajectories, 20 ns total production):

```bash
bash run_study.sh 5 CPU cpu
```

On an OpenMM CUDA-enabled Linux/GPU environment (CUDA plugin and drivers required):

```bash
bash run_study.sh 5 CUDA cuda
```

You can run each replica manually (`python simulate.py --seed 11 --ns 5 --platform CPU`, then 22, 33, 44), followed by `python diagnose.py` and `python benchmark.py`. Existing run/result folders are deliberately not overwritten. If a run fails, preserve its logs, move the incomplete folder aside, and rerun that replica. Use a fresh `--out` directory for a new experiment; pass the matching `--runs` directory to analysis. A checkpoint is saved for diagnostics; automatic restart/append is not implemented. Runtime depends heavily on hardware; CPU explicit-solvent MD may be slow. The workflow does not download any trained models or precomputed MD data.

### Google Colab

Upload the supplied ZIP, extract it, install requirements, and follow `COLAB.ipynb`. Select a GPU runtime and check available OpenMM platforms; CUDA is not guaranteed. Colab sessions may terminate during long runs; export each completed replica to persistent storage. Do not call a partial run complete.

## Evaluation and outputs

- `runs/replica_<seed>/`: `angles.npz`, `trajectory.dcd`, `thermo.csv`, `topology.pdb`, `system.xml`, `metadata.json`, final state, checkpoint. The manifest contains the input and angle-file SHA-256, the simulation parameters and completion status.
- `diagnostics/replica_traces.png`: time traces, per-replica periodic occupancy; `diagnostics.json`: approximate effective sample sizes from sine/cosine autocorrelation and finite thermodynamic log check.
- `results/ramachandran.png`: held-out MD, training MD, generated flow and diffusion relative histogram free energies for first model seed.
- `results/metrics.csv`, `seed_metrics.png`: Jensen–Shannon divergence (natural log), total variation and reference-density-weighted free-energy RMSE (kJ/mol), plus empirical baseline. Lower is better. Histograms use 48×48 periodic bins, Gaussian smoothing of one bin and a small pseudocount; free energy is -RT log p up to a constant. RMSE is on bins above 2% of peak reference density, with an optimal additive offset. These choices must be held fixed for both models.
- `results/REPORT.md`: automatically generated measured summary; `experiment.json` records actual training settings and input replica manifests. Model weights and generated samples are saved per seed.

## Scientific limitations and next steps

5 ns/replica is an initial benchmark, not proof of equilibrium. A single held-out replica may miss rare states; inspect trace mixing and effective sample sizes before interpreting comparisons. Extend to 50–100 ns per replica (or longer, as indicated by convergence diagnostics), vary starting conformers, use additional held-out replicas and block-bootstrap uncertainty. A follow-up should compare additional NFE budgets and a circular KDE baseline, report basin populations with uncertainty, and test sensitivity to histogram bins/smoothing. Neither model emulates kinetics, generates full protein structures, nor establishes protein-scale generalization. Avoid claiming a completed equilibrium free-energy surface without evidence. A genuine comparison requires completed MD outputs and actual metrics; do not select a favorable seed or exclude failed runs without disclosure.

## Validation performed during preparation

Five unit tests passed in the preparation environment: periodicity, signed dihedral and PBC geometry, wrapped-score correctness and periodic field, identical-density metrics, finite wrapped sampler outputs. A three-model-seed synthetic software smoke test completed; it is **not molecular data**. OpenMM was not available in that environment, and network restrictions prevented installation. The full MD integration test has not yet been executed. The included GitHub Actions workflow runs a real short OpenMM integration check when activated in a repository with package access. No MD trajectory or molecular result is included in this archive.

## Sources

- OpenMM test geometry, pinned to [8.4.0](https://raw.githubusercontent.com/openmm/openmm/8.4.0/wrappers/python/tests/systems/alanine-dipeptide-implicit.pdb).
- [OpenMM user guide](https://docs.openmm.org/8.4.0/userguide/) and [cookbook: Loading Input Files and Reporting Results](https://openmm.github.io/openmm-cookbook/latest/notebooks/tutorials/loading_and_reporting.html). The cookbook example uses ff19SB/OPC; this experiment deliberately uses Amber14/TIP3P instead.
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).
- Song et al., [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).

Before publishing, confirm permissions and license for any original course material; this directory does not include that material. Document your review, modifications and actual contributions.
