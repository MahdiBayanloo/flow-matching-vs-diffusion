# Periodic conformational-distribution extension

A new follow-up inspired by the original report's alanine-dipeptide proposal. The implemented model represents each angle as (cos, sin), trains both methods in ambient R⁴, and projects generated points back using atan2. This avoids the discontinuity at ±π in the representation; it is not intrinsic toroidal diffusion or atomistic simulation. A held-out joint histogram with a fixed pseudocount estimates relative dimensionless free energy −log p; Jensen–Shannon divergence and radial error quantify fidelity. Both samplers use 200 network evaluations.

## Executed synthetic validation
`python experiments/periodic_angles.py --epochs 80 --outdir runs/periodic-synthetic`

A three-component wrapped Gaussian mixture, 6,000 train points and 3,000 independent reference points, seed 7. See `results/extension/synthetic/` for exact values, plot and metadata. One seed, no confidence intervals; this checks the pipeline only, not biological validity. No claim about recovery of molecular kinetics or physical free energies is supported.

## Real molecular data (not executed)
Source: [mdshare alanine dipeptide](https://markovmodel.github.io/mdshare/ALA2/), Computational Molecular Biology Group, Freie Universität Berlin, CC BY 4.0 unless otherwise stated. Download the backbone dihedrals NPZ from that page. It contains three independent simulations at 300 K, each with 250,000 frames. Confirm from data metadata that the two columns are phi and psi in radians, in that order. Convert if needed and preserve attribution. No dataset is redistributed here.

```bash
python experiments/periodic_angles.py --npz data/alanine-dipeptide-3x250ns-backbone-dihedrals.npz --epochs 100 --outdir runs/alanine
```

The code trains on trajectories 0 and 1 and holds out trajectory 2, thinning each by 20; autocorrelation remains and must be studied. Future work: repeated trajectory splits, multiple training seeds, block bootstrap uncertainty, periodic kernel distances, physically defined basin populations and comparison with intrinsic manifold methods. Do not equate independent conformation generation with trajectory simulation or kinetics.

Data citations: Nüske et al., J. Chem. Phys. 146, 094104 (2017); Wehmeyer and Noé, J. Chem. Phys. 148, 241703 (2018). See source page for details.
