"""
rq35_steps_vs_quality.py -- Research questions 3/5: FM vs DDPM trade-offs.

Both methods generate by iterating the network many times. The number of
iterations ("sampling steps") is the main knob controlling the
quality-vs-compute trade-off at GENERATION time:

  * FM solves an ODE -- smooth, deterministic -- so few steps may suffice.
  * DDPM simulates a stochastic reverse chain trained with K=1000 steps;
    striding it down to few steps usually hurts more.

We train each method ONCE per seed, then evaluate the SAME trained model at
different sampling-step counts. Output: SWD vs steps curve, both methods,
3 seeds. This directly quantifies the oft-cited advantage of flow models.

The script is resumable per seed (finished seeds are stored in the CSV and
skipped on re-run).

Usage:
    python experiments/rq35_steps_vs_quality.py --dataset moons --epochs 150
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.run_utils import guard_run
from src.data import load_2d
from src.models import MLP
from src.flow_matching import flow_matching_loss, sample_ode
from src.ddpm import DDPM
from src.train import train, set_seed
from src.metrics import sliced_wasserstein

N_GEN = 1000  # = val-split size; SWD uses min(n_gen, n_val) samples anyway


def read_rows(csv_path):
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            next(f)
            for line in f:
                m, s, seed, swd = line.strip().split(",")
                rows.append((m, int(s), int(seed), float(swd)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="moons", choices=["moons", "double_well"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, nargs="+",
                    default=[1, 2, 5, 10, 20, 50, 100, 500, 1000])
    ap.add_argument("--outdir", default="runs/rq35_steps_vs_quality")
    args = ap.parse_args()
    guard_run(args.outdir, 'rq35_steps_vs_quality', args, ignore=())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(f"{args.outdir}/figures", exist_ok=True)
    os.makedirs(f"{args.outdir}/tables", exist_ok=True)
    csv_path = f"{args.outdir}/tables/rq35_{args.dataset}.csv"
    if not os.path.exists(csv_path):
        with open(csv_path, "w") as f:
            f.write("method,steps,seed,swd\n")

    done_seeds = {seed for _, _, seed, _ in read_rows(csv_path)}

    for seed in range(args.seeds):
        if seed in done_seeds:
            continue
        x_train, x_val, _, _ = load_2d(args.dataset, seed=seed)

        print(f"seed {seed}: training FM")
        set_seed(seed)
        fm_net = MLP(2, hidden=128, depth=3)
        train(fm_net, x_train, flow_matching_loss, epochs=args.epochs,
              device=device, seed=seed, log_every=10**9)

        print(f"seed {seed}: training DDPM")
        set_seed(seed)
        ddpm = DDPM(n_steps=1000, device=device)
        dd_net = MLP(2, hidden=128, depth=3)
        train(dd_net, x_train, ddpm.loss, epochs=args.epochs,
              device=device, seed=seed, log_every=10**9)

        lines = []
        for s in args.steps:
            g_fm = sample_ode(fm_net, N_GEN, (2,), n_steps=s, device=device).cpu()
            g_dd = ddpm.sample(dd_net, N_GEN, (2,), device=device, n_steps=s).cpu()
            swd_fm = sliced_wasserstein(g_fm, x_val)
            swd_dd = sliced_wasserstein(g_dd, x_val)
            lines.append(f"FM,{s},{seed},{swd_fm:.5f}\n")
            lines.append(f"DDPM,{s},{seed},{swd_dd:.5f}\n")
            print(f"  steps={s:5d}: FM {swd_fm:.4f}  DDPM {swd_dd:.4f}")
        # write the whole seed at once, so partial seeds are never recorded
        with open(csv_path, "a") as f:
            f.writelines(lines)

    rows = read_rows(csv_path)
    got_seeds = {seed for _, _, seed, _ in rows}
    if len(got_seeds) < args.seeds:
        print(f"seeds done: {sorted(got_seeds)}; rerun to continue")
        return

    # ---------------- aggregate + figure ----------------
    plt.figure(figsize=(6, 4))
    for m in ["FM", "DDPM"]:
        means, stds = [], []
        for s in args.steps:
            vals = [swd for mm, ss, _, swd in rows if mm == m and ss == s]
            means.append(np.mean(vals))
            stds.append(np.std(vals))
        plt.errorbar(args.steps, means, yerr=stds, marker="o", capsize=3, label=m)
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("sampling steps (FM: 2 evaluations/step; DDPM: 1)")
    plt.ylabel("sliced Wasserstein distance")
    plt.title(f"RQ3/5: sample quality vs sampling steps ({args.dataset})")
    plt.legend(); plt.tight_layout()
    fig_path = f"{args.outdir}/figures/rq35_{args.dataset}.png"
    plt.savefig(fig_path, dpi=130)
    print(f"saved {fig_path}")


if __name__ == "__main__":
    main()
