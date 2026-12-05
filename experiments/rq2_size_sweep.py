"""
rq2_size_sweep.py -- Research question 2: how does network size affect quality?

Sweep width x depth for BOTH methods on a 2D dataset, 3 seeds each,
measure SWD against the held-out split. Produces:
    results/tables/rq2_<dataset>.csv     (one row per run; resumable)
    results/figures/rq2_<dataset>.png

The sweep is RESUMABLE at two levels:
  * finished runs are appended to the CSV and skipped on re-run;
  * long trainings are checkpointed every --epochs_per_call epochs, so a
    single run can be spread over several invocations (useful on time-limited
    shared machines). On a normal machine just run the script once.

Note on determinism: a run completed in one shot and a run resumed from a
checkpoint use the same seeds but different RNG *consumption order*, so they
may differ slightly. All results in the report come from single-shot runs.

Usage:
    python experiments/rq2_size_sweep.py --dataset moons --epochs 150
"""

import argparse
import itertools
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
from src.models import MLP, count_params
from src.flow_matching import flow_matching_loss, sample_ode
from src.ddpm import DDPM
from src.train import train, set_seed
from src.metrics import sliced_wasserstein

N_GEN = 1000  # = size of the val split; SWD uses min(n_gen, n_val) samples


def run_one(method, dataset, width, depth, seed, epochs, device,
            ckpt_dir, epochs_per_call):
    """Train one configuration (checkpoint-resumable).

    Returns (swd, n_params) when finished, or None if more calls are needed.
    """
    x_train, x_val, _, _ = load_2d(dataset, seed=seed)
    set_seed(seed)
    net = MLP(2, hidden=width, depth=depth).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    ddpm = DDPM(n_steps=1000, device=device) if method == "DDPM" else None
    loss_fn = flow_matching_loss if method == "FM" else ddpm.loss

    ckpt = f"{ckpt_dir}/rq2_{dataset}_{method}_{width}_{depth}_{seed}.pt"
    ep_done = 0
    if os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location=device, weights_only=True)
        net.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        ep_done = blob["epoch"]

    if ep_done < epochs:
        target = min(epochs, ep_done + epochs_per_call)
        train(net, x_train, loss_fn, epochs=target, device=device, seed=seed,
              log_every=10**9, opt=opt, start_epoch=ep_done)
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                    "epoch": target}, ckpt)
        if target < epochs:
            print(f"  ...{method} w={width} d={depth} s={seed}: "
                  f"{target}/{epochs} epochs, resume later")
            return None

    if method == "FM":
        gen = sample_ode(net, N_GEN, (2,), n_steps=100, device=device).cpu()
    else:
        gen = ddpm.sample(net, N_GEN, (2,), device=device).cpu()
    return sliced_wasserstein(gen, x_val), count_params(net)


def read_done(csv_path):
    """Rows already computed: dict (method, width, depth, seed) -> (params, swd)."""
    done = {}
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            next(f)  # header
            for line in f:
                m, w, d, s, params, swd = line.strip().split(",")
                done[(m, int(w), int(d), int(s))] = (int(params), float(swd))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="moons", choices=["moons", "double_well"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--widths", type=int, nargs="+", default=[32, 128, 512])
    ap.add_argument("--depths", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--outdir", default="runs/rq2_size_sweep")
    ap.add_argument("--epochs_per_call", type=int, default=10**9,
                    help="checkpoint after this many epochs (chunked execution)")
    ap.add_argument("--max_runs", type=int, default=10**9)
    args = ap.parse_args()
    guard_run(args.outdir, 'rq2_size_sweep', args, ignore=('epochs_per_call', 'max_runs'))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(f"{args.outdir}/figures", exist_ok=True)
    os.makedirs(f"{args.outdir}/tables", exist_ok=True)
    ckpt_dir = f"{args.outdir}/cache"
    os.makedirs(ckpt_dir, exist_ok=True)
    csv_path = f"{args.outdir}/tables/rq2_{args.dataset}.csv"
    if not os.path.exists(csv_path):
        with open(csv_path, "w") as f:
            f.write("method,width,depth,seed,params,swd\n")

    done = read_done(csv_path)
    todo = [(m, w, d, s) for m, w, d, s in itertools.product(
        ["FM", "DDPM"], args.widths, args.depths, range(args.seeds))
        if (m, w, d, s) not in done]
    print(f"{len(done)} runs done, {len(todo)} to go")

    n_new = 0
    for m, w, d, s in todo:
        if n_new >= args.max_runs:
            break
        out = run_one(m, args.dataset, w, d, s, args.epochs, device,
                      ckpt_dir, args.epochs_per_call)
        if out is None:            # checkpointed mid-training; continue later
            return
        swd, n_params = out
        with open(csv_path, "a") as f:
            f.write(f"{m},{w},{d},{s},{n_params},{swd:.5f}\n")
        print(f"{m} w={w} d={d} seed={s}: SWD={swd:.4f}")
        n_new += 1

    done = read_done(csv_path)
    total = 2 * len(args.widths) * len(args.depths) * args.seeds
    if len(done) < total:
        print(f"{total - len(done)} runs remaining; rerun to continue")
        return

    # ---------------- aggregate + figure (only when sweep is complete) -------
    rows = []
    for m, w, d in itertools.product(["FM", "DDPM"], args.widths, args.depths):
        swds = [done[(m, w, d, s)][1] for s in range(args.seeds)]
        params = done[(m, w, d, 0)][0]
        rows.append(dict(method=m, width=w, depth=d, params=params,
                         swd_mean=float(np.mean(swds)), swd_std=float(np.std(swds))))

    agg_path = f"{args.outdir}/tables/rq2_{args.dataset}_agg.csv"
    with open(agg_path, "w") as f:
        f.write("method,width,depth,params,swd_mean,swd_std\n")
        for r in rows:
            f.write(f"{r['method']},{r['width']},{r['depth']},{r['params']},"
                    f"{r['swd_mean']:.5f},{r['swd_std']:.5f}\n")
    print(f"saved {agg_path}")

    plt.figure(figsize=(6, 4))
    for method, ls in [("FM", "-"), ("DDPM", "--")]:
        for d in args.depths:
            pts = sorted((r["params"], r["swd_mean"], r["swd_std"]) for r in rows
                         if r["method"] == method and r["depth"] == d)
            xs, ys, es = zip(*pts)
            plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, linestyle=ls,
                         label=f"{method}, depth {d}")
    plt.xscale("log")
    plt.xlabel("number of parameters")
    plt.ylabel("sliced Wasserstein distance (lower = better)")
    plt.title(f"RQ2: model size vs sample quality ({args.dataset})")
    plt.legend(); plt.tight_layout()
    fig_path = f"{args.outdir}/figures/rq2_{args.dataset}.png"
    plt.savefig(fig_path, dpi=130)
    print(f"saved {fig_path}")


if __name__ == "__main__":
    main()
