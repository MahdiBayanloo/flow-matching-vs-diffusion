"""
run_2d.py -- Train flow matching AND DDPM on a 2D dataset, plot samples,
compute metrics. This is the correctness sanity check for both methods
(plan tasks 2 & 3) and produces the report's "qualitative results" figure.

Usage:
    python experiments/run_2d.py --dataset moons --epochs 200
    python experiments/run_2d.py --dataset double_well --epochs 200

By default both methods are trained in one go. With --method fm (or ddpm)
only one method is trained and its generated samples are cached to disk;
metrics and figures are produced once both caches exist. This allows
retraining a single method without redoing the other.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.run_utils import guard_run
from src.data import load_2d
from src.models import MLP, count_params
from src.flow_matching import flow_matching_loss, sample_ode
from src.ddpm import DDPM
from src.train import train, set_seed
from src.metrics import sliced_wasserstein, mmd_gaussian, nn_distance_check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="moons", choices=["moons", "double_well"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_gen", type=int, default=5000)
    ap.add_argument("--outdir", default="runs/run_2d")
    ap.add_argument("--method", default="both", choices=["both", "fm", "ddpm"])
    args = ap.parse_args()
    guard_run(args.outdir, 'run_2d', args, ignore=('method',))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    os.makedirs(f"{args.outdir}/figures", exist_ok=True)
    os.makedirs(f"{args.outdir}/tables", exist_ok=True)

    # ---------------- data ----------------
    x_train, x_val, mean, std = load_2d(args.dataset, seed=args.seed)
    print(f"{args.dataset}: train {tuple(x_train.shape)}, val {tuple(x_val.shape)}")

    results = {}
    samples = {}
    losses = {}
    cache_dir = f"{args.outdir}/cache"
    os.makedirs(cache_dir, exist_ok=True)

    def cache_path(m):
        return f"{cache_dir}/2d_{args.dataset}_{m}_seed{args.seed}.pt"

    # ---------------- flow matching ----------------
    if args.method in ("both", "fm"):
        print("\n=== Flow matching ===")
        set_seed(args.seed)
        fm_net = MLP(2, hidden=args.hidden, depth=args.depth)
        print(f"MLP params: {count_params(fm_net):,}")
        losses["FM"] = train(fm_net, x_train, flow_matching_loss,
                             epochs=args.epochs, batch_size=args.batch_size,
                             lr=args.lr, device=device, seed=args.seed)
        samples["FM"] = sample_ode(fm_net, args.n_gen, (2,), n_steps=100,
                                   device=device).cpu()
        torch.save({"samples": samples["FM"], "losses": losses["FM"]},
                   cache_path("FM"))

    # ---------------- DDPM ----------------
    if args.method in ("both", "ddpm"):
        print("\n=== DDPM ===")
        set_seed(args.seed)
        ddpm = DDPM(n_steps=1000, device=device)
        dd_net = MLP(2, hidden=args.hidden, depth=args.depth)
        losses["DDPM"] = train(dd_net, x_train, ddpm.loss,
                               epochs=args.epochs, batch_size=args.batch_size,
                               lr=args.lr, device=device, seed=args.seed)
        samples["DDPM"] = ddpm.sample(dd_net, args.n_gen, (2,), device=device).cpu()
        torch.save({"samples": samples["DDPM"], "losses": losses["DDPM"]},
                   cache_path("DDPM"))

    # load whatever is cached (supports running fm and ddpm in separate calls)
    for m in ["FM", "DDPM"]:
        if m not in samples and os.path.exists(cache_path(m)):
            blob = torch.load(cache_path(m), map_location="cpu", weights_only=True)
            samples[m], losses[m] = blob["samples"], blob["losses"]
    if not all(m in samples for m in ["FM", "DDPM"]):
        print("waiting for the other method's samples; metrics skipped")
        return

    # ---------------- metrics (against held-out validation data) ----------------
    print("\n=== Metrics (vs held-out val split) ===")
    # baseline: how close is a *real* same-size split? (lower bound on SWD/MMD)
    ref_swd = sliced_wasserstein(x_train[:len(x_val)], x_val)
    print(f"real-vs-real reference SWD: {ref_swd:.4f}")
    for m in ["FM", "DDPM"]:
        swd = sliced_wasserstein(samples[m], x_val)
        mmd = mmd_gaussian(samples[m], x_val)
        d_gen, d_train = nn_distance_check(x_train, samples[m])
        results[m] = dict(swd=swd, mmd=mmd, nn_gen=d_gen, nn_train=d_train)
        print(f"{m:5s}: SWD {swd:.4f}  MMD {mmd:.5f}  "
              f"NN-dist gen {d_gen:.3f} / train {d_train:.3f}")

    # ---------------- figure: data vs generated ----------------
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    axes[0].scatter(x_train[:, 0], x_train[:, 1], s=2, alpha=0.3, c="k")
    axes[0].set_title(f"training data ({args.dataset})")
    for ax, m, color in zip(axes[1:], ["FM", "DDPM"], ["C0", "C1"]):
        ax.scatter(samples[m][:, 0], samples[m][:, 1], s=2, alpha=0.3, c=color)
        ax.set_title(f"{m}  (SWD={results[m]['swd']:.3f}, "
                     f"ref={ref_swd:.3f})")
    for ax in axes:
        ax.set_aspect("equal")
    plt.tight_layout()
    fig_path = f"{args.outdir}/figures/2d_{args.dataset}_seed{args.seed}.png"
    plt.savefig(fig_path, dpi=130)
    print(f"saved {fig_path}")

    # ---------------- figure: training curves ----------------
    plt.figure(figsize=(5, 3.5))
    for m in ["FM", "DDPM"]:
        plt.plot(losses[m], label=m)
    plt.xlabel("epoch"); plt.ylabel("training loss"); plt.legend()
    plt.title(f"training loss ({args.dataset})")
    plt.tight_layout()
    loss_path = f"{args.outdir}/figures/2d_{args.dataset}_loss_seed{args.seed}.png"
    plt.savefig(loss_path, dpi=130)
    print(f"saved {loss_path}")

    # ---------------- table (CSV) ----------------
    csv_path = f"{args.outdir}/tables/2d_{args.dataset}_seed{args.seed}.csv"
    with open(csv_path, "w") as f:
        f.write("method,swd,mmd,nn_gen,nn_train,ref_swd\n")
        for m, r in results.items():
            f.write(f"{m},{r['swd']:.5f},{r['mmd']:.6f},"
                    f"{r['nn_gen']:.4f},{r['nn_train']:.4f},{ref_swd:.5f}\n")
    print(f"saved {csv_path}")


if __name__ == "__main__":
    main()
