"""
run_mnist.py -- Train FM and DDPM on MNIST with MLP or U-Net backbone,
compute FID (self-trained feature net) and the memorization check.
Covers plan task 6 and research question 3 (are CNNs necessary?).

Training is checkpoint-resumable (see --epochs_per_call), so interrupted
runs continue where they stopped. The FID feature network is trained once
and cached.

IMPORTANT (rank-bottleneck finding): for DDPM the network must reproduce the
full-rank noise eps; an MLP with hidden width < 784 cannot, and its samples
stay pure noise no matter how long you train. Use --hidden 1024 (or more)
for the MLP + DDPM combination. Flow matching works even with width 512.

Full run (GPU):
    python experiments/run_mnist.py --arch unet --epochs 30
    python experiments/run_mnist.py --arch mlp --hidden 1024 --epochs 30
Reduced CPU run:
    python experiments/run_mnist.py --arch mlp --hidden 1024 --epochs 150 \
        --lr 1e-3 --n_train 8000 --n_gen 512 --ddpm_sample_steps 200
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
from src.data import load_mnist
from src.models import MLP, UNet, count_params
from src.flow_matching import flow_matching_loss, sample_ode
from src.ddpm import DDPM
from src.train import train, set_seed
from src.metrics import (MnistFeatureNet, train_feature_net, fid_score,
                         nn_distance_check)


def image_grid(x, path, n=8):
    """Save an n x n grid of images in [-1,1]."""
    n = min(n, int(len(x) ** 0.5))
    x = x[:n * n].clamp(-1, 1).add(1).div(2)          # -> [0,1]
    grid = x.reshape(n, n, 28, 28).permute(0, 2, 1, 3).reshape(n * 28, n * 28)
    plt.figure(figsize=(5, 5))
    plt.imshow(grid.cpu(), cmap="gray"); plt.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()
    print(f"saved {path}")


def make_net(arch, hidden):
    if arch == "mlp":
        return MLP(784, hidden=hidden, depth=4)
    return UNet(base_ch=32)


def get_feature_net(x_train, y_train, device, cache):
    """Train the FID feature extractor once; cache to disk."""
    net = MnistFeatureNet().to(device)
    if os.path.exists(cache):
        net.load_state_dict(torch.load(cache, map_location=device, weights_only=True))
        net.eval()
        return net
    print("training FID feature net...")
    net = train_feature_net(x_train, y_train, epochs=2, device=device)
    torch.save(net.state_dict(), cache)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="unet", choices=["mlp", "unet"])
    ap.add_argument("--hidden", type=int, default=1024,
                    help="MLP hidden width; must be > 784 for DDPM (see above)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_train", type=int, default=60000)
    ap.add_argument("--n_gen", type=int, default=2048)
    ap.add_argument("--fm_sample_steps", type=int, default=100)
    ap.add_argument("--ddpm_sample_steps", type=int, default=1000)
    ap.add_argument("--epochs_per_call", type=int, default=10**9)
    ap.add_argument("--data_root", default="./mnist_data")
    ap.add_argument("--outdir", default="runs/run_mnist")
    ap.add_argument("--tag", default="",
                    help="suffix for cache/output names (e.g. width tag)")
    args = ap.parse_args()
    if not 2 <= args.n_gen <= 5000:
        ap.error("n_gen must be 2..5000 for disjoint reference splits")
    guard_run(args.outdir, 'run_mnist', args, ignore=('epochs_per_call',))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}, arch: {args.arch}")
    os.makedirs(f"{args.outdir}/figures", exist_ok=True)
    os.makedirs(f"{args.outdir}/tables", exist_ok=True)
    cache_dir = f"{args.outdir}/cache"
    os.makedirs(cache_dir, exist_ok=True)
    name = f"{args.arch}{args.tag}_seed{args.seed}"

    # data: train split for training, TEST split as the real side of FID
    x_train, y_train = load_mnist(root=args.data_root, train=True,
                                  n_samples=args.n_train, seed=args.seed)
    x_test, _ = load_mnist(root=args.data_root, train=False)
    print(f"train {tuple(x_train.shape)}, test {tuple(x_test.shape)}")

    feat_net = get_feature_net(x_train, y_train, device,
                               f"{cache_dir}/fid_feature_net.pt")

    # FID baseline: real test data vs a disjoint block of real test data.
    # Generated samples cannot be expected to score below this value.
    fid_floor = fid_score(x_test[:args.n_gen], x_test[args.n_gen:2 * args.n_gen],
                          feat_net, device=device)
    print(f"FID floor (real vs real): {fid_floor:.2f}")

    results = {}
    for method in ["FM", "DDPM"]:
        print(f"\n=== {method} / {name} ===")
        set_seed(args.seed)
        net = make_net(args.arch, args.hidden).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)
        print(f"params: {count_params(net):,}")
        ddpm = DDPM(n_steps=1000, device=device) if method == "DDPM" else None
        loss_fn = flow_matching_loss if method == "FM" else ddpm.loss

        # ---- checkpoint-resumable training ----
        ckpt = f"{cache_dir}/mnist_{method}_{name}.pt"
        ep_done = 0
        if os.path.exists(ckpt):
            blob = torch.load(ckpt, map_location=device, weights_only=True)
            net.load_state_dict(blob["model"])
            opt.load_state_dict(blob["opt"])
            ep_done = blob["epoch"]
        while ep_done < args.epochs:
            target = min(args.epochs, ep_done + args.epochs_per_call)
            train(net, x_train, loss_fn, epochs=target,
                  batch_size=args.batch_size, lr=args.lr, device=device,
                  seed=args.seed, log_every=1, opt=opt, start_epoch=ep_done)
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                        "epoch": target}, ckpt)
            ep_done = target
            if args.epochs_per_call < 10**9 and ep_done < args.epochs:
                print(f"checkpointed at epoch {ep_done}; rerun to continue")
                return

        # ---- sampling (cached, since it is expensive on CPU) ----
        sample_cache = f"{cache_dir}/mnist_samples_{method}_{name}.pt"
        if os.path.exists(sample_cache):
            gen = torch.load(sample_cache, map_location="cpu", weights_only=True)
        else:
            net.to(device)
            if method == "FM":
                gen = sample_ode(net, args.n_gen, (1, 28, 28),
                                 n_steps=args.fm_sample_steps, device=device).cpu()
            else:
                gen = ddpm.sample(net, args.n_gen, (1, 28, 28), device=device,
                                  n_steps=args.ddpm_sample_steps,
                                  clip_x0=1.0).cpu()
            torch.save(gen, sample_cache)

        fid = fid_score(x_test[:args.n_gen], gen, feat_net, device=device)
        d_gen, d_train = nn_distance_check(x_train, gen)
        results[method] = dict(fid=fid, nn_gen=d_gen, nn_train=d_train)
        print(f"{method}: FID {fid:.2f} (floor {fid_floor:.2f})   "
              f"NN-dist gen {d_gen:.2f} / train {d_train:.2f}")
        image_grid(gen, f"{args.outdir}/figures/mnist_{method}_{name}.png")

    csv_path = f"{args.outdir}/tables/mnist_{name}.csv"
    with open(csv_path, "w") as f:
        f.write("method,arch,fid,fid_floor,nn_gen,nn_train\n")
        for m, r in results.items():
            f.write(f"{m},{name},{r['fid']:.3f},{fid_floor:.3f},"
                    f"{r['nn_gen']:.4f},{r['nn_train']:.4f}\n")
    print(f"saved {csv_path}")


if __name__ == "__main__":
    main()
