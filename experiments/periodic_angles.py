"""Independent follow-up: compare generators on periodic angular distributions.

Default input is a synthetic wrapped mixture, NOT molecular simulation data.
For real data pass an NPZ with independent trajectories arr_0, arr_1, arr_2,
each containing phi/psi radians in its two columns.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.distance import jensenshannon
from src.models import MLP
from src.train import train, set_seed
from src.ddpm import DDPM
from src.flow_matching import flow_matching_loss, sample_ode


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    centers = np.array([[-1.2, -0.8], [-2.4, 2.5], [1.1, 0.6]])
    i = rng.choice(3, size=n, p=[.5, .35, .15])
    return wrap(centers[i] + rng.normal(0, .35, (n, 2)))


def encode(a):
    return torch.tensor(np.stack((np.cos(a), np.sin(a)), axis=-1).reshape(-1,4), dtype=torch.float32)


def decode(x):
    q = x.detach().cpu().numpy().reshape(-1,2,2)
    return np.arctan2(q[...,1], q[...,0])


def hist(a, bins=36):
    h, _, _ = np.histogram2d(a[:,0], a[:,1], bins=bins, range=[[-np.pi,np.pi]]*2)
    return (h + .5) / (h.sum() + .5*h.size)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--npz', type=Path)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--outdir', type=Path, default=Path('runs/periodic'))
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.npz:
        with np.load(args.npz, allow_pickle=False) as z:
            arrays = [z[k] for k in ['arr_0','arr_1','arr_2']]
        if any(a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all() for a in arrays):
            raise ValueError('Expected independent trajectories of two finite phi/psi angles in radians')
        if any(np.max(np.abs(a)) > 2*np.pi+1e-4 for a in arrays):
            raise ValueError('Angles must be radians, not degrees')
        train_a = wrap(np.concatenate([a[::20] for a in arrays[:2]]))
        ref = wrap(arrays[2][::20])
        label = 'User-supplied trajectory angles (verify metadata)'
    else:
        train_a, ref = synthetic(6000,args.seed), synthetic(3000,args.seed+1)
        label = 'Synthetic wrapped mixture (not MD)'
    args.outdir.mkdir(parents=True, exist_ok=True)
    x = encode(train_a)
    target = hist(ref)
    fig, axs = plt.subplots(1,3,figsize=(11,3.8), layout='constrained')
    rows = []
    for ax, method in zip(axs, ['Reference','FM','DDPM']):
        if method == 'Reference':
            a = ref
        else:
            set_seed(args.seed)
            net = MLP(4,64,3)
            dd = DDPM(1000)
            train(net,x,flow_matching_loss if method=='FM' else dd.loss,epochs=args.epochs,seed=args.seed,log_every=50)
            set_seed(args.seed+2)
            # Equal 200 network evaluation budget; this is ambient-space generation + projection.
            gen = sample_ode(net,len(ref),(4,),n_steps=100) if method=='FM' else dd.sample(net,len(ref),(4,),n_steps=200)
            a = decode(gen)
            pred = hist(a)
            radius = np.linalg.norm(gen.numpy().reshape(-1,2,2),axis=-1)
            rows.append({'method':method,'nfe':200,'js_divergence':float(jensenshannon(target.ravel(),pred.ravel())**2),
                         'mean_radial_error':float(np.abs(radius-1).mean()),'n_samples':len(ref)})
        h = hist(a)
        f = -np.log(h); f -= f.min()
        im = ax.imshow(f.T, origin='lower',extent=[-np.pi,np.pi]*2,vmin=0,vmax=7,cmap='viridis_r',aspect='equal')
        ax.set(title=method,xlabel='phi (rad)',ylabel='psi (rad)')
    fig.colorbar(im,ax=axs,label='Relative -log probability (dimensionless)')
    fig.suptitle(label)
    fig.savefig(args.outdir/'landscapes.png',dpi=150)
    with (args.outdir/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (args.outdir/'metadata.json').write_text(json.dumps({'source':str(args.npz) if args.npz else 'synthetic','epochs':args.epochs,'seed':args.seed,'train_count':len(train_a),'reference_count':len(ref),'histogram_bins':36,'pseudocount':0.5},indent=2))
    print(rows)

if __name__=='__main__':
    main()
