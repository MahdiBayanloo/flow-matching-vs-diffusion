"""Compare flow matching and wrapped Brownian score diffusion on the angle torus."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import jensenshannon
from geometry import wrap

PI = np.pi
VAR = 16.0  # terminal Brownian variance (rad^2); first Fourier mode exp(-8)


def twrap(x):
    return torch.remainder(x + PI, 2 * PI) - PI


class Field(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width,width),
                                 nn.SiLU(), nn.Linear(width,width), nn.SiLU(), nn.Linear(width,2))

    def forward(self, x, t):
        return self.net(torch.cat([x.sin(), x.cos(), t, (PI*t).sin(), (PI*t).cos()], dim=-1))


def wrapped_score(delta, sigma):
    """Score of wrapped normal via a finite image sum, stable for the chosen sigma <=4."""
    k = torch.arange(-4, 5, device=delta.device, dtype=delta.dtype)
    images = twrap(delta)[..., None] + 2 * PI * k
    logw = -0.5 * (images / sigma[..., None]).square()
    return -(logw.softmax(-1) * images).sum(-1) / sigma.square()


def train(x, method, seed, updates, batch, device):
    torch.manual_seed(seed)
    model = Field().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for i in range(updates):
        y = x[torch.randint(len(x), (batch,), device=device)]
        t = torch.rand(batch, 1, device=device)
        if method == 'flow':
            z = torch.rand_like(y) * (2 * PI) - PI
            v = twrap(y-z)
            xt = twrap(z + t*v)
            target = v
        else:
            t = t * (1-0.001) + 0.001
            sigma = (VAR*t).sqrt()
            xt = twrap(y + sigma*torch.randn_like(y))
            target = sigma * wrapped_score(xt-y, sigma)
        loss = (model(xt,t)-target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 100 == 0 or i == updates-1:
            losses.append([i, float(loss.detach())])
    return model.eval(), losses


@torch.no_grad()
def sample(model, method, n, steps, seed, device):
    torch.manual_seed(seed)
    x = torch.rand(n,2,device=device) * (2*PI) - PI
    if method == 'flow':
        dt = 1/steps
        for i in range(steps):
            t = torch.full((n,1), i*dt, device=device)
            x = twrap(x + dt*model(x,t))
    else:
        # Reverse-time VE SDE on the torus, Euler–Maruyama; one model call per step.
        dt = (1-0.001)/steps
        for i in range(steps):
            t = torch.full((n,1), 1-i*dt, device=device)
            score = model(x,t)/(VAR*t).sqrt()
            x = twrap(x + VAR*dt*score + (VAR*dt)**0.5*torch.randn_like(x))
    return x.cpu().numpy()


def density(x, bins=48):
    h, _, _ = np.histogram2d(*wrap(x).T, bins=bins, range=[[-PI, PI]]*2)
    h = gaussian_filter(h, sigma=1.0, mode='wrap') + 1e-12
    return h/h.sum()


def free_energy(p, temperature=300):
    f = -0.008314462618 * temperature * np.log(p)
    return f-f.min()


def metrics(ref, gen):
    p, q = density(ref), density(gen)
    mask = p > p.max()*0.02
    # Relative free energies compared after removing arbitrary additive offset.
    d = free_energy(p)[mask] - free_energy(q)[mask]
    d -= np.average(d, weights=p[mask])
    return dict(js_divergence=float(jensenshannon(p.ravel(),q.ravel())**2),
                total_variation=float(0.5*np.abs(p-q).sum()),
                free_energy_weighted_rmse_kj_mol=float(np.sqrt(np.average(d*d,weights=p[mask]))))


def load_replica(root, seed):
    folder = root/f'replica_{seed}'
    meta = json.loads((folder/'metadata.json').read_text())
    path = folder/'angles.npz'
    if meta['status'] != 'complete' or meta['seed'] != seed:
        raise ValueError(f'Incomplete replica {seed}')
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta['angles_sha256']:
        raise ValueError(f'Hash mismatch for {seed}')
    with np.load(path) as f:
        a = f['angles']
    if a.ndim != 2 or a.shape[1] != 2 or len(a) != meta['frames'] or not np.isfinite(a).all():
        raise ValueError(f'Invalid angles for replica {seed}')
    return a, meta


def report(out, ref, train_data, examples, records, metadata):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import csv
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    (out/'experiment.json').write_text(json.dumps(metadata,indent=2))
    names = ['Held-out MD','Training MD','Flow matching','Wrapped diffusion'] if not metadata['synthetic_smoke'] else ['Synthetic holdout','Synthetic train','Flow matching','Wrapped diffusion']
    distributions = [ref,train_data,examples['flow'],examples['diffusion']]
    fig, axes=plt.subplots(2,2,figsize=(9,8), constrained_layout=True)
    for ax,name,data in zip(axes.flat,names,distributions):
        im=ax.imshow(free_energy(density(data)).T,origin='lower',extent=(-180,180,-180,180),vmin=0,vmax=15,cmap='viridis_r',aspect='equal')
        ax.set(title=name,xlabel='φ (degrees)',ylabel='ψ (degrees)',xticks=[-180,-90,0,90,180],yticks=[-180,-90,0,90,180])
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Relative histogram free energy (kJ/mol)')
    fig.suptitle('SYNTHETIC SOFTWARE TEST — not molecular data' if metadata['synthetic_smoke'] else 'Alanine dipeptide: periodic density comparison (first model seed)')
    fig.savefig(out/'ramachandran.png',dpi=180); plt.close(fig)
    keys=['js_divergence','total_variation','free_energy_weighted_rmse_kj_mol']
    methods=['empirical','flow','diffusion']
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    lines=['# Benchmark results','', '**SYNTHETIC SOFTWARE TEST — NOT molecular results.**' if metadata['synthetic_smoke'] else '**OpenMM trajectory benchmark.**', '', '| Method | JS divergence | Total variation | Free-energy RMSE (kJ/mol) |','|---|---:|---:|---:|']
    for method in methods:
        values=[]
        for k in keys:
            a=np.array([r[k] for r in records if r['method']==method]); values.append(f'{a.mean():.4f} ± {a.std(ddof=1) if len(a)>1 else 0:.4f}')
        lines.append('| '+method+' | '+' | '.join(values)+' |')
    for ax,k in zip(axes,keys):
        arrays=[np.array([r[k] for r in records if r['method']==m]) for m in methods]
        ax.bar(methods,[a.mean() for a in arrays],yerr=[a.std(ddof=1) if len(a)>1 else 0 for a in arrays],capsize=4)
        ax.set_title(k.replace('_',' '),fontsize=9); ax.tick_params(axis='x',rotation=20)
    fig.savefig(out/'seed_metrics.png',dpi=180); plt.close(fig)
    lines += ['', 'Means ± sample standard deviations across model/sampling seeds, not confidence intervals.', 'Both learned models use the same MLP and training updates; each sampler uses one network evaluation per step. The diffusion baseline is a wrapped Brownian score model, not the original Euclidean DDPM.', 'Histogram free energies are descriptive estimates, not evidence of equilibrium. A held-out MD replica reduces frame leakage but can differ in basin coverage; correlated frames and undersampled transitions limit conclusions.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=Path('runs'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--train-seeds',type=int,nargs='+',default=[11,22,33])
    p.add_argument('--test-seed',type=int,default=44)
    p.add_argument('--model-seeds',type=int,nargs='+',default=[1,2,3])
    p.add_argument('--updates',type=int,default=6000)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--nfe',type=int,default=256)
    p.add_argument('--samples',type=int,default=5000)
    p.add_argument('--device',default='cpu')
    p.add_argument('--smoke',action='store_true',help='Synthetic software test, never a molecular result')
    a=p.parse_args()
    if a.test_seed in a.train_seeds or len(set(a.train_seeds))!=len(a.train_seeds): p.error('Replica seeds must be disjoint and unique')
    if min(a.updates,a.batch,a.nfe,a.samples)<1: p.error('Positive experiment sizes required')
    if a.smoke:
        rng=np.random.default_rng(42)
        train_data=wrap(rng.normal(size=(500,2))+rng.choice([-1,1],(500,1))*2)
        ref=wrap(rng.normal(size=(300,2))+rng.choice([-1,1],(300,1))*2)
        a.updates=min(a.updates,20); a.nfe=min(a.nfe,8); a.samples=min(a.samples,200); a.model_seeds=[1,2,3]
        # Prevent synthetic outputs from being mistaken for or overwriting MD results.
        a.out=a.out/'SYNTHETIC_SMOKE_ONLY'
        manifests=[]
    else:
        pairs=[load_replica(a.runs,s) for s in a.train_seeds]
        ref,test_meta=load_replica(a.runs,a.test_seed)
        manifests=[m for _,m in pairs]+[test_meta]
        signature=lambda m: (m['temperature_K'],m['pressure_atm'],m['forcefield'],m['timestep_ps'],m['stride_ps'],m['production_ns'],m['equilibration_ps'],m['input_sha256'])
        if len(set(map(signature,manifests)))!=1: raise ValueError('Replica protocols differ')
        train_data=np.concatenate([x for x,_ in pairs])
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    x=torch.tensor(train_data,dtype=torch.float32,device=a.device)
    records=[]; examples={}
    for seed in a.model_seeds:
        rng=np.random.default_rng(seed)
        empirical=train_data[rng.integers(len(train_data),size=a.samples)]
        records.append(dict(method='empirical',seed=seed,**metrics(ref,empirical)))
        for method in ['flow','diffusion']:
            model, losses=train(x,method,seed,a.updates,a.batch,a.device)
            gen=sample(model,method,a.samples,a.nfe,seed+1000,a.device)
            if not np.isfinite(gen).all(): raise RuntimeError('Non-finite model samples')
            if method not in examples: examples[method]=gen
            records.append(dict(method=method,seed=seed,**metrics(ref,gen)))
            torch.save(model.state_dict(),a.out/f'{method}_{seed}.pt')
            np.savez_compressed(a.out/f'{method}_{seed}.npz',angles=gen,losses=losses)
            print(records[-1],flush=True)
    np.savez_compressed(a.out/'reference.npz',train=train_data,holdout=ref)
    report(a.out,ref,train_data,examples,records,dict(synthetic_smoke=a.smoke,train_seeds=a.train_seeds,test_seed=a.test_seed,model_seeds=a.model_seeds,updates=a.updates,batch=a.batch,nfe=a.nfe,samples=a.samples,device=a.device,torch_version=torch.__version__,replicas=manifests))

if __name__=='__main__':
    main()
