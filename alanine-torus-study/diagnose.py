"""Inspect MD coverage, thermodynamics, and correlated sampling before training."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark import load_replica, density


def statistical_inefficiency(x):
    """Approximate initial-positive-sequence integrated autocorrelation factor."""
    x=np.asarray(x,float); x=x-x.mean(); n=len(x)
    if n<4 or np.dot(x,x)<1e-14: return None
    f=np.fft.rfft(x,n=2*n); ac=np.fft.irfft(f*f.conj())[:n]; ac/=ac[0]
    g=1.0
    for i in range(1,n-1,2):
        pair=ac[i]+ac[i+1]
        if pair<=0: break
        g+=2*pair
    return float(max(1,g))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=Path('runs'))
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33,44])
    p.add_argument('--out',type=Path,default=Path('diagnostics'))
    args=p.parse_args(); args.out.mkdir(exist_ok=False,parents=True)
    fig,ax=plt.subplots(len(args.seeds),3,figsize=(12,3*len(args.seeds)),squeeze=False,constrained_layout=True)
    results=[]
    for i,seed in enumerate(args.seeds):
        a,meta=load_replica(args.runs,seed); t=np.arange(1,len(a)+1)*meta['stride_ps']/1000
        for j,k in enumerate(['phi','psi']):
            ax[i,j].scatter(t,np.degrees(a[:,j]),s=1,alpha=.5)
            ax[i,j].set(xlabel='Production time (ns)',ylabel=f'{k} (degrees)',ylim=(-180,180),title=f'Replica {seed}: {k}')
        ax[i,2].imshow(density(a).T,origin='lower',extent=(-180,180,-180,180),aspect='equal')
        ax[i,2].set(xlabel='φ (degrees)',ylabel='ψ (degrees)',title='Periodic-smoothed occupancy')
        g={f'{name}_{fun}':statistical_inefficiency(f(a[:,j])) for j,name in enumerate(['phi','psi']) for fun,f in [('sin',np.sin),('cos',np.cos)]}
        effective={k:(len(a)/v if v else None) for k,v in g.items()}
        thermo=np.genfromtxt(args.runs/f'replica_{seed}'/'thermo.csv',delimiter=',',skip_header=1,ndmin=2)
        results.append(dict(seed=seed,frames=len(a),production_ns=meta['production_ns'],statistical_inefficiency=g,approx_effective_samples=effective,thermo_finite=bool(np.isfinite(thermo).all())))
    fig.savefig(args.out/'replica_traces.png',dpi=180); plt.close(fig)
    (args.out/'diagnostics.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
    print('Inspect traces and basin coverage manually; effective sample estimates do not establish equilibrium.')

if __name__=='__main__': main()
