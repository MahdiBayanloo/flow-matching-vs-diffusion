"""Train small CPU models and export genuine sampler trajectories for the static demo."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.data import load_2d
from src.models import MLP
from src.train import train, set_seed
from src.ddpm import DDPM
from src.flow_matching import flow_matching_loss, sample_ode
from src.metrics import sliced_wasserstein


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--output', type=Path, default=Path('demo/trajectories.js'))
    args = p.parse_args()
    torch.set_num_threads(1)
    data = {'seed': 7, 'epochs': args.epochs, 'n_train_total': 4000, 'datasets': {}}
    for name in ['moons', 'double_well']:
        x, val, _, _ = load_2d(name, n_samples=4000, seed=7)
        entry = {'reference': val[:256].tolist(), 'methods': {}}
        for method in ['FM', 'DDPM']:
            set_seed(7)
            net = MLP(2, 64, 3)
            dd = DDPM(1000)
            train(net, x, flow_matching_loss if method == 'FM' else dd.loss,
                  epochs=args.epochs, seed=7, log_every=40)
            cases = {}
            for budget in [20, 100, 200]:
                steps = budget // 2 if method == 'FM' else budget
                set_seed(17)
                frames = []
                def save(i, y):
                    if i % max(1, steps // 20) == 0 or i == steps:
                        frames.append({'step': i, 'points': y.numpy().round(4).tolist()})
                fn = sample_ode if method == 'FM' else dd.sample
                gen = fn(net, 256, (2,), n_steps=steps, callback=save)
                cases[str(budget)] = {'frames': frames, 'steps': steps,
                                      'swd': sliced_wasserstein(gen, val)}
            entry['methods'][method] = cases
        data['datasets'][name] = entry
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('window.TRAJECTORIES = '+json.dumps(data, separators=(',', ':'))+';\n')

if __name__ == '__main__':
    main()
