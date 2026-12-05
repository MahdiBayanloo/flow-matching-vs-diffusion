"""Prevent incompatible configurations from sharing cached results."""
import json
from pathlib import Path


def guard_run(outdir, name, args, ignore=()):
    root = Path(outdir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}.config.json"
    config = {k: v for k, v in vars(args).items() if k not in {*ignore, 'outdir'}}
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError(f"Configuration differs from {path}; choose a fresh --outdir")
    else:
        if (root / 'cache').exists() or any((root / 'tables').glob('*.csv')):
            raise ValueError(f"Untracked outputs in {root}; choose a fresh --outdir")
        path.write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
