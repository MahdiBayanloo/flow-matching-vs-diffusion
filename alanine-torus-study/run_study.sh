#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
NS="${1:-5}"
PLATFORM="${2:-CPU}"
DEVICE="${3:-cpu}"
python prepare.py
for seed in 11 22 33 44; do
  python simulate.py --seed "$seed" --ns "$NS" --platform "$PLATFORM"
done
python diagnose.py
python benchmark.py --device "$DEVICE"
