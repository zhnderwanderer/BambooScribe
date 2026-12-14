#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${BAMBOO_PYTHON:-.venv/bin/python}"
protocol=splits/archive_pilot
out=results/archive_pilot
mkdir -p "$out"
"$py" -m bambooscribe.experiment features --images "$protocol/images.csv" --jobs 4
for seed in 42 123 2026; do
  if [[ ! -f "$out/seed-$seed/locked_runs.json" ]]; then
    "$py" -m bambooscribe.experiment train --output "$out" --seed "$seed" --train-pairs "$protocol/train_$seed.csv" --val-pairs "$protocol/val.csv" | tee "$out/train_$seed.log"
  fi
done
