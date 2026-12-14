#!/usr/bin/env bash
# Usage from the project root: DEVICE=mps BAMBOO_PYTHON=.venv/bin/python bash scripts/train_frozen.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${BAMBOO_PYTHON:-${PYTHON:-.venv/bin/python}}
device=${DEVICE:-cpu}
manifest=splits/archive_pilot/images.csv
feature_dir=artifacts/features
out_dir=${OUTPUT_DIR:-results/archive_pilot_frozen}
for seed in 42 123 2026; do
  if [[ -e "$out_dir/seed-$seed/locked_runs.json" ]]; then
    echo "Saved validation lock exists in $out_dir. Use a fresh OUTPUT_DIR for a rerun." >&2
    exit 1
  fi
done
mkdir -p "$feature_dir" "$out_dir"
for encoder in resnet50 dinov2; do
  if [[ ! -e "$feature_dir/$encoder.npz" ]]; then
    "$python_bin" -m bambooscribe.frozen --images "$manifest" --model "$encoder" \
      --output "$feature_dir/$encoder.npz" --device "$device"
  else
    "$python_bin" - "$feature_dir/$encoder.npz" <<'PY_VERIFY'
from pathlib import Path
import json
import sys
from bambooscribe.experiment import digest
path = Path(sys.argv[1])
if digest(path) != json.loads(path.with_suffix(".json").read_text())["cache_sha256"]:
    raise SystemExit(f"Embedding checksum mismatch: {path}")
PY_VERIFY
  fi
done
for seed in 42 123 2026; do
  "$python_bin" -m bambooscribe.experiment train --family-set frozen --seed "$seed" \
    --train-pairs "splits/archive_pilot/train_$seed.csv" --val-pairs splits/archive_pilot/val.csv \
    --cache "$feature_dir/classic.npz" --embedding "resnet50=$feature_dir/resnet50.npz" \
    --embedding "dinov2=$feature_dir/dinov2.npz" --output "$out_dir" | tee "$out_dir/train_$seed.log"
done
