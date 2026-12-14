#!/usr/bin/env bash
# Create a separate experiment directory to preserve existing locks and results.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# != 1 ]]; then echo "Usage: bash scripts/reproduce.sh NEW_DIRECTORY" >&2; exit 2; fi
target=$1
mkdir "$target"
target=$(cd "$target" && pwd)
python_bin=${BAMBOO_PYTHON:-"$project/.venv/bin/python"}
python_bin=$("$python_bin" -c 'import sys; print(sys.executable)')
mkdir -p "$target"/{scripts,data,reports,artifacts}
cp -R "$project/bambooscribe" "$project/tests" "$target/"
cp "$project/scripts/train_classic.sh" "$project/scripts/train_frozen.sh" "$target/scripts/"
cp -R "$project/data/reference" "$target/data/"
cp "$project/reports/published_counts.csv" "$target/reports/"
if [[ -d "$project/artifacts/checkpoints" ]]; then
  cp -R "$project/artifacts/checkpoints" "$target/artifacts/"
fi
cd "$target"
if [[ -f "$project/data/raw/labels.csv" ]]; then
  cp -R "$project/data/raw" data/
else
  "$python_bin" -m bambooscribe.recover
fi
"$python_bin" -m bambooscribe.audit --labels data/raw/labels.csv
"$python_bin" -m bambooscribe.audit_figures
prior=splits/preliminary_full_image_hash/archive_pilot
"$python_bin" -m bambooscribe.split --output "$prior"
"$python_bin" -m bambooscribe.augmentation_check
"$python_bin" -m bambooscribe.foreground_check --folds "$prior/images.csv"
"$python_bin" -m bambooscribe.split --foreground-candidates reports/image_audit/foreground_candidates.csv
BAMBOO_PYTHON="$python_bin" bash scripts/train_classic.sh
"$python_bin" -m bambooscribe.hard_pairs
"$python_bin" -m bambooscribe.cohort train-hard
"$python_bin" -m bambooscribe.budget
PYTHON="$python_bin" bash scripts/train_frozen.sh
"$python_bin" -m bambooscribe.cohort lock
"$python_bin" -m bambooscribe.cohort test
"$python_bin" -m bambooscribe.uncertainty
"$python_bin" -m bambooscribe.visualize
"$python_bin" -m pytest -q
