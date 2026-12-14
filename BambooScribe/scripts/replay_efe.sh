#!/usr/bin/env bash
# Refit the archived programs and rebuild the held-out comparison in an empty directory.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# != 1 ]]; then echo "Usage: bash scripts/replay_efe.sh NEW_DIRECTORY" >&2; exit 2; fi
mkdir "$1"
target=$(cd "$1" && pwd)
python_bin=${BAMBOO_PYTHON:-"$project/.venv/bin/python"}
mkdir -p "$target"/{results,reports,artifacts/features,splits}
cp -R "$project/bambooscribe" "$project/configs" "$target/"
for cache in classic.npz dinov2.npz; do
  ln -s "$project/artifacts/features/$cache" "$target/artifacts/features/$cache"
done
ln -s "$project/splits/archive_pilot" "$target/splits/archive_pilot"
for entry in cohort_lock.json archive_pilot archive_pilot_frozen hard_25 hard_50 siamese; do
  ln -s "$project/results/$entry" "$target/results/$entry"
done
ln -s "$project/reports/siamese_comparison" "$target/reports/siamese_comparison"
cd "$target"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
"$python_bin" -m bambooscribe.efe_design
"$python_bin" -m bambooscribe.efe_search seal fixed random oneshot round1
"$python_bin" -m bambooscribe.efe_eval prepare
"$python_bin" -m bambooscribe.efe_search run round1 round2 round3 fixed random oneshot
"$python_bin" -m bambooscribe.efe_search archive
"$python_bin" -m bambooscribe.efe_outer fit
"$python_bin" -m bambooscribe.efe_outer test
"$python_bin" -m bambooscribe.efe_verify
"$python_bin" -m bambooscribe.efe_flow
"$python_bin" -m bambooscribe.efe_report
"$python_bin" -m bambooscribe.efe_selected_compare
