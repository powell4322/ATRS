#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

python_bin=${ATRS_PYTHON:-python}
profile=gro_narm_100
experiment=ml1m_narm_seed42
metrics_archive=gro-ml1m-narm-seed42-e100-metrics.tar.gz
full_archive=gro-ml1m-narm-seed42-e100-full.tar.gz

printf '\n[%s] Starting ML-1M NARM Clean/GRO and six matched cells\n' "$(date '+%F %T %Z')"
"$python_bin" -u scripts/run_formal.py --configs "configs/$profile/$experiment.json" \
    --device cuda --defenses none gro --attacks random dfme become --restart-incomplete-attacks

tar -czf "$metrics_archive.part" -C "result/$profile" SUMMARY.md "$experiment"
mv -- "$metrics_archive.part" "$metrics_archive"
tar -czf "$full_archive.part" "runs/$profile/$experiment" "result/$profile"
mv -- "$full_archive.part" "$full_archive"
printf '\n[%s] NARM GRO complete\n%s\n%s\n%s\n' "$(date '+%F %T %Z')" \
    "$PWD/result/$profile/SUMMARY.md" "$PWD/$metrics_archive" "$PWD/$full_archive"
