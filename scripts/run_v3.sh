#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

references=${1:?provide the V3 reference directory}
teacher_zip=${2:?provide the Clean teacher zip}
python_bin=${ATRS_PYTHON:-python}
weight=runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt
output=runs/v3_ml1m_sasrec_seed42

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=COMPATIBLE CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ ! -s "$weight" ]]; then
    unzip -n "$teacher_zip" "$weight"
fi
"$python_bin" -u scripts/run_v3.py --references "$references" --output "$output"

shopt -s nullglob
metrics=(SUMMARY.md scores.json preflight.json run_config.json)
for path in "$output"/*/{status,training_complete,cell}.json "$output"/*/progress.jsonl; do
    [[ "$path" == *.partial-*/* ]] || metrics+=("${path#"$output/"}")
done
metrics_archive=atrs-v3-ml1m-sasrec-seed42-metrics.tar.gz
full_archive=atrs-v3-ml1m-sasrec-seed42-full.tar.gz
tar -czf "$metrics_archive.part" -C "$output" "${metrics[@]}"
mv -- "$metrics_archive.part" "$metrics_archive"
tar --exclude='*.partial-*' -czf "$full_archive.part" -C "$(dirname "$output")" "$(basename "$output")"
mv -- "$full_archive.part" "$full_archive"
printf 'V3 artifacts\n%s\n%s\n%s\n' "$PWD/$output/SUMMARY.md" "$PWD/$metrics_archive" "$PWD/$full_archive"
