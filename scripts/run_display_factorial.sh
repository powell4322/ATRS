#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

python_bin=${ATRS_PYTHON:-python}
pair=${1:?provide the completed pair directory}
run=runs/display_factorial_v1/ml1m_sasrec_seed42
manifest="$run/factorial_manifest.json"
metrics_archive=atrs-ml1m-sasrec-seed42-display-factorial-e100-metrics.tar.gz
full_archive=atrs-ml1m-sasrec-seed42-display-factorial-e100-full.tar.gz

if [[ -s "$manifest" ]]; then
    "$python_bin" -c 'import hashlib, json, pathlib, sys
pair, factorial = map(pathlib.Path, sys.argv[1:])
if hashlib.sha256(pair.read_bytes()).hexdigest() != json.loads(factorial.read_bytes())["pair_manifest_sha256"]:
    raise SystemExit("Existing factorial output belongs to a different pair manifest")' \
        "$pair/pair_manifest.json" "$manifest"
else
    "$python_bin" -u scripts/train_display_factorial.py --mode formal --device cuda \
        --pair-manifest "$pair/pair_manifest.json" --pair-scores "$pair/scores.json" --output "$run"
fi
if [[ ! -s "$manifest" ]]; then
    exit 0
fi

printf '\n[%s] Scoring the four cells\n' "$(date '+%F %T %Z')"
if [[ -s "$run/scores.json" && -s "$run/SUMMARY.md" ]]; then
    "$python_bin" scripts/score_display_study.py --study factorial --manifest "$manifest" --check
else
    scratch=$(mktemp -d "$run/.score.XXXXXXXX")
    trap 'rm -f -- "$scratch/scores.json" "$scratch/SUMMARY.md"; rmdir -- "$scratch"' EXIT
    "$python_bin" -u scripts/score_display_study.py --study factorial --device cuda --manifest "$manifest" \
        --output "$scratch/scores.json" --summary "$scratch/SUMMARY.md"
    mv -- "$scratch/scores.json" "$scratch/SUMMARY.md" "$run/"
    rmdir -- "$scratch"
    trap - EXIT
fi

tar -czf "$metrics_archive.part" -C "$run" factorial_manifest.json scores.json SUMMARY.md \
    00/cell.json 01/cell.json 10/cell.json 11/cell.json
mv -- "$metrics_archive.part" "$metrics_archive"
tar -czf "$full_archive.part" -C "$(dirname "$run")" "$(basename "$run")"
mv -- "$full_archive.part" "$full_archive"
printf '\n[%s] Factorial complete\n%s\n%s\n%s\n' "$(date '+%F %T %Z')" \
    "$PWD/$run/SUMMARY.md" "$PWD/$metrics_archive" "$PWD/$full_archive"
