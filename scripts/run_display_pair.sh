#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

python_bin=${ATRS_PYTHON:-python}
teacher_zip=${ATRS_TEACHER_ZIP:-/root/ATRS-ML1M-SASRec-seed42-teachers.zip}
teacher=runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt
run=runs/display_pair_v1/ml1m_sasrec_seed42
manifest="$run/pair_manifest.json"
metrics_archive=atrs-ml1m-sasrec-seed42-display-pair-e100-metrics.tar.gz
full_archive=atrs-ml1m-sasrec-seed42-display-pair-e100-full.tar.gz

if (($# != 0)) && [[ $# != 2 || $1 != --followup-only ]]; then
    printf 'Usage: bash scripts/run_display_pair.sh [--followup-only COMPLETED_PAIR_DIR]\n' >&2
    exit 2
fi

printf '\n[%s] Checking the formal run assets\n' "$(date '+%F %T %Z')"
"$python_bin" -c 'import sys, torch; assert sys.version_info >= (3, 10); assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.cuda.get_device_name(0))'
if [[ ! -f "$teacher" ]]; then
    unzip -n "$teacher_zip" "$teacher"
fi
sha256sum -c <<'EOF'
b725f3acb3986fe3130bffd1e77a74d182a1f51799567a236dbd60270f95b0a2  data/ml-1m.txt
4d61eaee20323dd29881eaf8d7e4660c62be2aa4a58e9b74d28c23b73ac07ece  runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt
EOF

if (($# == 2)); then
    exec bash scripts/run_display_factorial.sh "$2"
fi

if [[ ! -f "$manifest" ]]; then
    if [[ -e "$run" ]]; then
        printf 'Incomplete training in %s. Existing run assets are retained.\n' "$run" >&2
        exit 1
    fi
    printf '\n[%s] Starting teacher regression and two 100-epoch arms\n' "$(date '+%F %T %Z')"
    "$python_bin" -u scripts/train_display_pair.py --mode formal --device cuda --output "$run"
fi

printf '\n[%s] Checking the paired manifest and scoring the snapshots\n' "$(date '+%F %T %Z')"
if [[ -s "$run/scores.json" && -s "$run/SUMMARY.md" ]]; then
    "$python_bin" scripts/score_display_study.py --study pair --manifest "$manifest" --check
else
    scratch=$(mktemp -d "$run/.score.XXXXXXXX")
    trap 'rm -f -- "$scratch/scores.json" "$scratch/SUMMARY.md"; rmdir -- "$scratch"' EXIT
    "$python_bin" -u scripts/score_display_study.py --study pair --device cuda --manifest "$manifest" \
        --output "$scratch/scores.json" --summary "$scratch/SUMMARY.md"
    mv -- "$scratch/scores.json" "$scratch/SUMMARY.md" "$run/"
    rmdir -- "$scratch"
    trap - EXIT
fi

printf '\n[%s] Packaging the results\n' "$(date '+%F %T %Z')"
tar -czf "$metrics_archive.part" -C "$run" teacher_display.json pair_manifest.json scores.json SUMMARY.md \
    random_split/cell.json random_split/progress.jsonl \
    constrained_a_plus_b/cell.json constrained_a_plus_b/progress.jsonl
mv -- "$metrics_archive.part" "$metrics_archive"
tar -czf "$full_archive.part" -C "$(dirname "$run")" "$(basename "$run")"
mv -- "$full_archive.part" "$full_archive"
printf '\n[%s] Pair complete\n%s\n%s\n%s\n' "$(date '+%F %T %Z')" \
    "$PWD/$run/SUMMARY.md" "$PWD/$metrics_archive" "$PWD/$full_archive"
bash scripts/run_display_factorial.sh "$run"
printf '\n[%s] Complete\n' "$(date '+%F %T %Z')"
