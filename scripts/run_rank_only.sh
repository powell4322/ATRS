#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=COMPATIBLE

python_bin=${ATRS_PYTHON:-python}
teacher_zip=${ATRS_TEACHER_ZIP:-/root/ATRS-ML1M-SASRec-seed42-teachers.zip}
weight=runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt
run=runs/rank_only_v1/ml1m_sasrec_seed42
archive=${ATRS_E00_ARCHIVE:-/root/atrs-ml1m-sasrec-seed42-e00-full.tar.gz}
clean_run=${ATRS_CLEAN_RUN:-/root/workspace/ATRS-v2-e00/runs/v2_e00/ml1m_sasrec_seed42}
metrics=atrs-ml1m-sasrec-seed42-rank-only-e100-metrics.tar.gz
full=atrs-ml1m-sasrec-seed42-rank-only-e100-full.tar.gz

if [[ ! -s "$weight" ]]; then
    unzip -n "$teacher_zip" "$weight"
fi
if [[ ! -s "$clean_run/clean/queries.jsonl.gz" ]]; then
    clean_run=runs/source_e00/ml1m_sasrec_seed42
    if [[ ! -s "$clean_run/clean/queries.jsonl.gz" || ! -s "$clean_run/clean/terminal.jsonl.gz" ||
          ! -s "$clean_run/clean/checkpoints/epoch_100.pt" || ! -s "$clean_run/clean/checkpoints/epoch_080.pt" ||
          ! -s "$clean_run/e00_manifest.json" ]]; then
        printf '%s  %s\n' 642e6d98be943e679bf89427816d7e2523f41571773b0e8724b78b4e6c2f9dbb "$archive" | sha256sum -c -
        mkdir -p runs/source_e00
        tar -xzf "$archive" -C runs/source_e00 \
            ml1m_sasrec_seed42/e00_manifest.json \
            ml1m_sasrec_seed42/clean/queries.jsonl.gz ml1m_sasrec_seed42/clean/terminal.jsonl.gz \
            ml1m_sasrec_seed42/clean/checkpoints/epoch_080.pt ml1m_sasrec_seed42/clean/checkpoints/epoch_100.pt
    fi
fi

if [[ ! -s "$run/rank_only_manifest.json" ]]; then
    "$python_bin" -u scripts/run_rank_only.py --mode check --device cuda --clean-run "$clean_run"
    "$python_bin" -u scripts/run_rank_only.py --mode formal --device cuda --clean-run "$clean_run" --output "$run"
elif [[ ! -s "$run/scores.json" && ! -s "$run/SUMMARY.md" ]]; then
    "$python_bin" -u scripts/run_rank_only.py --mode evaluate --device cuda --clean-run "$clean_run" --output "$run"
fi

"$python_bin" -c 'import json, sys; assert json.load(open(sys.argv[1]))["status"] == "EVALUATED"' "$run/status.json"
tar -czf "$metrics.part" -C "$run" SUMMARY.md scores.json status.json rank_only_manifest.json \
    rank_only/cell.json rank_only/progress.jsonl
mv -- "$metrics.part" "$metrics"
tar -czf "$full.part" -C "$(dirname "$run")" "$(basename "$run")"
mv -- "$full.part" "$full"
printf 'Rank-only results\n%s\n%s\n%s\n' "$PWD/$run/SUMMARY.md" "$PWD/$metrics" "$PWD/$full"
