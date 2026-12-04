#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

rank_project=${ATRS_RANK_PROJECT:-/root/workspace/ATRS-v2-rank-only}
rank_status="$rank_project/runs/rank_only_v1/ml1m_sasrec_seed42/status.json"
printf 'Waiting for atrs-rank-only to finish\n'
while tmux has-session -t '=atrs-rank-only' 2>/dev/null; do sleep 20; done
"${ATRS_PYTHON:-python}" -c 'import json, sys; status=json.load(open(sys.argv[1]))["status"]; sys.exit(None if status=="EVALUATED" else f"rank_only status: {status}")' "$rank_status"
printf 'Rank-only evaluation completed. Starting cost-only.\n'

cached_clean="$rank_project/runs/source_e00/ml1m_sasrec_seed42"
if [[ -z "${ATRS_CLEAN_RUN:-}" && -s "$cached_clean/e00_manifest.json" ]]; then
    export ATRS_CLEAN_RUN="$cached_clean"
fi
weight=runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt
if [[ ! -s "$weight" && -s "$rank_project/$weight" ]]; then
    mkdir -p "$(dirname "$weight")"
    cp -- "$rank_project/$weight" "$weight"
fi
exec bash scripts/run_rank_only.sh cost_only
