#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
display_status=0
if (($# == 0)); then
    bash scripts/run_display_pair.sh || display_status=$?
elif (($# == 2)) && [[ $1 == --after-pair ]]; then
    bash scripts/run_display_pair.sh --followup-only "$2" || display_status=$?
elif (($# != 1)) || [[ $1 != --narm-only ]]; then
    printf 'Usage: bash scripts/run_overnight.sh [--after-pair COMPLETED_PAIR_DIR | --narm-only]\n' >&2
    exit 2
fi

if ((display_status)); then
    printf '\nDisplay stage exited %d. Continuing the independent NARM GRO stage.\n' "$display_status" >&2
fi
bash scripts/run_narm_gro.sh
if ((display_status)); then
    exit "$display_status"
fi
printf '\n[%s] Overnight queue complete\n' "$(date '+%F %T %Z')"
