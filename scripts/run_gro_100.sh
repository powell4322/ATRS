#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  random|dfme|become) ;;
  *) printf 'Usage: bash scripts/run_gro_100.sh {random|dfme|become}\n' >&2; exit 2 ;;
esac
if [ "$#" -ne 1 ]; then
  printf 'Choose one experiment per run.\n' >&2
  exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python -u scripts/run_formal.py --configs configs/gro_100/ml1m_sasrec_seed42.json \
  --defenses gro --attacks "$1"

results=gro-ml1m-sasrec-seed42-e100.tar.gz
tar -czf "$results" -C result/gro_100 ml1m_sasrec_seed42
printf '结果包 %s/%s\n' "$PWD" "$results"
