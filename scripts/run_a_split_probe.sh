#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

stamp="$(date -u +%Y%m%d-%H%M%S)-$$"
output="runs/diagnostics/a-split-$stamp"
python -u -m atrs.research t2-t4 --matched-split \
  --config configs/gro_100/ml1m_sasrec_seed42.json --device "${ATRS_DEVICE:-cuda}" \
  --seed 42 --sequences 24 --length 24 --queries 24 --candidates 8 \
  --warmup-epochs 2 --batch-size 128 --reference-rows 16 --output "$output"

package="atrs-ml1m-sasrec-seed42-a-split-probe-$stamp.tar.gz"
tar -czf "$package" -C "$output" config.json result.json
printf '结果包 %s/%s\n' "$PWD" "$package"
