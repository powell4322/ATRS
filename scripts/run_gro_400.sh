#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
bash setup.sh

zip=runs/transfer/ATRS-ML1M-SASRec-seed42-teachers.zip
release=https://github.com/powell4322/ATRS/releases/download/checkpoints-ml1m-sasrec-seed42
sha=12b8258bd3f5a60cf5e52ea6019de520c8a3cc31b038ebca24ac6ae532661304
mkdir -p runs/transfer
if [ ! -f "$zip" ] || ! printf '%s  %s\n' "$sha" "$zip" | sha256sum -c --status; then
  curl -fL --retry 3 -o "$zip.part" "$release/${zip##*/}"
  printf '%s  %s\n' "$sha" "$zip.part" | sha256sum -c -
  mv "$zip.part" "$zip"
fi
unzip -n "$zip"

python -u scripts/run_formal.py --configs configs/gro_400/ml1m_sasrec_seed42.json \
  --defenses gro --attacks random dfme become

results=gro-ml1m-sasrec-seed42-e400.tar.gz
tar -czf "$results" -C result/gro_400 ml1m_sasrec_seed42
printf '结果包：%s/%s\n' "$PWD" "$results"
