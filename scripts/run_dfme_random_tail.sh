#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

profile=random_tail_90
experiment=ml1m_sasrec_seed42
config="configs/$profile/$experiment.json"
case "${1:-}" in
  smoke)
    profile="${profile}_smoke"
    smoke_config="runs/$profile/$experiment.json"
    python - "$config" "$smoke_config" <<'PY'
import json
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:])
config = json.loads(source.read_text(encoding="utf-8"))
config["run_root"] = (output.parent / output.stem).as_posix()
config["attacks"]["dfme"].update(n_sequences=8, sequence_len=20, epochs=1, warmup_steps=0)
config["configuration_sources"]["run_selection"] = "90-item control smoke only: 8 sequences, length 20, 1 epoch"
config["surrogate_validation"]["every"] = 1
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
    config="$smoke_config"
    ;;
  formal) ;;
  *) printf 'Usage: bash scripts/run_dfme_random_tail.sh {smoke|formal}\n' >&2; exit 2 ;;
esac

python -u scripts/run_formal.py --configs "$config" --defenses random-tail --attacks dfme \
  2>&1 | python -u scripts/tqdm_progress.py

package="atrs-ml1m-sasrec-seed42-dfme-${profile//_/-}.tar.gz"
tar -czf "$package" -C "result/$profile" "$experiment" SUMMARY.md
printf '结果包 %s/%s\n' "$PWD" "$package"
