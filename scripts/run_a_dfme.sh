#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

mode=${1:-formal}
case "$mode" in
  formal) profile=a_dfme_100; device=cuda ;;
  smoke) profile=a_dfme_smoke; device=cpu ;;
  *) printf 'Usage: bash scripts/run_a_dfme.sh [formal|smoke]\n' >&2; exit 2 ;;
esac

experiment=ml1m_sasrec_seed42
config="runs/$profile/$experiment.json"
python - "$mode" "configs/gro_100/$experiment.json" "$config" <<'PY'
import json
import sys
from pathlib import Path

mode, base, output = sys.argv[1:]
base, output = Path(base), Path(output)
config = json.loads(base.read_text(encoding="utf-8"))
bands = json.loads(Path("configs/random_tail_bands.json").read_text(encoding="utf-8"))["split"]
policy = json.loads(Path("configs/a_dfme_policy.json").read_text(encoding="utf-8"))
config["run_root"] = (output.parent / output.stem).as_posix()
config["runnable_defenses"] = ["a"]
config["random_tail_edit"] = {"bands": bands, "pool_end": 200, "seed": config["seed"]}
config["learning_progress"] = policy
config["configuration_sources"]["run_selection"] = f"Scheme A against DFME at the matched split budget ({mode})"
if mode == "smoke":
    config["attacks"]["dfme"].update(n_sequences=3, sequence_len=5, epochs=1, warmup_steps=0)
    config["surrogate_validation"]["every"] = 1
    policy.update(warmup_sequences=3, warmup_length=5, warmup_epochs=1, reference_rows=4)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

python -u scripts/run_formal.py --configs "$config" --defenses a --attacks dfme \
  --device "${ATRS_DEVICE:-$device}" 2>&1 | python -u scripts/tqdm_progress.py

package="atrs-ml1m-sasrec-seed42-${profile//_/-}.tar.gz"
tar -czf "$package" -C result "$profile"
printf '结果包 %s/%s\n' "$PWD" "$package"
