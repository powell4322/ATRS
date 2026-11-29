#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

mode=${1:-}
selection=${2:-}
experiment=ml1m_sasrec_seed42
case "$mode" in
  smoke) selection=${selection:-split}; suffix=_smoke ;;
  formal) selection=${selection:-all}; suffix= ;;
  *) printf 'Usage: bash scripts/run_dfme_random_tail.sh {smoke|formal} [split|early|late|all]\n' >&2; exit 2 ;;
esac
case "$selection" in
  split|early|late) variants=("$selection") ;;
  all) variants=(split early late) ;;
  *) printf 'Choose a variant: split, early, late or all.\n' >&2; exit 2 ;;
esac

profiles=()
for variant in "${variants[@]}"; do
  profile="random_tail_bands_${variant}${suffix}"
  config="runs/$profile/$experiment.json"
  python - "$mode" "$variant" "configs/gro_100/$experiment.json" "$config" <<'PY'
import json
import sys
from pathlib import Path

mode, variant, source, output = sys.argv[1:]
source, output = Path(source), Path(output)
config = json.loads(source.read_text(encoding="utf-8"))
bands = json.loads(Path("configs/random_tail_bands.json").read_text(encoding="utf-8"))[variant]
config["run_root"] = (output.parent / output.stem).as_posix()
config["runnable_defenses"] = ["random-tail"]
config["random_tail_edit"] = {"bands": bands, "pool_end": 200, "seed": config["seed"]}
config["configuration_sources"]["run_selection"] = f"DFME random tail band control: {variant} ({mode})"
if mode == "smoke":
    config["attacks"]["dfme"].update(n_sequences=8, sequence_len=20, epochs=1, warmup_steps=0)
    config["surrogate_validation"]["every"] = 1
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
  printf '\nDFME %s (%s)\n' "$variant" "$mode"
  python -u scripts/run_formal.py --configs "$config" --defenses random-tail --attacks dfme \
    --device "${ATRS_DEVICE:-cuda}" 2>&1 | python -u scripts/tqdm_progress.py
  profiles+=("$profile")
done

package="atrs-ml1m-sasrec-seed42-dfme-rank-bands"
[[ "$selection" == all ]] || package+="-$selection"
package+="${suffix//_/-}.tar.gz"
tar -czf "$package" -C result "${profiles[@]}"
printf '结果包 %s/%s\n' "$PWD" "$package"
