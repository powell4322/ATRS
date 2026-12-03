"""Reuse published CPU readouts and fill missing offline ATRS V2 evaluation stages."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from audit_v2_display import (
    DATA_SHA,
    MANIFEST_SHA,
    TEACHER_SHA,
    SASRec,
    archived,
    clean_snapshot,
    load_split,
    popularity_groups,
    sha256,
)
from replay_v2_controls import evaluate
from v2_validation_pool import validation_pools

FORMAL_ARCHIVE = "12135574f200edaa3080ca27cbd1b4f434b15a005ac2c83fe3d5393c96ebabda"
PUBLISHED = Path("result/v2_all_replay/ml1m_sasrec_seed42")
TEACHER = Path("runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt")


def write_report(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / "report.json"
        pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
        os.link(pending, path)


def archive_counts(source, split):
    groups = popularity_groups(Counter(i for seq in split.train.values() for i in seq), split.n_items)
    if source.is_dir():
        arms = archived(source, groups)
    else:
        if sha256(source) != FORMAL_ARCHIVE:
            raise ValueError("unexpected display-pair full archive")
        names = ["pair_manifest.json"] + [
            f"{arm}/{kind}.jsonl.gz"
            for arm in ("random_split", "constrained_a_plus_b")
            for kind in ("queries", "terminal")
        ]
        with TemporaryDirectory() as tmp, tarfile.open(source, "r:gz") as tar:
            root = Path(tmp)
            for name in names:
                member = tar.getmember(f"ml1m_sasrec_seed42/{name}")
                if not member.isfile():
                    raise ValueError(f"unexpected archive entry {name}")
                dest = root / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                with tar.extractfile(member) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            arms = archived(root, groups)
    return {"manifest_sha256": MANIFEST_SHA, "data_sha256": DATA_SHA, "arms": arms}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output-dir", type=Path, default=PUBLISHED)
    p.add_argument("--archive", type=Path, help="formal pair .tar.gz or directory with pair_manifest.json")
    p.add_argument("--clean-snapshot", type=Path, help="existing formal Clean epoch-100 snapshot")
    p.add_argument(
        "--factorial-manifest", type=Path, help="existing complete formal 00/01/10/11 snapshot manifest"
    )
    args = p.parse_args()
    split = load_split("data/ml-1m.txt")
    if split.source_sha256 != DATA_SHA:
        raise ValueError("ML-1M data hash mismatch")
    checks = json.loads((PUBLISHED / "published_sha256.json").read_bytes())

    # Published byte hashes use LF to allow either Git checkout line ending.
    def fingerprint(path):
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    def save(name, report):
        path = args.output_dir / name
        write_report(path, report)
        write_report(
            path.with_suffix(".receipt.json"), {"sha256": fingerprint(path), "data_sha256": DATA_SHA}
        )

    def reused(name):
        dest = args.output_dir / name
        if not dest.exists():
            return False
        digest = fingerprint(dest)
        receipt = dest.with_suffix(".receipt.json")
        local = receipt.is_file() and json.loads(receipt.read_bytes()) == {
            "sha256": digest,
            "data_sha256": DATA_SHA,
        }
        if not local and digest != checks.get(name):
            raise ValueError(f"unverified existing result {dest}; use a fresh output directory")
        print("Reuse", dest, flush=True)
        return True

    if not reused("e01_archive.json"):
        if args.archive:
            save("e01_archive.json", archive_counts(args.archive, split))
        else:
            print("E01 archived trajectories require --archive")
    controls = args.output_dir / "validation_controls.json"
    if not reused(controls.name):
        save(controls.name, evaluate(validation_pools(split, args.device), split, args.device))
    elif json.loads(controls.read_bytes())["device"] != args.device:
        print(
            "Reused controls have a different device. Supply a new --output-dir for a device-specific replication."
        )

    if args.clean_snapshot:
        output = args.output_dir / "clean_e100_test.json"
        if output.exists():
            old = json.loads(output.read_bytes())
            if old["sha256"] != sha256(args.clean_snapshot) or old["device"] != args.device:
                raise ValueError("existing Clean result has different inputs")
        else:
            if sha256(TEACHER) != TEACHER_SHA:
                raise ValueError("unexpected teacher")
            saved = torch.load(TEACHER, map_location="cpu", weights_only=True)
            model = SASRec(**saved["model_config"])
            model.load_state_dict(saved["model"])
            torch.set_num_threads(2)
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            options = SimpleNamespace(batch_size=64, device=args.device, fold="test")
            users = sorted(split.users, key=lambda u: len(split.train[u]))
            result = clean_snapshot(args.clean_snapshot, model, split, users, options)
            write_report(
                output,
                dict(
                    result, device=args.device, fold="test", data_sha256=DATA_SHA, teacher_sha256=TEACHER_SHA
                ),
            )
    else:
        print("E00 display_utility_v1 Clean E100 checkpoint missing; legacy Clean is summarized separately.")
    if args.factorial_manifest:
        manifest = json.loads(args.factorial_manifest.read_bytes())
        if manifest.get("study") != "factorial" or manifest.get("mode") != "formal":
            raise ValueError("expected a formal factorial manifest")
        output = args.output_dir / "factorial_test.json"
        if output.exists():
            if json.loads(output.read_bytes())["manifest_sha256"] != sha256(args.factorial_manifest):
                raise ValueError("existing factorial result belongs to a different manifest")
        else:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/score_display_study.py",
                    "--study",
                    "factorial",
                    "--manifest",
                    str(args.factorial_manifest),
                    "--device",
                    args.device,
                    "--output",
                    str(output),
                ],
                check=True,
            )
    else:
        print("E08 formal factorial incomplete; only protected/protected M11 is available.")


if __name__ == "__main__":
    main()
