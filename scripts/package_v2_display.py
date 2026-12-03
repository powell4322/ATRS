"""Package the fixed ML-1M inputs and isolated teacher audit for offline replay."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt"
FILES = (
    "scripts/audit_v2_display.py",
    "docs/13_V2_DISPLAY_RUN.md",
    "src/atrs/__init__.py",
    "src/atrs/api.py",
    "src/atrs/data.py",
    "src/atrs/model.py",
    "data/ml-1m.txt",
    CHECKPOINT,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        archive = Path(tmp) / "audit.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as zipped:
            fingerprints = []
            for name in FILES:
                data = (ROOT / name).read_bytes()
                zipped.writestr(name, data)
                fingerprints.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
            zipped.writestr("SHA256SUMS", "\n".join(fingerprints) + "\n")
        with ZipFile(archive) as zipped:
            if zipped.testzip() is not None:
                raise ValueError("failed ZIP verification")
        os.link(archive, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
