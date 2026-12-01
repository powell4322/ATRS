"""Display ATRS epoch lines as tqdm bars while forwarding the rest of the console."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from typing import TextIO


EPOCH_LINE = re.compile(
    r"(?P<label>(?:none|gro|continued-clean|random-tail|a\+b|a|b|random_split|constrained_a_plus_b)"
    r"/(?:random|dfme|become)(?: phase=\d+)?) "
    r"\[[#-]+\] (?P<epoch>\d+)/(?P<total>\d+) \| (?P<details>.+)"
)


def render_progress(lines: Iterable[str], output: TextIO) -> None:
    progress_bar = None
    if output.isatty():
        try:
            from tqdm import tqdm as progress_bar
        except ImportError:
            output.write("Install tqdm with python -m pip install tqdm to enable the progress view.\n")

    if progress_bar is None:
        for line in lines:
            output.write(line)
            output.flush()
        return

    bar = None
    try:
        for line in lines:
            text = line.rstrip("\r\n")
            match = EPOCH_LINE.fullmatch(text)
            if match is None:
                progress_bar.write(text, file=output)
                output.flush()
                continue

            label, details = match["label"], match["details"]
            epoch, total = int(match["epoch"]), int(match["total"])
            if bar is None or label != bar.desc or total != bar.total or epoch < bar.n:
                if bar is not None:
                    bar.close()
                bar = progress_bar(total=total, initial=epoch, desc=label, postfix=details,
                                   file=output, dynamic_ncols=True, mininterval=0, miniters=1,
                                   bar_format="{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}{postfix}")
            else:
                bar.set_postfix_str(details, refresh=False)
                bar.update(epoch - bar.n)
            if epoch == total:
                bar.close()
                bar = None
    finally:
        if bar is not None:
            bar.close()


if __name__ == "__main__":
    try:
        render_progress(sys.stdin, sys.stdout)
    except KeyboardInterrupt:
        sys.exit(130)
