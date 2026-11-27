"""Render a standalone SVG from the latest Random or DFME pass in a JSONL log."""

from __future__ import annotations

import argparse
from html import escape
import json
import math
from pathlib import Path


def read_epochs(log: Path) -> list[dict]:
    rows = []
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break  # An active writer may still be appending this row.
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event") == "attack_generation":
                rows.clear()
            if row.get("event") != "attack_epoch" or row.get("phase") is not None:
                continue
            if rows and row["epoch"] <= rows[-1]["epoch"]:
                rows.clear()
            rows.append(row)
    if not rows:
        raise ValueError(f"No completed Random or DFME epochs in {log}")
    return rows


def write_training_plot(log: Path, output: Path) -> None:
    rows = read_epochs(log)
    seconds = []
    for index, row in enumerate(rows):
        elapsed = row.get("epoch_seconds")
        if elapsed is None and index:
            elapsed = row["seconds"] - rows[index - 1]["seconds"]
        seconds.append(elapsed)
    series = [
        ("Distillation loss", "#2563eb", [row.get("loss") for row in rows]),
        ("Synthetic validation Recall@10", "#7c3aed", [row.get("synthetic_recall@10") for row in rows]),
        ("Synthetic validation NDCG@10", "#047857", [row.get("synthetic_ndcg@10") for row in rows]),
        ("Seconds per epoch", "#a16207", seconds),
    ]
    series = [(label, color, [(row["epoch"], value) for row, value in zip(rows, values)
                             if value is not None and math.isfinite(value)])
              for label, color, values in series]
    series = [(label, color, points) for label, color, points in series if points]
    width, height = 800, 80 + 185 * len(series)
    x_first, x_last = rows[0]["epoch"], rows[-1]["epoch"]
    title = escape(f"{rows[-1]['defense']}/{rows[-1]['attack']} training")
    best_epoch = next((row["best_epoch"] for row in reversed(rows) if "best_epoch" in row), None)
    subtitle = f"Latest epoch {x_last}/{rows[-1]['epochs']}"
    if best_epoch is not None:
        subtitle += f" · Best validation checkpoint {best_epoch}"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{title}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<g fill="#172033" font-family="system-ui, sans-serif">',
        f'<text x="28" y="35" font-size="23" font-weight="700">{title}</text>',
        f'<text x="28" y="59" font-size="14">{subtitle}</text>',
    ]
    for index, (label, color, points) in enumerate(series):
        top = 108 + 185 * index
        bottom, left, right = top + 109, 87, 765
        low, high = min(value for _, value in points), max(value for _, value in points)
        spread = high - low or max(abs(high) * 0.05, 0.01)
        middle = (high + low) / 2
        low, high = middle - 0.55 * spread, middle + 0.55 * spread
        svg.append(f'<text x="28" y="{top - 13}" font-size="15" font-weight="600">{label}</text>')
        for ratio in (0.0, 0.5, 1.0):
            y = bottom - ratio * (bottom - top)
            value = low + ratio * (high - low)
            svg.append(f'<path d="M{left} {y}H{right}" stroke="#dce2ea"/>')
            svg.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" font-size="12">{value:.4g}</text>')
        coordinates = [
            (left + (right - left) * (epoch - x_first) / max(1, x_last - x_first),
             bottom - (bottom - top) * (value - low) / (high - low))
            for epoch, value in points
        ]
        line = " ".join(f"{x:.1f},{y:.1f}" for x, y in coordinates)
        svg.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"/>')
        for (epoch, value), (x, y) in zip(points, coordinates):
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{color}">'
                       f'<title>Epoch {epoch} · {value:.6g}</title></circle>')
        svg.append(f'<text x="{left}" y="{bottom + 18}" font-size="12">Epoch {x_first}</text>')
        if x_last != x_first:
            svg.append(f'<text x="{right}" y="{bottom + 18}" text-anchor="end" font-size="12">{x_last}</text>')
    svg.extend(("</g>", "</svg>"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.log.with_name(f"{args.log.stem}_training.svg")
    write_training_plot(args.log, output)
    print(output)


if __name__ == "__main__":
    main()
