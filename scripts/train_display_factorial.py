"""Train the display-protocol factorial once the paired endpoints qualify."""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
from itertools import islice
from pathlib import Path

import torch

from atrs.attacks import Sample
from atrs.cli import _configuration, _configured_split, _identity, _load_teacher
from atrs.training import git_commit, set_seed
from run_display_comparison import display_editors, display_oracle, load_matched_calibration
from score_display_study import BASE, CONFIG, factorial_gate, set_display_precision, template, verify
from train_display_pair import archive_arm_data, fit_arm, generate_arm, write_json


def protected_prefixes(base, cell, n_items, limits=(None, None)):
    item_ids = tuple(range(n_items + 1))
    batches = []
    files = (("queries", "queries_sha256"), ("terminal", "terminal_sha256"))
    for (filename, field), limit in zip(files, limits, strict=True):
        path = base / f"{filename}.jsonl.gz"
        if _identity(path) != cell[field]:
            raise ValueError(f"paired query archive failed its hash check: {path}")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            batches.append([tuple(item_ids[item] for item in json.loads(line)["prefix"])
                            for line in islice(stream, limit)])
    return batches


def cross_rank(arm, prefixes, teacher, config, editor, device, batch_size):
    oracle = display_oracle(teacher, config, editor, device=device, batch_size=batch_size)
    check_cost = getattr(editor, "tail_cost_constraint", False)
    if check_cost:
        editor.tail_audit.clear()
    label = f"M{arm}" if arm in {"01", "10"} else arm
    total = sum(map(len, prefixes))
    batches = []
    done = 0
    for batch in prefixes:
        samples = []
        for start in range(0, len(batch), batch_size):
            part = batch[start:start + batch_size]
            rankings = oracle.predict_topk(part)
            if any(len(row) != config["api"]["topk"] for row in rankings):
                raise ValueError(f"incomplete Top-100 in M{arm}")
            samples.extend(Sample(prefix, tuple(ranking)) for prefix, ranking in zip(part, rankings, strict=True))
            done += len(part)
            if (start // batch_size) % 400 == 0 or done == total:
                print(f"{label} | reranked {done:,}/{total:,} frozen prefixes", flush=True)
        batches.append(samples)
    oracle.counts.retained_samples = len(batches[0])
    counts = oracle.counters()
    if counts["requested_prefixes"] != total or counts["unique_queried_prefixes"] != total:
        raise ValueError("replay changed the matched query budget")
    if check_cost and (editor.tail_audit["selected_cost_violations"] or
                       editor.tail_audit["requests"] + oracle.edit_fallbacks != total):
        raise ValueError("replay violated or bypassed the tail-cost check")
    return (*batches, counts, oracle.edit_fallbacks)


def train_cell(arm, output, identity, split, config, device, settings, data, editor, trajectory=None):
    samples, terminal, counts, fallbacks = data
    arm_dir = output / arm
    arm_dir.mkdir()
    generation = archive_arm_data(arm_dir, samples, terminal, counts, fallbacks, settings["batch_size"], editor)
    if trajectory is not None and generation["trajectory_sha256"] != trajectory:
        raise ValueError(f"M{arm} did not receive the same ordered prefixes as its row")
    epoch = settings["epochs"]
    cell = fit_arm(arm, output, identity, split, config, device, settings, samples, terminal,
                   generation, fixed_epochs=(epoch,))
    cell["snapshots"] = {"fixed": cell["snapshots"][str(epoch)]}
    write_json(arm_dir / "cell.json", cell)
    return cell


def reuse_protected(output, base, cell, epoch):
    snap = cell["snapshots"][str(epoch)]
    path = Path("11") / "checkpoints" / f"epoch_{epoch:03d}.pt"
    target = output / path
    target.parent.mkdir(parents=True)
    shutil.copyfile(base / snap["file"], target)
    if _identity(target) != snap["sha256"]:
        raise ValueError("protected checkpoint changed during reuse")
    reused = {**cell, "snapshots": {"fixed": {**snap, "file": path.as_posix()}},
              "reused_pair_snapshot": {"arm": "constrained_a_plus_b", "epoch": epoch, "sha256": snap["sha256"]}}
    write_json(output / "11" / "cell.json", reused)
    return reused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--pair-scores", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    set_display_precision(args.device)
    pair_path = args.pair_manifest
    pair = json.loads(pair_path.read_bytes())
    display = json.loads(BASE.read_bytes())
    if pair["study"] != "pair" or pair["mode"] != args.mode:
        raise ValueError("the factorial requires a pair manifest from the same run mode")
    pair_hash = _identity(pair_path)
    if args.mode == "formal":
        if args.pair_scores is None:
            parser.error("formal factorial requires --pair-scores")
        scores = json.loads(args.pair_scores.read_bytes())
        if scores["study"] != "pair" or scores["manifest_sha256"] != pair_hash:
            raise ValueError("pair scores refer to a different manifest")
        gate = factorial_gate(scores)
        if not gate["eligible"]:
            print(f"Factorial skipped | paired direction criterion did not pass | {gate['differences']}", flush=True)
            return
        verify(pair, pair_path.parent, display)
    if args.output.exists() or (args.device == "cuda" and not torch.cuda.is_available()):
        parser.error("requires a fresh output directory and CUDA if requested")

    config = _configuration(str(CONFIG))
    split = _configured_split(config)
    seed = pair["seed"]
    set_seed(seed)
    teacher, teacher_path, _ = _load_teacher(config, split, "none", Path(config["run_root"]), args.device)
    teacher_hash = _identity(teacher_path)
    source, table = load_matched_calibration(config, teacher_hash, split.n_items)
    if (pair["protocol"], pair["data_sha256"], pair["teacher_sha256"], pair["source_config_sha256"],
            pair["b_result_sha256"]) != (display["protocol"], split.source_sha256, teacher_hash,
                                         config["_config_sha256"], _identity(source)):
        raise ValueError("the pair and factorial assets differ")
    settings = pair["dfme"]
    if args.mode == "formal" and settings != config["attacks"]["dfme"]:
        raise ValueError("factorial requires the original paired training schedule")
    epoch = settings["epochs"]
    starts = pair["initial_items"]
    identity = {"display_protocol": pair["protocol"], "study_mode": args.mode, "data_sha256": split.source_sha256,
                "teacher_sha256": teacher_hash, "seed": seed, "device": args.device, "pair_manifest_sha256": pair_hash}
    args.output.mkdir(parents=True)
    cells = {}
    protected = pair["cells"]["constrained_a_plus_b"]
    protected_prefix = protected_prefixes(pair_path.parent / "constrained_a_plus_b", protected, split.n_items)
    cells["11"] = reuse_protected(args.output, pair_path.parent, protected, epoch)
    print(f"M11 | reused protected paired checkpoint at epoch {epoch}", flush=True)

    print("M00 | generating Clean trajectories", flush=True)
    data = generate_arm("00", teacher, split, config, None, args.device, settings, seed, starts)
    cells["00"] = train_cell("00", args.output, identity, split, config, args.device, settings, data, None)
    clean_prefix = [[sample.prefix for sample in rows] for rows in data[:2]]
    del data
    editors, _ = display_editors(teacher, split, config, args.device, table)
    editor = editors["constrained_a_plus_b"]
    for arm, prefixes, supervision, reference in (
            ("01", clean_prefix, editor, cells["00"]), ("10", protected_prefix, None, cells["11"])):
        data = cross_rank(arm, prefixes, teacher, config, supervision, args.device, settings["generation_batch_size"])
        cells[arm] = train_cell(arm, args.output, identity, split, config, args.device, settings, data, supervision,
                                reference["trajectory_sha256"])
        del data
    manifest = template("factorial", display)
    manifest.update({"mode": args.mode, "git_commit": git_commit(), "pair_manifest_sha256": pair_hash,
                     "fixed_epoch": epoch, "dfme": settings, "cells": {name: cells[name] for name in sorted(cells)}})
    for field in ("rows", "effective_prefixes", "logical_queries", "initial_state_sha256", "updates_per_epoch"):
        if len({cell[field] for cell in cells.values()}) != 1:
            raise ValueError(f"factorial differs in {field}")
    if args.mode == "formal":
        verify(manifest, args.output, display)
        result = args.output / "factorial_manifest.json"
    else:
        for name, cell in cells.items():
            snap = cell["snapshots"]["fixed"]
            saved = torch.load(args.output / snap["file"], map_location="cpu", weights_only=True)
            if saved["epoch"] != epoch or saved["metadata"]["training_steps"] != snap["steps"]:
                raise ValueError(f"invalid short-run snapshot for M{name}")
        result = args.output / "smoke_manifest.json"
    write_json(result, manifest)
    print(result, flush=True)


if __name__ == "__main__":
    main()
