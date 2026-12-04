"""Train one supervision control on the frozen E00 query prefixes."""
from __future__ import annotations

import argparse
import gzip
from itertools import islice
import json
import os
from pathlib import Path

import torch

from atrs.api import RandomTailEdit, RankingOracle, TailOrderEdit
from atrs.attacks import Sample
from atrs.cli import _configuration, _configured_split, _identity, _load_teacher
from atrs.training import git_commit
from audit_v2_display import MANIFEST_SHA, metrics
from replay_v2_controls import CostOnlyEdit
from run_v2_e00 import ENDPOINTS, PAIR, checked_manifest, initial_state, matched_pair, status
from score_display_study import BASE, CONFIG, DISPLAY_METRICS, FIXED_PREFIX_STUDIES, METRICS, score_snapshots, set_display_precision, template, verify
from train_display_factorial import cross_rank, protected_prefixes
from train_display_pair import PROTOCOL, archive_arm_data, fit_arm, write_json


FROZEN_FIELDS = ("rows", "effective_prefixes", "logical_queries", "updates_per_epoch",
                 "terminal_rows", "trajectory_sha256")
LABELS = {"rank_only": ("Rank-only", "E07 仅换序"), "cost_only": ("Cost-only", "E05 仅低代价替换"),
          "fixed_random_split": ("Fixed Random Split", "随机 split 候选零")}


def clean_source(root, cfg, display, pair):
    manifest_sha = _identity(root / "e00_manifest.json")
    published = json.loads(ENDPOINTS.read_bytes())["display_clean_e100"]
    if manifest_sha != published["manifest_sha256"]:
        raise ValueError("E00 manifest SHA-256 differs from the completed reference run")
    manifest = checked_manifest(root, display, pair, "formal")
    if manifest["configuration"]["source_config_sha256"] != cfg["_config_sha256"]:
        raise ValueError("E00 used a different configuration")
    cell = manifest["cells"]["clean"]
    for name in ("queries", "terminal"):
        path = root / "clean" / f"{name}.jsonl.gz"
        if _identity(path) != cell[f"{name}_sha256"]:
            raise ValueError(f"E00 {name} archive SHA-256 mismatch: {path}")
    return cell, manifest_sha


def rotate_row(prefix, ranking, editor, max_len):
    clean = set(ranking)
    if len(clean) != editor.k or clean.intersection(prefix):
        raise ValueError("frozen Clean row contains duplicate or ineligible IDs")
    rotated = editor(prefix[-max_len:], ranking)
    if (rotated[:10] != list(ranking[:10]) or set(rotated) != clean
            or sum(a != b for a, b in zip(ranking, rotated, strict=True)) != editor.split_edit.replacements):
        raise ValueError("rank_only changed the ordered Top-10, membership, or edit budget")
    return rotated


def replay(path, editor, max_len, n_items, limit):
    # Share catalog integers across the two hundred thousand archived rows.
    catalog = {i: i for i in range(1, n_items + 1)}
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in islice(stream, limit):
            row = json.loads(line)
            prefix, ranking = (tuple(catalog[i] for i in row[k]) for k in ("prefix", "ranking"))
            if not prefix or len(prefix) > max_len:
                raise ValueError(f"invalid frozen row in {path}")
            rows.append(Sample(prefix, tuple(rotate_row(prefix, ranking, editor, max_len))))
    return rows


def compare_teacher(teacher, cfg, split, users, editor, device, frozen_metrics, arm):
    print(f"Teacher display | clean and {arm} | {len(users):,} users", flush=True)
    histories = [tuple(split.train[u]) + (split.valid[u],) for u in users]
    oracle = RankingOracle.for_display(teacher, k=editor.k, device=device)
    clean_rows = oracle.predict_topk(histories)
    edit_count = sum(count for _, _, count in cfg["random_tail_edit"]["bands"])
    if arm == "rank_only":
        changed_rows = [rotate_row(prefix, clean, editor, cfg["model"]["max_len"])
                        for prefix, clean in zip(histories, clean_rows, strict=True)]
    else:
        edited = RankingOracle.for_display(teacher, k=editor.k, device=device, editor=editor)
        if arm == "cost_only":
            editor.tail_audit.clear()
        changed_rows = edited.predict_topk(histories)
        if edited.edit_fallbacks or (arm == "cost_only" and editor.tail_audit["selected_cost_violations"]):
            raise ValueError(f"{arm} display fell back or exceeded candidate-zero cost")
    readings = {"clean": dict.fromkeys(DISPLAY_METRICS, 0.), arm: dict.fromkeys(DISPLAY_METRICS, 0.)}
    matches = 0
    for user, clean, changed in zip(users, clean_rows, changed_rows, strict=True):
        changed_members = len(set(changed) - set(clean))
        matches += changed_members == 0
        if (changed[:10] != clean[:10] or sum(a != b for a, b in zip(clean, changed, strict=True)) != edit_count
                or (arm != "rank_only" and changed_members != edit_count)):
            raise ValueError("display changed the ordered Top-10 or violated the editing budget")
        target = split.test[user]
        for name, row in (("clean", clean), (arm, changed)):
            row_metrics = metrics(row.index(target) + 1 if target in row else 0)
            for key in DISPLAY_METRICS:
                readings[name][key] += row_metrics[key] / len(users)
    if frozen_metrics is not None and any(abs(readings["clean"][k] - frozen_metrics[k]) > 1e-6 for k in DISPLAY_METRICS):
        raise ValueError("Clean teacher utility differs from the archived test reference")
    return {"users": len(users), "ordered_top10_matches": len(users), "top100_members_match": matches,
            "positions_changed_per_list": edit_count, "metrics": readings}


def train(root, clean_root, clean, source_sha, cfg, split, pair, display, teacher, editor, device, mode, arm):
    formal = mode == "formal"
    settings = pair["dfme"].copy()
    fixed, every = pair["fixed_epochs"], pair["validation_every"]
    if not formal:
        settings.update(epochs=2, warmup_steps=0)
        fixed, every = [1, 2], 1
    arm_dir = root / arm
    arm_dir.mkdir()
    limit = (None, None) if formal else (8, 4)
    if arm == "rank_only":
        print("Replaying frozen E00 lists with the original split positions", flush=True)
        samples, terminal = [replay(clean_root / "clean" / f"{name}.jsonl.gz", editor,
                                    cfg["model"]["max_len"], split.n_items, cap)
                             for name, cap in zip(("queries", "terminal"), limit, strict=True)]
        counts = {"requested_prefixes": len(samples) + len(terminal), "oracle_requests": 0,
                  "retained_samples": len(samples), "model_forward_calls": 0}
        fallbacks = 0
    else:
        prefixes = protected_prefixes(clean_root / "clean", clean, split.n_items, limits=limit)
        samples, terminal, counts, fallbacks = cross_rank(arm, prefixes, teacher, cfg, editor, device,
                                                          settings["generation_batch_size"])
        if fallbacks:
            raise ValueError(f"{arm} encountered an undersized candidate pool")
    generation = archive_arm_data(arm_dir, samples, terminal, counts, fallbacks, settings["batch_size"], editor)
    if formal and any(generation[k] != clean[k] for k in FROZEN_FIELDS):
        raise ValueError(f"{arm} replay changed E00 prefixes, training budget, or update count")
    print(f"{arm} | {generation['rows']:,} rows | {generation['logical_queries']:,} frozen prefixes "
          f"| {generation['updates_per_epoch']:,} updates/epoch", flush=True)
    identity = {"display_protocol": PROTOCOL, "study_mode": mode, "data_sha256": pair["data_sha256"],
                "teacher_sha256": pair["teacher_sha256"], "seed": pair["seed"], "device": device,
                "pair_manifest_sha256": MANIFEST_SHA, "e00_manifest_sha256": source_sha}
    cell = fit_arm(arm, root, identity, split, cfg, device, settings, samples, terminal, generation, fixed, every)
    cells = {arm: cell}
    if formal:
        snapshots = {tag: {**snap, "file": Path(os.path.relpath(clean_root / snap["file"], root)).as_posix()}
                     for tag, snap in clean["snapshots"].items()}
        cells = {"clean": {**clean, "snapshots": snapshots}, **cells}
    return {**template(arm, display), "mode": mode, "cells": cells,
            "e00_manifest_sha256": source_sha, "pair_manifest_sha256": MANIFEST_SHA, "git_commit": git_commit(),
            "dfme": settings, "fixed_epochs": fixed, "validation_every": every, "device": device,
            "source_query_policy": ("frozen_clean_prefixes_and_members" if arm == "rank_only" else "frozen_clean_prefixes"),
            "edit_bands": cfg["random_tail_edit"]["bands"],
            "torch_version": str(torch.__version__)}


def cost_reference(root, cost_root, clean, pair, source_sha, display):
    path = cost_root / "cost_only_manifest.json"
    manifest = json.loads(path.read_bytes())
    scores = json.loads((cost_root / "scores.json").read_bytes())
    if (manifest["study"] != "cost_only" or manifest["mode"] != "formal"
            or manifest["e00_manifest_sha256"] != source_sha or manifest["pair_manifest_sha256"] != MANIFEST_SHA
            or manifest["dfme"] != pair["dfme"] or scores["manifest_sha256"] != _identity(path)):
        raise ValueError("cost_only reference does not match the fixed E00 experiment")
    verify(manifest, cost_root, display)
    cell = manifest["cells"]["cost_only"]
    if any(cell[k] != clean[k] for k in (*FROZEN_FIELDS, "initial_state_sha256")):
        raise ValueError("cost_only reference differs in the trajectory, initialization or budget")
    snapshots = {tag: {**snap, "file": Path(os.path.relpath(cost_root / snap["file"], root)).as_posix()}
                 for tag, snap in cell["snapshots"].items()}
    return {**cell, "snapshots": snapshots}, scores["display"]["metrics"]["cost_only"], scores["manifest_sha256"]


def evaluate(root, manifest, cfg, split, teacher, editor, device, display, reference):
    formal = manifest["mode"] == "formal"
    arm = manifest["study"]
    users = sorted(split.users, key=lambda u: len(split.train[u]))
    users = users if formal else users[:16]
    teacher_rows = compare_teacher(teacher, cfg, split, users, editor, device,
                                   display["methods"]["clean"]["metrics"] if formal else None, arm)
    tags = [*(str(epoch) for epoch in manifest["fixed_epochs"]), "best"]
    comparison = manifest
    if reference is not None:
        cell, teacher_metrics, reference_sha = reference
        comparison = {**manifest, "cells": {**manifest["cells"], "cost_only": cell}}
        teacher_rows["metrics"]["cost_only"] = teacher_metrics
    _, _, readings = score_snapshots(comparison, root, cfg, split, teacher, device, tags=tags,
                                     users=users, display=display if formal else None)
    results = {"study": arm, "mode": manifest["mode"], "seed": manifest["seed"], "device": device,
               "users": len(users), "display": teacher_rows, "readings": readings,
               "manifest_sha256": _identity(root / f"{arm}_manifest.json")}
    if reference is not None:
        results["cost_only_manifest_sha256"] = reference_sha
    label = LABELS[arm][1]
    lines = [f"# {label} · 固定 Clean 前缀", "", f"{manifest['mode']} · {len(users):,} 名用户。", "",
             "| 选点 | 组别 | 实际轮次 | 代理 Recall@10 | 代理 NDCG@10 | Agr@10 | 接口 NDCG@50 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for tag in tags:
        for name, row in readings[tag]["cells"].items():
            epoch = comparison["cells"][name]["snapshots"][tag]["epoch"]
            values = [row[key] for key in METRICS] + [teacher_rows["metrics"][name]["ndcg@50"]]
            lines.append(f"| {tag} | {name} | {epoch} | " + " | ".join(f"{v:.6f}" for v in values) + " |")
    if formal:
        lines += ["", "第 100 轮为主读数。差值单位为百分点。", "",
                  "| 对比 | 轮次 | Recall@10 差值 [95% 区间] | NDCG@10 差值 [95% 区间] |", "|---|---:|---:|---:|"]
        for contrast in readings["100"]["paired_differences"]:
            for tag in ("100", "80"):
                pairs = readings[tag]["paired_differences"][contrast]
                formatted = []
                for key in METRICS[:2]:
                    row = pairs[key]
                    lo, hi = row["user_ci95"]
                    formatted.append(f"{100*row['mean']:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]")
                lines.append(f"| {contrast.replace('_minus_', ' − ')} | {tag} | " + " | ".join(formatted) + " |")
        lines += ["", "区间反映 seed 42 下的用户差异。"]
    with (root / "scores.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
    with (root / "SUMMARY.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("check", "smoke", "formal", "evaluate"), required=True)
    p.add_argument("--clean-run", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--policy", choices=FIXED_PREFIX_STUDIES, default="rank_only")
    p.add_argument("--cost-only-run", type=Path, help="score the compatible cost_only reference against fixed_random_split")
    args = p.parse_args()
    arm = args.policy
    log_name = LABELS[arm][0]
    root = args.output
    if args.cost_only_run is not None and (arm != "fixed_random_split" or args.mode == "smoke"):
        p.error("--cost-only-run requires the formal fixed_random_split study")
    if args.mode != "check" and root is None:
        p.error("--output is required outside check mode")
    if args.mode in {"formal", "smoke"} and root.exists():
        p.error("choose a fresh output directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    set_display_precision(args.device)
    try:
        cfg = _configuration(str(CONFIG))
        display = json.loads(BASE.read_bytes())
        pair = matched_pair(PAIR, cfg, display)
        clean, source_sha = clean_source(args.clean_run, cfg, display, pair)
        reference = (None if args.cost_only_run is None else
                     cost_reference(root or Path.cwd(), args.cost_only_run, clean, pair, source_sha, display))
        split = _configured_split(cfg)
        weight = Path(cfg["_teacher_run_root"]) / "checkpoints/teacher_none_best.pt"
        if _identity(weight) != pair["teacher_sha256"] or split.source_sha256 != pair["data_sha256"]:
            raise ValueError("teacher or data hash differs from E00")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        if args.mode in {"check", "formal"} and initial_state(cfg, split, pair) != clean["initial_state_sha256"]:
            raise ValueError("initialization differs from E00; use ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=COMPATIBLE")
        teacher, _, _ = _load_teacher(cfg, split, "none", Path(cfg["run_root"]), args.device)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        p.exit(1, f"{log_name} BLOCKED | {exc}\n")
    print(f"{log_name} {'SMOKE' if args.mode == 'smoke' else 'READY'} | frozen E00 assets verified", flush=True)
    if args.mode == "check":
        return

    split_editor = RandomTailEdit(k=cfg["api"]["topk"], **cfg["random_tail_edit"])
    if arm == "rank_only":
        editor = TailOrderEdit(split_editor)
    elif arm == "cost_only":
        editor = CostOnlyEdit(split_editor)
    else:
        editor = split_editor
    path = root / f"{arm}_manifest.json"
    if args.mode == "evaluate":
        manifest = json.loads(path.read_bytes())
    else:
        root.mkdir(parents=True)
        status(root, "RUNNING", "RUNNING", "READY", experiment=arm)
        try:
            manifest = train(root, args.clean_run, clean, source_sha, cfg, split, pair, display, teacher,
                             editor, args.device, args.mode, arm)
            write_json(path, manifest)
        except Exception as exc:
            status(root, "BLOCKED", "BLOCKED", "READY", experiment=arm, error=str(exc))
            raise
    if (root / "scores.json").exists() or (root / "SUMMARY.md").exists():
        p.error("scoring output already exists")
    status(root, "COMPLETED", "COMPLETED", "RUNNING", experiment=arm)
    try:
        if args.mode in {"formal", "evaluate"}:
            if (manifest["study"] != arm or manifest["e00_manifest_sha256"] != source_sha
                    or manifest["mode"] != "formal"):
                raise ValueError(f"scoring requires the formal {arm} manifest and the same frozen E00 inputs")
            verify(manifest, root, display)
            cell, baseline = (manifest["cells"][name] for name in (arm, "clean"))
            if (any(cell[k] != clean[k] for k in (*FROZEN_FIELDS, "initial_state_sha256"))
                    or any(snap["sha256"] != clean["snapshots"][tag]["sha256"]
                           for tag, snap in baseline["snapshots"].items())):
                raise ValueError(f"formal {arm} differs from the E00 trajectory, budget, or reference snapshots")
        evaluate(root, manifest, cfg, split, teacher, editor, args.device, display, reference)
    except Exception as exc:
        status(root, "BLOCKED", "COMPLETED", "BLOCKED", experiment=arm, error=str(exc))
        raise
    status(root, "EVALUATED", "COMPLETED", "EVALUATED", experiment=arm)
    print(f"{log_name} EVALUATED | {root / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
