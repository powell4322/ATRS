"""Run a paired offline DFME study on the frozen ML-1M display protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from atrs.attacks import distill_epoch, generate_dfme
from atrs.cli import _configuration, _configured_split, _identity, _load_teacher, _model, _save_queries
from atrs.evaluation import evaluate, synthetic_ranking_at_10
from atrs.training import (append_jsonl, git_commit, linear_warmup_decay, print_epoch_progress,
                           save_checkpoint, set_seed, source_optimizer)
from run_display_comparison import display_editors, display_oracle, load_matched_calibration
from score_display_study import (ARMS, BASE, CONFIG, DISPLAY_METRICS, check_display_readings,
                                 display_tail_deltas, display_tail_matches, set_display_precision,
                                 template, verify, verify_display_regression)


PROTOCOL = "display_utility_v1"
ARMS_TO_TRAIN = ARMS["pair"]
DISPLAY_ARMS = ("clean", *ARMS_TO_TRAIN)
METRIC_LABELS = {"synthetic_recall@10": "synthetic R@10", "synthetic_ndcg@10": "synthetic NDCG@10"}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode() + b"\n")
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(bytes(raw.tolist()))
    return digest.hexdigest()


def verify_display(teacher, split, config, editors, device):
    clean = {}
    readings = {}
    width = config["api"]["topk"]
    bands = config["random_tail_edit"]["bands"]
    pool_end = config["random_tail_edit"]["pool_end"]
    for arm in DISPLAY_ARMS:
        editor = editors[arm]
        histogram = Counter()

        def observe(users, rankings):
            for user, ranking in zip(users, rankings, strict=True):
                if arm == "clean":
                    clean[user] = ranking
                base = clean[user]
                eligible = split.n_items - len(set(split.train[user]) | {split.valid[user]})
                if len(ranking) != min(width, eligible) or ranking[:10] != base[:10]:
                    raise ValueError(f"display width or ordered Top-10 differs for {arm}, user {user}")
                edited = editor is not None and eligible >= pool_end
                changed = 0
                for lo, hi, budget in bands:
                    count = sum(a != b for a, b in zip(base[lo - 1:hi], ranking[lo - 1:hi], strict=True))
                    if count != (budget if edited else 0):
                        raise ValueError(f"split band budget differs for {arm}, user {user}")
                    changed += count
                if sum(a != b for a, b in zip(base, ranking, strict=True)) != changed:
                    raise ValueError(f"changed items outside split bands for {arm}, user {user}")
                histogram[str(changed)] += 1

        print(f"Teacher display | {arm} | {len(split.users):,} users", flush=True)
        oracle = display_oracle(teacher, config, editor, device=device, batch_size=64)
        constrained = arm == "constrained_a_plus_b"
        if constrained:
            editor.tail_audit.clear()
        metrics = evaluate(None, split, mode="full", ndcg_cutoffs=(10, 50), display=True,
                           ranking_api=oracle, on_rankings=observe, device=device, batch_size=64)
        audit = dict(editor.tail_audit) if constrained else {}
        if constrained and (audit.get("selected_cost_violations", 0) or
                            audit.get("requests", 0) + oracle.edit_fallbacks != len(split.users)):
            raise ValueError("constrained display requests violated or bypassed the tail-cost check")
        readings[arm] = {"metrics": metrics, "ordered_top10_matches_clean": sum(histogram.values()),
                         "edit_histogram": dict(histogram), "edit_fallbacks": oracle.edit_fallbacks,
                         "tail_cost_audit": audit}
        print(f"{arm} | " + " | ".join(f"{k}={metrics[k]:.6f}" for k in DISPLAY_METRICS), flush=True)
    editors["constrained_a_plus_b"].tail_audit.clear()
    return readings


def generate_arm(arm, teacher, split, config, editor, device, settings, seed, starts):
    started = time.perf_counter()
    terminal = []
    oracle = display_oracle(teacher, config, editor, device=device, batch_size=config["api"]["batch_size"])

    def generation_progress(done, total):
        elapsed = time.perf_counter() - started
        eta = elapsed * (total - done) / (60 * done)
        print(f"{arm}/dfme | generated {done}/{total} | {elapsed:.1f}s elapsed | ETA {eta:.1f} min", flush=True)

    samples = generate_dfme(oracle, n_sequences=len(starts), sequence_len=settings["sequence_len"],
                            n_items=split.n_items, initial_items=starts, rng=random.Random(seed + 3001),
                            batch_size=settings["generation_batch_size"], terminal_samples=terminal,
                            progress=generation_progress)
    counts = oracle.counters()
    queries = counts["requested_prefixes"]
    rows = len(samples)
    effective = len({sample.prefix for sample in samples})
    if (counts["generated_sequences"] != len(starts) or queries != len(starts) * settings["sequence_len"]
            or len(terminal) != len(starts)
            or rows != queries - len(terminal) or counts["retained_samples"] != rows
            or effective != rows or counts["unique_queried_prefixes"] != queries):
        raise ValueError(f"{arm} produced unmatched or repeated training prefixes: {counts}")
    if getattr(editor, "tail_cost_constraint", False) and (editor.tail_audit["selected_cost_violations"] or
                                                          editor.tail_audit["requests"] + oracle.edit_fallbacks != queries):
        raise ValueError("constrained generation requests violated or bypassed the tail-cost check")
    return samples, terminal, counts, oracle.edit_fallbacks


def archive_arm_data(arm_dir, samples, terminal, counts, fallbacks, batch_size, editor):
    queries_sha = _save_queries(arm_dir / "queries.jsonl.gz", samples)
    terminal_sha = _save_queries(arm_dir / "terminal.jsonl.gz", terminal)
    trajectory = hashlib.sha256()
    for batch in (samples, terminal):
        for sample in batch:
            trajectory.update(json.dumps(sample.prefix, separators=(",", ":")).encode() + b"\n")
    return {"rows": len(samples), "effective_prefixes": len({sample.prefix for sample in samples}),
            "logical_queries": counts["requested_prefixes"], "terminal_rows": len(terminal),
            "updates_per_epoch": math.ceil(len(samples) / batch_size),
            "trajectory_sha256": trajectory.hexdigest(), "query_counts": counts, "edit_fallbacks": fallbacks,
            "queries_sha256": queries_sha, "terminal_sha256": terminal_sha,
            "tail_cost_audit": dict(editor.tail_audit) if getattr(editor, "tail_cost_constraint", False) else {}}


def fit_arm(arm, output, identity, split, config, device, settings, samples, terminal, generation,
            fixed_epochs, validation_every=None):
    arm_dir = output / arm
    log = arm_dir / "progress.jsonl"
    append_jsonl(log, {"event": "generation", **generation})
    seed = identity["seed"]
    updates_per_epoch = generation["updates_per_epoch"]
    set_seed(seed + 2001)
    student = _model(config, split.n_items).to(device)
    initial = state_hash(student)
    optimizer = source_optimizer(student, lr=settings["lr"],
                                 weight_decay=config["training"]["weight_decay"], name=settings["optimizer"])
    epochs = settings["epochs"]
    scheduler = linear_warmup_decay(optimizer, warmup_steps=settings["warmup_steps"],
                                    total_steps=epochs * updates_per_epoch)
    steps = 0

    def count_step(*_):
        nonlocal steps
        steps += 1

    handle = optimizer.register_step_post_hook(count_step)
    rng = random.Random(seed + 3002)
    snapshots = {}
    curve = {}
    best_score = -math.inf
    fixed_tags = {str(epoch) for epoch in fixed_epochs}
    train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        loss = distill_epoch(student, optimizer, samples, "dfme", batch_size=settings["batch_size"],
                             device=device, rng=rng, margin_rank=settings["margin_rank"],
                             margin_neg=settings["margin_neg"], negative_sampling=settings["negative_sampling"],
                             scheduler=scheduler)
        if steps != epoch * updates_per_epoch or not math.isfinite(loss):
            raise ValueError(f"unexpected optimizer updates or loss at {arm}/{epoch}")
        validation = {}
        better = False
        if validation_every is not None and epoch % validation_every == 0:
            validation = synthetic_ranking_at_10(student, terminal, device=device,
                                                 batch_size=config["training"]["eval_batch_size"])
            score = validation["synthetic_ndcg@10"]
            curve[str(epoch)] = score
            better = score > best_score
        tag = str(epoch)
        if tag in fixed_tags or better:
            snapshot = arm_dir / "checkpoints" / f"epoch_{epoch:03d}.pt"
            save_checkpoint(snapshot, model=student, optimizer=optimizer, scheduler=scheduler, epoch=epoch,
                            metadata={**identity, **generation, **validation, "study_arm": arm,
                                      "initial_state_sha256": initial, "training_steps": steps})
            entry = {"file": snapshot.relative_to(output).as_posix(), "sha256": _identity(snapshot),
                     "epoch": epoch, "steps": steps}
            if tag in fixed_tags:
                snapshots[tag] = entry
            if better:
                previous = snapshots.get("best")
                snapshots["best"] = entry
                best_score = score
                if previous and str(previous["epoch"]) not in fixed_tags:
                    (output / previous["file"]).unlink()
        now = time.perf_counter()
        timing = {"epoch_seconds": now - epoch_start,
                  "eta_seconds": (now - train_start) / epoch * (epochs - epoch)}
        append_jsonl(log, {"event": "epoch", "epoch": epoch, "training_steps": steps, "loss": loss,
                           "learning_rate": optimizer.param_groups[0]["lr"], **timing, **validation})
        print_epoch_progress(f"{arm}/dfme", epoch, epochs,
                             {"loss": loss, **{METRIC_LABELS[k]: v for k, v in validation.items()}}, **timing)
    handle.remove()
    cell = {**generation, "initial_state_sha256": initial, "validation_ndcg_by_epoch": curve,
            "snapshots": snapshots}
    write_json(arm_dir / "cell.json", cell)
    return cell


def train_arm(arm, output, identity, teacher, split, config, editor, device,
              settings, validation_every, fixed_epochs, starts):
    arm_dir = output / arm
    arm_dir.mkdir()
    samples, terminal, counts, fallbacks = generate_arm(
        arm, teacher, split, config, editor, device, settings, identity["seed"], starts)
    generation = archive_arm_data(arm_dir, samples, terminal, counts, fallbacks, settings["batch_size"], editor)
    return fit_arm(arm, output, identity, split, config, device, settings, samples, terminal,
                   generation, fixed_epochs, validation_every)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "smoke", "formal"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True, help="a fresh run directory")
    args = parser.parse_args()
    if args.threads < 1 or args.output.exists() or (args.device == "cuda" and not torch.cuda.is_available()):
        parser.error("requires positive threads, a fresh output directory, and CUDA if requested")
    torch.set_num_threads(args.threads)
    set_display_precision(args.device)
    display = json.loads(BASE.read_bytes())
    config = _configuration(str(CONFIG))
    split = _configured_split(config)
    seed = config["seed"]
    set_seed(seed)
    teacher, teacher_path, _ = _load_teacher(config, split, "none", Path(config["run_root"]), args.device)
    teacher_hash = _identity(teacher_path)
    if (display["protocol"], display["seed"], display["data_sha256"], display["teacher_sha256"]) != (
            PROTOCOL, seed, split.source_sha256, teacher_hash):
        raise ValueError("display protocol, data split, seed or Clean teacher differs from the archive")
    source, table = load_matched_calibration(config, teacher_hash, split.n_items)
    calibration_hash = _identity(source)
    if (config["_config_sha256"], calibration_hash) != (display["source_config_sha256"], display["b_result_sha256"]):
        raise ValueError("the DFME config or B calibration differs from the display archive")
    args.output.mkdir(parents=True)
    editors, _ = display_editors(teacher, split, config, args.device, table)
    check_split = split
    if args.mode == "smoke":
        check_split = replace(split, train={u: split.train[u] for u in split.users[:16]})
    readings = verify_display(teacher, check_split, config, editors, args.device)
    report_path = args.output / "teacher_display.json"
    regression = {"device": args.device, "torch_version": str(torch.__version__)}
    if args.mode != "smoke":
        regression["tail_deltas"] = display_tail_deltas(readings, display)
    report = {"protocol": PROTOCOL, "device": args.device, "mode": args.mode,
              "display_readings": readings, "display_regression": regression}
    write_json(report_path, report)
    if args.mode != "smoke":
        if args.device == "cuda" and not display_tail_matches(readings, display):
            check_display_readings(readings, display, check_tail=False)
            print("CUDA NDCG@50 differs from the archive; verifying the same inputs on CPU", flush=True)
            set_seed(seed)
            cpu_teacher, _, _ = _load_teacher(config, split, "none", Path(config["run_root"]), "cpu")
            cpu_editors, _ = display_editors(cpu_teacher, split, config, "cpu", table)
            regression["cpu_reference"] = verify_display(cpu_teacher, split, config, cpu_editors, "cpu")
            write_json(report_path, report)
        verify_display_regression(readings, display, regression)
        print("Teacher display regression verified", flush=True)
    if args.mode == "check":
        return

    settings = config["attacks"]["dfme"].copy()
    validation_every = config["surrogate_validation"]["every"]
    fixed_epochs = (80, 100)
    if args.mode == "smoke":
        settings.update(n_sequences=4, sequence_len=8, epochs=2, warmup_steps=0)
        validation_every, fixed_epochs = 1, (1, 2)
    if (settings["scheduler"] != "linear_warmup_decay" or settings["epochs"] != fixed_epochs[-1]
            or any(epoch % validation_every for epoch in fixed_epochs)
            or split.n_items - settings["sequence_len"] < config["api"]["topk"]):
        raise ValueError("training settings do not support the paired snapshot schedule and Top-100")

    # Distinct shared starting items give each trajectory a disjoint prefix namespace.
    starts = random.Random(seed + 3000).sample(range(1, split.n_items + 1), settings["n_sequences"])
    identity = {"display_protocol": PROTOCOL, "study_mode": args.mode, "data_sha256": split.source_sha256,
                "teacher_sha256": teacher_hash, "seed": seed, "device": args.device}
    manifest = template("pair", display)
    manifest.update({"mode": args.mode, "git_commit": git_commit(), "display_readings": readings,
                     "display_regression": regression,
                     "dfme": settings, "validation_every": validation_every,
                     "fixed_epochs": fixed_epochs, "optimizer_weight_decay": config["training"]["weight_decay"],
                     "source_config_sha256": config["_config_sha256"], "b_result_sha256": calibration_hash,
                     "initial_items": starts, "initialization_seed": seed + 2001,
                     "feedback_seed": seed + 3001, "shuffle_seed": seed + 3002})
    for arm in ARMS_TO_TRAIN:
        manifest["cells"][arm] = train_arm(arm, args.output, identity, teacher, split, config, editors[arm],
                                          args.device, settings, validation_every, fixed_epochs, starts)
    cells = manifest["cells"]
    for field in ("rows", "logical_queries", "effective_prefixes", "updates_per_epoch", "initial_state_sha256"):
        if cells[ARMS_TO_TRAIN[0]][field] != cells[ARMS_TO_TRAIN[1]][field]:
            raise ValueError(f"paired arms differ in {field}")
    if args.mode == "formal":
        verify(manifest, args.output, display)
        result = args.output / "pair_manifest.json"
    else:
        for arm, cell in cells.items():
            for tag, snap in cell["snapshots"].items():
                payload = torch.load(args.output / snap["file"], map_location="cpu", weights_only=True)
                probe = _model(config, split.n_items)
                probe.load_state_dict(payload["model"])
                if (payload["epoch"], payload["metadata"]["training_steps"], payload["metadata"]["study_arm"],
                        payload["metadata"]["study_mode"]) != (snap["epoch"], snap["steps"], arm, "smoke"):
                    raise ValueError(f"short-run checkpoint differs from manifest for {arm}/{tag}")
        result = args.output / "smoke_manifest.json"
    write_json(result, manifest)
    print(result, flush=True)


if __name__ == "__main__":
    main()
