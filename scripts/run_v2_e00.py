"""Train and evaluate the matched local Clean control for ATRS V2."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from atrs.cli import _configuration, _configured_split, _identity, _load_teacher, _model
from atrs.training import git_commit, set_seed
from audit_v2_display import MANIFEST_SHA
from score_display_study import BASE, CONFIG, METRICS, score_snapshots, set_display_precision, template, verify
from train_display_pair import PROTOCOL, state_hash, train_arm, write_json


PAIR = Path("result/display_pair_v1/ml1m_sasrec_seed42/pair_manifest.json")
ENDPOINTS = Path("result/v2_all_replay/ml1m_sasrec_seed42/archived_endpoints.json")
BUDGET = ("rows", "effective_prefixes", "logical_queries", "updates_per_epoch", "initial_state_sha256")


def matched_pair(path, cfg, display):
    if _identity(path) != MANIFEST_SHA:
        raise ValueError("pair manifest SHA-256 does not match the published formal run")
    pair = json.loads(path.read_bytes())
    if (pair["mode"] != "formal" or pair["study"] != "pair" or pair["protocol"] != PROTOCOL
            or any(pair[k] != display[k] for k in ("data_sha256", "teacher_sha256", "seed"))
            or pair["source_config_sha256"] != cfg["_config_sha256"]
            or pair["dfme"] != cfg["attacks"]["dfme"]
            or pair["optimizer_weight_decay"] != cfg["training"]["weight_decay"]
            or cfg["api"]["topk"] != 100
            or pair["fixed_epochs"] != [80, 100] or pair["validation_every"] != 20
            or [pair[k] for k in ("initialization_seed", "feedback_seed", "shuffle_seed")]
            != [pair["seed"] + offset for offset in (2001, 3001, 3002)]):
        raise ValueError("pair manifest does not match the frozen experiment settings")
    return pair


def initial_state(cfg, split, pair):
    set_seed(pair["initialization_seed"])
    return state_hash(_model(cfg, split.n_items))


def historical_endpoints(display):
    historical = json.loads(ENDPOINTS.read_bytes())["display_pair"]
    if historical["manifest_sha256"] != MANIFEST_SHA or historical["test_users"] != display["test_users"]:
        raise ValueError("historical endpoints differ from the reference run")
    return historical["readings"]["100"]


def status(root, state, training, evaluation, **details):
    pending = root / ".status.tmp"
    write_json(pending, {"experiment": "E00", "status": state, "training_status": training,
                         "evaluation_status": evaluation, **details})
    pending.replace(root / "status.json")


def checked_manifest(root, display, pair, mode):
    manifest = json.loads((root / "e00_manifest.json").read_bytes())
    cell = manifest["cells"]["clean"]
    if (manifest["study"] != "e00" or manifest["mode"] != mode
            or manifest["pair_manifest_sha256"] != MANIFEST_SHA):
        raise ValueError("output does not belong to the requested E00 run")
    if mode == "formal":
        verify(manifest, root, display)
        control = pair["cells"]["random_split"]
        if (any(cell[k] != control[k] for k in BUDGET)
                or manifest["configuration"]["dfme"] != pair["dfme"]
                or manifest["configuration"]["initial_items"] != pair["initial_items"]
                or manifest["configuration"]["validation_every"] != pair["validation_every"]
                or set(map(int, cell["validation_ndcg_by_epoch"])) != set(range(20, 101, 20))
                or cell["edit_fallbacks"] != 0
                or cell["query_counts"]["oracle_requests"] != control["query_counts"]["oracle_requests"]
                or cell["snapshots"]["100"]["steps"] != control["snapshots"]["100"]["steps"]):
            raise ValueError("Clean training does not match the reference budget or initialization")
    return manifest


def evaluate_run(root, manifest, cfg, split, teacher, device, display, historical):
    output = root / "scores.json"
    summary = root / "SUMMARY.md"
    if output.exists() or summary.exists():
        raise FileExistsError("evaluation already exists; completed outputs are protected")
    formal = manifest["mode"] == "formal"
    tags = [*(str(e) for e in manifest["configuration"]["fixed_epochs"]), "best"]
    users, teacher_metrics, readings = score_snapshots(
        manifest, root, cfg, split, teacher, device, tags=tags,
        users=None if formal else split.users[:16], display=display if formal else None)
    report = {"mode": manifest["mode"], "evaluation_status": "EVALUATED", "fold": "test",
              "users": users, "device": device, "teacher": teacher_metrics, "readings": readings,
              "manifest_sha256": _identity(root / "e00_manifest.json")}
    lines = ["# E00 Clean 展示基线", "", f"{manifest['mode']} · {users:,} 名用户。", "",
             "| 读数 | 实际轮次 | 代理 Recall@10 | 代理 NDCG@10 | 代理 Agr@10（诊断） |",
             "|---|---:|---:|---:|---:|"]
    for tag in tags:
        row = readings[tag]["cells"]["clean"]
        epoch = manifest["cells"]["clean"]["snapshots"][tag]["epoch"]
        lines.append(f"| {tag} | {epoch} | " + " | ".join(f"{row[k]:.6f}" for k in METRICS) + " |")
    if formal:
        reference = readings["100"]["cells"]["clean"]
        comparisons = {arm: {key: {"value": values[key], "delta": values[key] - reference[key],
                                   "relative_suppression": ((reference[key] - values[key]) / reference[key]
                                                            if reference[key] else None)}
                             for key in METRICS[:2]} for arm, values in historical.items()}
        report["edited_vs_clean_e100"] = comparisons
        lines += ["", "第 100 轮为主读数，教师 Recall@10 / NDCG@10 "
                  f"为 {teacher_metrics[METRICS[0]]:.6f} / {teacher_metrics[METRICS[1]]:.6f}。",
                  "", "| 相对 Clean | 代理 Recall@10 变化（百分点） | 代理 NDCG@10 变化（百分点） |",
                  "|---|---:|---:|"]
        for arm, row in comparisons.items():
            lines.append(f"| {arm} | {100*row[METRICS[0]]['delta']:+.4f} | {100*row[METRICS[1]]['delta']:+.4f} |")
        lines += ["", "历史编辑组与本次 Clean 的差值是 seed 42 的描述性读数。"]
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    with summary.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=("check", "smoke", "formal", "evaluate"))
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.mode != "check" and args.output is None:
        p.error("--output is required outside check mode")
    if args.mode in {"smoke", "formal"} and args.output.exists():
        p.error("output directory already exists; choose a fresh directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    set_display_precision(args.device)
    try:
        cfg = _configuration(str(CONFIG))
        display = json.loads(BASE.read_bytes())
        pair = matched_pair(PAIR, cfg, display)
        historical = historical_endpoints(display)
        split = _configured_split(cfg)
        path = Path(cfg["_teacher_run_root"]) / "checkpoints/teacher_none_best.pt"
        if not path.is_file() or _identity(path) != pair["teacher_sha256"]:
            raise ValueError(f"missing or mismatched frozen teacher: {path}")
        if split.source_sha256 != pair["data_sha256"] or len(split.users) != display["test_users"]:
            raise ValueError("data hash or user count differs from the archived experiment")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        initial = initial_state(cfg, split, pair)
        matched_initial = pair["cells"]["random_split"]["initial_state_sha256"]
        if args.mode != "smoke" and initial != matched_initial:
            raise ValueError(f"student initialization differs from the pair on PyTorch {torch.__version__}; "
                             "use the reference environment")
        teacher, _, _ = _load_teacher(cfg, split, "none", Path(cfg["run_root"]), args.device)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        p.exit(1, f"E00 BLOCKED | {exc}\n")
    print(f"E00 {'SMOKE' if args.mode == 'smoke' else 'READY'} | teacher and data verified "
          f"| initialization matches pair={initial == matched_initial} | device={args.device}", flush=True)
    if args.mode == "check":
        return

    root = args.output
    mode = "formal" if args.mode == "evaluate" else args.mode
    if args.mode != "evaluate":
        root.mkdir(parents=True)
        settings = pair["dfme"].copy()
        fixed, every, starts = pair["fixed_epochs"], pair["validation_every"], pair["initial_items"]
        if mode == "smoke":
            settings.update(n_sequences=4, sequence_len=8, epochs=2, warmup_steps=0)
            fixed, every, starts = [1, 2], 1, starts[:4]
        identity = {"display_protocol": PROTOCOL, "study_mode": mode, "data_sha256": pair["data_sha256"],
                    "teacher_sha256": pair["teacher_sha256"], "seed": pair["seed"], "device": args.device,
                    "pair_manifest_sha256": MANIFEST_SHA}
        status(root, "RUNNING", "RUNNING", "READY")
        try:
            cell = train_arm("clean", root, identity, teacher, split, cfg, None, args.device,
                             settings, every, fixed, starts)
            if cell["initial_state_sha256"] != initial:
                raise ValueError("student initialization changed after the preflight check")
            manifest = template("e00", display)
            manifest.update(
                mode=mode, dataset=cfg["dataset"], backbone=cfg["backbone"], defense="none",
                display_protocol=PROTOCOL, git_commit=git_commit(), teacher_checkpoint=str(path),
                torch_version=str(torch.__version__), device=args.device,
                pair_manifest_sha256=MANIFEST_SHA, checkpoint_epoch=settings["epochs"],
                training_status="COMPLETED", evaluation_status="READY",
                configuration={"source_config": str(CONFIG), "source_config_sha256": cfg["_config_sha256"],
                               "dfme": settings, "api": cfg["api"], "fixed_epochs": fixed, "validation_every": every,
                               "initial_items": starts, "optimizer_weight_decay": pair["optimizer_weight_decay"],
                               **{k: pair[k] for k in ("initialization_seed", "feedback_seed", "shuffle_seed")}},
                cells={"clean": cell})
            write_json(root / "e00_manifest.json", manifest)
            manifest = checked_manifest(root, display, pair, mode)
        except Exception as exc:
            status(root, "BLOCKED", "BLOCKED", "READY", error=str(exc))
            raise
    else:
        manifest = checked_manifest(root, display, pair, mode)
        if (root / "scores.json").exists() or (root / "SUMMARY.md").exists():
            p.error("evaluation output already exists")
    status(root, "COMPLETED", "COMPLETED", "RUNNING", checkpoint_epoch=manifest["checkpoint_epoch"])
    try:
        evaluate_run(root, manifest, cfg, split, teacher, args.device, display, historical)
    except Exception as exc:
        status(root, "BLOCKED", "COMPLETED", "BLOCKED", error=str(exc))
        raise
    status(root, "EVALUATED", "COMPLETED", "EVALUATED", checkpoint_epoch=manifest["checkpoint_epoch"])
    print(f"E00 EVALUATED | {root / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
