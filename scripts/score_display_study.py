"""Inference-only evaluation of previously saved model snapshots on the display study."""
import argparse
import json
import math
from pathlib import Path

import torch

from atrs.api import RankingOracle
from atrs.cli import _configuration, _configured_split, _identity, _load_teacher, _model


BASE = Path("result/display_utility_v1/ml1m_sasrec_seed42/result.json")
CONFIG = Path("result/a_plus_b_dfme_100/ml1m_sasrec_seed42/config.json")
METHODS = ("clean", "random_split", "a_plus_b", "constrained_a_plus_b")
FIXED_PREFIX_STUDIES = ("rank_only", "cost_only", "fixed_random_split")
ARMS = {"pair": (METHODS[1], METHODS[3]), "joint": METHODS, "factorial": ("00", "01", "10", "11"),
        "e00": ("clean",), **{study: ("clean", study) for study in FIXED_PREFIX_STUDIES}}
METRICS = ("recall@10", "ndcg@10", "agr_clean@10")
DISPLAY_METRICS = ("recall@10", "ndcg@10", "ndcg@50")
PAIR_ENDPOINTS = ("agr_clean@10", "ndcg@10")


def factorial_gate(pair_scores):
    deltas = {tag: {key: pair_scores["readings"][tag]["paired_differences"]["constrained_minus_random"][key]["mean"]
                    for key in PAIR_ENDPOINTS} for tag in ("100", "80")}
    if any(not math.isfinite(value) for row in deltas.values() for value in row.values()):
        raise ValueError("non-finite paired differences")
    return {"eligible": all(value < 0 for row in deltas.values() for value in row.values()), "differences": deltas}


def contrasts(study, values):
    if study == "e00":
        return {}
    if study in FIXED_PREFIX_STUDIES:
        out = {f"{study}_minus_clean": values[study] - values["clean"]} if "clean" in values else {}
        if study == "fixed_random_split" and "cost_only" in values:
            out["cost_only_minus_fixed_random_split"] = values["cost_only"] - values[study]
        return out
    if study == "factorial":
        a, b, c, d = (values[k] for k in ARMS[study])
        return {"trajectory_given_clean": c - a, "trajectory_given_protected": d - b,
                "supervision_given_clean": b - a, "supervision_given_protected": d - c,
                "interaction": (d - c) - (b - a)}
    out = {"constrained_minus_random": values[METHODS[3]] - values[METHODS[1]]}
    if study == "joint":
        out["constrained_minus_joint"] = values[METHODS[3]] - values[METHODS[2]]
        out["joint_minus_random"] = values[METHODS[2]] - values[METHODS[1]]
        out["random_minus_clean"] = values[METHODS[1]] - values[METHODS[0]]
    return out


def expected_snapshots(study):
    return ("fixed",) if study == "factorial" else ("80", "100", "best")


def template(study, display):
    cells = {}
    for arm in ARMS[study]:
        cell = {"rows": None, "effective_prefixes": None, "logical_queries": None,
                "initial_state_sha256": None, "trajectory_sha256": None,
                "snapshots": {tag: {"file": f"{arm}/{tag}.pt", "sha256": None, "epoch": None, "steps": None}
                              for tag in expected_snapshots(study)}}
        if study != "factorial":
            cell["validation_ndcg_by_epoch"] = {}
        cells[arm] = cell
    return {"study": study, "protocol": display["protocol"], "data_sha256": display["data_sha256"],
            "teacher_sha256": display["teacher_sha256"], "seed": display["seed"],
            "protected_policy": study if study in FIXED_PREFIX_STUDIES else "constrained_a_plus_b", "cells": cells}


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def set_display_precision(device):
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False


def check_display_readings(readings, display, *, check_tail=True):
    if set(readings) != {"clean", *ARMS["pair"]}:
        raise ValueError("requires Clean and both paired teacher display readings")
    cutoffs = DISPLAY_METRICS if check_tail else DISPLAY_METRICS[:2]
    for arm, row in readings.items():
        metrics = row["metrics"]
        if (metrics["users"] != display["test_users"] or
                row["ordered_top10_matches_clean"] != display["test_users"] or
                any(f"{metrics[k]:.6f}" != f"{display['methods'][arm]['metrics'][k]:.6f}"
                    for k in cutoffs)):
            raise ValueError(f"teacher display disagrees with the frozen evaluation for {arm}: {metrics}")


def display_tail_deltas(readings, display):
    return {arm: row["metrics"]["ndcg@50"] - display["methods"][arm]["metrics"]["ndcg@50"]
            for arm, row in readings.items()}


def check_display_audit(readings, display):
    users = display["test_users"]
    for arm, row in readings.items():
        expected_edits = {"0" if arm == "clean" else "10": users}
        audit = row.get("tail_cost_audit", {})
        if (row.get("edit_histogram") != expected_edits or row.get("edit_fallbacks") != 0
                or (arm == "constrained_a_plus_b" and
                    (audit.get("requests"), audit.get("selected_cost_violations")) != (users, 0))):
            raise ValueError(f"teacher regression violated the checked display invariants for {arm}")


def verify_display_regression(readings, display, regression):
    reference = regression.get("cpu_reference") if regression else None
    report_only = regression and regression.get("tail_comparison") == "report_only"
    if reference is None and not report_only:
        check_display_readings(readings, display)
        return
    check_display_readings(readings, display, check_tail=False)
    if (regression.get("device") not in ({"cpu", "cuda"} if report_only else {"cuda"})
            or regression.get("tail_deltas") != display_tail_deltas(readings, display)
            or any(not math.isfinite(row["metrics"]["ndcg@50"]) or not 0 <= row["metrics"]["ndcg@50"] <= 1
                   for row in readings.values())):
        raise ValueError("display tail comparison lacks consistent provenance")
    check_display_audit(readings, display)
    if reference is not None:
        check_display_readings(reference, display)
        check_display_audit(reference, display)


def verify(manifest, base, display):
    study = manifest["study"]
    expected = template(study, display)
    if any(manifest.get(k) != v for k, v in expected.items() if k != "cells"):
        raise ValueError("manifest disagrees with the frozen display protocol")
    if "mode" in manifest and manifest["mode"] != "formal":
        raise ValueError("the scorer requires formal snapshots")
    if study in ("e00", *FIXED_PREFIX_STUDIES) and (manifest.get("mode") != "formal"
                                                  or not digest(manifest.get("pair_manifest_sha256"))):
        raise ValueError(f"{study} requires formal snapshots and the source pair manifest digest")
    if study in FIXED_PREFIX_STUDIES and not digest(manifest.get("e00_manifest_sha256")):
        raise ValueError(f"{study} requires the frozen E00 manifest digest")
    formal_pair = study in ("pair", "e00", *FIXED_PREFIX_STUDIES) and manifest.get("mode") == "formal"
    formal_factorial = study == "factorial" and manifest.get("mode") == "formal"
    if formal_factorial and (manifest.get("fixed_epoch") != 100 or not digest(manifest.get("pair_manifest_sha256"))):
        raise ValueError("formal factorial requires the paired provenance and the fixed epoch 100")
    if (study == "pair" and formal_pair) or "display_readings" in manifest:
        verify_display_regression(manifest["display_readings"], display, manifest.get("display_regression"))
    cells = manifest["cells"]
    headers = {}
    if set(cells) != set(ARMS[study]):
        raise ValueError("incorrect study cells")
    for name, cell in cells.items():
        for field in ("rows", "effective_prefixes", "logical_queries"):
            if type(cell.get(field)) is not int or cell[field] < 1:
                raise ValueError(f"{name} requires observed {field}")
        for field in ("initial_state_sha256", "trajectory_sha256"):
            if not digest(cell.get(field)):
                raise ValueError(f"{name} requires {field}")
        snaps = cell["snapshots"]
        if set(snaps) != set(expected_snapshots(study)):
            raise ValueError(f"incomplete snapshots for {name}")
        if study != "factorial":
            curve = {int(k): v for k, v in cell["validation_ndcg_by_epoch"].items()}
            if (not curve or any(not 1 <= e <= 100 or not math.isfinite(v) or not 0 <= v <= 1
                                 for e, v in curve.items())):
                raise ValueError(f"invalid synthetic validation observations for {name}")
            best = max(sorted(curve), key=curve.get)
            if snaps["best"]["epoch"] != best:
                raise ValueError(f"best snapshot differs from earliest validation maximum for {name}")
            for fixed in ("80", "100"):
                if best == int(fixed) and snaps[fixed] != snaps["best"]:
                    raise ValueError(f"best and fixed epoch {fixed} require the same snapshot for {name}")
        for tag, snap in snaps.items():
            if (type(snap["epoch"]) is not int or snap["epoch"] < 1 or
                    type(snap["steps"]) is not int or snap["steps"] < 1 or
                    (tag.isdigit() and snap["epoch"] != int(tag))):
                raise ValueError(f"wrong epoch or step count for {name}/{tag}")
            path = base / snap["file"]
            if not path.is_file() or not digest(snap["sha256"]) or _identity(path) != snap["sha256"]:
                raise ValueError(f"missing snapshot or SHA-256 mismatch: {path}")
            key = snap["sha256"]
            if key not in headers:
                saved = torch.load(path, map_location="cpu", weights_only=True)
                headers[key] = saved["epoch"], saved["metadata"]
            epoch, meta = headers[key]
            expected_arm = name
            if formal_factorial and name == "11":
                source = cell["reused_pair_snapshot"]
                if source != {"arm": "constrained_a_plus_b", "epoch": epoch, "sha256": key}:
                    raise ValueError("M11 must reference the unchanged protected pair checkpoint")
                expected_arm = source["arm"]
            if (epoch != snap["epoch"] or meta.get("training_steps") != snap["steps"]
                    or meta.get("display_protocol", meta.get("protocol")) != display["protocol"]
                    or meta.get("data_sha256") != display["data_sha256"]
                    or meta.get("teacher_sha256") != display["teacher_sha256"]
                    or meta.get("study_arm") != expected_arm):
                raise ValueError(f"snapshot metadata differs from {name}/{tag}")
            if formal_pair and (
                    meta.get("study_mode") != "formal" or meta.get("seed") != display["seed"] or
                    snap["steps"] != epoch * cell["updates_per_epoch"] or
                    meta.get("synthetic_ndcg@10") != curve[epoch] or
                    any(meta.get(field) != cell[field] for field in (
                        "rows", "effective_prefixes", "logical_queries", "trajectory_sha256",
                        "initial_state_sha256", "updates_per_epoch"))):
                raise ValueError(f"formal provenance differs from {name}/{tag}")
            if study in ("e00", *FIXED_PREFIX_STUDIES) and meta.get("pair_manifest_sha256") != manifest["pair_manifest_sha256"]:
                raise ValueError(f"snapshot provenance differs from the E00 source pair for {tag}")
            if study in FIXED_PREFIX_STUDIES and name == study and (
                    meta.get("e00_manifest_sha256") != manifest["e00_manifest_sha256"]):
                raise ValueError(f"{study} snapshot provenance differs from the E00 reference for {tag}")
            if formal_factorial and (
                    meta.get("study_mode") != "formal" or meta.get("seed") != display["seed"] or
                    epoch != manifest["fixed_epoch"] or snap["steps"] != epoch * cell["updates_per_epoch"] or
                    (name != "11" and meta.get("pair_manifest_sha256") != manifest["pair_manifest_sha256"]) or
                    any(meta.get(field) != cell[field] for field in (
                        "rows", "effective_prefixes", "logical_queries", "trajectory_sha256",
                        "initial_state_sha256", "updates_per_epoch"))):
                raise ValueError(f"factorial provenance differs from {name}/{tag}")
    for field in ("rows", "effective_prefixes", "logical_queries", "initial_state_sha256"):
        if len({c[field] for c in cells.values()}) != 1:
            raise ValueError(f"unmatched {field}")
    for tag in expected_snapshots(study):
        if tag != "best" and len({(c["snapshots"][tag]["steps"], c["snapshots"][tag]["epoch"])
                                  for c in cells.values()}) != 1:
            raise ValueError(f"unmatched updates at {tag}")
    if study == "factorial":
        for left, right in (("00", "01"), ("10", "11")):
            if cells[left]["trajectory_sha256"] != cells[right]["trajectory_sha256"]:
                raise ValueError(f"{left} and {right} must use the same ordered prefixes")
    else:
        if study in FIXED_PREFIX_STUDIES and len({c["trajectory_sha256"] for c in cells.values()}) != 1:
            raise ValueError(f"{study} requires the same ordered prefixes as E00")
        grids = [set(int(k) for k in c["validation_ndcg_by_epoch"]) for c in cells.values()]
        if any(grid != grids[0] for grid in grids):
            raise ValueError("validation schedules differ")


def heads(model, histories, device):
    oracle = RankingOracle.for_display(model, k=10, device=device)
    return oracle.predict_topk(histories)


def user_metrics(rankings, reference, targets):
    rows = []
    for head, clean, target in zip(rankings, reference, targets, strict=True):
        hit = target in head
        gain = 1 / math.log2(head.index(target) + 2) if hit else 0.
        rows.append((float(hit), gain, len(set(head).intersection(clean)) / max(1, len(clean))))
    return torch.tensor(rows, dtype=torch.float64)


def report_delta(delta):
    # Paired normal intervals over users, conditional on a single fitted seed.
    mean = delta.mean(0)
    radius = 1.96 * delta.std(0) / math.sqrt(len(delta))
    return {k: {"mean": m, "user_ci95": [m - r, m + r]} for k, m, r in zip(METRICS, mean.tolist(), radius.tolist())}


def pair_summary(output):
    lines = ["# DFME 展示协议配对结果", "",
             f"ML-1M · SASRec · seed {output['inputs']['seed']} · {output['users']:,} 名用户。",
             "95% 区间来自同一训练种子下的逐用户配对差值。", "",
             "| 选点 | 组别 | 实际轮次 | 代理 Agr@10（Clean 参照） | 代理真实 NDCG@10 | 接口 NDCG@50 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for tag in ("100", "80", "best"):
        for arm in ARMS["pair"]:
            reading = output["readings"][tag]["cells"][arm]
            epoch = output["inputs"]["cells"][arm]["snapshots"][tag]["epoch"]
            lines.append(f"| {tag} | {arm} | {epoch} | {reading['agr_clean@10']:.6f} | "
                         f"{reading['ndcg@10']:.6f} | {output['display'][arm]['ndcg@50']:.6f} |")
    lines.extend(["", "| 选点 | 代理 Agr@10 差值 [95% 区间] | 代理真实 NDCG@10 差值 [95% 区间] |",
                  "| --- | ---: | ---: |"])
    for tag in ("100", "80", "best"):
        differences = output["readings"][tag]["paired_differences"]["constrained_minus_random"]
        values = []
        for metric in ("agr_clean@10", "ndcg@10"):
            row = differences[metric]
            lo, hi = row["user_ci95"]
            values.append(f"{row['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]")
        lines.append(f"| {tag} | " + " | ".join(values) + " |")
    lines.extend(["", "差值为约束组减随机组。第 100 轮是主结果，第 80 轮检查方向，best 为补充。"])
    regression = output["inputs"].get("display_regression", {})
    if regression.get("tail_comparison") == "report_only":
        lines.append("表中接口 NDCG@50 使用本次运行实测。与冻结归档的差值保存在清单。")
    elif regression.get("cpu_reference") is not None:
        lines.append("表中接口 NDCG@50 使用本次 CUDA 实测。CPU 回放复现了冻结归档，两个设备的读数均保存在清单。")
    gate = factorial_gate(output)
    directions = {tag: [rows[m] < 0 for m in PAIR_ENDPOINTS] for tag, rows in gate["differences"].items()}
    if gate["eligible"]:
        lines.append("两个固定轮的两项差值均为负。结合效应量和区间判断是否开展前缀来源 × 排序监督四格。")
    elif directions["100"] == [True, False] and directions["80"][0]:
        lines.append("固定第 100 轮只有 Agr@10 下降，保护证据限于对 Clean 前十的复现度。")
    else:
        lines.append("两个固定轮的结果尚不足以支持联合保护收益。")
    return "\n".join(lines) + "\n"


def factorial_summary(output):
    reading = output["readings"]["fixed"]
    epoch = output["inputs"]["cells"]["00"]["snapshots"]["fixed"]["epoch"]
    steps = output["inputs"]["cells"]["00"]["snapshots"]["fixed"]["steps"]
    lines = ["# DFME 前缀 × 监督四格结果", "",
             f"seed {output['inputs']['seed']} · {output['users']:,} 名用户 · 第 {epoch} 轮 · {steps:,} 次更新。"]
    if "reused_pair_snapshot" in output["inputs"]["cells"]["11"]:
        lines.append(f"M11 复用正式配对的约束 A+B 第 {epoch} 轮快照。")
    lines.extend(["", "| 格 | 前缀来源 | 排序监督 | Agr@10 | 真实 NDCG@10 |",
                  "| --- | --- | --- | ---: | ---: |"])
    for arm, row in reading["cells"].items():
        sources = ["Clean" if digit == "0" else "约束 A+B" for digit in arm]
        lines.append(f"| M{arm} | {sources[0]} | {sources[1]} | {row['agr_clean@10']:.6f} | {row['ndcg@10']:.6f} |")
    lines.extend(["", "| 对比 | Agr@10 差值 [95% 区间] | 真实 NDCG@10 差值 [95% 区间] |",
                  "| --- | ---: | ---: |"])
    labels = {"trajectory_given_clean": "前缀效应 M10−M00", "trajectory_given_protected": "前缀效应 M11−M01",
              "supervision_given_clean": "监督效应 M01−M00", "supervision_given_protected": "监督效应 M11−M10",
              "interaction": "交互 (M11−M10)−(M01−M00)"}
    for name, effect in reading["paired_differences"].items():
        values = []
        for key in PAIR_ENDPOINTS:
            delta = effect[key]
            lo, hi = delta["user_ci95"]
            values.append(f"{delta['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]")
        lines.append(f"| {labels[name]} | " + " | ".join(values) + " |")
    lines.extend(["", "区间来自 seed 42 下的逐用户配对差值。"])
    return "\n".join(lines) + "\n"


def score_snapshots(manifest, base, cfg, split, teacher, device, *, tags=None, users=None, display=None):
    users = sorted(split.users, key=lambda u: len(split.train[u])) if users is None else users
    histories = [split.train[u] + [split.valid[u]] for u in users]
    targets = [split.test[u] for u in users]
    ref = heads(teacher, histories, device)
    clean = user_metrics(ref, ref, targets).mean(0)
    if display is not None and (
            len(users) != display["test_users"] or
            any(abs(clean[i].item() - display["methods"]["clean"]["metrics"][k]) > 1e-6
                for i, k in enumerate(METRICS[:2]))):
        raise ValueError("frozen Clean reference does not reproduce archived utility")
    cache, readings = {}, {}
    for tag in tags if tags is not None else expected_snapshots(manifest["study"]):
        matched = {}
        for arm, cell in manifest["cells"].items():
            snap = cell["snapshots"][tag]
            key = snap["sha256"]
            if key not in cache:
                path = base / snap["file"]
                if _identity(path) != key:
                    raise ValueError(f"snapshot SHA-256 mismatch for {arm}/{tag}")
                payload = torch.load(path, map_location="cpu", weights_only=True)
                model = _model(cfg, split.n_items)
                if payload["model_config"] != model.config():
                    raise ValueError(f"model configuration differs for {arm}/{tag}")
                model.load_state_dict(payload["model"])
                cache[key] = user_metrics(heads(model, histories, device), ref, targets)
            matched[arm] = cache[key]
        readings[tag] = {"cells": {arm: dict(zip(METRICS, raw.mean(0).tolist())) for arm, raw in matched.items()},
                         "paired_differences": {k: report_delta(v)
                                                for k, v in contrasts(manifest["study"], matched).items()}}
    return len(users), dict(zip(METRICS[:2], clean[:2].tolist())), readings


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", choices=ARMS, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--template", action="store_true", help="write an empty input manifest")
    cli.add_argument("--check", action="store_true", help="validate inputs without running inference")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--summary", type=Path, help="write a Markdown results table for pair or factorial")
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    display = json.loads(BASE.read_bytes())
    if args.template:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("x", encoding="utf-8") as out:
            json.dump(template(args.study, display), out, indent=2)
        print(args.manifest)
        return
    manifest = json.loads(args.manifest.read_bytes())
    if manifest["study"] != args.study:
        cli.error("study differs from manifest")
    verify(manifest, args.manifest.parent, display)
    if args.check:
        print("Matched inputs verified.")
        return
    if not args.output or args.output.exists():
        cli.error("provide a new --output file")
    if args.summary and (args.study not in {"pair", "factorial"} or args.summary.exists()
                         or args.summary.resolve() == args.output.resolve()):
        cli.error("--summary requires a separate new file for pair or factorial")
    cfg = _configuration(str(CONFIG))
    split = _configured_split(cfg)
    torch.set_num_threads(2)
    set_display_precision(args.device)
    teacher, teacher_path, _ = _load_teacher(cfg, split, "none", Path(cfg["run_root"]), args.device)
    if _identity(teacher_path) != display["teacher_sha256"] or split.source_sha256 != display["data_sha256"]:
        raise ValueError("teacher or dataset mismatch")
    users, _, readings = score_snapshots(manifest, args.manifest.parent, cfg, split, teacher, args.device,
                                         display=display)
    output = {"study": args.study, "manifest_sha256": _identity(args.manifest), "inputs": manifest,
              "users": users, "display": {k: row["metrics"] for k, row in display["methods"].items()},
              "readings": readings}
    if "display_readings" in manifest:
        output["display"].update({k: row["metrics"] for k, row in manifest["display_readings"].items()})
    if args.study == "pair":
        output["factorial_gate"] = factorial_gate(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(output, out, indent=2, allow_nan=False)
    print(args.output)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        with args.summary.open("x", encoding="utf-8") as out:
            summary = pair_summary if args.study == "pair" else factorial_summary
            out.write(summary(output))
        print(args.summary)


if __name__ == "__main__":
    main()
