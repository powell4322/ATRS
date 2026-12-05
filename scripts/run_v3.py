"""Run the five ATRS V3 conditions on the frozen ML-1M experiment inputs."""

import argparse
from collections import Counter
import gzip
from itertools import islice, pairwise
import json
import os
from pathlib import Path
import time

import torch

from atrs.api import RankingOracle
from atrs.cli import _configuration, _configured_split, _identity, _load_teacher, _model
from atrs.training import git_commit
from audit_v2_display import BUCKETS, GROUPS, distribution, metrics, popularity_groups
from run_v2_e00 import ENDPOINTS, PAIR, initial_state, matched_pair, status
from score_display_study import BASE, CONFIG, METRICS, report_delta, set_display_precision
from train_display_factorial import cross_rank, protected_prefixes
from train_display_pair import PROTOCOL, archive_arm_data, fit_arm, generate_arm, write_json
from v3_editors import A_POLICIES, POLICIES, V3Editor, population_ranks, training_prefixes


M10 = "random_m10"
ARMS = (M10, *POLICIES)
TAGS = ("100", "80", "best")
REFERENCE_METRICS = ("recall@10", "ndcg@10")


def json_file(path):
    return json.loads(path.read_bytes())


def references(root, pair, display):
    published = json_file(ENDPOINTS)
    all_refs = {}
    for folder, manifest_name, arms, fingerprint in (
        ("e00", "e00", ("clean",), published["display_clean_e100"]["manifest_sha256"]),
        ("pair", "pair", ("random_split", "constrained_a_plus_b"), published["display_pair"]["manifest_sha256"]),
        ("fixed", "fixed_random_split", ("fixed_random_split",),
         "a2125ea071b6b785734af1a96eb563aeb7cebd0187bd08b446e3a095a7635135"),
    ):
        base = root / folder
        path = base / f"{manifest_name}_manifest.json"
        if fingerprint is not None and _identity(path) != fingerprint:
            raise ValueError(f"unexpected reference manifest {path}")
        manifest = json_file(path)
        if (manifest["study"] != manifest_name or manifest["mode"] != "formal"
                or any(manifest[k] != display[k] for k in ("protocol", "data_sha256", "teacher_sha256", "seed"))):
            raise ValueError(f"incompatible reference manifest {path}")
        if folder == "fixed" and (manifest["e00_manifest_sha256"] != published["display_clean_e100"]["manifest_sha256"]
                                  or manifest["pair_manifest_sha256"] != published["display_pair"]["manifest_sha256"]):
            raise ValueError("fixed random split must reference the frozen E00 experiment")
        for arm in arms:
            cell = manifest["cells"][arm]
            reference = pair["cells"]["random_split"]
            if any(cell[k] != reference[k] for k in ("initial_state_sha256", "rows", "logical_queries", "updates_per_epoch")):
                raise ValueError(f"unmatched reference budget for {arm}")
            all_refs[arm] = (base, cell)
    if all_refs["fixed_random_split"][1]["trajectory_sha256"] != all_refs["clean"][1]["trajectory_sha256"]:
        raise ValueError("fixed random split and Clean must reuse the same trajectories")
    return all_refs


def rows_for_users(split, users, fold):
    if fold == "test":
        return [split.train[u] + [split.valid[u]] for u in users], [split.test[u] for u in users]
    return [split.train[u] for u in users], [split.valid[u] for u in users]


def rank_model(model, histories, device, editor=None):
    api = RankingOracle.for_display(model, k=100, device=device, editor=editor)
    return api.predict_topk(histories), api.edit_fallbacks


def user_scores(rows, clean, targets):
    values = []
    for row, prior, target in zip(rows, clean, targets, strict=True):
        result = metrics(row.index(target) + 1 if target in row else 0)
        agr = len(set(row[:10]).intersection(prior[:10])) / max(1, len(prior[:10]))
        values.append([result[k] for k in REFERENCE_METRICS] + [agr]
                      + [v for k, v in result.items() if k not in REFERENCE_METRICS])
    return torch.tensor(values, dtype=torch.float64)


SCORE_KEYS = (*METRICS, *(k for k in metrics(0) if k not in REFERENCE_METRICS))


def averages(values):
    return dict(zip(SCORE_KEYS, values.mean(0).tolist(), strict=True))


def checked_display(split, histories, base, rows, fallback, cfg):
    histogram = Counter()
    for prior, row, prefix in zip(base, rows, histories, strict=True):
        if (len(row) != len(prior) or len(set(row)) != len(row) or set(prefix).intersection(row)
                or row[:10] != prior[:10]):
            raise ValueError("display failed history filtering, uniqueness or ordered Top-10")
        eligible = split.n_items - len(set(prefix)) >= cfg["random_tail_edit"]["pool_end"]
        expected = sum(band[2] for band in cfg["random_tail_edit"]["bands"]) if eligible else 0
        if len(set(row) - set(prior)) != expected:
            raise ValueError("display changed the membership budget")
        histogram[str(expected)] += 1
    if histogram["0"] != fallback:
        raise ValueError("display fallback count differs from observed rankings")
    return dict(histogram)


def sample_archive(base, arm, cell, size):
    path = base / arm / "terminal.jsonl.gz"
    if _identity(path) != cell["terminal_sha256"]:
        raise ValueError("unexpected terminal archive")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line)["prefix"] for line in islice(stream, size)]


def preflight(root, cfg, teacher, split, refs, device, groups, frequency, prior_size, smoke):
    count = 12 if smoke else 128
    prior_rows = training_prefixes(split, cfg["seed"], min(prior_size, 32) if smoke else prior_size)
    prior_file = root / "rank_prior.json"
    fingerprint = _identity(Path(cfg["_teacher_run_root"]) / "checkpoints/teacher_none_best.pt")
    key = [cfg["_config_sha256"], split.source_sha256, fingerprint,
           len(prior_rows), "unmasked_catalog_rank", device, str(torch.__version__)]
    if prior_file.exists():
        cached = json_file(prior_file)
        if cached["key"] != key:
            raise ValueError("rank-prior cache differs from the current inputs")
        prior, prior_seconds = cached["prior"], cached["seconds"]
    else:
        prior, prior_seconds = population_ranks(teacher, prior_rows, device)
        write_json(prior_file, {"key": key, "prior": prior, "seconds": prior_seconds})
    users = sorted(split.users)[:count] if smoke else sorted(split.users)[:: max(1, len(split.users)//count)][:count]
    valid, targets = rows_for_users(split, users, "valid")
    base_dir, cell = refs["random_split"]
    batches = [prior_rows[:count], sample_archive(base_dir, "random_split", cell, count), valid]
    histories = [row for batch in batches for row in batch]
    clean, _ = rank_model(teacher, histories, device)
    editors = {arm: V3Editor(arm, cfg, groups, frequency, prior) for arm in POLICIES}
    selected = {}
    audit = {}
    for name, editor in editors.items():
        try:
            t0 = time.monotonic()
            rows, fallback = rank_model(teacher, histories, device, editor)
            histogram = checked_display(split, histories, clean, rows, fallback, cfg)
            selected[name] = editor.selection
            audit[name] = {"seconds": time.monotonic() - t0, "edit_histogram": histogram,
                           "fallbacks": fallback, "audit": dict(editor.tail_audit),
                           "validation_teacher": averages(user_scores(rows[-len(valid):], clean[-len(valid):], targets))}
            if editor.tail_audit["selected_cost_violations"] or editor.tail_audit["feedback_constraint_violations"]:
                raise ValueError("constraint violated")
        except (ValueError, RuntimeError) as exc:
            selected.pop(name, None)
            audit[name] = {"blocked": str(exc)}
    for name, row in audit.items():
        if "blocked" in row:
            continue
        n = row["audit"]["requests"]
        if n == 0:
            row["blocked"] = "no eligible candidate pools"
            continue
        row["differs_from_candidate_zero"] = 1 - row["audit"].get("selected_candidate_0", 0) / n
        row["differs_from"] = {other: sum(a != b for a, b in zip(selected[name], choice, strict=True)) / n
                               for other, choice in selected.items() if other != name}
        if not smoke:
            if name in A_POLICIES and row["audit"].get("A_range_nonzero", 0) / n < .01:
                row["blocked"] = "A-Pers score nearly constant"
            elif name == "v3_b_stable_c" and row["audit"].get("selected_B_TV_lower", 0) / n < .01:
                row["blocked"] = "B-Stable rarely lowers feedback TV"
            elif row["differs_from_candidate_zero"] < .01:
                row["blocked"] = "almost all choices equal candidate zero"
            elif any(row["differs_from"].get(other, 1.) < .01 for other in (
                    ("v3_c_only", "v3_a_pers_c", "v3_b_stable_c") if name == "v3_ab_c" else
                    (() if name == "v3_c_only" else ("v3_c_only",)))):
                row["blocked"] = "selection nearly identical to another scheduled control"
    clean_valid = clean[-len(valid):]
    write_json(root / "preflight.json", {"mode": "smoke" if smoke else "formal", "prior_seconds": prior_seconds,
               "prior_prefixes": len(prior_rows), "prefixes_by_source": list(map(len, batches)), "arms": audit,
               "clean_validation_teacher": averages(user_scores(clean_valid, clean_valid, targets))})
    return prior, audit


def train(root, arm, cfg, split, teacher, pair, refs, groups, editor, device, smoke):
    start = time.monotonic()
    settings = pair["dfme"].copy()
    fixed, every = [20, 40, 60, 80, 100], 20
    starts = pair["initial_items"]
    if smoke:
        settings.update(n_sequences=4, sequence_len=8, epochs=2, warmup_steps=0)
        starts, fixed, every = starts[:4], [1, 2], 1
    arm_dir = root / arm
    arm_dir.mkdir()
    status(arm_dir, "RUNNING", "RUNNING", "READY", experiment=arm)
    if arm == M10:
        ref_dir, reference = refs["random_split"]
        limits = (8, 4) if smoke else (None, None)
        prefixes = protected_prefixes(ref_dir / "random_split", reference, split.n_items, limits=limits)
        samples, terminal, counts, fallbacks = cross_rank(arm, prefixes, teacher, cfg, None, device,
                                                          settings["generation_batch_size"])
    else:
        editor.selection = None
        samples, terminal, counts, fallbacks = generate_arm(arm, teacher, split, cfg, editor, device, settings,
                                                            pair["seed"], starts)
        if editor.tail_audit["feedback_constraint_violations"]:
            raise ValueError("feedback selection violated candidate-zero bound")
    generation = archive_arm_data(arm_dir, samples, terminal, counts, fallbacks, settings["batch_size"], editor)
    if not smoke and ((generation["rows"], generation["logical_queries"], generation["updates_per_epoch"]) != (199000, 200000, 1555)
                      or (arm == M10 and generation["trajectory_sha256"] != reference["trajectory_sha256"])):
        raise ValueError("query, training or archived trajectory budget mismatch")
    exposure = [Counter() for _ in BUCKETS]
    for sample in (*samples, *terminal):
        for count, (lo, hi) in zip(exposure, BUCKETS, strict=True):
            count.update(sample.ranking[lo-1:hi])
    transitions = Counter((groups[a], groups[b]) for sample in terminal for a, b in pairwise(sample.prefix))
    successors = Counter(item for sample in terminal for item in sample.prefix[1:])
    generation["exposure"] = {f"{lo}-{hi}": distribution(count, groups)
                              for count, (lo, hi) in zip(exposure, BUCKETS, strict=True)}
    generation["trajectory"] = {"successors": distribution(successors, groups), "group_transitions": {
        a: {b: transitions[a, b] for b in GROUPS} for a in GROUPS}}
    identity = {"display_protocol": PROTOCOL, "study_mode": "smoke" if smoke else "formal",
                "data_sha256": pair["data_sha256"], "teacher_sha256": pair["teacher_sha256"], "seed": pair["seed"],
                "device": device, "pair_manifest_sha256": _identity(PAIR), "git_commit": git_commit()}
    before_fit = time.monotonic()
    cell = fit_arm(arm, root, identity, split, cfg, device, settings, samples, terminal, generation, fixed, every)
    if not smoke and cell["initial_state_sha256"] != pair["cells"]["random_split"]["initial_state_sha256"]:
        raise ValueError("student initialization differs from the matched experiment")
    cell.update(configuration=settings, generation_seconds=before_fit - start, training_seconds=time.monotonic() - before_fit)
    write_json(arm_dir / "cell.json", cell)
    return cell


def checkpoint_scores(base, cell, cfg, split, device, folds, tags):
    result, cache = {}, {}
    for tag in tags:
        snap = cell["snapshots"][tag]
        path = base / snap["file"]
        if _identity(path) != snap["sha256"]:
            raise ValueError(f"checkpoint digest mismatch: {path}")
        if snap["sha256"] not in cache:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            model = _model(cfg, split.n_items)
            if model.config() != payload["model_config"] or payload["epoch"] != snap["epoch"]:
                raise ValueError(f"checkpoint configuration or epoch mismatch: {path}")
            model.load_state_dict(payload["model"])
            cache[snap["sha256"]] = {fold: user_scores(rank_model(model, histories, device)[0], clean, targets)
                                     for fold, (histories, targets, clean) in folds.items()}
        result[tag] = cache[snap["sha256"]]
    return result


def compare(rows):
    result = {"M10_factorial": {}, "method_differences": {}}
    pairs = [(arm, "v3_c_only") for arm in POLICIES[1:]] + [("v3_c_only", "clean"),
             ("v3_ab_c", "v3_a_pers_c"), ("v3_ab_c", "v3_b_stable_c"),
             ("v3_ab_c", "constrained_a_plus_b"), ("v3_ab_c", "random_split")]
    for tag in ("100", "80"):
        vectors = {arm: readings[tag]["test"][:, :3] for arm, readings in rows.items() if tag in readings}
        result["method_differences"][tag] = {f"{a}_minus_{b}": report_delta(vectors[a]-vectors[b])
                                             for a, b in pairs if a in vectors and b in vectors}
        if all(arm in vectors for arm in ("clean", "fixed_random_split", M10, "random_split")):
            a, b, c, d = (vectors[name] for name in ("clean", "fixed_random_split", M10, "random_split"))
            result["M10_factorial"][tag] = {name: report_delta(delta) for name, delta in {
                "M01-M00": b-a, "M10-M00": c-a, "M11-M10": d-c, "M11-M01": d-b,
                "interaction": d-c-b+a, "M11-M00": d-a}.items()}
    return result


def write_summary(path, rows, teacher_scores, state, scores, mode, cells):
    primary = "E100" if mode == "formal" else "E2 冒烟读数"
    lines = ["# ATRS V3 实验结果", "", f"模式 `{mode}`，主读数 {primary}。", "",
             "| 条件 | 状态 | 教师 R@10 | 教师 NDCG@10 | 教师 NDCG@50 | 代理 R@10 | 代理 NDCG@10 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        tag = "100" if mode == "formal" else "2"
        if arm not in rows:
            lines.append(f"| {arm} | {state.get(arm, '待运行')} | — | — | — | — | — |")
            continue
        t = teacher_scores[arm]
        r = averages(rows[arm][tag]["test"])
        line = f"| {arm} | 已评分 | {t['recall@10']:.6f} | {t['ndcg@10']:.6f} | {t['ndcg@50']:.6f} |"
        lines.append(line + f" {r['recall@10']:.6f} | {r['ndcg@10']:.6f} |")
    if "clean" in rows:
        clean = averages(rows["clean"]["100"]["test"])
        lines.extend(["", "| 相对 Clean · E100 | 代理 Recall@10 相对降幅 | 代理 NDCG@10 相对降幅 |",
                      "|---|---:|---:|"])
        for arm in ARMS:
            if arm in rows:
                current = averages(rows[arm]["100"]["test"])
                lines.append(f"| {arm} | " + " | ".join(f"{1-current[k]/clean[k]:.2%}" for k in REFERENCE_METRICS) + " |")
    for section, title in (("M10_factorial", "随机 split 四格"), ("method_differences", "策略配对差值")):
        if not scores[section].get("100"):
            continue
        lines.extend(["", f"## {title}", "", "E100 配对差值及逐用户 95% 区间，单位为百分点。", "",
                      "| 对比 | Recall@10 | NDCG@10 | E80 NDCG 差值 |", "|---|---:|---:|---:|"])
        for name, result in scores[section]["100"].items():
            def format_delta(row):
                lo, hi = row["user_ci95"]
                return f"{100 * row['mean']:+.3f} [{100 * lo:+.3f}, {100 * hi:+.3f}]"
            earlier = scores[section].get("80", {}).get(name)
            ndcg80 = "—" if earlier is None else f"{100 * earlier['ndcg@10']['mean']:+.3f}"
            lines.append(f"| {name} | " + " | ".join(format_delta(result[k]) for k in REFERENCE_METRICS) + f" | {ndcg80} |")
    if cells:
        lines.extend(["", "## 反馈与耗时", "",
                      "| 条件 | 候选零分组 TV 均值 | 实际分组 TV 均值 | 后继物品覆盖数 | 训练小时 |",
                      "|---|---:|---:|---:|---:|"])
        for arm, cell in cells.items():
            audit = cell["tail_cost_audit"]
            count = audit.get("requests", 0)
            tv = " | ".join(f"{audit[key] / count:.4f}" for key in ("reference_B_TV_sum", "selected_B_TV_sum")) if count else "— | —"
            lines.append(f"| {arm} | {tv} | {cell['trajectory']['successors']['covered_items']} | {cell['training_seconds']/3600:.2f} |")
    lines.extend(["", "E80、best、验证折、教师尾部指标、逐用户数据及日志见结果包。区间只反映 seed 42 下的用户差异。",
                  "M10 使用历史随机轨迹和 Clean 标签。V3 的 B 只直接约束分组 TV，最终代理效果需结合已完成的对照解释。"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--references", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--mode", choices=("smoke", "preflight", "formal"), default="formal")
    cli.add_argument("--prior-prefixes", type=int, default=2048)
    args = cli.parse_args()
    if args.prior_prefixes < 1 or (args.device == "cuda" and not torch.cuda.is_available()):
        cli.error("positive prior size and an available device are required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    set_display_precision(args.device)
    cfg = _configuration(str(CONFIG))
    split = _configured_split(cfg)
    display = json_file(BASE)
    pair = matched_pair(PAIR, cfg, display)
    refs = references(args.references, pair, display)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    run_meta = {"mode": args.mode, "device": args.device, "git_commit": git_commit(), "configuration_sha256": cfg["_config_sha256"],
                "teacher_sha256": pair["teacher_sha256"], "data_sha256": pair["data_sha256"], "seed": pair["seed"],
                "configuration": str(CONFIG), "formal_dfme": pair["dfme"], "edit_bands": cfg["random_tail_edit"]["bands"],
                "initialization_sha256": initial_state(cfg, split, pair), "prior_prefixes": args.prior_prefixes,
                "reference_checkpoints": {name: {tag: cell["snapshots"][tag]["sha256"] for tag in TAGS}
                                          for name, (_, cell) in refs.items()}}
    if args.mode != "smoke" and run_meta["initialization_sha256"] != pair["cells"]["random_split"]["initial_state_sha256"]:
        raise ValueError("initial state differs from E00; use AVX2 and MKL COMPATIBLE")
    meta_file = root / "run_config.json"
    if meta_file.exists() and json_file(meta_file) != run_meta:
        raise ValueError("existing run directory has different inputs or mode")
    write_json(meta_file, run_meta)
    teacher, teacher_path, _ = _load_teacher(cfg, split, "none", Path(cfg["run_root"]), args.device)
    if _identity(teacher_path) != pair["teacher_sha256"]:
        raise ValueError("teacher SHA-256 mismatch")
    frequency = Counter(i for seq in split.train.values() for i in seq)
    groups = popularity_groups(frequency, split.n_items)
    smoke = args.mode == "smoke"
    try:
        prior, audit = preflight(root, cfg, teacher, split, refs, args.device, groups, frequency, args.prior_prefixes, smoke)
    except (OSError, RuntimeError, ValueError) as exc:
        prior, audit = None, {arm: {"blocked": str(exc)} for arm in A_POLICIES}
        fallback = {arm: V3Editor(arm, cfg, groups, frequency, None) for arm in POLICIES if arm not in A_POLICIES}
        users = sorted(split.users)[:32]
        histories, targets = rows_for_users(split, users, "valid")
        clean, _ = rank_model(teacher, histories, args.device)
        for arm, editor in fallback.items():
            try:
                rows, count = rank_model(teacher, histories, args.device, editor)
                audit[arm] = {"edit_histogram": checked_display(split, histories, clean, rows, count, cfg),
                              "audit": dict(editor.tail_audit)}
            except (RuntimeError, ValueError) as sub_exc:
                audit[arm] = {"blocked": str(sub_exc)}
        write_json(root / "preflight.json", {"arms": audit})
    print("V3 preflight", {name: val.get("blocked", "ready") for name, val in audit.items()}, flush=True)
    if args.mode == "preflight":
        return

    device = args.device
    users = sorted(split.users, key=lambda u: len(split.train[u]))
    users = users[:16] if smoke else users
    folds = {}
    for fold in ("test", "valid"):
        histories, targets = rows_for_users(split, users, fold)
        clean, _ = rank_model(teacher, histories, device)
        folds[fold] = histories, targets, clean
    rows, teacher_scores, state, cells = {}, {}, {}, {}
    tags = ("2", "1", "best") if smoke else TAGS
    if not smoke:
        for name, (base, cell) in refs.items():
            try:
                rows[name] = checkpoint_scores(base, cell, cfg, split, device, folds, tags)
            except (OSError, ValueError, RuntimeError) as exc:
                state[name] = f"参考评分失败 {exc}"

    for arm in ARMS:
        if arm in audit and "blocked" in audit[arm]:
            state[arm] = f"预检跳过 {audit[arm]['blocked']}"
            continue
        editor = None if arm == M10 else V3Editor(arm, cfg, groups, frequency, prior)
        arm_dir = root / arm
        try:
            if (arm_dir / "scores.json").exists():
                saved = json_file(arm_dir / "scores.json")
                if saved["users"] != users:
                    raise ValueError("existing scores use a different user order")
                rows[arm] = {k: {f: torch.tensor(v, dtype=torch.float64) for f, v in data.items()}
                             for k, data in saved["user_metrics"].items()}
                teacher_scores[arm] = saved["teacher_test"]
                cells[arm] = json_file(arm_dir / "training_complete.json")
                print(f"Reused {arm} scores", flush=True)
                continue
            if (arm_dir / "training_complete.json").exists():
                cell = json_file(arm_dir / "training_complete.json")
            else:
                if arm_dir.exists():
                    arm_dir.rename(root / f"{arm}.partial-{time.time_ns()}")
                cell = train(root, arm, cfg, split, teacher, pair, refs, groups, editor, device, smoke)
                write_json(arm_dir / "training_complete.json", cell)
            cells[arm] = cell
            status(arm_dir, "COMPLETED", "COMPLETED", "RUNNING", experiment=arm)
            t0 = time.monotonic()
            histories, targets, clean = folds["test"]
            rankings, fallback_count = rank_model(teacher, histories, device, editor)
            if editor is not None:
                checked_display(split, histories, clean, rankings, fallback_count, cfg)
            teacher_scores[arm] = averages(user_scores(rankings, clean, targets))
            rows[arm] = checkpoint_scores(root, cell, cfg, split, device, folds, tags)
            write_json(arm_dir / "scores.json", {"users": users, "columns": SCORE_KEYS, "teacher_test": teacher_scores[arm],
                       "scoring_seconds": time.monotonic()-t0, "user_metrics": {
                           k: {f: v.tolist() for f, v in data.items()} for k, data in rows[arm].items()}})
            status(arm_dir, "EVALUATED", "COMPLETED", "EVALUATED", experiment=arm)
        except Exception as exc:
            state[arm] = f"失败 {exc}"
            rows.pop(arm, None)
            if arm_dir.exists():
                status(arm_dir, "BLOCKED", "COMPLETED" if (arm_dir / "training_complete.json").exists() else "BLOCKED",
                       "BLOCKED", experiment=arm, error=str(exc))
            print(f"{arm}: {state[arm]}", flush=True)
        comparisons = compare(rows)
        write_summary(root / "SUMMARY.md", rows, teacher_scores, state, comparisons, args.mode, cells)

    comparisons = compare(rows)
    write_summary(root / "SUMMARY.md", rows, teacher_scores, state, comparisons, args.mode, cells)
    write_json(root / "scores.json", {"mode": args.mode, "states": {arm: state.get(arm, "EVALUATED") for arm in ARMS},
               "means": {arm: {tag: {fold: averages(v) for fold, v in by_fold.items()}
                               for tag, by_fold in data.items()} for arm, data in rows.items()},
               "teacher": teacher_scores, **comparisons})
    if args.mode == "formal":
        Path("docs/ATRS_V3_ACCEPTANCE.md").write_bytes((root / "SUMMARY.md").read_bytes())
    print(f"V3 results: {root / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
