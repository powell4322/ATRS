"""Run the four teacher-side display conditions on the archived ML-1M split."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

from atrs.a_defense import prepare_editor
from atrs.api import RandomTailEdit, RankingOracle
from atrs.cli import _configuration, _configured_split, _load_teacher
from atrs.evaluation import evaluate
from atrs.training import git_commit, set_seed
from export_results import publish_display_comparison, sha256


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "result"
SEED_RUN = "ml1m_sasrec_seed42"


def paired_tail_effects(gains):
    """User-paired changes in the held-out item's NDCG@50, conditional on this seed."""
    left = gains["constrained_a_plus_b"]
    results = {}
    for name in ("a_plus_b", "random_split", "clean"):
        right = gains[name]
        if left.keys() != right.keys() or len(left) < 2:
            raise ValueError("unmatched users in paired tail analysis")
        delta = [left[u] - right[u] for u in left]
        mean = statistics.mean(delta)
        radius = 1.96 * statistics.stdev(delta) / math.sqrt(len(delta))
        results["constrained_minus_" + name] = {
            "users": len(delta), "mean_delta_ndcg50": mean, "user_ci95_normal": [mean-radius, mean+radius],
            "wins": sum(x > 0 for x in delta), "ties": delta.count(0.), "losses": sum(x < 0 for x in delta)}
    return results


def load_matched_calibration(config, teacher_hash, n_items):
    source = PROFILES / "b_dfme_100" / SEED_RUN / "b_dfme.json"
    manifest = json.loads(source.with_name("manifest.json").read_bytes())
    if sha256(source) != manifest["cells"][0]["sha256"]:
        raise ValueError("archived B calibration failed its manifest checksum")
    result = json.loads(source.read_bytes())
    table = result["learning_progress"]["query_value"]
    if (result["teacher_sha256"] != teacher_hash or result["data_sha256"] != config["expected_data_sha256"]
            or result["seed"] != config["seed"] or result["random_tail_edit"] != config["random_tail_edit"]
            or result["learning_progress"]["settings"] != config["learning_progress"]
            or table["settings"] != config["query_value"] or len(table["item_values"]) != n_items + 1):
        raise ValueError("archived B calibration differs from the comparison inputs")
    return source, table


def display_editors(teacher, split, config, device, table):
    joint, setup = prepare_editor(teacher, split, config, device)
    joint.mode = "a+b"
    joint.query_values = torch.tensor(table["item_values"], dtype=torch.float64, device=device)
    joint.joint_weight = config["query_value"]["joint_a_weight"]
    constrained = copy.copy(joint)
    constrained.selected = Counter()
    constrained.tail_audit = Counter()
    constrained.tail_cost_constraint = True
    random_edit = RandomTailEdit(k=config["api"]["topk"], **config["random_tail_edit"])
    return {"clean": None, "random_split": random_edit, "a_plus_b": joint,
            "constrained_a_plus_b": constrained}, setup


def display_oracle(teacher, config, editor, *, device, batch_size, cache=False):
    return RankingOracle.for_display(teacher, k=config["api"]["topk"], batch_size=batch_size,
                                     cache=cache, device=device, editor=editor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-user-effects", action="store_true", help="report paired tail utility and changed lists")
    args = parser.parse_args()
    if args.paired_user_effects and (args.output / "result.json").exists():
        parser.error("choose a new output directory for the paired study")
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads and batch size must be positive")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)

    config_path = PROFILES / "a_plus_b_dfme_100" / SEED_RUN / "config.json"
    config = _configuration(str(config_path))
    split = _configured_split(config)
    set_seed(config["seed"])
    teacher, teacher_path, _ = _load_teacher(config, split, "none", Path(config["run_root"]), args.device)
    teacher_hash = sha256(teacher_path)
    source, table = load_matched_calibration(config, teacher_hash, split.n_items)
    audit_path = PROFILES / "utility_feedback_audit" / SEED_RUN / "diagnostics.json"
    previous = json.loads(audit_path.read_bytes())
    expected = previous["validation_replay"]["random_anchor"]
    if (previous["inputs"]["data_sha256"], previous["inputs"]["clean_teacher_sha256"]) != (split.source_sha256, teacher_hash):
        raise ValueError("validation replay inputs changed")

    print("Preparing A's frozen proxy and the archived B value table", flush=True)
    start = time.perf_counter()
    editors, setup = display_editors(teacher, split, config, args.device, table)
    constrained = editors["constrained_a_plus_b"]
    k = config["api"]["topk"]

    def oracle(editor):
        return display_oracle(teacher, config, editor, device=args.device, batch_size=args.batch_size)

    validation_users = random.Random(config["seed"]).sample(split.users, previous["validation_replay"]["users"])
    validation = oracle(constrained)
    validation.predict_topk([split.train[user] for user in validation_users])
    replay = dict(constrained.tail_audit)
    replay["mean_admitted"] = replay["admitted"] / len(validation_users)
    replay["expected_mean_admitted"] = expected["admitted_mean"]
    replay["expected_strict_improvements"] = expected["strictly_lower_cost_and_higher_B_than_anchor"]
    if (replay["mean_admitted"] != replay["expected_mean_admitted"] or replay["selected_cost_violations"]
            or replay["strictly_lower_cost_and_higher_B"] != replay["expected_strict_improvements"]):
        raise ValueError(f"validation replay disagrees with the archived protocol: {replay}")
    print(f"Validation replay verified: {replay['mean_admitted']:.4f} admitted, "
          f"{replay['strictly_lower_cost_and_higher_B']} strict improvements", flush=True)
    constrained.tail_audit.clear()
    constrained.selected.clear()
    constrained.seconds = 0.0

    clean = {}
    methods = {}
    gains = {}
    joint_rankings = {}
    changed_by_constraint = 0
    for name, editor in editors.items():
        print(f"Evaluating {name} on {len(split.users):,} test users", flush=True)
        audit = Counter()
        histogram = Counter()
        if args.paired_user_effects:
            gains[name] = {}
        started = time.perf_counter()

        def observe(users, rankings):
            nonlocal changed_by_constraint
            for user, ranking in zip(users, rankings):
                if args.paired_user_effects:
                    top = ranking[:50]
                    target = split.test[user]
                    gains[name][user] = 1 / math.log2(top.index(target) + 2) if target in top else 0.
                    if name == "a_plus_b":
                        joint_rankings[user] = tuple(ranking)
                    if name == "constrained_a_plus_b":
                        changed_by_constraint += tuple(ranking) != joint_rankings[user]
                if len(ranking) != k:
                    raise ValueError(f"user {user} received {len(ranking)} items under {name}")
                if name == "clean":
                    clean[user] = ranking
                baseline = clean[user]
                if baseline[:10] != ranking[:10]:
                    raise ValueError(f"user {user} lost the ordered Clean Top-10 under {name}")
                for lo, hi, expected_count in config["random_tail_edit"]["bands"]:
                    changed = sum(a != b for a, b in zip(baseline[lo - 1:hi], ranking[lo - 1:hi]))
                    if changed != (expected_count if editor else 0):
                        raise ValueError(f"user {user} violated the split band budget under {name}")
                histogram[str(sum(a != b for a, b in zip(baseline, ranking)))] += 1
                audit.update(("legality_checked", "ordered_top10_matches_clean"))

        ranking_api = oracle(editor)
        metrics = evaluate(None, split, mode="full", ndcg_cutoffs=(10, 50), display=True,
                           ranking_api=ranking_api, on_rankings=observe, device=args.device, batch_size=args.batch_size)
        methods[name] = {"metrics": metrics, "audit": {**dict(audit), "edit_histogram": dict(histogram)},
                         "queries": ranking_api.counters(), "seconds": time.perf_counter() - started}
        print(f"{name}: R@10={metrics['recall@10']:.6f}, NDCG@10={metrics['ndcg@10']:.6f}, "
              f"NDCG@50={metrics['ndcg@50']:.6f}, {methods[name]['seconds']:.1f}s", flush=True)
    if constrained.tail_audit["selected_cost_violations"]:
        raise ValueError("constrained policy selected a candidate above the random cost")
    report = {"protocol": "display_utility_v1", "dataset": config["dataset"], "backbone": config["backbone"],
              "seed": config["seed"], "test_users": len(split.users), "device": args.device, "git_commit": git_commit(),
              "data_sha256": split.source_sha256, "teacher_sha256": teacher_hash,
              "source_config_sha256": sha256(config_path), "b_result_sha256": sha256(source),
              "replay_sha256": sha256(audit_path), "edit": config["random_tail_edit"],
              "selector": {"candidates": config["learning_progress"]["candidates"],
                           "joint_a_weight": editors["a_plus_b"].joint_weight, "constraint_reference": "candidate 0"},
              "defender_setup": setup, "validation": replay, "constrained_test": dict(constrained.tail_audit),
              "methods": methods, "seconds": time.perf_counter() - start}
    if args.paired_user_effects:
        effects = paired_tail_effects(gains)
        for name, per_user in gains.items():
            if abs(statistics.mean(per_user.values()) - methods[name]["metrics"]["ndcg@50"]) > 1e-7:
                raise ValueError(f"individual and aggregate utility disagree for {name}")
        report["paired_tail_utility"] = {"changed_lists_vs_unconstrained": changed_by_constraint,
                                         "comparisons": effects}
    publish_display_comparison(args.output, report)
    print(args.output / "result.json", flush=True)


if __name__ == "__main__":
    main()
