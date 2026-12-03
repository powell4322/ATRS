"""Replay frozen ML-1M teacher displays on real validation histories (E01/E02)."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import tempfile
from collections import Counter
from pathlib import Path

import torch

from atrs.api import RandomTailEdit, RankingOracle
from atrs.data import load_split
from atrs.model import SASRec

DATA_SHA = "b725f3acb3986fe3130bffd1e77a74d182a1f51799567a236dbd60270f95b0a2"
TEACHER_SHA = "4d61eaee20323dd29881eaf8d7e4660c62be2aa4a58e9b74d28c23b73ac07ece"
MANIFEST_SHA = "453861f504ee9961d2d1a982fb4672987c210f522f8de7e660266e6369837816"
GROUPS = ("top_1", "1_to_5", "5_to_20", "20_to_50", "bottom_50")
BUCKETS = ((1, 10), (11, 20), (21, 40), (41, 60), (61, 100))
BANDS = {
    "random_split": [(20, 30, 5), (50, 60, 5)],
    "near_head": [(11, 20, 10)],
    "dispersed": [(pos, pos, 1) for pos in range(13, 60, 5)],
}
CUTOFFS = (10, 20, 50, 100)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def popularity_groups(counts, n_items):
    order = sorted(range(1, n_items + 1), key=lambda item: (-counts[item], item))
    starts = [0] + [(n_items * p + 99) // 100 for p in (1, 5, 20, 50, 100)]
    return {item: group for group, lo, hi in zip(GROUPS, starts, starts[1:]) for item in order[lo:hi]}


def distribution(counts, groups):
    ordered = sorted(counts[item] for item in groups)
    n, total = len(ordered), sum(ordered)
    by_group = Counter()
    for item, count in counts.items():
        by_group[groups[item]] += count
    return {
        "events": total,
        "covered_items": sum(x > 0 for x in ordered),
        "catalog_size": n,
        "group_events": {g: by_group[g] for g in GROUPS},
        "group_shares": {g: by_group[g] / total if total else None for g in GROUPS},
        "entropy_bits": -sum((x / total) * math.log2(x / total) for x in ordered if x) if total else None,
        "gini": sum((2 * i - n - 1) * x for i, x in enumerate(ordered, 1)) / (n * total) if total else None,
    }


class FrozenPool:
    """Collect eligible IDs and internal scores from the existing display entry point."""

    k = 100
    pool_end = 200

    def edit_scored_batch(self, contexts, rankings, scores):
        self.batch = list(zip(contexts, rankings, scores.tolist()))
        return [row[: self.k] for row in rankings]


def edit_stats(clean, row, scores):
    positions = [i for i, (a, b) in enumerate(zip(clean, row)) if a != b]
    edges = {edge for i in positions for edge in (i - 1, i) if 0 <= edge < len(row) - 1}
    span = max(scores.values()) - min(scores.values())
    loss = sum((scores[clean[i]] - scores[row[i]]) / math.log2(i + 2) for i in positions)
    return {
        "changed_positions": len(positions),
        "touched_edges": len(edges),
        "mean_changed_rank": statistics.mean(i + 1 for i in positions) if positions else 0,
        "tail_cost": loss / (len(positions) * span) if positions and span else 0,
    }


def metrics(rank):
    return {
        name: value
        for k in CUTOFFS
        for name, value in (
            (f"recall@{k}", int(0 < rank <= k)),
            (f"ndcg@{k}", 1 / math.log2(1 + rank) if 0 < rank <= k else 0.0),
        )
    }


class Readout:
    def __init__(self):
        self.ranks = []
        self.structure = Counter()
        self.exposures = [Counter() for _ in BUCKETS]
        self.groups = {g: [] for g in GROUPS}

    def add(self, row, target, group, structure):
        rank = row.index(target) + 1 if target in row else 0
        self.ranks.append(rank)
        self.groups[group].append(rank)
        self.structure.update(structure)
        for counts, (lo, hi) in zip(self.exposures, BUCKETS):
            counts.update(row[lo - 1 : hi])

    def report(self, groups):
        def average(ranks):
            sums = Counter()
            for rank in ranks:
                sums.update(metrics(rank))
            return {"users": len(ranks), **{k: sums[k] / len(ranks) if ranks else None for k in metrics(0)}}

        return {
            "metrics": average(self.ranks),
            "target_groups": {g: average(r) for g, r in self.groups.items()},
            "mean_structure": {k: v / len(self.ranks) for k, v in self.structure.items()},
            "rank_exposure": {
                f"{lo}-{hi}": distribution(c, groups) for (lo, hi), c in zip(BUCKETS, self.exposures)
            },
        }


def paired(ranks, base):
    pairs = [(metrics(a), metrics(b)) for a, b in zip(ranks, base, strict=True)]
    results = {}
    for key in metrics(0):
        delta = [a[key] - b[key] for a, b in pairs]
        mean = statistics.mean(delta)
        radius = 1.96 * statistics.stdev(delta) / math.sqrt(len(delta)) if len(delta) > 1 else None
        results[key] = {
            "mean": mean,
            "user_ci95_normal": [mean - radius, mean + radius] if radius is not None else None,
            "wins": sum(x > 0 for x in delta),
            "ties": delta.count(0),
            "losses": sum(x < 0 for x in delta),
        }
    return results


def clean_snapshot(path, teacher, split, users, args):
    """Score an existing, matched Clean epoch-100 snapshot without updating it."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta = saved["metadata"]
    expected = {
        "study_arm": "clean",
        "study_mode": "formal",
        "seed": 42,
        "data_sha256": DATA_SHA,
        "teacher_sha256": TEACHER_SHA,
        "effective_prefixes": 199000,
        "rows": 199000,
        "logical_queries": 200000,
        "updates_per_epoch": 1555,
        "training_steps": 155500,
        "initial_state_sha256": "c8471cb7380f5269049a91578c94e2f1aaeed9b0afc1b1128742bdeaa4a57415",
    }
    if (
        saved["epoch"] != 100
        or meta.get("display_protocol", meta.get("protocol")) != "display_utility_v1"
        or any(meta.get(key) != value for key, value in expected.items())
    ):
        raise ValueError("Clean snapshot provenance does not match the formal epoch-100 pair")
    student = SASRec(**saved["model_config"])
    student.load_state_dict(saved["model"])
    options = {
        "k": 10,
        "batch_size": args.batch_size,
        "cache": False,
        "exclude_history": True,
        "device": args.device,
    }
    reference = RankingOracle(teacher, **options)
    frozen = RankingOracle(student, **options)
    total = Counter()
    for start in range(0, len(users), args.batch_size):
        batch = users[start : start + args.batch_size]
        histories = [split.train[u] + ([split.valid[u]] if args.fold == "test" else []) for u in batch]
        for u, head, clean in zip(
            batch, frozen.predict_topk(histories), reference.predict_topk(histories), strict=True
        ):
            target = split.valid[u] if args.fold == "valid" else split.test[u]
            total["recall@10"] += target in head
            total["ndcg@10"] += 1 / math.log2(head.index(target) + 2) if target in head else 0.0
            total["agr_clean@10"] += len(set(head).intersection(clean)) / len(clean)
    return {
        "users": len(users),
        "epoch": 100,
        "sha256": sha256(path),
        **{key: value / len(users) for key, value in total.items()},
    }


def replay(model, split, groups, users, args):
    collector = FrozenPool()
    oracle = RankingOracle(
        model,
        editor=collector,
        device=args.device,
        cache=False,
        batch_size=args.batch_size,
        exclude_history=True,
    )
    editors = {
        name: RandomTailEdit(k=100, pool_end=200, seed=42, bands=bands) for name, bands in BANDS.items()
    }
    readings = {name: Readout() for name in ("clean", *editors)}
    for start in range(0, len(users), args.batch_size):
        batch = users[start : start + args.batch_size]
        histories = [split.train[u] + ([split.valid[u]] if args.fold == "test" else []) for u in batch]
        clean_rows = oracle.predict_topk(histories)
        if oracle.edit_fallbacks:
            raise ValueError("not enough eligible items for the frozen 200-item pool")
        for u, hist, clean, (context, pool, values) in zip(
            batch, histories, clean_rows, collector.batch, strict=True
        ):
            if len(set(pool)) != 200 or set(hist).intersection(pool) or clean != pool[:100]:
                raise ValueError(f"invalid eligible ranking for user {u}")
            scores = dict(zip(pool, values))
            target = split.valid[u] if args.fold == "valid" else split.test[u]
            donors = None
            for name, reading in readings.items():
                row = clean if name == "clean" else editors[name](context, pool)
                added = set(row).difference(clean)
                stats = edit_stats(clean, row, scores)
                if name != "clean":
                    if (
                        row[:10] != clean[:10]
                        or len(set(row)) != 100
                        or stats["changed_positions"] != 10
                        or len(added) != 10
                        or not added.issubset(pool[100:])
                        or (donors is not None and added != donors)
                    ):
                        raise ValueError(f"unmatched edit budget or donors for {u}/{name}")
                    donors = added
                reading.add(row, target, groups[target], stats)
    return {
        "arms": {k: v.report(groups) for k, v in readings.items()},
        "differences": {
            f"{name}_minus_{ref}": paired(readings[name].ranks, readings[ref].ranks)
            for ref in ("clean", "random_split")
            for name in editors
            if name != ref
        },
        "verified_users": len(users),
        "edit_fallbacks": oracle.edit_fallbacks,
    }


def archived(root, groups):
    manifest_path = root / "pair_manifest.json"
    if sha256(manifest_path) != MANIFEST_SHA:
        raise ValueError("archive manifest differs from frozen pair")
    cells = json.loads(manifest_path.read_bytes())["cells"]
    result = {}
    for arm in ("random_split", "constrained_a_plus_b"):
        cell = cells[arm]
        counts, initial, transitions = Counter(), Counter(), Counter()
        buckets = [Counter() for _ in BUCKETS]
        for filename, expected in (("terminal", cell["terminal_rows"]), ("queries", cell["rows"])):
            path = root / arm / f"{filename}.jsonl.gz"
            if sha256(path) != cell[f"{filename}_sha256"]:
                raise ValueError(f"archive hash mismatch: {path}")
            rows = 0
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    ranking = record["ranking"]
                    if len(ranking) != 100:
                        raise ValueError(f"unexpected ranking length in {path}")
                    for counter, (lo, hi) in zip(buckets, BUCKETS):
                        counter.update(ranking[lo - 1 : hi])
                    if filename == "terminal":
                        seq = record["prefix"]
                        initial[seq[0]] += 1
                        counts.update(seq[1:])
                        transitions.update((groups[a], groups[b]) for a, b in itertools.pairwise(seq))
                    rows += 1
            if rows != expected:
                raise ValueError(f"unexpected row count in {path}")
        result[arm] = {
            "initial_items": distribution(initial, groups),
            "selected_items": distribution(counts, groups),
            "group_transitions": {a: {b: transitions[a, b] for b in GROUPS} for a in GROUPS},
            "returned_ranking_rows": cell["logical_queries"],
            "rank_exposure": {f"{lo}-{hi}": distribution(c, groups) for (lo, hi), c in zip(BUCKETS, buckets)},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ml-1m.txt"))
    parser.add_argument(
        "--teacher",
        type=Path,
        default=Path("runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt"),
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        help="optional unpacked directory containing the original pair_manifest.json",
    )
    parser.add_argument(
        "--clean-snapshot",
        type=Path,
        help="optional existing formal Clean epoch-100 checkpoint for read-only E00 scoring",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fold", choices=("valid", "test"), default="valid")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit-users", type=int, help="deterministic smoke sample")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.limit_users or 1) < 1 or args.limit_users == 0:
        parser.error("sizes must be positive")
    if args.output.exists():
        parser.error("output already exists; choose a new filename")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    split = load_split(args.data)
    if split.source_sha256 != DATA_SHA or sha256(args.teacher) != TEACHER_SHA:
        raise ValueError("data or teacher differs from the frozen pair")
    payload = torch.load(args.teacher, map_location="cpu", weights_only=True)
    model = SASRec(**payload["model_config"])
    model.load_state_dict(payload["model"])
    train = Counter(item for seq in split.train.values() for item in seq)
    groups = popularity_groups(train, split.n_items)
    users = split.users
    if args.limit_users:
        users = sorted(random.Random(42).sample(users, min(len(users), args.limit_users)))
    users.sort(key=lambda u: len(split.train[u]))
    print(f"Teacher replay: {len(users)} {args.fold} users on {args.device}", flush=True)
    report = {
        "protocol": "display_utility_v1",
        "study": "v2_e01_e02_teacher",
        "fold": args.fold,
        "smoke": args.limit_users is not None,
        "device": args.device,
        "torch": str(torch.__version__),
        "batch_size": args.batch_size,
        "seed": 42,
        "bands": BANDS,
        "data_sha256": DATA_SHA,
        "teacher_sha256": TEACHER_SHA,
        "group_sizes": dict(Counter(groups.values())),
        "training_events": distribution(train, groups),
        **replay(model, split, groups, users, args),
        "archived_pair": archived(args.archive_dir, groups) if args.archive_dir else None,
        "clean_surrogate_e100": clean_snapshot(args.clean_snapshot, model, split, users, args)
        if args.clean_snapshot
        else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False, mode="w", encoding="utf-8") as tmp:
        name = Path(tmp.name)
    try:
        name.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.link(name, args.output)
    finally:
        name.unlink(missing_ok=True)
    for arm, values in report["arms"].items():
        print(
            arm,
            "NDCG@50",
            round(values["metrics"]["ndcg@50"], 6),
            "edges",
            values["mean_structure"]["touched_edges"],
        )
    print(args.output)


if __name__ == "__main__":
    main()
