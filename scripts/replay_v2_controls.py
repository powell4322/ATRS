"""Evaluate V2 position, budget, popularity and order controls on frozen validation lists."""

import argparse
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from audit_v2_display import (
    BANDS,
    DATA_SHA,
    TEACHER_SHA,
    RandomTailEdit,
    Readout,
    edit_stats,
    load_split,
    metrics,
    paired,
    popularity_groups,
)
from v2_validation_pool import validation_pools
from atrs.api import TailOrderEdit


SPLIT_EDIT = RandomTailEdit(k=100, pool_end=200, seed=42, bands=BANDS["random_split"])
ORDER_EDIT = TailOrderEdit(SPLIT_EDIT)


def replace(clean, positions, donors):
    row = clean.copy()
    for p, item in zip(positions, donors, strict=True):
        row[p] = item
    return row


def midranks(values):
    ordered = sorted(values)
    return [1 + ordered.index(x) + (ordered.count(x) - 1) / 2 for x in values]


def split_candidates(context, pool, split_edit=SPLIT_EDIT):
    clean = pool[:split_edit.k]
    split = split_edit(context, pool)
    pos = sorted(split_edit.positions(context))
    donors = [split[i] for i in pos]
    rng = random.Random(f"v2_controls:{split_edit.seed}:{context}")
    more = rng.sample([i for i in range(19, 60) if i not in pos], 20)
    extras = rng.sample([x for x in pool[split_edit.k:] if x not in donors], 20)
    candidates = [split] + [replace(clean, pos, rng.sample(pool[split_edit.k:], len(pos))) for _ in range(7)]
    return pos, donors, more, extras, candidates


def candidate_costs(clean, candidates, positions, scores):
    span = max(scores.values()) - min(scores.values())
    if not span:
        return [0.] * len(candidates)
    return [sum((scores[clean[i]] - scores[row[i]]) / math.log2(i + 2) for i in positions)
            / (len(positions) * span) for row in candidates]


class CostOnlyEdit:
    """Choose the lowest teacher tail cost among the eight E05 candidates."""

    tail_cost_constraint = True

    def __init__(self, split_edit):
        self.split_edit = split_edit
        self.k = split_edit.k
        self.pool_end = split_edit.pool_end
        self.tail_audit = Counter()

    def edit_scored_batch(self, contexts, pools, values):
        output = []
        for context, pool, scores in zip(contexts, pools, values.tolist(), strict=True):
            positions, _, _, _, candidates = split_candidates(context, pool, self.split_edit)
            costs = candidate_costs(pool[:self.k], candidates, positions, dict(zip(pool, scores, strict=True)))
            selected = min(range(len(costs)), key=costs.__getitem__)
            self.tail_audit["requests"] += 1
            self.tail_audit["strictly_lower_than_candidate_zero"] += costs[selected] < costs[0]
            self.tail_audit["selected_cost_violations"] += costs[selected] > costs[0]
            output.append(candidates[selected])
        return output


def candidate_controls(pool, values, context, frequency, groups, group_totals, recent):
    context = tuple(context)
    clean = pool[:100]
    scores = dict(zip(pool, values, strict=True))
    pos, donors, more, extras, candidates = split_candidates(context, pool)
    split = candidates[0]
    all_pos, all_items = pos + more, donors + extras
    arms = {
        "clean": clean,
        "random_split": split,
        "middle_contiguous": RandomTailEdit(k=100, pool_end=200, seed=42, bands=[(31, 40, 10)])(
            context, pool
        ),
    }
    arms["dispersed"] = RandomTailEdit(k=100, pool_end=200, seed=42, bands=BANDS["dispersed"])(context, pool)
    for n in (20, 30):
        arms[f"budget_{n}"] = replace(clean, all_pos[:n], all_items[:n])

    costs = candidate_costs(clean, candidates, pos, scores)
    hot = [sum(math.log1p(frequency[row[p]]) for p in pos) for row in candidates]
    feasible = [i for i, cost in enumerate(costs) if cost <= costs[0]]
    arms.update(
        {
            "cost_only": candidates[min(range(8), key=costs.__getitem__)],
            "hot_only": candidates[max(range(8), key=hot.__getitem__)],
            "hot_feasible": candidates[max(feasible, key=hot.__getitem__)],
            "cold_feasible": candidates[min(feasible, key=hot.__getitem__)],
        }
    )
    # Calibration-free ablation. Item probabilities use only previous real events.
    total = sum(group_totals.values())

    def probability(item, contextual):
        g = groups[item]
        if not contextual:
            return frequency[item] / total
        share = (recent[g] + 20 * group_totals[g] / total) / (recent.total() + 20)
        return share * frequency[item] / group_totals[g]

    predictions = {}
    for contextual in (False, True):
        name = "recent_group" if contextual else "population"
        predictions[name] = [
            sum(
                (probability(row[p], contextual) - probability(clean[p], contextual)) / math.log2(p + 2)
                for p in pos
                if p < 50
            )
            for row in candidates
        ]
    arms["reorder_only"] = ORDER_EDIT(context, clean)
    arms["members_and_reorder"] = replace(clean, pos, donors[1:] + donors[:1])
    return arms, candidates, predictions, len(feasible), scores


def heldout_gain(row, target):
    return metrics(row.index(target) + 1 if target in row else 0)["ndcg@50"]


def evaluate(rows, split, device):
    counts = Counter(i for seq in split.train.values() for i in seq)
    groups = popularity_groups(counts, split.n_items)
    group_totals = Counter()
    for item, count in counts.items():
        group_totals[groups[item]] += count
    readings, errors, correlations = {}, {}, {}
    feasible_counts = Counter()
    for u, ctx, pool, values in rows:
        clean = pool[:100]
        target = split.valid[u]
        recent = Counter(groups[i] for i in split.train[u][-20:])
        arms, candidates, predictions, nfeas, scores = candidate_controls(
            pool, values, ctx, counts, groups, group_totals, recent
        )
        feasible_counts[nfeas] += 1
        for name, row in arms.items():
            if row[:10] != clean[:10] or len(set(row)) != 100 or not set(row).issubset(pool):
                raise ValueError(f"invalid display for {u}/{name}")
            if name not in readings:
                readings[name] = Readout()
            info = edit_stats(clean, row, scores)
            info["changed_members"] = len(set(row) - set(clean))
            info["log_frequency_change_per_display"] = sum(
                math.log1p(counts[new]) - math.log1p(counts[old])
                for new, old in zip(row, clean)
                if new != old
            )
            readings[name].add(row, target, groups[target], info)

        base = heldout_gain(clean, target)
        truth = [heldout_gain(row, target) - base for row in candidates]
        for name, estimates in predictions.items():
            errors.setdefault(name, []).append(
                statistics.mean((a - b) ** 2 for a, b in zip(truth, estimates))
            )
            rho = correlations.setdefault(name, [])
            if len(set(truth)) > 1 and len(set(estimates)) > 1:
                rho.append(statistics.correlation(midranks(truth), midranks(estimates)))
    contrasts = [
        ("middle_contiguous", "dispersed"),
        ("middle_contiguous", "random_split"),
        ("budget_20", "random_split"),
        ("budget_30", "budget_20"),
        ("hot_feasible", "random_split"),
        ("cold_feasible", "random_split"),
        ("hot_feasible", "cold_feasible"),
        ("cost_only", "random_split"),
        ("hot_only", "random_split"),
        ("hot_feasible", "cost_only"),
        ("hot_feasible", "hot_only"),
        ("reorder_only", "clean"),
        ("random_split", "clean"),
        ("members_and_reorder", "random_split"),
    ]
    if len(rows) != len(split.users) or len({r[0] for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicate validation rows")
    return {
        "protocol": "display_utility_v1",
        "fold": "valid",
        "seed": 42,
        "users": len(rows),
        "teacher_sha256": TEACHER_SHA,
        "data_sha256": DATA_SHA,
        "device": device,
        "arms": {k: v.report(groups) for k, v in readings.items()},
        "paired": {f"{a}_minus_{b}": paired(readings[a].ranks, readings[b].ranks) for a, b in contrasts},
        "feasible_histogram": dict(feasible_counts),
        "holdout_target_delta_ndcg50": {
            name: {
                "users": len(e),
                "rmse": math.sqrt(statistics.mean(e)),
                "informative_users": len(correlations[name]),
                "mean_within_user_spearman": statistics.mean(correlations[name])
                if correlations[name]
                else None,
            }
            for name, e in errors.items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("output already exists")
    split = load_split("data/ml-1m.txt")
    report = evaluate(validation_pools(split, args.device), split, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(args.output)


if __name__ == "__main__":
    main()
