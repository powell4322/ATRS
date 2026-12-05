"""Teacher-only supervision and feedback selectors for the ATRS V3 controls."""

from collections import Counter
import random
from time import perf_counter

import torch

from atrs.api import RandomTailEdit, catalog_rank_indices
from atrs.data import left_pad
from replay_v2_controls import candidate_costs, split_candidates


POLICIES = ("v3_c_only", "v3_a_pers_c", "v3_b_stable_c", "v3_ab_c")
A_POLICIES = ("v3_a_pers_c", "v3_ab_c")


def training_prefixes(split, seed, size):
    rng = random.Random(seed + 6201)
    users = rng.sample(sorted(split.users), min(size, len(split.users)))
    return [tuple(split.train[u][:rng.randint(1, len(split.train[u]))]) for u in users]


@torch.no_grad()
def population_ranks(teacher, prefixes, device, batch_size=64):
    start_time = perf_counter()
    teacher.eval()
    counts = torch.zeros(teacher.n_items, dtype=torch.float64, device=device)
    for start in range(0, len(prefixes), batch_size):
        batch = prefixes[start : start + batch_size]
        width = min(teacher.max_len, max(map(len, batch)))
        inputs = torch.tensor([left_pad(x, width) for x in batch], device=device)
        counts += catalog_rank_indices(teacher.next_scores(inputs)[:, 1:]).sum(0)
    base = 1 - counts / (len(prefixes) * (teacher.n_items - 1))
    return [0.0, *base.tolist()], perf_counter() - start_time


def select_candidate(policy, seed, context, costs, a, tv):
    feasible = [i for i, cost in enumerate(costs) if cost <= costs[0]]
    joint = [i for i in feasible if tv[i] <= tv[0]]
    if policy == "v3_c_only":
        index = random.Random(f"v3-choice:{seed}:{context}").choice(feasible)
    elif policy == "v3_a_pers_c":
        index = min(feasible, key=lambda i: (-a[i], i))
    elif policy == "v3_b_stable_c":
        index = min(feasible, key=lambda i: (tv[i], costs[i], i))
    elif policy == "v3_ab_c":
        index = min(joint, key=lambda i: (-a[i], tv[i], costs[i], i))
    else:
        raise ValueError(f"unknown V3 policy {policy}")
    return index, len(feasible), len(joint)


class V3Editor:
    tail_cost_constraint = True

    def __init__(self, policy, cfg, groups, frequencies, prior):
        self.policy = policy
        self.requires_catalog_ranks = policy in A_POLICIES
        self.split = RandomTailEdit(k=cfg["api"]["topk"], **cfg["random_tail_edit"])
        self.k = self.split.k
        self.pool_end = self.split.pool_end
        self.bands = cfg["random_tail_edit"]["bands"]
        if self.requires_catalog_ranks and (prior is None or len(prior) != len(groups) + 1):
            raise ValueError("A-Pers needs the full catalog rank prior")
        self.groups, self.frequencies, self.prior = groups, frequencies, prior
        self.tail_audit = Counter()
        self.selection = []

    def edit_scored_batch(self, contexts, pools, scores):
        return self._edit(contexts, pools, scores.tolist(), [None] * len(pools))

    def edit_ranked_batch(self, contexts, pools, scores, ranks):
        return self._edit(contexts, pools, scores.tolist(), ranks.tolist())

    def _edit(self, contexts, pools, scores, ranks):
        start = perf_counter()
        rows = []
        for context, pool, values, positions_in_catalog in zip(contexts, pools, scores, ranks, strict=True):
            positions, _, _, _, candidates = split_candidates(context, pool, self.split)
            clean = pool[: self.k]
            costs = candidate_costs(clean, candidates, positions, dict(zip(pool, values, strict=True)))
            removed = [clean[i] for i in positions]
            removed_groups = Counter(self.groups[item] for item in removed)
            donors = [[row[i] for i in positions] for row in candidates]
            tv = [sum(abs(n) for n in _group_delta(self.groups, row, removed_groups).values()) for row in donors]
            scores_a = [0.] * len(candidates)
            if positions_in_catalog is not None:
                residual = {item: max(0., 1 - rank / (len(self.groups) - 1) - self.prior[item])
                            for item, rank in zip(pool, positions_in_catalog, strict=True)}
                base = sum(residual[item] for item in removed)
                scores_a = [(base - sum(residual[item] for item in row)) / len(positions) for row in donors]
            index, feasible, joint = select_candidate(self.policy, self.split.seed, context, costs, scores_a, tv)
            row = candidates[index]
            if row[:10] != clean[:10] or any(sum(clean[i] != row[i] for i in range(lo - 1, hi)) != count
                                             for lo, hi, count in self.bands):
                raise ValueError("V3 changed the head or edit budget")
            stats = self.tail_audit
            stats["requests"] += 1
            stats["edited_items"] += len(positions)
            stats["selected_cost_violations"] += costs[index] > costs[0]
            stats["feedback_constraint_violations"] += self.policy == "v3_ab_c" and tv[index] > tv[0]
            stats[f"c_feasible_{feasible}"] += 1
            stats[f"joint_feasible_{joint}"] += 1
            stats[f"selected_candidate_{index}"] += 1
            stats["selected_tail_cost_sum"] += costs[index]
            stats["reference_tail_cost_sum"] += costs[0]
            stats["selected_A_sum"] += scores_a[index]
            stats["A_range_nonzero"] += max(scores_a) - min(scores_a) > 1e-12
            stats["selected_B_TV_sum"] += tv[index] / (2 * self.k)
            stats["reference_B_TV_sum"] += tv[0] / (2 * self.k)
            stats["selected_B_TV_lower"] += tv[index] < tv[0]
            stats["donor_minus_removed_frequency_sum"] += (sum(self.frequencies[i] for i in donors[index])
                                                           - sum(self.frequencies[i] for i in removed))
            rows.append(row)
            if self.selection is not None:
                self.selection.append(index)
        self.tail_audit["selection_seconds"] += perf_counter() - start
        return rows


def _group_delta(groups, donors, removed):
    delta = Counter(groups[item] for item in donors)
    delta.subtract(removed)
    return delta
