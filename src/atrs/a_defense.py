"""Frozen defender proxy and split-band selection for A, B and A+B."""
from __future__ import annotations

import random
import time
from collections import Counter

import torch

from .api import RankingOracle
from .attacks import distill_epoch, generate_dfme
from .data import left_pad
from .learning_progress import rank_editors, reference_batch, reference_loss
from .model import SASRec
from .training import set_seed, source_optimizer


def candidate_objectives(scores, direction, candidates, negatives, margin_rank, margin_neg):
    """Return minus each candidate's directional DFME loss derivative."""
    flat_ranks = candidates.flatten(1)
    ranked = scores.gather(1, flat_ranks).reshape_as(candidates)
    ranked_direction = direction.gather(1, flat_ranks).reshape_as(candidates)
    negative = scores.gather(1, negatives).unsqueeze(1)
    negative_direction = direction.gather(1, negatives).unsqueeze(1)
    intra_active = ranked[..., 1:] - ranked[..., :-1] + margin_rank > 0
    inter_active = negative - ranked + margin_neg > 0
    intra = ((ranked_direction[..., 1:] - ranked_direction[..., :-1]) * intra_active).mean(-1)
    inter = ((negative_direction - ranked_direction) * inter_active).mean(-1)
    # The clean candidate's derivative is a constant across all edited candidates.
    return -(intra + inter)


def joint_objectives(current, future, weight):
    def normalize(values):
        centered = values - values.amin(dim=1, keepdim=True)
        width = centered.amax(dim=1, keepdim=True)
        return centered / torch.where(width > 0, width, 1.)

    return weight * normalize(current) + (1 - weight) * normalize(future)


def tail_relevance_costs(pool_ids, pool_scores, candidate_ids, n_items):
    """Discounted score loss at edited positions relative to the eligible Clean list."""
    scores = pool_scores.to(dtype=torch.float64)
    k = candidate_ids.size(2)
    lookup = scores.new_zeros((scores.size(0), n_items + 1)).scatter_(1, pool_ids, scores)
    candidate_scores = lookup.gather(1, candidate_ids.flatten(1)).reshape_as(candidate_ids)
    changed = candidate_ids.ne(pool_ids[:, None, :k])
    discounts = torch.arange(2, k + 2, dtype=scores.dtype, device=scores.device).log2()
    span = scores[:, 0] - scores[:, -1]
    loss = ((scores[:, None, :k] - candidate_scores) * changed / discounts).sum(dim=2)
    mean = loss / changed.sum(dim=2).clamp_min(1)
    return torch.where(span[:, None] > 0, mean / torch.where(span[:, None] > 0, span[:, None], 1.), 0.)


def choose_admissible(objectives, costs):
    admitted = costs.le(costs[:, :1])
    return objectives.masked_fill(~admitted, -torch.inf).argmax(dim=1), admitted


class LearningProgressEditor:
    def __init__(self, student, reference, *, k: int, edit: dict, candidates: int,
                 margin_rank: float, margin_neg: float):
        self.student = student.eval()
        self.device = next(student.parameters()).device
        self.k = k
        self.pool_end = edit["pool_end"]
        self.seed = edit["seed"]
        self.margin_rank = margin_rank
        self.margin_neg = margin_neg
        if student.n_items < self.pool_end + k:
            raise ValueError("Scheme A needs enough catalog items for its pool and shared negatives")
        self.editors = tuple(rank_editors(k, edit, candidates).values())
        parameters = dict(student.named_parameters())
        tokens, positives, negatives = reference
        loss = reference_loss(student.next_scores(tokens), positives, negatives)
        self.direction = dict(zip(parameters, torch.autograd.grad(loss, tuple(parameters.values()))))
        self.params = {name: value.detach() for name, value in parameters.items()}
        self.reference_loss = float(loss.detach())
        self.selected = Counter()
        self.seconds = 0.0
        self.mode = "a"
        self.query_values = None
        self.joint_weight = None
        self.tail_cost_constraint = False
        self.tail_audit = Counter()

    def _negatives(self, context, candidates):
        rng = random.Random(f"{self.seed}:{context}:a-negatives")
        forbidden = set().union(*candidates)
        negatives = []
        while len(negatives) < self.k:
            item = rng.randrange(1, self.student.n_items + 1)
            if item not in forbidden:
                negatives.append(item)
                forbidden.add(item)
        return negatives

    def current_objectives(self, contexts, lists, candidate_ids):
        # SASRec numbers non-padding positions. Trim padding common to the whole batch.
        width = min(self.student.max_len, max(map(len, contexts)))
        tokens = torch.tensor([left_pad(context, width) for context in contexts], device=self.device)
        primal, tangent = torch.func.jvp(
            lambda params: torch.func.functional_call(self.student, params, (tokens,), {"last_only": True}),
            (self.params,), (self.direction,),
        )
        negatives = [self._negatives(context, candidates) for context, candidates in zip(contexts, lists)]
        return candidate_objectives(primal, tangent, candidate_ids, torch.tensor(negatives, device=self.device),
                                    self.margin_rank, self.margin_neg)

    @torch.no_grad()
    def edit_batch(self, contexts, rankings):
        return self.edit_scored_batch(contexts, rankings, None)

    @torch.no_grad()
    def edit_scored_batch(self, contexts, rankings, pool_scores):
        started = time.perf_counter()
        lists = [[editor(context, ranking) for editor in self.editors]
                 for context, ranking in zip(contexts, rankings)]
        ids = torch.tensor(lists, device=self.device)
        if self.mode == "a":
            objectives = self.current_objectives(contexts, lists, ids)
        else:
            # Under uniform DFME sampling the unedited list's mean is a constant.
            future = -self.query_values[ids].mean(dim=-1)
            if self.mode == "b":
                objectives = future
            else:
                current = self.current_objectives(contexts, lists, ids)
                objectives = joint_objectives(current, future, self.joint_weight)
        # torch.max picks candidate zero, the matched random control, on an exact tie.
        if not torch.isfinite(objectives).all().item():
            raise RuntimeError(f"Scheme {self.mode} produced a non-finite selection score")
        if self.tail_cost_constraint:
            if pool_scores is None or not torch.isfinite(pool_scores).all().item():
                raise ValueError("constrained editing requires finite defender scores for the eligible pool")
            pool_ids = torch.tensor(rankings, device=self.device)
            costs = tail_relevance_costs(pool_ids, pool_scores, ids, self.student.n_items)
            indices, admitted = choose_admissible(objectives, costs)
            # Use double precision for strict improvements in the replay audit.
            values = self.query_values.to(torch.float64)
            delta = (values[pool_ids[:, None, :self.k]] - values[ids]).sum(dim=2) / self.k
            improved = (costs < costs[:, :1]) & (delta > delta[:, :1])
            selected_costs = costs.gather(1, indices[:, None]).squeeze(1)
            self.tail_audit.update({"requests": costs.size(0), "admitted": int(admitted.sum()),
                                    "strictly_lower_cost_and_higher_B": int(improved.any(dim=1).sum()),
                                    "selected_cost_violations": int((selected_costs > costs[:, 0]).sum())})
            chosen = indices.tolist()
        else:
            chosen = objectives.argmax(dim=1).tolist()
        self.selected.update(chosen)
        self.seconds += time.perf_counter() - started
        return [candidates[index] for candidates, index in zip(lists, chosen)]

    def stats(self):
        return {"candidate_counts": [self.selected[i] for i in range(len(self.editors))],
                "editor_seconds": self.seconds}


@torch.no_grad()
def calibrate_query_values(editor, teacher, samples, config, device: str):
    """Estimate short-horizon query values offline using clean continuation rankings."""
    started = time.perf_counter()
    policy = config["query_value"]
    api = config["api"]
    n_items = editor.student.n_items
    pool_end = editor.pool_end
    rng = random.Random(config["seed"] + 5001)
    distinct = list(dict.fromkeys(sample.prefix for sample in samples))
    prefixes = rng.sample(distinct, min(policy["prefixes"], len(distinct)))
    base = RankingOracle(teacher, k=pool_end, batch_size=api["batch_size"], device=device, cache=False)
    rankings = base.predict_topk(prefixes)
    edit_ranks = [rank - 1 for start, end, _ in config["random_tail_edit"]["bands"]
                  for rank in range(start, end + 1)]
    per_side = policy["successors_per_prefix"] // 2
    continuations = []
    for prefix, ranking in zip(prefixes, rankings):
        old_items = [ranking[rank] for rank in edit_ranks]
        donors = ranking[editor.k:pool_end]
        next_items = rng.sample(old_items, per_side) + rng.sample(donors, per_side)
        continuations.extend(prefix + (item,) for item in next_items)

    next_oracle = RankingOracle(teacher, k=editor.k, batch_size=api["batch_size"], device=device, cache=False)
    responses = next_oracle.predict_topk(continuations)
    sums, counts = [0.0] * (n_items + 1), [0] * (n_items + 1)
    for start in range(0, len(responses), api["batch_size"]):
        contexts = continuations[start:start + api["batch_size"]]
        lists = [[ranking] for ranking in responses[start:start + api["batch_size"]]]
        ids = torch.tensor(lists, device=device)
        values = -editor.current_objectives(contexts, lists, ids).squeeze(dim=1)
        if not torch.isfinite(values).all().item():
            raise RuntimeError("query-value calibration produced a non-finite score")
        for context, value in zip(contexts, values.tolist()):
            item = context[-1]
            sums[item] += value
            counts[item] += 1
    prior = sum(sums) / len(continuations)
    shrinkage = policy["shrinkage"]
    estimates = [(total + shrinkage * prior) / (count + shrinkage) if count else prior
                 for count, total in zip(counts, sums)]
    editor.query_values = torch.tensor(estimates, device=device)
    return {"settings": policy, "calibration_prefixes": len(prefixes), "observations": len(continuations),
            "observed_items": sum(count > 0 for count in counts), "item_catalog_size": n_items,
            "prior_mean": prior, "item_observation_counts": counts, "item_values": estimates,
            "base_query_counts": base.counters(), "continuation_query_counts": next_oracle.counters(),
            "seconds": time.perf_counter() - started}


def prepare_editor(teacher, split, config, device: str, *, mode: str = "a"):
    started = time.perf_counter()
    policy = config["learning_progress"]
    settings = config["attacks"]["dfme"]
    seed = config["seed"]
    api = config["api"]
    count = policy["warmup_sequences"]
    length = policy["warmup_length"]
    if 2 * count > split.n_items:
        raise ValueError("Scheme A needs a distinct set of starting items for its warm-up")
    initial = random.Random(seed + 101).sample(range(1, split.n_items + 1), 2 * count)[:count]
    source = RankingOracle(teacher, k=api["topk"], batch_size=api["batch_size"],
                           max_requests=count * length, device=device)
    samples = generate_dfme(source, n_sequences=count, sequence_len=length, n_items=split.n_items,
                            rng=random.Random(seed + 102), batch_size=32, initial_items=initial)

    set_seed(seed + 2001)
    student = SASRec(n_items=split.n_items, **config["model"]).to(device)
    optimizer = source_optimizer(student, lr=settings["lr"], weight_decay=config["training"]["weight_decay"],
                                 name=settings.get("optimizer", "adamw"))
    rng = random.Random(seed + 3001)
    losses = [distill_epoch(student, optimizer, samples, "dfme", batch_size=settings["batch_size"],
                            device=device, rng=rng, margin_rank=settings["margin_rank"],
                            margin_neg=settings["margin_neg"],
                            negative_sampling=settings.get("negative_sampling", "outside_topk"))
              for _ in range(policy["warmup_epochs"])]
    reference, indices = reference_batch(split, length=min(student.max_len, policy["reference_length"]),
                                         rows=policy["reference_rows"], seed=seed, device=device)
    editor = LearningProgressEditor(student, reference, k=api["topk"], edit=config["random_tail_edit"],
                                    candidates=policy["candidates"], margin_rank=settings["margin_rank"],
                                    margin_neg=settings["margin_neg"])
    details = {"settings": policy, "warmup_query_counts": source.counters(), "warmup_losses": losses,
               "reference_window_indices": indices, "reference_loss": editor.reference_loss,
               "candidate_negative_sampling": "shared uniform outside candidate union, without replacement"}
    if mode in {"b", "a+b"}:
        print(f"{mode}/dfme | preparing offline next-query value table", flush=True)
        editor.mode = mode
        editor.joint_weight = config["query_value"]["joint_a_weight"]
        details["query_value"] = calibrate_query_values(editor, teacher, samples, config, device)
    details["setup_seconds"] = time.perf_counter() - started
    return editor, details
