"""Scheme A, using a frozen defender proxy to select a split-band edit."""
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

    @torch.no_grad()
    def edit_batch(self, contexts, rankings):
        started = time.perf_counter()
        # SASRec numbers non-padding positions. Trim padding common to the whole batch.
        width = min(self.student.max_len, max(map(len, contexts)))
        tokens = torch.tensor([left_pad(context, width) for context in contexts], device=self.device)
        primal, tangent = torch.func.jvp(
            lambda params: torch.func.functional_call(self.student, params, (tokens,), {"last_only": True}),
            (self.params,), (self.direction,),
        )
        lists = [[editor(context, ranking) for editor in self.editors]
                 for context, ranking in zip(contexts, rankings)]
        negatives = [self._negatives(context, candidates) for context, candidates in zip(contexts, lists)]
        objectives = candidate_objectives(primal, tangent, torch.tensor(lists, device=self.device),
                                          torch.tensor(negatives, device=self.device),
                                          self.margin_rank, self.margin_neg)
        # torch.max picks candidate zero, the matched random control, on an exact tie.
        if not torch.isfinite(objectives).all().item():
            raise RuntimeError("Scheme A produced a non-finite selection score")
        chosen = objectives.argmax(dim=1).tolist()
        self.selected.update(chosen)
        self.seconds += time.perf_counter() - started
        return [candidates[index] for candidates, index in zip(lists, chosen)]

    def stats(self):
        return {"candidate_counts": [self.selected[i] for i in range(len(self.editors))],
                "editor_seconds": self.seconds}


def prepare_editor(teacher, split, config, device: str):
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
    return editor, {"settings": policy, "warmup_query_counts": source.counters(), "warmup_losses": losses,
                    "reference_window_indices": indices, "reference_loss": editor.reference_loss,
                    "candidate_negative_sampling": "shared uniform outside candidate union, without replacement",
                    "setup_seconds": time.perf_counter() - started}
