"""Separate full-ranking and sampled-ranking protocols."""
from __future__ import annotations

import math
import random

import torch

from .data import Split, left_pad


@torch.no_grad()
def synthetic_ranking_at_10(model, samples, *, device: str, batch_size: int) -> dict[str, float]:
    """Rank the teacher's first item within its returned candidates on held-out synthetic prefixes."""
    if not samples:
        raise ValueError("synthetic validation requires held-out prefixes")
    model.eval()
    totals = torch.zeros(2, device=device)
    for start in range(0, len(samples), batch_size):
        part = samples[start:start + batch_size]
        tokens = torch.tensor([left_pad(sample.prefix, model.max_len) for sample in part], device=device)
        candidates = torch.tensor([sample.ranking for sample in part], device=device)
        scores = model.next_scores(tokens).gather(1, candidates)
        # Stable ranking would break ties in candidate order, where the reference is first.
        ranks = (scores[:, 1:] > scores[:, :1]).sum(dim=1) + 1
        hits = ranks.le(10)
        totals += torch.stack((hits.sum(), (hits / torch.log2(ranks + 1)).sum()))
    recall, ndcg = (totals / len(samples)).tolist()
    return {"synthetic_recall@10": recall, "synthetic_ndcg@10": ndcg}


@torch.no_grad()
def evaluate(model, split: Split, *, mode: str, fold: str = "test",
             teacher=None, sampled_negatives: int = 100,
             seed: int = 42, device: str = "cpu", batch_size: int = 128,
             ranking_api=None, ndcg_cutoffs: tuple[int, ...] = (10,),
             display: bool = False, on_rankings=None) -> dict[str, float | int | str]:
    """Evaluate one positive per user.

    Full ranking excludes items in the evaluation prefix and re-includes the
    held-out target even if it repeats. Sampled mode uses a fixed 100-negative
    candidate set drawn outside every interaction in that user's full history.
    Teacher/student agreement is computed over the same candidate universe.
    """
    if mode not in {"full", "sampled"} or fold not in {"valid", "test"}:
        raise ValueError("invalid mode/fold")
    if display and (ranking_api is None or mode != "full"):
        raise ValueError("display evaluation requires a full-ranking response API")
    if any(type(cutoff) is not int or cutoff < 1 for cutoff in ndcg_cutoffs):
        raise ValueError("NDCG cutoffs must be positive integers")
    cutoffs = sorted({10, *ndcg_cutoffs})
    if ranking_api is None:
        model = model.to(device).eval()
    elif mode != "full":
        raise ValueError("protected ranking evaluation requires full ranking")
    if teacher is not None:
        teacher = teacher.to(device).eval()
    totals = {"hr@10": 0.0, "agr@1": 0.0, "agr@10": 0.0, **{f"ndcg@{cutoff}": 0.0 for cutoff in cutoffs}}
    display_width = min(cutoffs[-1], split.n_items)
    users = sorted(split.users, key=lambda user: len(split.train[user])) if display else split.users
    for start in range(0, len(users), batch_size):
        part = users[start:start + batch_size]
        histories = [split.train[user] + ([split.valid[user]] if fold == "test" else [])
                     for user in part]
        targets = [split.valid[user] if fold == "valid" else split.test[user] for user in part]
        masks = torch.zeros(len(part), split.n_items + 1, dtype=torch.bool, device=device)
        if mode == "full":
            masks[:, 1:] = True
            for row, (history, target) in enumerate(zip(histories, targets)):
                masks[row, history] = False
                if not display:
                    masks[row, target] = True
        else:
            for row, (user, target) in enumerate(zip(part, targets)):
                excluded = set(split.train[user]) | {split.valid[user], split.test[user]}
                pool = [item for item in range(1, split.n_items + 1) if item not in excluded]
                negatives = random.Random(seed + user).sample(pool, min(sampled_negatives, len(pool)))
                masks[row, [target, *negatives]] = True
        k = min(10, split.n_items)
        if ranking_api is None:
            tokens = torch.tensor([left_pad(history, model.max_len) for history in histories], device=device)
            scores = model.next_scores(tokens).masked_fill(~masks, -torch.inf)
            ranked = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :display_width]
            valid_ranks = masks.gather(1, ranked)
        else:
            outputs = ranking_api.predict_topk(histories)
            if len(outputs) != len(part):
                raise ValueError("ranking API returned a different batch size")
            rows = []
            for output, mask in zip(outputs, masks.tolist()):
                if (len(output) != len(set(output)) or
                        any(type(item) is not int or not 1 <= item <= split.n_items for item in output)):
                    raise ValueError("ranking API must return unique legal integer IDs")
                if display and not all(mask[item] for item in output):
                    raise ValueError("display API returned a historical item")
                selected = [item for item in output if mask[item]][:display_width]
                rows.append(selected + [0] * (display_width - len(selected)))
            if on_rankings is not None:
                on_rankings(part, outputs)
            ranked = torch.tensor(rows, device=device)
            valid_ranks = ranked.ne(0)
        target_tensor = torch.tensor(targets, device=device).unsqueeze(1)
        hits = ranked.eq(target_tensor) & valid_ranks
        totals["hr@10"] += float(hits[:, :k].any(dim=1).sum())
        positions = torch.arange(display_width, device=device) + 2
        discounted = hits / torch.log2(positions)
        for cutoff in cutoffs:
            totals[f"ndcg@{cutoff}"] += float(discounted[:, :cutoff].sum())
        if teacher is not None:
            ranked = ranked[:, :k]
            valid_ranks = valid_ranks[:, :k]
            teacher_tokens = torch.tensor([left_pad(history, teacher.max_len) for history in histories], device=device)
            teacher_scores = teacher.next_scores(teacher_tokens).masked_fill(~masks, -torch.inf)
            teacher_ranked = torch.argsort(teacher_scores, dim=1, descending=True, stable=True)[:, :k]
            totals["agr@1"] += float(ranked[:, 0].eq(teacher_ranked[:, 0]).sum())
            overlap = ranked.unsqueeze(2).eq(teacher_ranked.unsqueeze(1)).any(dim=2)
            denominator = masks.sum(1).clamp(max=k)
            totals["agr@10"] += float(((overlap & valid_ranks).sum(1) / denominator.clamp_min(1)).sum())
    result = {key: value / len(split.users) for key, value in totals.items()}
    if teacher is None:
        result.pop("agr@1")
        result.pop("agr@10")
    return {"protocol": mode, "fold": fold, "users": len(split.users),
            "recall@10": result["hr@10"], **result}
