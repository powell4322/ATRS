"""Ranking-only oracle boundary and exact request accounting."""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Protocol, Sequence

import torch

from .data import left_pad


@dataclass
class QueryCounts:
    generated_sequences: int = 0
    requested_prefixes: int = 0
    unique_queried_prefixes: int = 0
    unique_model_contexts: int = 0
    oracle_requests: int = 0  # one new prefix, not one batch forward
    model_forward_calls: int = 0  # one batched model invocation
    cache_hits: int = 0
    retained_samples: int = 0
    feedback_prefixes: int = 0
    feedback_oracle_requests: int = 0


class BudgetExhausted(RuntimeError):
    pass


class RankingEditor(Protocol):
    k: int
    pool_end: int

    def edit_batch(self, contexts: list[tuple[int, ...]], rankings: list[list[int]]) -> list[list[int]]: ...


class RandomTailEdit:
    """Sample replacement positions and items from one clean ranking."""

    def __init__(self, *, k: int, pool_end: int, seed: int,
                 tail_start: int | None = None, replacements: int | None = None,
                 bands: Sequence[Sequence[int]] | None = None):
        if any(type(number) is not int for number in (k, pool_end, seed)) or not 10 < k < pool_end:
            raise ValueError("the edit pool must extend beyond the returned ranking")
        self.__legacy_positions = bands is None
        if bands is None:
            bands = ((tail_start, k, replacements),)
        elif tail_start is not None or replacements is not None:
            raise ValueError("provide bands or a single tail range")

        position_ranges = []
        used_positions = set()
        for band in bands:
            if len(band) != 3 or any(type(number) is not int for number in band):
                raise ValueError("each band requires integer start rank, end rank and replacement count")
            start, end, count = band
            if not 11 <= start <= end <= k or not 1 <= count <= end - start + 1:
                raise ValueError("each edit band must fit the ranking and preserve Top-10")
            positions = range(start - 1, end)
            if not used_positions.isdisjoint(positions):
                raise ValueError("the edit bands must be disjoint")
            used_positions.update(positions)
            position_ranges.append((positions, count))
        self.replacements = sum(count for _, count in position_ranges)
        if not 1 <= self.replacements <= pool_end - k:
            raise ValueError("the total replacement count must fit the item pool")
        self.k = k
        self.pool_end = pool_end
        self.seed = seed
        self.__position_ranges = tuple(position_ranges)

    def __call__(self, context: tuple[int, ...], ranking: list[int]) -> list[int]:
        rng = random.Random(f"{self.seed}:{context}")
        result = ranking[:self.k]
        positions = self._sample_positions(rng) if self.__legacy_positions else self.positions(context)
        items = rng.sample(ranking[self.k:self.pool_end], self.replacements)
        for position, item in zip(positions, items):
            result[position] = item
        return result

    def _sample_positions(self, rng):
        return [position for span, count in self.__position_ranges for position in rng.sample(span, count)]

    def positions(self, context: tuple[int, ...]) -> list[int]:
        """Return the exact positions used by this replacement policy."""
        suffix = "" if self.__legacy_positions else ":positions"
        return self._sample_positions(random.Random(f"{self.seed}:{context}{suffix}"))

    def edit_batch(self, contexts: list[tuple[int, ...]], rankings: list[list[int]]) -> list[list[int]]:
        return [self(context, ranking) for context, ranking in zip(contexts, rankings)]


class TailOrderEdit:
    """Cycle the items in the split's sorted positions, retaining every member."""

    def __init__(self, split_edit: RandomTailEdit):
        self.split_edit = split_edit
        self.k = split_edit.k
        self.pool_end = self.k
        if split_edit.replacements < 2:
            raise ValueError("cycling requires at least two positions")

    def __call__(self, context: tuple[int, ...], ranking: Sequence[int]) -> list[int]:
        if len(ranking) != self.k:
            raise ValueError("cycling requires a complete ranked list")
        positions = sorted(self.split_edit.positions(context))
        result = list(ranking)
        for dest, source in zip(positions, positions[1:] + positions[:1], strict=True):
            result[dest] = ranking[source]
        return result

    def edit_batch(self, contexts: list[tuple[int, ...]], rankings: list[list[int]]) -> list[list[int]]:
        return [self(context, ranking) for context, ranking in zip(contexts, rankings, strict=True)]


class RankingOracle:
    @classmethod
    def for_display(cls, model, *, k: int = 100, batch_size: int = 64, cache: bool = False,
                    device: str = "cpu", editor: RankingEditor | None = None) -> RankingOracle:
        """Build a history-filtered display. Pass no editor for Clean."""
        return cls(model, k=k, batch_size=batch_size, cache=cache, device=device,
                   editor=editor, exclude_history=True)

    def __init__(self, model, *, k: int = 100, max_requests: int | None = None,
                 batch_size: int = 128, cache: bool = True, device: str = "cpu",
                 editor: RankingEditor | None = None, exclude_history: bool = False):
        if k < 1 or k > model.n_items:
            raise ValueError("k must be in 1..n_items")
        if batch_size < 1 or (max_requests is not None and max_requests < 0):
            raise ValueError("batch_size must be positive and max_requests nonnegative")
        if editor is not None and (editor.k != k or not k <= editor.pool_end <= model.n_items):
            raise ValueError("the editor must match the API width and fit the item catalog")
        self.__model = model.to(device).eval()
        for parameter in self.__model.parameters():
            parameter.requires_grad_(False)
        self.k = k
        self.max_requests = max_requests
        self.batch_size = batch_size
        self.device = device
        self.cache = cache
        self.exclude_history = exclude_history
        self.__editor = editor
        self.__rank_pool_size = editor.pool_end if editor is not None else k
        self.__cache: dict[tuple[int, ...], tuple[int, ...]] = {}
        self.__seen: set[tuple[int, ...]] = set()
        self.__contexts: set[tuple[int, ...]] = set()
        self.counts = QueryCounts()
        self.edit_fallbacks = 0  # New requests with fewer eligible items than the editor's pool.

    def predict_topk(self, prefixes: Sequence[Sequence[int]], *,
                     feedback: bool = False) -> list[list[int]]:
        keys = [tuple(int(x) for x in prefix) for prefix in prefixes]
        for key in keys:
            if not key or any(x < 1 or x > self.__model.n_items for x in key):
                raise ValueError("prefixes must contain valid positive item IDs")
        pending = (list(dict.fromkeys(key for key in keys if key not in self.__cache))
                   if self.cache else keys)
        new_count = len(pending)
        if self.max_requests is not None and self.counts.oracle_requests + new_count > self.max_requests:
            raise BudgetExhausted(f"request budget {self.max_requests} exceeded")
        results = self.__cache if self.cache else {}
        fresh: dict[tuple[int, ...], tuple[int, ...]] = {}
        uncached: list[list[int]] = []
        with torch.no_grad():
            for start in range(0, len(pending), self.batch_size):
                part = pending[start:start + self.batch_size]
                width = self.__model.max_len
                if self.exclude_history:
                    width = min(width, max(map(len, part)))
                inputs = torch.tensor([left_pad(key, width) for key in part], device=self.device)
                scores = self.__model.next_scores(inputs)[:, 1:]
                catalog_ranks = (catalog_rank_indices(scores)
                                 if getattr(self.__editor, "requires_catalog_ranks", False) else None)
                if self.exclude_history:
                    blocked = [(row, item - 1) for row, key in enumerate(part) for item in set(key)]
                    row_indices, item_indices = zip(*blocked)
                    scores[row_indices, item_indices] = -torch.inf
                # Stable sorting gives a defined item-ID tie break.
                ranked = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :self.__rank_pool_size]
                rows = (ranked + 1).tolist()
                if self.__editor is not None:
                    contexts = [key[-self.__model.max_len:] for key in part]
                    if self.exclude_history:
                        counts = [self.__model.n_items - len(set(key)) for key in part]
                        editable = [i for i, count in enumerate(counts) if count >= self.__rank_pool_size]
                        self.edit_fallbacks += len(part) - len(editable)
                        edits = [rows[i].copy() for i in editable]
                        if editable:
                            score_editor = getattr(self.__editor, "edit_scored_batch", None)
                            if score_editor is not None:
                                pool_scores = scores.gather(1, ranked)[editable]
                                edit_contexts = [contexts[i] for i in editable]
                                if catalog_ranks is None:
                                    edited = score_editor(edit_contexts, edits, pool_scores)
                                else:
                                    pool_ranks = catalog_ranks.gather(1, ranked)[editable]
                                    edited = self.__editor.edit_ranked_batch(edit_contexts, edits, pool_scores, pool_ranks)
                            else:
                                edited = self.__editor.edit_batch([contexts[i] for i in editable], edits)
                            if len(edited) != len(editable):
                                raise ValueError("display editor returned a different batch size")
                            for i, row in zip(editable, edited):
                                if (len(row) != self.k or any(type(item) is not int for item in row)
                                        or len(set(row)) != self.k or not set(row).issubset(rows[i])):
                                    raise ValueError("display editor must return unique IDs from the eligible pool")
                                rows[i] = row
                        rows = [row[:min(self.k, count)] for row, count in zip(rows, counts)]
                    else:
                        rows = self.__editor.edit_batch(contexts, rows)
                elif self.exclude_history:
                    rows = [row[:self.__model.n_items - len(set(key))] for row, key in zip(rows, part)]
                if self.cache:
                    fresh.update((key, tuple(row)) for key, row in zip(part, rows))
                else:
                    uncached.extend(rows)
                self.counts.model_forward_calls += 1
        results.update(fresh)
        self.__seen.update(keys)
        self.__contexts.update(key[-self.__model.max_len:] for key in keys)
        self.counts.requested_prefixes += len(keys)
        self.counts.oracle_requests += new_count
        self.counts.cache_hits += len(keys) - new_count
        self.counts.unique_queried_prefixes = len(self.__seen)
        self.counts.unique_model_contexts = len(self.__contexts)
        if feedback:
            self.counts.feedback_prefixes += len(keys)
            self.counts.feedback_oracle_requests += new_count
        return [list(results[key]) for key in keys] if self.cache else uncached

    def counters(self) -> dict:
        return asdict(self.counts)


def catalog_rank_indices(scores: torch.Tensor) -> torch.Tensor:
    """Zero-based unmasked catalog ranks with the same item-ID tie break as display."""
    ordered = torch.argsort(scores, dim=1, descending=True, stable=True)
    positions = torch.arange(scores.shape[1], device=scores.device).expand_as(ordered)
    return torch.empty_like(ordered).scatter_(1, ordered, positions)
