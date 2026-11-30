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
        # Band comparisons share the sampled replacement items for a given context.
        position_rng = rng if self.__legacy_positions else random.Random(f"{self.seed}:{context}:positions")
        result = ranking[:self.k]
        positions = [position for span, count in self.__position_ranges
                     for position in position_rng.sample(span, count)]
        items = rng.sample(ranking[self.k:self.pool_end], self.replacements)
        for position, item in zip(positions, items):
            result[position] = item
        return result

    def edit_batch(self, contexts: list[tuple[int, ...]], rankings: list[list[int]]) -> list[list[int]]:
        return [self(context, ranking) for context, ranking in zip(contexts, rankings)]


class RankingOracle:
    def __init__(self, model, *, k: int = 100, max_requests: int | None = None,
                 batch_size: int = 128, cache: bool = True, device: str = "cpu",
                 editor: RankingEditor | None = None):
        if k < 1 or k > model.n_items:
            raise ValueError("k must be in 1..n_items")
        if batch_size < 1 or (max_requests is not None and max_requests < 0):
            raise ValueError("batch_size must be positive and max_requests nonnegative")
        if editor is not None and (editor.k != k or editor.pool_end > model.n_items):
            raise ValueError("the editor must match the API width and fit the item catalog")
        self.__model = model.to(device).eval()
        for parameter in self.__model.parameters():
            parameter.requires_grad_(False)
        self.k = k
        self.max_requests = max_requests
        self.batch_size = batch_size
        self.device = device
        self.cache = cache
        self.__editor = editor
        self.__rank_pool_size = editor.pool_end if editor is not None else k
        self.__cache: dict[tuple[int, ...], tuple[int, ...]] = {}
        self.__seen: set[tuple[int, ...]] = set()
        self.__contexts: set[tuple[int, ...]] = set()
        self.counts = QueryCounts()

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
                inputs = torch.tensor([left_pad(key, self.__model.max_len) for key in part], device=self.device)
                scores = self.__model.next_scores(inputs)[:, 1:]
                # No seen-item filtering: matches the DFME/BECOME generator source.
                # Stable sorting gives a defined item-ID tie break.
                ranked = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :self.__rank_pool_size] + 1
                rows = ranked.tolist()
                if self.__editor is not None:
                    rows = self.__editor.edit_batch([key[-self.__model.max_len:] for key in part], rows)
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
