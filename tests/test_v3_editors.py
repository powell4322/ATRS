from collections import Counter
from pathlib import Path

import pytest
import torch

from atrs.api import RankingOracle, catalog_rank_indices
from atrs.model import SASRec


@pytest.fixture
def v3(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v3_editors
    return v3_editors


def test_catalog_ranks_break_ties_by_item_id():
    raw = torch.tensor([[.5, .9, .5, .1]])
    assert catalog_rank_indices(raw).tolist() == [[1, 0, 2, 3]]


def test_selection_respects_candidate_zero_and_feedback_budgets(v3):
    cost = [3., 1., 4., 2.]
    a = [0., 1., 5., 3.]
    tv = [4, 2, 0, 5]
    for policy, expected in zip(v3.POLICIES[1:], (3, 1, 1), strict=True):
        selected, c, joint = v3.select_candidate(policy, 42, (7,), cost, a, tv)
        assert (selected, c, joint) == (expected, 3, 2)
    first = v3.select_candidate(v3.POLICIES[0], 42, (7,), cost, a, tv)
    assert first == v3.select_candidate(v3.POLICIES[0], 42, (7,), cost, a, tv)
    assert first[0] in (0, 1, 3)


def test_v3_uses_original_split_and_filters_full_history(v3):
    torch.manual_seed(42)
    teacher = SASRec(310, max_len=5, hidden=8, layers=1, heads=2)
    cfg = {"api": {"topk": 100}, "random_tail_edit": {
        "bands": ((20, 30, 5), (50, 60, 5)), "pool_end": 200, "seed": 42}}
    groups = {i: i % 5 for i in range(1, 311)}
    frequencies = Counter(groups)
    prior, _ = v3.population_ranks(teacher, [(1, 2, 3), (4, 5, 6)], "cpu")
    assert len(prior) == 311 and sum(prior) == pytest.approx(155.)
    histories = [tuple(range(1, 21)), tuple(range(1, 121))]
    clean = RankingOracle.for_display(teacher).predict_topk(histories)
    for policy in v3.POLICIES:
        editor = v3.V3Editor(policy, cfg, groups, frequencies, prior)
        oracle = RankingOracle.for_display(teacher, editor=editor)
        edited, fallback = oracle.predict_topk(histories)
        assert fallback == clean[1] and oracle.edit_fallbacks == 1
        assert edited[:10] == clean[0][:10] and set(edited).isdisjoint(histories[0])
        assert len(set(edited) - set(clean[0])) == 10
        assert editor.tail_audit["requests"] == 1
        assert editor.tail_audit["selected_cost_violations"] == 0
        assert editor.tail_audit["feedback_constraint_violations"] == 0


def test_m10_pairing_interaction_signs(v3):
    from run_v3 import compare
    values = {"clean": 10., "fixed_random_split": 8., "random_m10": 12., "random_split": 11.}
    result = compare({arm: {"100": {"test": torch.full((3, 3), value)}} for arm, value in values.items()})
    assert [row["ndcg@10"]["mean"] for row in result["M10_factorial"]["100"].values()] == [-2, 2, -1, 3, 1, 1]
