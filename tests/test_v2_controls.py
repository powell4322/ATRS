import sys
from collections import Counter
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from replay_v2_controls import candidate_controls
from run_v2_batch import archive_counts


def test_controls_match_donors_positions_and_nested_budgets():
    pool = list(range(1, 201))
    counts = Counter({i: i for i in pool})
    groups = dict.fromkeys(pool, "all")
    for ctx in ([202], [203, 204]):
        arms, candidates, predictions, n, scores = candidate_controls(
            pool, [-i for i in pool], ctx, counts, groups, Counter(all=sum(counts.values())), Counter(all=5)
        )
        clean = arms["clean"]
        anchor = arms["random_split"]

        def changes(row):
            return {i for i, item in enumerate(row) if item != pool[i]}

        for row in arms.values():
            assert row[:10] == clean[:10] and len(set(row)) == 100
        assert changes(anchor) < changes(arms["budget_20"]) < changes(arms["budget_30"])
        assert len(changes(arms["budget_30"])) == 30
        assert all(arms["budget_30"][p] == anchor[p] for p in changes(anchor))
        donors = set(anchor) - set(clean)
        assert set(arms["dispersed"]) - set(clean) == set(arms["middle_contiguous"]) - set(clean) == donors
        assert set(arms["reorder_only"]) == set(clean)
        assert set(arms["members_and_reorder"]) == set(anchor)
        from audit_v2_display import edit_stats

        limit = edit_stats(clean, anchor, scores)["tail_cost"]
        for arm in ("hot_feasible", "cold_feasible"):
            assert edit_stats(clean, arms[arm], scores)["tail_cost"] <= limit
        assert 1 <= n <= 8 and len(candidates) == 8 and len(predictions["recent_group"]) == 8


def test_e01_rejects_wrong_archive(tmp_path):
    from types import SimpleNamespace

    bad = tmp_path / "wrong.tar.gz"
    bad.write_bytes(b"wrong archive")
    with pytest.raises(ValueError, match="unexpected display-pair"):
        archive_counts(bad, SimpleNamespace(train={1: [1]}, n_items=1))
