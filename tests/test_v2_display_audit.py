import gzip
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

source = Path(__file__).resolve().parents[1] / "scripts/audit_v2_display.py"
spec = importlib.util.spec_from_file_location("audit_v2_display", source)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_position_policies_share_members_and_preserve_head():
    pool = list(range(1, 201))
    scores = {item: -item for item in pool}
    moved_sets = []
    for name, bands in audit.BANDS.items():
        edit = audit.RandomTailEdit(k=100, pool_end=200, seed=42, bands=bands)
        row = edit((201, 202), pool)
        assert row[:10] == pool[:10]
        stats = audit.edit_stats(pool[:100], row, scores)
        assert stats["changed_positions"] == 10
        assert stats["tail_cost"] > 0
        if name != "random_split":
            assert stats["touched_edges"] == {"near_head": 11, "dispersed": 20}[name]
        moved_sets.append(set(row) - set(pool[:100]))
    assert len(moved_sets[0]) == 10
    assert moved_sets[0] == moved_sets[1] == moved_sets[2]


def test_popularity_and_paired_readout():
    groups = audit.popularity_groups(Counter({2: 4, 3: 4}), 100)
    assert groups[2] == "top_1" and groups[3] == "1_to_5"
    stats = audit.distribution(Counter({2: 1}), groups)
    assert stats["gini"] == pytest.approx(0.99)
    assert stats["entropy_bits"] == 0 and stats["covered_items"] == 1
    effects = audit.paired([1, 11], [11, 1])["recall@10"]
    assert effects["mean"] == 0 and effects["wins"] == effects["losses"] == 1


def test_archive_counts_each_realized_transition_once(tmp_path, monkeypatch):
    cells = {}
    for arm in ("random_split", "constrained_a_plus_b"):
        directory = tmp_path / arm
        directory.mkdir()
        cell = {"terminal_rows": 1, "rows": 2, "logical_queries": 3}
        for name, seqs in (("terminal", [[1, 2, 3]]), ("queries", [[1], [1, 2]])):
            path = directory / f"{name}.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf8") as out:
                for seq in seqs:
                    out.write(json.dumps({"prefix": seq, "ranking": list(range(4, 104))}) + "\n")
            cell[f"{name}_sha256"] = audit.sha256(path)
        cells[arm] = cell
    manifest = tmp_path / "pair_manifest.json"
    manifest.write_text(json.dumps({"cells": cells}), encoding="utf8")
    monkeypatch.setattr(audit, "MANIFEST_SHA", audit.sha256(manifest))
    groups = audit.popularity_groups(Counter(), 103)
    stats = audit.archived(tmp_path, groups)["random_split"]
    assert stats["initial_items"]["events"] == 1 and stats["selected_items"]["events"] == 2
    assert sum(sum(d.values()) for d in stats["group_transitions"].values()) == 2
    assert stats["rank_exposure"]["1-10"]["events"] == 30
    (tmp_path / "random_split/terminal.jsonl.gz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="archive hash mismatch"):
        audit.archived(tmp_path, groups)


def test_clean_snapshot_requires_matched_formal_provenance(tmp_path):
    path = tmp_path / "snapshot.pt"
    torch.save({"epoch": 100, "metadata": {"study_arm": "random_split"}}, path)
    with pytest.raises(ValueError, match="provenance"):
        audit.clean_snapshot(path, None, None, [], SimpleNamespace())
