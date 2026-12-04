"""Regression coverage for frozen-snapshot pairing and the display readouts."""
import json
from copy import deepcopy
from pathlib import Path
import sys

import pytest
import torch

from atrs import a_defense
from atrs.api import RandomTailEdit, RankingOracle, TailOrderEdit
from atrs.data import load_split
from atrs.model import SASRec


def test_paired_user_tail_readout(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_display_comparison import paired_tail_effects
    gains = {key: {2: 0.1, 1: 0.2, 3: 0.0} for key in ("clean", "random_split", "a_plus_b")}
    gains["constrained_a_plus_b"] = {3: 0.0, 1: 0.1, 2: 0.3}
    out = paired_tail_effects(gains)["constrained_minus_random_split"]
    assert (out["wins"], out["ties"], out["losses"]) == (1, 1, 1)
    assert out["mean_delta_ndcg50"] == pytest.approx(0.1 / 3)


def test_pair_response_matches_constraint_anchor_and_budget(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_display_pair import display_oracle

    torch.manual_seed(42)
    teacher = SASRec(310, max_len=4, hidden=8, layers=1, heads=2, dropout=0, attention_dropout=0)
    student = SASRec(310, max_len=4, hidden=8, layers=1, heads=2, dropout=0, attention_dropout=0)
    edit = {"bands": ((20, 30, 5), (50, 60, 5)), "pool_end": 200, "seed": 42}
    cfg = {"api": {"topk": 100}}
    prefix = tuple(range(1, 16))
    clean = display_oracle(teacher, cfg, None, device="cpu", batch_size=2)
    random_api = display_oracle(teacher, cfg, RandomTailEdit(k=100, **edit), device="cpu", batch_size=2)
    reference = (torch.tensor([[0, 1, 2, 3]]), torch.tensor([[0, 2, 3, 4]]),
                 torch.tensor([[0, 5, 6, 7]]))
    editor = a_defense.LearningProgressEditor(student, reference, k=100, edit=edit,
                                              candidates=8, margin_rank=.75, margin_neg=1.5)
    editor.mode = "a+b"
    editor.query_values = torch.linspace(0, 1, 311, dtype=torch.float64)
    editor.joint_weight = 0.5
    editor.tail_cost_constraint = True
    protected = display_oracle(teacher, cfg, editor, device="cpu", batch_size=2)
    seen = {}
    calculate = a_defense.tail_relevance_costs
    choose = a_defense.choose_admissible

    def capture_cost(pool_ids, scores, candidates, n_items):
        seen["candidates"] = candidates[0].tolist()
        seen["costs"] = calculate(pool_ids, scores, candidates, n_items)
        return seen["costs"]

    def capture_choice(objectives, costs):
        seen["scores"] = objectives
        return choose(objectives, costs)

    monkeypatch.setattr(a_defense, "tail_relevance_costs", capture_cost)
    monkeypatch.setattr(a_defense, "choose_admissible", capture_choice)
    fallback = tuple(range(1, 122))
    display, fallback_clean = clean.predict_topk([prefix, fallback])
    eligible = [item for item in range(1, 311) if item not in prefix]
    with torch.no_grad():
        scores = teacher.next_scores(torch.tensor([prefix[-teacher.max_len:]]))[0]
    assert display == sorted(eligible, key=lambda item: (-float(scores[item]), item))[:100]
    assert clean.edit_fallbacks == 0
    random, fallback_random = random_api.predict_topk([prefix, fallback])
    selected, fallback_selected = protected.predict_topk([prefix, fallback])
    assert len(seen["candidates"]) == 8
    assert random == seen["candidates"][0]
    admitted = [i for i, cost in enumerate(seen["costs"][0]) if cost <= seen["costs"][0, 0]]
    winner = max(admitted, key=lambda i: seen["scores"][0, i])
    assert selected == seen["candidates"][winner]
    for ranking in (random, selected):
        assert len(set(ranking)) == 100
        assert set(prefix).isdisjoint(ranking)
        assert ranking[:10] == display[:10]
        assert sum(a != b for a, b in zip(ranking, display)) == 10
        assert all(sum(a != b for a, b in zip(ranking[lo-1:hi], display[lo-1:hi])) == budget
                   for lo, hi, budget in edit["bands"])
    assert fallback_clean == fallback_random == fallback_selected
    assert random_api.edit_fallbacks == protected.edit_fallbacks == 1


def test_rank_only_cycles_the_e07_split_positions_after_history_filtering(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_rank_only import rotate_row

    torch.manual_seed(42)
    teacher = SASRec(310, max_len=4, hidden=8, layers=1, heads=2, dropout=0)
    split = RandomTailEdit(k=100, pool_end=200, seed=42, bands=((20, 30, 5), (50, 60, 5)))
    ordering = TailOrderEdit(split)
    prefix = tuple(range(1, 20))
    pool = list(range(20, 220))
    baseline = pool[:100]
    edited = split(prefix[-4:], pool)
    positions = [i for i, (a, b) in enumerate(zip(baseline, edited, strict=True)) if a != b]
    out = rotate_row(prefix, baseline, ordering, 4)
    assert [i for i, (a, b) in enumerate(zip(baseline, out, strict=True)) if a != b] == positions
    assert [out[i] for i in positions] == [baseline[i] for i in positions[1:] + positions[:1]]
    oracle = RankingOracle.for_display(teacher, k=100)
    edited_oracle = RankingOracle.for_display(teacher, k=100, editor=ordering)
    live, = oracle.predict_topk([prefix])
    rotated, = edited_oracle.predict_topk([prefix])
    assert rotated == rotate_row(prefix, live, ordering, 4)
    assert rotated[:10] == live[:10] and set(rotated) == set(live)
    assert set(rotated).isdisjoint(prefix)


def test_cost_only_selects_the_same_candidate_as_e05(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_v2_display import edit_stats
    from replay_v2_controls import CostOnlyEdit, SPLIT_EDIT, split_candidates

    pool = list(range(1, 201))
    context = (212, 217, 223)
    values = [200 - i for i in range(200)]
    positions, _, _, _, candidates = split_candidates(context, pool)
    assert SPLIT_EDIT.edit_batch([context], [pool]) == [candidates[0]]
    costs = [edit_stats(pool[:100], row, dict(zip(pool, values, strict=True)))["tail_cost"] for row in candidates]
    editor = CostOnlyEdit(SPLIT_EDIT)
    selected, = editor.edit_scored_batch([context], [pool], torch.tensor([values]))
    assert selected == candidates[min(range(8), key=costs.__getitem__)]
    assert len(set(selected) - set(pool[:100])) == len(positions) == 10
    assert selected[:10] == pool[:10]
    assert editor.tail_audit["requests"] == 1
    assert editor.tail_audit["selected_cost_violations"] == 0


@pytest.mark.parametrize("study", ["pair", "joint", "factorial", "e00", "rank_only", "cost_only", "fixed_random_split"])
def test_frozen_study_entrypoint(study, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import score_display_study as scorer
    torch.set_num_threads(1)
    torch.manual_seed(42)
    data = tmp_path / "events.txt"
    data.write_text("".join(f"{u} {i}\n" for u in range(1, 5) for i in range(4*u-3, 4*u+1)))
    split = load_split(data)
    def model():
        return SASRec(split.n_items, max_len=5, hidden=8, layers=1, heads=2)
    teacher = model().eval()
    path = tmp_path / "teacher.pt"
    torch.save(teacher.state_dict(), path)
    histories = [split.train[u] + [split.valid[u]] for u in split.users]
    heads = scorer.heads(teacher, histories, "cpu")
    v = scorer.user_metrics(heads, heads, [split.test[u] for u in split.users]).mean(0)
    metrics = {**dict(zip(scorer.METRICS, v.tolist())), "users": 4, "ndcg@50": 0.33}
    display = {"methods": {arm: {"metrics": metrics} for arm in scorer.METHODS},
               "protocol": "display_utility_v1", "data_sha256": split.source_sha256, "test_users": 4,
               "teacher_sha256": scorer._identity(path), "seed": 42}
    report = tmp_path / "display.json"
    report.write_text(json.dumps(display))
    monkeypatch.setattr(scorer, "BASE", report)
    monkeypatch.setattr(scorer, "_configuration", lambda _: {"run_root": "."})
    monkeypatch.setattr(scorer, "_configured_split", lambda _: split)
    monkeypatch.setattr(scorer, "_load_teacher", lambda *args: (teacher, path, None))
    monkeypatch.setattr(scorer, "_model", lambda *args: model())
    manifest = scorer.template(study, display)
    if study == "pair":
        manifest["mode"] = "formal"
        manifest["display_readings"] = {arm: {"metrics": metrics, "ordered_top10_matches_clean": 4}
                                        for arm in ("clean", *scorer.ARMS["pair"])}
    if study in {"factorial", "e00"}:
        manifest.update(mode="formal", pair_manifest_sha256="c"*64, fixed_epoch=100)
    if study in scorer.FIXED_PREFIX_STUDIES:
        manifest.update(mode="formal", pair_manifest_sha256="c"*64, e00_manifest_sha256="d"*64)
    for arm, cell in manifest["cells"].items():
        cell.update(rows=8, effective_prefixes=7, logical_queries=10,
                    initial_state_sha256="a"*64, trajectory_sha256="b"*64)
        cell["updates_per_epoch"] = 2
        if study != "factorial":
            cell["validation_ndcg_by_epoch"] = {"100": 0.6, "80": 0.6}
        for tag in scorer.expected_snapshots(study):
            e = {"fixed": 100, "80": 80, "best": 80, "100": 100}[tag]
            fn = tmp_path / f"{arm}-{e}.pt"
            if not fn.exists():
                source = "constrained_a_plus_b" if arm == "11" else arm
                torch.save({"model": teacher.state_dict(), "model_config": teacher.config(), "epoch": e,
                            "metadata": {**cell, "training_steps": 2*e, "data_sha256": split.source_sha256,
                                         "protocol": display["protocol"], "teacher_sha256": display["teacher_sha256"],
                                         "study_arm": source, "seed": 42, "study_mode": "formal",
                                         "pair_manifest_sha256": "c"*64,
                                         "e00_manifest_sha256": "d"*64,
                                         "synthetic_ndcg@10": 0.6}}, fn)
            cell["snapshots"][tag] = {"epoch": e, "steps": 2*e, "file": fn.name, "sha256": scorer._identity(fn)}
            if arm == "11":
                cell["reused_pair_snapshot"] = {"arm": source, "epoch": e, "sha256": scorer._identity(fn)}
    inputs, output = tmp_path/"manifest.json", tmp_path/"out.json"
    inputs.write_text(json.dumps(manifest))
    args = ["score", "--study", study, "--manifest", str(inputs), "--output", str(output)]
    if study in {"pair", "factorial"}:
        summary = tmp_path / "summary.md"
        args += ["--summary", str(summary)]
    monkeypatch.setattr(sys, "argv", args)
    scorer.main()
    result = json.loads(output.read_bytes())
    for row in result["readings"].values():
        for effect in row["paired_differences"].values():
            assert effect["agr_clean@10"]["mean"] == 0
    if study == "pair":
        assert "0.330000" in summary.read_text(encoding="utf-8")
        first = next(iter(manifest["cells"].values()))
        first["snapshots"]["best"] = first["snapshots"]["100"]
        with pytest.raises(ValueError, match="earliest"):
            scorer.verify(manifest, tmp_path, display)
        first["snapshots"]["best"] = first["snapshots"]["80"]
        manifest["mode"] = "smoke"
        with pytest.raises(ValueError, match="requires formal snapshots"):
            scorer.verify(manifest, tmp_path, display)
        manifest["mode"] = "formal"
    if study == "factorial":
        assert "M11 复用" in summary.read_text(encoding="utf-8")
        source = manifest["cells"]["11"]["reused_pair_snapshot"]
        source["arm"] = "random_split"
        with pytest.raises(ValueError, match="unchanged protected"):
            scorer.verify(manifest, tmp_path, display)
        source["arm"] = "constrained_a_plus_b"
    if study == "e00":
        assert set(result["readings"]["100"]["cells"]) == {"clean"}
        manifest["pair_manifest_sha256"] = "d"*64
        with pytest.raises(ValueError, match="E00 source pair"):
            scorer.verify(manifest, tmp_path, display)
        manifest["pair_manifest_sha256"] = "c"*64
    if study in scorer.FIXED_PREFIX_STUDIES:
        assert set(result["readings"]["100"]["paired_differences"]) == {f"{study}_minus_clean"}
        manifest["e00_manifest_sha256"] = "e"*64
        with pytest.raises(ValueError, match="E00 reference"):
            scorer.verify(manifest, tmp_path, display)
        manifest["e00_manifest_sha256"] = "d"*64
    if study == "fixed_random_split":
        vectors = {"clean": torch.ones((2, 3)), "fixed_random_split": torch.ones((2, 3)) * 2,
                   "cost_only": torch.zeros((2, 3))}
        assert torch.equal(scorer.contrasts(study, vectors)["cost_only_minus_fixed_random_split"],
                           torch.full((2, 3), -2.))
    first = next(iter(manifest["cells"].values()))
    first["effective_prefixes"] += 1
    with pytest.raises(ValueError, match="provenance|unmatched effective_prefixes"):
        scorer.verify(manifest, tmp_path, display)


def test_factorial_effect_signs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_display_study import contrasts
    got = contrasts("factorial", {"00": 10, "01": 8, "10": 9, "11": 4})
    assert list(got.values()) == [-1, -4, -2, -5, -3]


def test_factorial_only_triggers_for_both_fixed_epochs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_display_study import PAIR_ENDPOINTS, factorial_gate
    scores = {"readings": {tag: {"paired_differences": {"constrained_minus_random": {
        key: {"mean": -0.01} for key in PAIR_ENDPOINTS}}} for tag in ("80", "100")}}
    assert factorial_gate(scores)["eligible"]
    row = scores["readings"]["80"]["paired_differences"]["constrained_minus_random"]
    row["ndcg@10"]["mean"] = 0.0
    assert not factorial_gate(scores)["eligible"]


def test_reported_tail_drift_still_checks_the_display_invariants(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_display_study import ARMS, display_tail_deltas, verify_display_regression

    names = ("clean", *ARMS["pair"])
    metrics = {"users": 4, "recall@10": .5, "ndcg@10": .25, "ndcg@50": .4}
    display = {"test_users": 4, "methods": {name: {"metrics": metrics.copy()} for name in names}}
    cpu = {name: {"metrics": metrics.copy(), "ordered_top10_matches_clean": 4, "edit_fallbacks": 0,
                  "edit_histogram": {"0" if name == "clean" else "10": 4}} for name in names}
    cpu["constrained_a_plus_b"]["tail_cost_audit"] = {"requests": 4, "selected_cost_violations": 0}
    cuda = deepcopy(cpu)
    protected = cuda["constrained_a_plus_b"]
    protected["metrics"]["ndcg@50"] = .41
    with pytest.raises(ValueError, match="frozen evaluation"):
        verify_display_regression(cuda, display, None)
    legacy = {"device": "cuda", "tail_deltas": display_tail_deltas(cuda, display), "cpu_reference": cpu}
    verify_display_regression(cuda, display, legacy)
    regression = {"device": "cuda", "tail_comparison": "report_only", "tail_deltas": display_tail_deltas(cuda, display)}
    verify_display_regression(cuda, display, regression)
    protected["metrics"]["ndcg@10"] = .26
    with pytest.raises(ValueError, match="frozen evaluation"):
        verify_display_regression(cuda, display, regression)
    protected["metrics"]["ndcg@10"] = .25
    protected["edit_histogram"] = {"9": 4}
    with pytest.raises(ValueError, match="display invariants"):
        verify_display_regression(cuda, display, regression)
    protected["edit_histogram"] = {"10": 4}
    cpu["random_split"]["metrics"]["ndcg@50"] = .42
    with pytest.raises(ValueError, match="frozen evaluation"):
        verify_display_regression(cuda, display, legacy)
