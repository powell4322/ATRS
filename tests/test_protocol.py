import json
import math
import random
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from atrs.a_defense import candidate_objectives, choose_admissible, joint_objectives, tail_relevance_costs
from atrs.api import BudgetExhausted, RandomTailEdit, RankingOracle
from atrs.attacks import Sample, generate_dfme, generate_random, pairwise_loss
from atrs.cli import _save_queries
from atrs.data import Split, load_split
from atrs.evaluation import evaluate, synthetic_ranking_at_10
from atrs.learning_progress import LearningProgressProbe
from atrs.model import NARM, SASRec
from atrs.training import SASWindows, source_optimizer


class DeterministicTeacher:
    n_items = 6
    max_len = 5

    def __init__(self):
        self.forwards = 0

    def to(self, _device):
        return self

    def eval(self):
        return self

    def parameters(self):
        return iter(())

    def next_scores(self, tokens):
        self.forwards += 1
        return torch.arange(7).float().repeat(tokens.size(0), 1)


def test_split_and_training_do_not_include_holdouts(tmp_path):
    source = tmp_path / "data.txt"
    source.write_text("1 1\n1 2\n1 3\n1 4\n1 5\n", encoding="utf-8")
    split = load_split(source)
    assert split.train[1] == [1, 2, 3]
    assert split.valid[1] == 4 and split.test[1] == 5
    windows = SASWindows(split, max_len=4)
    tokens, positive, negatives = windows[0]
    assert 4 not in positive and 5 not in positive
    assert all(item == 0 or item not in {1, 2, 3} for item in negatives.tolist())


def test_narm_sampled_prefix_and_left_padding(tmp_path):
    source = tmp_path / "data.txt"
    source.write_text("1 1\n1 2\n1 3\n1 4\n1 5\n", encoding="utf-8")
    split = load_split(source)
    windows = SASWindows(split, max_len=4, single_target=True)
    supervised = set()
    for epoch in range(10):
        windows.epoch = epoch
        tokens, positive, negative = windows[0]
        visible = tokens[tokens.ne(0)].tolist()
        assert visible == split.train[1][:len(visible)]
        assert positive.tolist() == [split.train[1][len(visible)]]
        assert negative.item() not in split.train[1]
        supervised.add(positive.item())
    assert supervised == {2, 3}

    model = NARM(split.n_items, max_len=4, hidden=8, dropout=0).eval()
    with torch.no_grad():
        scores = model.next_scores(torch.tensor([[0, 0, 1, 2], [0, 0, 0, 1]]))
        torch.testing.assert_close(scores[0], model.next_scores(torch.tensor([[1, 2]]))[0])
        torch.testing.assert_close(scores[1], model.next_scores(torch.tensor([[1]]))[0])
    loss = model.bce_loss(tokens[None], positive[None], negative[None])
    loss.backward()
    assert torch.isfinite(loss) and model.gru.weight_ih_l0.grad.abs().sum() > 0


def test_oracle_returns_only_ranked_ids_and_counts_cached_prefixes():
    teacher = DeterministicTeacher()
    oracle = RankingOracle(teacher, k=3, max_requests=2, batch_size=2)
    assert oracle.predict_topk([[1], [2], [1]]) == [[6, 5, 4]] * 3
    assert oracle.counters()["oracle_requests"] == 2
    assert oracle.counters()["model_forward_calls"] == 1
    assert teacher.forwards == 1
    assert oracle.predict_topk([[2]]) == [[6, 5, 4]]
    assert oracle.counters()["cache_hits"] == 2
    assert oracle.counters()["requested_prefixes"] == 4
    with pytest.raises(BudgetExhausted):
        oracle.predict_topk([[3]])
    assert oracle.counters()["oracle_requests"] == 2


def test_display_oracle_filters_full_history_before_sending_scores_to_editor():
    class ScoredEditor:
        k, pool_end = 2, 3

        def edit_scored_batch(self, contexts, rankings, scores):
            assert contexts == [(2, 1, 2, 1, 2)]
            assert rankings == [[5, 4, 3]]
            assert scores.tolist() == [[5., 4., 3.]]
            return [[5, 3]]

    histories = [[6, 2, 1, 2, 1, 2], [1, 2, 3, 4, 5]]
    clean = RankingOracle.for_display(DeterministicTeacher(), k=2)
    edited = RankingOracle.for_display(DeterministicTeacher(), k=2, editor=ScoredEditor())
    assert clean.predict_topk(histories) == [[5, 4], [6]]
    assert edited.predict_topk(histories) == [[5, 3], [6]]
    assert edited.edit_fallbacks == 1


@pytest.mark.parametrize(("invalid", "message"), [
    ([], "batch size"),
    ([[5]], "unique IDs"),
    ([[5, 5]], "unique IDs"),
    ([[5, 6]], "eligible pool"),
])
def test_display_rejects_invalid_editor_output(invalid, message):
    class InvalidEditor:
        k, pool_end = 2, 3

        def edit_batch(self, contexts, rankings):
            rankings[0][0] = 6
            return invalid

    oracle = RankingOracle.for_display(DeterministicTeacher(), k=2, editor=InvalidEditor())
    with pytest.raises(ValueError, match=message):
        oracle.predict_topk([[6]])


def test_tail_constraint_rejects_more_costly_candidate_and_handles_flat_range():
    ids = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]])
    scores = torch.tensor([[5., 4., 3., 2., 1.], [3., 3., 3., 3., 3.]])
    candidates = torch.tensor([[[1, 2, 4], [1, 2, 5], [1, 2, 3]]] * 2)
    costs = tail_relevance_costs(ids, scores, candidates, 5)
    torch.testing.assert_close(costs, torch.tensor([[.125, .25, 0.], [0., 0., 0.]], dtype=torch.float64))
    choice, admitted = choose_admissible(torch.tensor([[.5, .9, .6], [.5, .9, .6]]), costs)
    assert admitted.tolist() == [[True, False, True], [True, True, True]]
    assert choice.tolist() == [2, 1]


def test_display_ndcg50_reads_the_returned_ranks_and_excludes_seen_targets():
    split = Split({1: [60], 2: [55, 59]}, {1: 58, 2: 58}, {1: 20, 2: 55}, 60, "hash", "fixture", 7)

    class Display:
        def predict_topk(self, histories):
            return [list(range(1, 51)) for _ in histories]

    result = evaluate(None, split, mode="full", display=True, ranking_api=Display(), ndcg_cutoffs=(10, 50))
    assert result["recall@10"] == result["ndcg@10"] == 0
    assert result["ndcg@50"] == pytest.approx(1 / (2 * math.log2(21)))


def test_uncached_queries_count_each_request_and_unique_prefixes_accumulate():
    oracle = RankingOracle(DeterministicTeacher(), k=3, cache=False, max_requests=4)
    oracle.predict_topk([[1], [2], [1]])
    oracle.predict_topk([[3]], feedback=True)
    counts = oracle.counters()
    assert counts["unique_queried_prefixes"] == 3
    assert counts["requested_prefixes"] == counts["oracle_requests"] == 4
    assert counts["feedback_prefixes"] == counts["feedback_oracle_requests"] == 1


@pytest.mark.parametrize(("tail_start", "replacements"), [(51, 10), (11, 90)])
def test_random_tail_oracle_returns_exact_budget_and_caches_edited_rankings(tail_start, replacements):
    class LargerTeacher(DeterministicTeacher):
        n_items = 250

        def next_scores(self, tokens):
            self.forwards += 1
            return torch.arange(self.n_items + 1).float().repeat(tokens.size(0), 1)

    teacher = LargerTeacher()
    edit = RandomTailEdit(k=100, tail_start=tail_start, pool_end=200, replacements=replacements, seed=42)
    oracle = RankingOracle(teacher, k=100, editor=edit)
    contexts = [(1, 2, 3, 4, 5), (8,), (9, 1, 2, 3, 4, 5)]
    first, second, same_context, cached = oracle.predict_topk([*contexts, contexts[0]])
    assert same_context == cached == first
    assert oracle.predict_topk([contexts[1]]) == [second]
    assert teacher.forwards == 1
    counts = oracle.counters()
    assert counts["oracle_requests"] == 3 and counts["cache_hits"] == 2
    assert counts["unique_model_contexts"] == 2

    clean = list(range(250, 150, -1))
    for row in (first, second):
        assert len(row) == len(set(row)) == 100
        assert row[:tail_start - 1] == clean[:tail_start - 1]
        assert sum(a != b for a, b in zip(row, clean)) == replacements
        new_items = set(row).difference(clean)
        assert len(new_items) == replacements
        assert new_items <= set(range(51, 151))


def test_random_tail_bands_share_replacement_items_and_fill_requested_positions():
    config = Path(__file__).resolve().parents[1] / "configs" / "random_tail_bands.json"
    policies = json.loads(config.read_text(encoding="utf-8"))
    ranking = list(range(1, 201))
    shared_items = []
    for bands in policies.values():
        editor = RandomTailEdit(k=100, pool_end=200, seed=42, bands=bands)
        edited = editor((10, 20), ranking)
        changed = {rank for rank, item in enumerate(edited, start=1) if item != ranking[rank - 1]}
        assert len(changed) == 10
        assert len(edited) == len(set(edited)) == 100
        for start, end, count in bands:
            assert len(changed.intersection(range(start, end + 1))) == count
        shared_items.append(sorted(item for item in edited if item > 100))
    assert shared_items[0] == shared_items[1] == shared_items[2]


def test_learning_progress_counterfactual_reuses_the_same_adam_state():
    model = SASRec(16, max_len=4, hidden=8, layers=1, heads=2, dropout=0).eval()
    optimizer = source_optimizer(model, lr=0.001, weight_decay=0.01, name="adam")
    tokens = torch.tensor([[0, 1, 2, 3]])
    model.next_scores(tokens).sum().backward()
    optimizer.step()
    reference = tokens, torch.tensor([[4]]), torch.tensor([[5]])
    probe = LearningProgressProbe(model, reference, eta=0.001, optimizer=optimizer)
    original = deepcopy(optimizer.state_dict())
    gradient = torch.autograd.grad(model.next_scores(tokens).square().sum(), tuple(model.parameters()))

    trial, trial_optimizer = deepcopy((model, optimizer))
    for parameter, grad in zip(trial.parameters(), gradient):
        parameter.grad = grad.detach().clone()
    torch.nn.utils.clip_grad_norm_(trial.parameters(), 5)
    trial_optimizer.step()
    expected = float(probe._reference_loss(dict(trial.named_parameters())).detach())

    assert probe._optimizer_reference_loss(gradient) == pytest.approx(expected, abs=1e-8)
    assert probe._optimizer_reference_loss(gradient) == pytest.approx(expected, abs=1e-8)
    for key, state in optimizer.state_dict()["state"].items():
        for field, value in state.items():
            torch.testing.assert_close(value, original["state"][key][field])


def test_scheme_a_batched_score_matches_dfme_loss_derivative():
    scores = torch.tensor([[0., 0., 1., 3., 0., 3.], [0., 1., 2., 0., 4., 1.]], requires_grad=True)
    direction = torch.tensor([[0., 2., 1., -1., 4., -2.], [0., -3., 2., 1., 0., -1.]])
    candidates = torch.tensor([[[1, 2, 3], [1, 4, 2]], [[2, 3, 4], [2, 4, 1]]])
    negatives = torch.tensor([[5, 4, 5], [5, 3, 5]])
    predicted = candidate_objectives(scores, direction, candidates, negatives, 1., 2.)
    for row in range(len(scores)):
        for index, candidate in enumerate(candidates[row]):
            loss = pairwise_loss(scores[row:row + 1], candidate[None], negatives[row:row + 1], 1., 2.)
            gradient, = torch.autograd.grad(loss, scores)
            torch.testing.assert_close(predicted[row, index], -(gradient * direction).sum())


def test_joint_defense_uses_balanced_per_query_scores_and_ignores_constant_terms():
    current = torch.tensor([[5., 7., 9.], [2., 2., 2.]])
    future = torch.tensor([[30., 50., 10.], [1., 4., 2.]])
    out = joint_objectives(current, future, .5)
    torch.testing.assert_close(out, torch.tensor([[.25, .75, .5], [0., .5, 1. / 6.]]))
    assert out.argmax(dim=1).tolist() == [1, 1]


@pytest.mark.parametrize("generate", [generate_random, generate_dfme])
def test_synthetic_validation_uses_terminal_queries_without_changing_training_or_budget(generate):
    with_validation = RankingOracle(DeterministicTeacher(), k=3)
    without_validation = RankingOracle(DeterministicTeacher(), k=3)
    held_out = []
    settings = {"n_sequences": 2, "sequence_len": 4, "n_items": 6, "batch_size": 2}
    training = generate(with_validation, rng=random.Random(42), terminal_samples=held_out, **settings)
    original = generate(without_validation, rng=random.Random(42), **settings)
    assert training == original
    assert with_validation.counters() == without_validation.counters()
    assert len(training) == 6 and len(held_out) == 2
    assert all(len(sample.prefix) == 4 for sample in held_out)


def test_synthetic_ranking_scores_teacher_first_within_returned_candidates():
    queries = [Sample((1, 2), (4, 5, 2)), Sample((3,), (6, 4, 1))]
    scores = synthetic_ranking_at_10(DeterministicTeacher(), queries, device="cpu", batch_size=1)
    assert scores["synthetic_recall@10"] == 1.0
    assert scores["synthetic_ndcg@10"] == pytest.approx((1 / math.log2(3) + 1) / 2)


def test_distillation_losses_preserve_dfme_and_become_weighting():
    scores = torch.tensor([[0.0, 3.0, 2.0, 1.0, 0.0]], requires_grad=True)
    topk = torch.tensor([[1, 2]])
    negatives = torch.tensor([[3, 4]])
    dfme = pairwise_loss(scores, topk, negatives, 0.5, 2.5)
    become = pairwise_loss(scores, topk, negatives, 0.5, 2.5, beta=0.5)
    assert torch.isclose(dfme, 2 * become)
    become.backward()
    assert torch.isfinite(scores.grad).all()


def test_dfme_intra_gradient_cancels_for_internal_swap_when_all_hinges_active():
    scores = torch.tensor([[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]], requires_grad=True)
    clean = torch.tensor([[1, 2, 3, 4]])
    edited = torch.tensor([[1, 3, 2, 4]])
    negatives = torch.tensor([[5, 6, 7, 8]])
    gradients = []
    for ranks in (clean, edited):
        loss = pairwise_loss(scores, ranks, negatives, 1.0, 1.0, component="intra")
        gradients.append(torch.autograd.grad(loss, scores)[0])
    expected = torch.zeros_like(scores)
    expected[0, 1], expected[0, 4] = -1 / 3, 1 / 3
    torch.testing.assert_close(gradients[0], expected)
    torch.testing.assert_close(gradients[1], expected)


def test_full_ranking_filters_seen_items_for_both_models(tmp_path):
    source = tmp_path / "data.txt"
    source.write_text("1 1\n1 2\n1 3\n1 4\n1 5\n2 2\n2 3\n2 4\n2 5\n2 6\n", encoding="utf-8")
    split = load_split(source)
    torch.manual_seed(3)
    model = SASRec(6, max_len=4, hidden=8, layers=1, heads=2, dropout=0)
    result = evaluate(model, split, mode="full", teacher=model, batch_size=2)
    assert result["agr@1"] == 1.0
    assert result["agr@10"] == 1.0
    assert math.isfinite(result["ndcg@10"])


def test_full_ranking_handles_different_candidate_counts_in_the_same_batch(tmp_path):
    source = tmp_path / "data.txt"
    source.write_text("1 1\n1 2\n1 3\n1 4\n1 5\n1 6\n2 1\n2 2\n2 3\n", encoding="utf-8")
    split = load_split(source)
    model = DeterministicTeacher()
    metrics = evaluate(model, split, mode="full", teacher=model, batch_size=2)
    assert metrics == evaluate(model, split, mode="full", teacher=model, batch_size=1)
    assert metrics["hr@10"] == metrics["agr@10"] == 1.0


def test_protected_target_utility_uses_the_returned_ranking(tmp_path):
    source = tmp_path / "data.txt"
    source.write_text("1 1\n1 2\n1 3\n1 4\n1 5\n1 6\n", encoding="utf-8")
    split = load_split(source)

    class ProtectedAPI:
        def predict_topk(self, histories):
            assert histories == [[1, 2, 3, 4, 5]]
            return [[5, 4, 3]]

    teacher = DeterministicTeacher()
    assert evaluate(teacher, split, mode="full")["recall@10"] == 1.0
    protected = evaluate(teacher, split, mode="full", ranking_api=ProtectedAPI())
    assert protected["recall@10"] == protected["ndcg@10"] == 0.0


def test_next_scores_preserves_full_forward_values_and_gradients():
    torch.manual_seed(11)
    model = SASRec(12, max_len=5, hidden=8, layers=1, heads=2, dropout=0).eval()
    tokens = torch.tensor([[0, 0, 1, 2, 3], [0, 4, 5, 6, 7]])
    full = model(tokens)[:, -1, :]
    last_only = model.next_scores(tokens)
    torch.testing.assert_close(last_only, full)
    expected = torch.autograd.grad(full.square().mean(), tuple(model.parameters()))
    actual = torch.autograd.grad(last_only.square().mean(), tuple(model.parameters()))
    for found, wanted in zip(actual, expected):
        torch.testing.assert_close(found, wanted)


def test_exported_query_dataset_has_stable_checksum(tmp_path):
    samples = [Sample((1, 2), (4, 3, 2)), Sample((2, 4), (1, 5, 6))]
    first = _save_queries(tmp_path / "a.jsonl.gz", samples)
    second = _save_queries(tmp_path / "b.jsonl.gz", samples)
    assert first == second
