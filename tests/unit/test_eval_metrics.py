import pytest

from citerag.evaluation.metrics import first_relevant_rank, hit_rate, mean_reciprocal_rank


def test_first_relevant_rank():
    assert first_relevant_rank([False, True, True]) == 2
    assert first_relevant_rank([False, False]) is None
    assert first_relevant_rank([]) is None


def test_hit_rate_respects_k():
    ranks = [1, 3, None, 6]
    assert hit_rate(ranks, k=1) == 0.25
    assert hit_rate(ranks, k=5) == 0.5


def test_mrr_counts_misses_as_zero():
    assert mean_reciprocal_rank([1, 2, None, 4]) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


def test_empty_inputs_give_zero():
    assert hit_rate([], 5) == 0.0
    assert mean_reciprocal_rank([]) == 0.0


def test_hit_rate_with_k_zero_is_zero():
    assert hit_rate([1, 2], k=0) == 0.0


def test_mrr_of_all_misses_is_zero():
    assert mean_reciprocal_rank([None, None]) == 0.0


def test_perfect_ranking_has_mrr_one():
    assert mean_reciprocal_rank([1, 1, 1]) == 1.0


def test_hit_rate_grows_with_k():
    ranks = [1, 2, 5, None]
    assert [hit_rate(ranks, k) for k in (1, 2, 5)] == [0.25, 0.5, 0.75]


def test_hit_rate_counts_rank_exactly_at_k():
    from citerag.evaluation.metrics import hit_rate

    assert hit_rate([3], k=3) == 1.0
    assert hit_rate([4], k=3) == 0.0


def test_first_relevant_rank_ignores_later_hits():
    from citerag.evaluation.metrics import first_relevant_rank

    assert first_relevant_rank([False, True, True]) == 2


def test_mrr_of_all_misses_is_zero():
    from citerag.evaluation.metrics import mean_reciprocal_rank

    assert mean_reciprocal_rank([None, None]) == 0.0


def test_mrr_averages_reciprocal_ranks():
    from citerag.evaluation.metrics import mean_reciprocal_rank

    assert mean_reciprocal_rank([1, 2]) == 0.75


def test_hit_rate_of_empty_ranks_is_zero():
    from citerag.evaluation.metrics import hit_rate

    assert hit_rate([], k=5) == 0.0
