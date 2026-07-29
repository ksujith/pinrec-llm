import math

import pytest

from pinrec_llm.eval.metrics import aggregate, dcg_at_k, hit_rate_at_k, mrr, ndcg_at_k


class TestNDCG:
    def test_perfect_ranking(self):
        assert ndcg_at_k(["a", "b", "c"], {"a"}, k=3) == pytest.approx(1.0)

    def test_relevant_at_rank_two(self):
        # Single relevant item at rank 2: DCG = 1/log2(3), ideal = 1/log2(2)
        expected = (1 / math.log2(3)) / (1 / math.log2(2))
        assert ndcg_at_k(["x", "a", "y"], {"a"}, k=3) == pytest.approx(expected)

    def test_relevant_outside_k(self):
        assert ndcg_at_k(["x", "y", "a"], {"a"}, k=2) == 0.0

    def test_no_relevant_items(self):
        assert ndcg_at_k(["x", "y"], set(), k=2) == 0.0

    def test_graded_relevance_prefers_higher_gain_first(self):
        high_first = ndcg_at_k(["a", "b"], {"a": 3, "b": 1}, k=2)
        low_first = ndcg_at_k(["b", "a"], {"a": 3, "b": 1}, k=2)
        assert high_first == pytest.approx(1.0)
        assert low_first < high_first

    def test_bounded_in_unit_interval(self):
        value = ndcg_at_k(["x", "b", "a"], {"a": 2, "b": 1}, k=3)
        assert 0.0 < value < 1.0

    def test_invalid_k(self):
        with pytest.raises(ValueError):
            ndcg_at_k(["a"], {"a"}, k=0)


class TestDCG:
    def test_binary_gains(self):
        # relevant at ranks 1 and 3: 1/log2(2) + 1/log2(4)
        expected = 1.0 + 1 / math.log2(4)
        assert dcg_at_k(["a", "x", "b"], {"a", "b"}, k=3) == pytest.approx(expected)


class TestMRR:
    def test_first_position(self):
        assert mrr(["a", "b"], {"a"}) == 1.0

    def test_third_position(self):
        assert mrr(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)

    def test_not_found(self):
        assert mrr(["x", "y"], {"a"}) == 0.0


class TestHitRate:
    def test_hit(self):
        assert hit_rate_at_k(["x", "a"], {"a"}, k=2) == 1.0

    def test_miss(self):
        assert hit_rate_at_k(["x", "a"], {"a"}, k=1) == 0.0


def test_aggregate_means():
    rows = [{"MRR": 1.0, "NDCG@5": 0.5}, {"MRR": 0.0, "NDCG@5": 1.0}]
    assert aggregate(rows) == {"MRR": 0.5, "NDCG@5": 0.75}


def test_aggregate_empty():
    assert aggregate([]) == {}
