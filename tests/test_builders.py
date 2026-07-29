import random
from collections import Counter

import pytest

from pinrec_llm.data import builders
from pinrec_llm.data.movielens import Dataset, leave_one_out
from pinrec_llm.data.prompts import CANDIDATE_LETTERS


@pytest.fixture
def dataset():
    items = {i: f"Item {i}" for i in range(1, 101)}
    sequences = {1: [1, 2, 3, 4, 5, 6, 7], 2: [10, 11, 12, 13, 14]}
    popularity = Counter({i: 101 - i for i in items})  # item 1 most popular
    return Dataset(sequences=sequences, item_titles=items, item_popularity=popularity)


def test_leave_one_out_split():
    history, val, test = leave_one_out([1, 2, 3, 4, 5])
    assert history == [1, 2, 3]
    assert val == 4
    assert test == 5


def test_leave_one_out_too_short():
    with pytest.raises(ValueError):
        leave_one_out([1, 2])


def test_sample_slate_contains_target_and_no_seen(dataset):
    rng = random.Random(0)
    slate = builders.sample_slate(dataset, seen={1, 2, 3}, target=50, slate_size=10, rng=rng)
    assert len(slate) == 10
    assert 50 in slate
    assert not {1, 2, 3} & set(slate)
    assert len(set(slate)) == 10


def test_ranking_example_target_index(dataset):
    rng = random.Random(0)
    example = builders.build_ranking_example(
        dataset, user_id=1, history=[1, 2, 3], target=50, slate_size=10, rng=rng
    )
    assert example.candidate_items[example.target_index] == 50
    assert "Item 50" in example.prompt


def test_teacher_ranking_puts_target_first(dataset):
    rng = random.Random(0)
    example = builders.build_ranking_example(
        dataset, user_id=1, history=[1, 2, 3], target=50, slate_size=10, rng=rng
    )
    order = builders.teacher_ranking(dataset, example)
    assert order[0] == example.target_index
    assert sorted(order) == list(range(10))
    # Remaining slots are sorted by descending popularity (item id ascending here).
    rest_items = [example.candidate_items[i] for i in order[1:]]
    assert rest_items == sorted(rest_items)


def test_sft_completion_starts_with_target_letter(dataset):
    rng = random.Random(0)
    example = builders.build_ranking_example(
        dataset, user_id=1, history=[1, 2, 3], target=50, slate_size=10, rng=rng
    )
    sft = builders.build_sft_example(dataset, example)
    assert sft.completion.split(" > ")[0] == CANDIDATE_LETTERS[example.target_index]


def test_dpo_pair_demotes_target(dataset):
    rng = random.Random(0)
    example = builders.build_ranking_example(
        dataset, user_id=1, history=[1, 2, 3], target=50, slate_size=10, rng=rng
    )
    dpo = builders.build_dpo_example(dataset, example, rng)
    target_letter = CANDIDATE_LETTERS[example.target_index]
    chosen = dpo.chosen.split(" > ")
    rejected = dpo.rejected.split(" > ")
    assert chosen[0] == target_letter
    assert rejected.index(target_letter) >= len(rejected) // 2
    assert sorted(chosen) == sorted(rejected)  # same slate, different order
