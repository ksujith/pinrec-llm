import pytest

from pinrec_llm.rank.ranker import parse_ranking


def test_clean_ranking():
    assert parse_ranking("C > A > B", 3) == [2, 0, 1]


def test_duplicates_keep_first_occurrence():
    assert parse_ranking("B > B > A > C", 3) == [1, 0, 2]


def test_missing_letters_appended_in_slate_order():
    assert parse_ranking("C", 4) == [2, 0, 1, 3]


def test_prose_around_ranking():
    text = "Sure! Based on the history, my ranking is: B > C > A. Hope that helps."
    assert parse_ranking(text, 3) == [1, 2, 0]


def test_letters_inside_words_ignored():
    # "I" and "A" as standalone words still count, letters inside words do not.
    assert parse_ranking("The answer: C > B > A", 3) == [2, 1, 0]


def test_out_of_slate_letters_ignored():
    assert parse_ranking("Z > B > A", 2) == [1, 0]


def test_garbage_returns_full_permutation():
    result = parse_ranking("no letters here", 5)
    assert sorted(result) == [0, 1, 2, 3, 4]


def test_always_full_permutation():
    result = parse_ranking("D > A", 6)
    assert sorted(result) == list(range(6))
    assert result[:2] == [3, 0]


def test_invalid_slate_size():
    with pytest.raises(ValueError):
        parse_ranking("A", 0)
    with pytest.raises(ValueError):
        parse_ranking("A", 27)
