import pytest

from pinrec_llm.data.prompts import (
    build_prompt,
    format_candidates,
    format_history,
    format_ranking,
)


def test_format_history_truncates_to_most_recent():
    titles = [f"Movie {i}" for i in range(20)]
    text = format_history(titles, max_items=5)
    assert "Movie 19" in text
    assert "Movie 14" not in text
    assert text.startswith("1. Movie 15")


def test_format_candidates_letters():
    text = format_candidates(["First", "Second"])
    assert text == "A. First\nB. Second"


def test_format_candidates_rejects_oversized_slate():
    with pytest.raises(ValueError):
        format_candidates([f"Item {i}" for i in range(27)])


def test_build_prompt_contains_all_parts():
    prompt = build_prompt(["Seen Movie"], ["Cand One", "Cand Two"])
    assert "Seen Movie" in prompt
    assert "A. Cand One" in prompt
    assert "B. Cand Two" in prompt
    assert "best to worst" in prompt


def test_format_ranking():
    assert format_ranking([2, 0, 1]) == "C > A > B"
