"""Prompt templates for the listwise ranking task.

The model sees a user's recent history and a lettered candidate slate, and
must output the candidate letters ordered from most to least likely next
interaction (e.g. "C > A > F > ...").
"""

from __future__ import annotations

import string

CANDIDATE_LETTERS = string.ascii_uppercase

SYSTEM_PROMPT = (
    "You are a recommendation ranking assistant. Given a user's interaction "
    "history and a list of candidate items, rank ALL candidates from most to "
    "least likely to be the user's next interaction. Respond with only the "
    "candidate letters separated by ' > '."
)

USER_TEMPLATE = """The user has recently interacted with these items (oldest to newest):
{history}

Rank the following candidate items for this user:
{candidates}

Answer with the candidate letters from best to worst, separated by ' > '."""


def format_history(titles: list[str], max_items: int = 15) -> str:
    recent = titles[-max_items:]
    return "\n".join(f"{i}. {title}" for i, title in enumerate(recent, start=1))


def format_candidates(titles: list[str]) -> str:
    if len(titles) > len(CANDIDATE_LETTERS):
        raise ValueError(f"at most {len(CANDIDATE_LETTERS)} candidates supported")
    return "\n".join(
        f"{CANDIDATE_LETTERS[i]}. {title}" for i, title in enumerate(titles)
    )


def build_prompt(history_titles: list[str], candidate_titles: list[str]) -> str:
    return USER_TEMPLATE.format(
        history=format_history(history_titles),
        candidates=format_candidates(candidate_titles),
    )


def format_ranking(order: list[int]) -> str:
    """Render a ranking (list of candidate indices, best first) as letters."""
    return " > ".join(CANDIDATE_LETTERS[i] for i in order)
