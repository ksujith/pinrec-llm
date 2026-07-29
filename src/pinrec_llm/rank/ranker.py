"""Parse model output into a ranking, robust to malformed generations.

The model is instructed to answer like "C > A > F > B". Real generations can
repeat letters, skip letters, or include prose. `parse_ranking` extracts the
first occurrence of each valid candidate letter in order, then appends any
missing candidates in slate order so downstream metrics always see a full
permutation of the slate.
"""

from __future__ import annotations

import re

from pinrec_llm.data.prompts import CANDIDATE_LETTERS


def parse_ranking(text: str, slate_size: int) -> list[int]:
    """Extract a full ranking (slate indices, best first) from model text."""
    if slate_size < 1 or slate_size > len(CANDIDATE_LETTERS):
        raise ValueError(f"slate_size must be in [1, {len(CANDIDATE_LETTERS)}]")
    valid = CANDIDATE_LETTERS[:slate_size]
    order: list[int] = []
    seen: set[int] = set()
    # Letters must stand alone (not inside words) to count as ranking tokens.
    for match in re.finditer(r"\b([A-Z])\b", text):
        letter = match.group(1)
        if letter in valid:
            idx = valid.index(letter)
            if idx not in seen:
                seen.add(idx)
                order.append(idx)
    for idx in range(slate_size):
        if idx not in seen:
            order.append(idx)
    return order
