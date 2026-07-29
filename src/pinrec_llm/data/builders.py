"""Build SFT instruction examples and DPO preference pairs from user sequences.

SFT target ranking: the ground-truth next item first, then the remaining
candidates ordered by global popularity (a strong heuristic teacher for the
tail of the ranking).

DPO pairs: `chosen` is the SFT-style ranking with the ground-truth item at
rank 1; `rejected` is the same ranking with the ground-truth item demoted into
the bottom half of the slate. The pair isolates exactly the behavior we care
about — placing the true next interaction at the top.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from pinrec_llm.data.movielens import Dataset
from pinrec_llm.data.prompts import SYSTEM_PROMPT, build_prompt, format_ranking


@dataclass
class RankingExample:
    """One listwise ranking query, shared by SFT / DPO / evaluation."""

    user_id: int
    prompt: str
    candidate_items: list[int]  # item ids in slate order (A, B, C, ...)
    target_index: int  # index of ground-truth item within the slate


@dataclass
class SFTExample:
    system: str
    prompt: str
    completion: str


@dataclass
class DPOExample:
    system: str
    prompt: str
    chosen: str
    rejected: str


def sample_slate(
    dataset: Dataset,
    seen: set[int],
    target: int,
    slate_size: int,
    rng: random.Random,
) -> list[int]:
    """Target plus (slate_size - 1) unseen negatives, shuffled."""
    pool = [i for i in dataset.all_items if i not in seen and i != target]
    negatives = rng.sample(pool, slate_size - 1)
    slate = negatives + [target]
    rng.shuffle(slate)
    return slate


def build_ranking_example(
    dataset: Dataset,
    user_id: int,
    history: list[int],
    target: int,
    slate_size: int,
    rng: random.Random,
) -> RankingExample:
    slate = sample_slate(dataset, set(history), target, slate_size, rng)
    prompt = build_prompt(
        [dataset.item_titles[i] for i in history],
        [dataset.item_titles[i] for i in slate],
    )
    return RankingExample(
        user_id=user_id,
        prompt=prompt,
        candidate_items=slate,
        target_index=slate.index(target),
    )


def teacher_ranking(dataset: Dataset, example: RankingExample) -> list[int]:
    """Slate indices ranked best-first: target on top, rest by popularity."""
    rest = [
        i for i in range(len(example.candidate_items)) if i != example.target_index
    ]
    rest.sort(
        key=lambda i: dataset.item_popularity[example.candidate_items[i]],
        reverse=True,
    )
    return [example.target_index] + rest


def build_sft_example(dataset: Dataset, example: RankingExample) -> SFTExample:
    return SFTExample(
        system=SYSTEM_PROMPT,
        prompt=example.prompt,
        completion=format_ranking(teacher_ranking(dataset, example)),
    )


def build_dpo_example(
    dataset: Dataset, example: RankingExample, rng: random.Random
) -> DPOExample:
    chosen_order = teacher_ranking(dataset, example)
    slate_size = len(example.candidate_items)
    # Demote the ground-truth item into the bottom half of the slate.
    demoted_rank = rng.randint(slate_size // 2, slate_size - 1)
    rejected_order = [i for i in chosen_order if i != example.target_index]
    rejected_order.insert(demoted_rank, example.target_index)
    return DPOExample(
        system=SYSTEM_PROMPT,
        prompt=example.prompt,
        chosen=format_ranking(chosen_order),
        rejected=format_ranking(rejected_order),
    )
