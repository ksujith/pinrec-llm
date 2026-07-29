"""MovieLens-1M download and preprocessing into per-user interaction sequences.

MovieLens-1M is a standard public benchmark for sequential recommendation:
~1M ratings from ~6K users over ~3.7K movies. We keep ratings >= 4 as positive
interactions, sort each user's history by timestamp, and use leave-one-out
splitting (last item = test, second-to-last = validation).
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ML_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
POSITIVE_THRESHOLD = 4
MIN_HISTORY = 5


@dataclass
class Interaction:
    user_id: int
    item_id: int
    rating: int
    timestamp: int


@dataclass
class Dataset:
    """User sequences plus item metadata, ready for example building."""

    sequences: dict[int, list[int]]  # user_id -> item ids, chronological
    item_titles: dict[int, str]  # item_id -> "Title (Year) [genres]"
    item_popularity: Counter = field(default_factory=Counter)

    @property
    def all_items(self) -> list[int]:
        return list(self.item_titles)


def download_ml1m(data_dir: Path) -> Path:
    """Download and extract MovieLens-1M if not already present."""
    target = data_dir / "ml-1m"
    if (target / "ratings.dat").exists():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MovieLens-1M from {ML_1M_URL} ...")
    with urllib.request.urlopen(ML_1M_URL) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(data_dir)
    return target


def parse_ratings(path: Path) -> list[Interaction]:
    interactions = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            user, item, rating, ts = line.strip().split("::")
            interactions.append(Interaction(int(user), int(item), int(rating), int(ts)))
    return interactions


def parse_movies(path: Path) -> dict[int, str]:
    titles = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            item_id, title, genres = line.strip().split("::")
            titles[int(item_id)] = f"{title} [{genres.replace('|', ', ')}]"
    return titles


def build_dataset(data_dir: Path, min_history: int = MIN_HISTORY) -> Dataset:
    """Build chronological positive-interaction sequences per user."""
    root = download_ml1m(data_dir)
    interactions = parse_ratings(root / "ratings.dat")
    titles = parse_movies(root / "movies.dat")

    by_user: dict[int, list[Interaction]] = {}
    for inter in interactions:
        if inter.rating >= POSITIVE_THRESHOLD:
            by_user.setdefault(inter.user_id, []).append(inter)

    sequences = {}
    popularity: Counter = Counter()
    for user_id, inters in by_user.items():
        if len(inters) < min_history:
            continue
        inters.sort(key=lambda i: i.timestamp)
        seq = [i.item_id for i in inters]
        sequences[user_id] = seq
        popularity.update(seq)

    return Dataset(sequences=sequences, item_titles=titles, item_popularity=popularity)


def leave_one_out(sequence: list[int]) -> tuple[list[int], int, int]:
    """Split one sequence into (train_history, val_target, test_target)."""
    if len(sequence) < 3:
        raise ValueError("sequence too short for leave-one-out split")
    return sequence[:-2], sequence[-2], sequence[-1]
