"""End-to-end dataset preparation: MovieLens sequences -> JSONL splits.

Outputs three files under the processed directory:
  sft.jsonl   - {"messages": [...]} chat-format instruction examples
  dpo.jsonl   - {"prompt": [...], "chosen": [...], "rejected": [...]}
  eval.jsonl  - {"user_id", "prompt", "candidate_items", "target_index"}

Leave-one-out protocol: SFT/DPO train toward the validation target (second to
last item); evaluation ranks a fresh slate for the held-out test target (last
item) with the validation item included in the visible history.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

from pinrec_llm.data import builders
from pinrec_llm.data.movielens import build_dataset, leave_one_out
from pinrec_llm.data.prompts import SYSTEM_PROMPT


def _chat(system: str, user: str, assistant: str | None = None) -> list[dict]:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    if assistant is not None:
        messages.append({"role": "assistant", "content": assistant})
    return messages


def prepare(
    data_dir: Path,
    out_dir: Path,
    slate_size: int = 20,
    max_users: int | None = None,
    seed: int = 42,
) -> dict[str, int]:
    rng = random.Random(seed)
    dataset = build_dataset(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    user_ids = sorted(dataset.sequences)
    if max_users is not None:
        user_ids = rng.sample(user_ids, min(max_users, len(user_ids)))

    counts = {"sft": 0, "dpo": 0, "eval": 0}
    with (
        open(out_dir / "sft.jsonl", "w") as sft_f,
        open(out_dir / "dpo.jsonl", "w") as dpo_f,
        open(out_dir / "eval.jsonl", "w") as eval_f,
    ):
        for user_id in user_ids:
            history, val_target, test_target = leave_one_out(
                dataset.sequences[user_id]
            )

            train_ex = builders.build_ranking_example(
                dataset, user_id, history, val_target, slate_size, rng
            )
            sft = builders.build_sft_example(dataset, train_ex)
            sft_f.write(
                json.dumps({"messages": _chat(sft.system, sft.prompt, sft.completion)})
                + "\n"
            )
            counts["sft"] += 1

            dpo = builders.build_dpo_example(dataset, train_ex, rng)
            dpo_f.write(
                json.dumps(
                    {
                        "prompt": _chat(dpo.system, dpo.prompt),
                        "chosen": [{"role": "assistant", "content": dpo.chosen}],
                        "rejected": [{"role": "assistant", "content": dpo.rejected}],
                    }
                )
                + "\n"
            )
            counts["dpo"] += 1

            eval_ex = builders.build_ranking_example(
                dataset, user_id, history + [val_target], test_target, slate_size, rng
            )
            record = asdict(eval_ex)
            record["system"] = SYSTEM_PROMPT
            eval_f.write(json.dumps(record) + "\n")
            counts["eval"] += 1

    return counts
