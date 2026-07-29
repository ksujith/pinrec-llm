"""Evaluate rankers on the held-out eval split with NDCG@k / MRR / Hit@k.

Supports three rankers:
  - "model":      an LLM (base or tuned adapter) generating listwise rankings
  - "popularity": items ranked by global training popularity (strong baseline)
  - "random":     random permutation of the slate (sanity floor)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from pinrec_llm.eval.metrics import aggregate, hit_rate_at_k, mrr, ndcg_at_k
from pinrec_llm.rank.ranker import parse_ranking


def load_eval_split(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def rank_with_model(examples: list[dict], config: dict) -> list[list[int]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = config["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if config.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, config["adapter"])
    model.eval()

    rankings = []
    for i, example in enumerate(examples):
        messages = [
            {"role": "system", "content": example["system"]},
            {"role": "user", "content": example["prompt"]},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(
                inputs,
                max_new_tokens=config.get("max_new_tokens", 128),
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(output[0][inputs.shape[1] :], skip_special_tokens=True)
        rankings.append(parse_ranking(text, len(example["candidate_items"])))
        if (i + 1) % 50 == 0:
            print(f"  ranked {i + 1}/{len(examples)}")
    return rankings


def rank_with_popularity(
    examples: list[dict], popularity: dict[int, int]
) -> list[list[int]]:
    return [
        sorted(
            range(len(ex["candidate_items"])),
            key=lambda i: popularity.get(ex["candidate_items"][i], 0),
            reverse=True,
        )
        for ex in examples
    ]


def rank_randomly(examples: list[dict], seed: int = 42) -> list[list[int]]:
    rng = random.Random(seed)
    rankings = []
    for ex in examples:
        order = list(range(len(ex["candidate_items"])))
        rng.shuffle(order)
        rankings.append(order)
    return rankings


def score(
    examples: list[dict], rankings: list[list[int]], ks: tuple[int, ...] = (1, 5, 10)
) -> dict[str, float]:
    per_query = []
    for example, ranking in zip(examples, rankings):
        relevant = {example["target_index"]}
        row = {"MRR": mrr(ranking, relevant)}
        for k in ks:
            row[f"NDCG@{k}"] = ndcg_at_k(ranking, relevant, k)
            row[f"Hit@{k}"] = hit_rate_at_k(ranking, relevant, k)
        per_query.append(row)
    return aggregate(per_query)


def run_evaluation(config: dict) -> dict[str, float]:
    examples = load_eval_split(Path(config["eval_file"]))
    if config.get("max_examples"):
        examples = examples[: config["max_examples"]]

    ranker = config.get("ranker", "model")
    if ranker == "model":
        rankings = rank_with_model(examples, config)
    elif ranker == "popularity":
        with open(config["popularity_file"]) as f:
            popularity = {int(k): v for k, v in json.load(f).items()}
        rankings = rank_with_popularity(examples, popularity)
    elif ranker == "random":
        rankings = rank_randomly(examples, config.get("seed", 42))
    else:
        raise ValueError(f"unknown ranker: {ranker!r}")

    metrics = score(examples, rankings, tuple(config.get("ks", (1, 5, 10))))
    print(f"\nResults ({ranker}, n={len(examples)}):")
    for name, value in sorted(metrics.items()):
        print(f"  {name:>10}: {value:.4f}")
    if config.get("output_file"):
        out = Path(config["output_file"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"ranker": ranker, "n": len(examples), **metrics}, indent=2))
        print(f"Saved to {out}")
    return metrics
