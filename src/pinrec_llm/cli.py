"""pinrec CLI: prepare-data, train-sft, train-dpo, evaluate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_config(path: str) -> dict:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def cmd_prepare_data(args: argparse.Namespace) -> None:
    from pinrec_llm.data.movielens import build_dataset
    from pinrec_llm.data.prepare import prepare

    counts = prepare(
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        slate_size=args.slate_size,
        max_users=args.max_users,
        seed=args.seed,
    )
    # Persist popularity for the popularity baseline ranker.
    dataset = build_dataset(Path(args.data_dir))
    with open(Path(args.out_dir) / "popularity.json", "w") as f:
        json.dump(dict(dataset.item_popularity), f)
    print(f"Wrote {counts} examples to {args.out_dir}")


def cmd_train_sft(args: argparse.Namespace) -> None:
    from pinrec_llm.train.sft import train_sft

    train_sft(_load_config(args.config))


def cmd_train_dpo(args: argparse.Namespace) -> None:
    from pinrec_llm.train.dpo import train_dpo

    train_dpo(_load_config(args.config))


def cmd_evaluate(args: argparse.Namespace) -> None:
    from pinrec_llm.eval.evaluate import run_evaluation

    config = _load_config(args.config)
    if args.ranker:
        config["ranker"] = args.ranker
    run_evaluation(config)


def main() -> None:
    parser = argparse.ArgumentParser(prog="pinrec", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-data", help="Download MovieLens-1M and build JSONL splits")
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--slate-size", type=int, default=20)
    p.add_argument("--max-users", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_prepare_data)

    p = sub.add_parser("train-sft", help="Instruction-tune with LoRA (TRL SFTTrainer)")
    p.add_argument("--config", default="configs/sft.yaml")
    p.set_defaults(func=cmd_train_sft)

    p = sub.add_parser("train-dpo", help="DPO preference optimization (TRL DPOTrainer)")
    p.add_argument("--config", default="configs/dpo.yaml")
    p.set_defaults(func=cmd_train_dpo)

    p = sub.add_parser("evaluate", help="Evaluate a ranker with NDCG@k / MRR / Hit@k")
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--ranker", choices=["model", "popularity", "random"], default=None)
    p.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
