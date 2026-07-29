# PinRec-LLM

**LLM ranking for recommendations** — instruction tuning (SFT), Direct Preference Optimization (DPO), and NDCG/MRR evaluation, end to end on a public benchmark.

An open-source pipeline that turns an off-the-shelf instruction LLM into a listwise recommendation ranker:

1. **Data** — builds per-user interaction sequences from MovieLens-1M with leave-one-out splits, and renders each ranking query as a chat prompt over a lettered candidate slate.
2. **SFT** — LoRA instruction tuning ([TRL `SFTTrainer`](https://huggingface.co/docs/trl)) toward rankings with the ground-truth next item first and the tail ordered by popularity.
3. **DPO** — preference optimization on (chosen, rejected) ranking pairs that differ only in where the ground-truth item lands, isolating exactly the top-rank behavior.
4. **Evaluation** — NDCG@k, MRR, and Hit@k over held-out test targets, with popularity and random baselines for reference.

```
history + candidate slate ──> LLM ──> "C > A > F > ..." ──> parse ──> NDCG@k / MRR / Hit@k
```

## Install

```bash
pip install -e .            # core (data prep, metrics, parsing — stdlib only)
pip install -e ".[train]"   # + torch / transformers / peft / trl for training & model eval
pip install -e ".[dev]"     # + pytest
```

## Quickstart

```bash
# 1. Download MovieLens-1M and build SFT / DPO / eval JSONL splits
pinrec prepare-data --slate-size 20

# 2. Instruction-tune with LoRA
pinrec train-sft --config configs/sft.yaml

# 3. DPO on ranking preference pairs (starts from the SFT adapter)
pinrec train-dpo --config configs/dpo.yaml

# 4. Evaluate — tuned model vs. baselines
pinrec evaluate --config configs/eval.yaml                 # tuned model
pinrec evaluate --config configs/eval.yaml --ranker popularity
pinrec evaluate --config configs/eval.yaml --ranker random
```

The default config uses `Qwen/Qwen2.5-1.5B-Instruct`, which trains comfortably on a single 24 GB GPU with LoRA; swap `model_name` in the configs for any chat model on the Hugging Face Hub. For a CPU-only smoke run, uncomment `max_examples` in the configs and use `--max-users 200` during data prep.

## Task formulation

Each query shows the user's recent history and a slate of `k` candidates (the held-out next item plus `k−1` sampled unseen negatives), lettered `A..T`:

```
The user has recently interacted with these items (oldest to newest):
1. Toy Story (1995) [Animation, Children's, Comedy]
...

Rank the following candidate items for this user:
A. Heat (1995) [Action, Crime, Thriller]
B. ...

Answer with the candidate letters from best to worst, separated by ' > '.
```

The model answers with an ordering like `C > A > F > ...`. The parser (`pinrec_llm/rank/ranker.py`) is robust to prose, repeated letters, and truncated lists — it always recovers a full permutation of the slate so metrics stay well-defined.

**DPO pair construction:** `chosen` puts the ground-truth item at rank 1; `rejected` demotes it into the bottom half of the slate while keeping everything else fixed. The preference signal therefore targets precisely the ranking behavior NDCG/MRR measure.

## Layout

```
src/pinrec_llm/
├── data/          # MovieLens download, prompts, SFT/DPO example builders, JSONL prep
├── train/         # sft.py (TRL SFTTrainer + LoRA), dpo.py (TRL DPOTrainer)
├── rank/          # generation -> ranking parser
├── eval/          # metrics (NDCG@k, MRR, Hit@k) + evaluation runner & baselines
└── cli.py         # `pinrec` entry point
configs/           # sft.yaml, dpo.yaml, eval.yaml
tests/             # pure-stdlib unit tests (no GPU / no downloads)
```

## Metrics

Implemented from scratch in `pinrec_llm/eval/metrics.py` (pure stdlib, unit-tested):

- **NDCG@k** — graded or binary relevance, `(2^rel − 1) / log2(rank + 1)` gains
- **MRR** — reciprocal rank of the first relevant item
- **Hit@k** — whether the ground-truth item appears in the top k

## Tests

```bash
pytest -v
```

Tests cover the metrics, prompt formatting, slate/teacher-ranking/DPO-pair construction, and output parsing — all dependency-free, run in CI on Python 3.10 and 3.12.

## License

MIT
