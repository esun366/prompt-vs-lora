# When Is Prompt Optimization Enough? — Week-One Pipeline

Pilot infrastructure for the external-vs-internal correction study: given a
language-model failure, is it better fixed by changing the *context* around a
frozen model (prompt optimization) or by changing the *model* (LoRA)?

This repo implements the week-one deliverable: a reproducible pipeline that
compares **original model** vs **prompt-optimized** vs **LoRA-adapted** on a
controlled task family with interpretable failure categories.

## Fixed experimental choices

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` — HF-compatible, hidden-state and
  gradient access verified (29 hidden-state layers), LoRA-supported via peft,
  greedy decoding for reproducible inference, small enough for many repeated
  trials on a 16GB M-series Mac (MPS). Fixed for the first month.
- **Task family:** controlled arithmetic word problems, generated from
  templates with exact ground truth. Difficulty = number of chained
  operations. Eight variants implement the manipulation axes:
  `base`, `irrelevant_information`, `negation`, `multiple_operations`,
  `unusual_formatting` (number words, odd layout), `reordered_facts`
  (ordinal markers out of order), `output_constraints` (mechanically checked
  format requirements), `combined`.
- **External intervention:** TextGrad-style loop. A critic LLM (Claude, via
  the `claude` CLI or the Anthropic SDK) sees a family of failures and
  proposes a revised **system prompt** for the frozen model; task prompts are
  never edited. Best-of-N under a fixed budget, scored on the train split.
- **Internal intervention:** one LoRA adapter (r=8) per failure cluster
  (= variant), trained on canonical worked solutions **constructed
  programmatically from the generator's spec** — no human labels, no
  distillation. The system prompt stays fixed at the baseline default so the
  two intervention levels stay separable.

## Layout

```
src/tasks/arithmetic.py    task generator (variants, difficulty, seeded)
src/model/runner.py        model wrapper: deterministic generate + token logprobs
src/eval/evaluator.py      answer extraction, format checking, provisional failure categories
src/external/critic.py     structured critic (diagnosis, revised prompt, predicted level, confidence)
src/internal/targets.py    supervised correction targets from problem specs
scripts/generate_data.py   build dataset with train/heldout splits
scripts/run_inference.py   resumable inference + full logging (one JSON row per example)
scripts/rerun_failures.py  re-run failures across seeds/temperatures (stability probing)
scripts/optimize_prompts.py  external correction loop -> optimized_prompts.json + critic_log.jsonl
scripts/train_lora.py      internal correction: per-cluster LoRA adapter + cost metadata
scripts/run_comparison.py  orchestrates held-out + regression evals for all conditions
scripts/aggregate.py       quick accuracy tables from any result files
scripts/report.py          final markdown comparison report
```

## Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export HF_HOME="$(pwd)/data/hf_cache"   # keep model weights inside the project

# 1. data (240 examples: 8 variants x 30, split 15 train / 15 heldout each)
python scripts/generate_data.py --n-per-variant 30 --base-seed 42

# 2. baseline
python scripts/run_inference.py --out data/results/baseline.jsonl --condition baseline
python scripts/aggregate.py data/results/baseline.jsonl

# 3. external correction (needs `claude` CLI or ANTHROPIC_API_KEY)
python scripts/optimize_prompts.py --budget 3

# 4. internal correction (one adapter per variant that has train failures)
python scripts/train_lora.py --variant negation --out-dir data/adapters/negation
# ... repeat per failing variant

# 5. three-way held-out comparison + out-of-scope regression checks
python scripts/run_comparison.py

# 6. report
python scripts/report.py
```

Every inference row logs: input, prompt, system prompt, model output, gold
answer, correctness (strict = numeric + format), token logprob confidence,
variant, seed, provisional failure category, condition, adapter/model
identifiers, timestamp. All runs are append-only JSONL and resumable.

## Logged failure categories (provisional)

Assigned mechanically from the observable mismatch; the *empirical*
intervention labels (externally/internally correctable, either, unresolved)
come from intervention outcomes, per the project docs:

- `format_violation` — right number, violated an explicit output constraint
- `wrong_answer_negation` — answer matches the counterfactual where the
  negated event happened (model executed the negated op)
- `wrong_answer_distractor` — answer explainable by folding in a distractor
  quantity
- `wrong_answer_order` — wrong on a reordered-facts example
- `wrong_answer_arithmetic` — wrong number, no structural explanation
- `no_answer` — no parsable number

## Reference docs

- "When Is Prompt Optimization Enough?" (project proposal)
- "Mechanistically Grounded Textual Gradients" (companion proposal)
- TextGrad: https://arxiv.org/abs/2406.07496
- Activation patching best practices: https://arxiv.org/abs/2309.16042
