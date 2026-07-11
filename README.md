# Prompt Optimization vs. LoRA — Correction Study

Pilot infrastructure for the external-vs-internal correction study: given a
language-model failure, is it better fixed by changing the *context* around a
frozen model (prompt optimization) or by changing the *model* (LoRA)?

This repo implements a reproducible pipeline that compares **original
model** vs **prompt-optimized** vs **LoRA-adapted** on a controlled task
family with interpretable failure categories, plus a second phase that
collects behavioral and mechanistic evidence on each failure and pilots a
diagnostic router that predicts which intervention will fix it.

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
src/tasks/paraphrase.py    paraphrase renderer (behavioral stability probing)
src/model/runner.py        model wrapper: deterministic generate + token logprobs
src/eval/evaluator.py      answer extraction, format checking, provisional failure categories
src/external/critic.py     structured critic (diagnosis, revised prompt, predicted level, confidence)
src/internal/targets.py    supervised correction targets from problem specs
src/pipeline/              diagnostic router feature/label plumbing
scripts/generate_data.py   build dataset with train/heldout splits
scripts/run_inference.py   resumable inference + full logging (one JSON row per example)
scripts/rerun_failures.py  re-run failures across seeds/temperatures (stability probing)
scripts/optimize_prompts.py  external correction loop -> optimized_prompts.json + critic_log.jsonl
scripts/train_lora.py      internal correction: per-cluster LoRA adapter + cost metadata
scripts/run_comparison.py  orchestrates held-out + regression evals for all conditions
scripts/collect_behavioral.py  behavioral probes on baseline failures (paraphrase/seed/fewshot sensitivity)
scripts/collect_mechanistic.py residual-stream gradient evidence per failure (loss, peak layer, grad norms)
scripts/activation_patching.py failed->successful activation patching, layer-by-layer recovery search
scripts/train_router.py    diagnostic router: predicts which intervention fixes a failure, LOO CV
scripts/gpu_queue.sh       serial GPU queue: comparison -> behavioral -> mechanistic -> patching (resumable)
scripts/aggregate.py       quick accuracy tables from any result files
scripts/report.py          final markdown comparison report (with McNemar significance)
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

# 7. behavioral evidence on baseline failures
python scripts/collect_behavioral.py --failures-only

# 8. mechanistic evidence (residual-stream gradients)
python scripts/collect_mechanistic.py

# 9. activation patching (capped pairs)
python scripts/activation_patching.py --max-pairs 30

# 10. diagnostic router
python scripts/train_router.py
```

After LoRA training (step 4), `scripts/gpu_queue.sh` runs steps 5, 7, 8, 9
serially in one shot and is safe to re-run — every stage resumes from
whatever's already in `data/results/`.

Every inference row logs: input, prompt, system prompt, model output, gold
answer, correctness (strict = numeric + format), token logprob confidence,
variant, seed, provisional failure category, condition, adapter/model
identifiers, timestamp. All runs are append-only JSONL and resumable.

## Results (week one)

Full tables and analysis: [`data/reports/comparison.md`](data/reports/comparison.md),
[`data/reports/analysis_addendum.md`](data/reports/analysis_addendum.md),
[`data/reports/router.md`](data/reports/router.md). Headline held-out
accuracy (strict: number + format), n=15 per cell:

| variant | baseline | prompt-optimized | LoRA |
|---|---|---|---|
| base | 0.867 | – | 0.867 |
| combined | 0.000 | – | 0.000 |
| irrelevant_information | 0.800 | 0.400 | 0.733 |
| multiple_operations | 0.667 | 0.867 | 0.933 |
| negation | 0.600 | – | 0.333 |
| output_constraints | 0.067 | – | 0.267 |
| reordered_facts | 0.800 | 0.533 | 1.000 |
| unusual_formatting | 0.733 | – | 0.733 |

All numbers were independently recomputed from the raw result files and
every anomaly diagnosis below was adversarially verified (see the addendum
for the full methodology and evidence trail). At n=15 per cell, the unpaired
minimum detectable effect is ~47 points — treat unstarred deltas as
inconclusive, not as evidence of no effect.

- **The one paired-significant finding is negative for prompt optimization**:
  the critic-accepted `irrelevant_information` prompt hurt heldout accuracy,
  0.800 → 0.400 (exact McNemar p = 0.031). Cause: the critic's acceptance
  rule takes any train-split improvement with no margin or validation split,
  so it overfits the 15 train examples — `reordered_facts` was accepted on a
  **+1/15** margin driven by baseline train-split noise, not a real fix.
  `multiple_operations` is the one variant that genuinely generalized under
  prompt optimization (+0.200).
- **LoRA's failure mode is behavioral template overfitting, not a training
  bug**: the `negation` adapter (2 training examples) learned to apply
  operations the prompt says didn't happen, hurting its own variant
  (0.600 → 0.333); the `irrelevant_information` adapter learned an
  unconditional "discard this fact" policy that deletes real operations when
  applied out-of-scope to the distractor-free `base` variant (0.867 → 0.533).
- **`combined` (5 stacked perturbations) is genuinely hard, not a pipeline
  artifact** — 0.000 heldout under both interventions, verified against the
  evaluator and gold answers (baseline train accuracy is actually 0.200,
  proving the task is solvable and scored correctly).
- **Diagnostic router pilot**: on the 11 failures labeled under both
  interventions, behavioral features (paraphrase/seed/few-shot sensitivity)
  route which intervention will fix a failure far better than mechanistic
  summary features do at this scale — depth-2 tree 0.909 / logistic
  regression 0.818 leave-one-out accuracy vs. 0.636 always-LoRA baseline,
  while mechanistic features alone score below the baseline. n=11, so
  directional only — see `router.md` for the full ablation table.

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
