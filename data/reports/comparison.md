# Week-one comparison: original vs prompt-optimized vs LoRA

## Held-out accuracy by failure family (strict: number + format)

| variant | baseline | prompt-optimized | LoRA | Δ prompt | p (prompt) | Δ LoRA | p (LoRA) |
|---|---|---|---|---|---|---|---|
| base | 0.867 (n=15) | - | 0.867 (n=15) | - | - | +0.000 | 1.000 (1→1) |
| combined | 0.000 (n=15) | - | 0.000 (n=15) | - | - | +0.000 | 1.000 (0→0) |
| irrelevant_information | 0.800 (n=15) | 0.400 (n=15) | 0.733 (n=15) | -0.400* | 0.031 (6→0) | -0.067 | 1.000 (2→1) |
| multiple_operations | 0.667 (n=15) | 0.867 (n=15) | 0.933 (n=15) | +0.200 | 0.375 (1→4) | +0.267 | 0.219 (1→5) |
| negation | 0.600 (n=15) | - | 0.333 (n=15) | - | - | -0.267 | 0.289 (6→2) |
| output_constraints | 0.067 (n=15) | - | 0.267 (n=15) | - | - | +0.200 | 0.375 (1→4) |
| reordered_facts | 0.800 (n=15) | 0.533 (n=15) | 1.000 (n=15) | -0.267 | 0.125 (4→0) | +0.200 | 0.250 (0→3) |
| unusual_formatting | 0.733 (n=15) | - | 0.733 (n=15) | - | - | +0.000 | 1.000 (0→0) |

p = exact McNemar test paired by example id, shown as p (correct→wrong flips → wrong→correct flips); * = p < 0.05. At n=15 per cell the unpaired minimum detectable effect is ~47 points, so unstarred deltas are inconclusive, not evidence of no effect.

Overall baseline held-out accuracy: **0.567** (120 examples)

## Baseline failure categories (held-out)

- wrong_answer_arithmetic: 47
- wrong_answer_order: 3
- format_violation: 2

## Regression: interventions applied out-of-scope (base variant held-out)

Baseline accuracy on base variant: 0.867

| intervention | base-variant accuracy | Δ vs baseline | p |
|---|---|---|---|
| regression_lora:combined | 0.800 (n=15) | -0.067 | 1.000 (2→1) |
| regression_lora:irrelevant_information | 0.533 (n=15) | -0.333 | 0.125 (6→1) |
| regression_lora:multiple_operations | 0.933 (n=15) | +0.067 | 1.000 (0→1) |
| regression_lora:negation | 0.800 (n=15) | -0.067 | 1.000 (3→2) |
| regression_lora:output_constraints | 0.867 (n=15) | +0.000 | 1.000 (1→1) |
| regression_lora:reordered_facts | 0.867 (n=15) | +0.000 | 1.000 (1→1) |
| regression_lora:unusual_formatting | 0.800 (n=15) | -0.067 | 1.000 (1→0) |
| regression_prompt:irrelevant_information | 0.800 (n=15) | -0.067 | 1.000 (2→1) |
| regression_prompt:multiple_operations | 0.867 (n=15) | +0.000 | 1.000 (1→1) |
| regression_prompt:reordered_facts | 0.733 (n=15) | -0.133 | 0.625 (3→1) |

## Provisional empirical intervention labels

Rule: held-out Δ >= +0.10 counts as improvement, Δ <= -0.10 as harmful; baseline >= 0.85 is treated as near-ceiling. Labels are descriptive — with n=15 most deltas are not individually significant (see p columns above).

| variant | label |
|---|---|
| base | no meaningful failure at baseline (near ceiling) |
| combined | internal tested, not reliable; external not yet tested |
| irrelevant_information | unresolved (external harmful, internal not reliable) |
| multiple_operations | correctable by either |
| negation | internal harmful; external not yet tested |
| output_constraints | internally correctable |
| reordered_facts | internally correctable; optimized prompt harmful |
| unusual_formatting | internal tested, not reliable; external not yet tested |

## Critic predictions vs observed outcomes

| variant | critic predicted level | confidence | prompt fixed it? |
|---|---|---|---|
| base | mixed (last round; no accepted prompt — rounds may disagree) | 0.55 | - |
| combined | mixed (last round; no accepted prompt — rounds may disagree) | 0.4 | - |
| irrelevant_information | mixed | 0.4 | no |
| multiple_operations | mixed | 0.55 | yes |
| negation | external (last round; no accepted prompt — rounds may disagree) | 0.55 | - |
| output_constraints | mixed (last round; no accepted prompt — rounds may disagree) | 0.45 | - |
| reordered_facts | mixed | 0.35 | no |
| unusual_formatting | mixed (last round; no accepted prompt — rounds may disagree) | 0.5 | - |

## LoRA training cost

| variant | train examples | steps | trainable params | wall-clock (s) |
|---|---|---|---|---|
| base | 2 | 8 | 9,232,384 | 10 |
| combined | 12 | 48 | 9,232,384 | 3167 |
| irrelevant_information | 7 | 32 | 9,232,384 | 754 |
| multiple_operations | 3 | 16 | 9,232,384 | 18 |
| negation | 2 | 8 | 9,232,384 | 14 |
| output_constraints | 6 | 24 | 9,232,384 | 30 |
| reordered_facts | 8 | 32 | 9,232,384 | 45 |
| unusual_formatting | 2 | 8 | 9,232,384 | 11 |

Wall-clock is not comparable across adapters: runs that shared the GPU with other jobs (combined, irrelevant_information) are inflated by MPS contention — compare steps instead.
