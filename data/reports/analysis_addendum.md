# Week-one analysis addendum: verification and diagnosis of the comparison results

Companion to `comparison.md` (2026-07-10). Every number in that report was
independently recomputed from the raw JSONL files and matched exactly; the
evaluator was re-run on all stored `combined` outputs and reproduced every
correctness flag. Each diagnosis below was produced by one investigation and
then independently re-derived by an adversarial reviewer instructed to refute
it; all three survived with every load-bearing number reproducing.

## 1. Statistics: what n=15 can and cannot support

- Unpaired (Fisher exact) tests cannot resolve anything at this sample size:
  the minimum detectable effect for 15-vs-15 proportions (α=0.05, power 0.8)
  is **~47 percentage points**. None of the 21 headline/regression deltas is
  unpaired-significant. Non-significance here is *inconclusive*, not evidence
  of no effect.
- The paired structure (same 15 problems under both conditions) is much
  sharper. Exact McNemar on the four key comparisons:
  - **irrelevant_information prompt drop 0.800→0.400: p = 0.031** (6
    correct→wrong, 0 wrong→correct) — the one statistically supported claim
    in the study so far, and it is a *negative* result for prompt optimization.
  - reordered_facts prompt drop: p = 0.125 (4→0). negation LoRA drop:
    p = 0.289 (6→2). irrelevant_information-LoRA regression on base:
    p = 0.125 (6→1). Suggestive, not individually significant.
- `comparison.md` now carries McNemar columns; treat unstarred deltas as noise
  until n grows.

## 2. Why prompt optimization hurt 2 of its 3 variants (verified, not a bug)

**Root cause: the critic loop overfits 15 train examples through a no-margin
acceptance rule, and the accepted prompts are rigid procedural scaffolds that
misdirect a 1.5B model.**

- `scripts/optimize_prompts.py:176` accepts any candidate with
  `acc > best_acc` — no margin, no validation split. reordered_facts was
  accepted on a **+1/15 margin** (0.533 vs baseline-train 0.467). Its prompt
  scores 0.533 on *both* splits — uniformly worse than the model's natural
  chain-of-thought (0.800 heldout); it "won" only because baseline train-split
  accuracy is noise-depressed (0.467 train vs 0.800 heldout, identical
  difficulty mix). This is selection on split noise, not generalization gap.
- Mechanism, visible in outputs: the irrelevant_information prompt's two-pass
  FILTER/COMPUTE procedure with "apply ALL items in the list" makes the model
  fold distractors into the arithmetic (id 3_0016: gold 86, answered 185 after
  adding a friend's oranges and notebooks) and drop real operations
  (id 2_0024: gold 436, stopped before "multiplied by 2", answered 218). The
  reordered_facts relabel-by-position recipe shifts ordinal labels and drops
  operations (id 4_0017: gold 118, dropped "Third, gives away 47", answered 165).
- All 10 correct→wrong flips are numeric failures with `format_ok=True`; the
  recorded system prompts are byte-identical to `optimized_prompts.json`;
  decoding is greedy. Format breakage, harness bugs, and sampling noise are
  ruled out.
- multiple_operations (+0.200, 1 flip / 4 rescues) genuinely generalized — its
  accepted prompt was also the least procedural of the three.

**Recommended fixes before the next critic run** (not applied — experiment
design is a joint decision): require a minimum acceptance margin (≥3/15) or a
binomial test; hold out a validation subset inside the train split; compare
candidate vs baseline on the same split; steer the critic away from rigid
multi-pass scaffolds for small models.

## 3. combined = 0.000 is genuine difficulty, not an artifact (verified)

- The task is solvable and correctly scored: gold answers re-verified for all
  30 combined examples (twice — from the spec and by re-parsing the rendered
  prompt text); the evaluator re-run reproduces every stored flag; and
  **baseline combined train accuracy is actually 3/15 = 0.200**, proving the
  evaluator can pass combined. Only heldout is 0/15.
- The heldout failure is numeric, not format: baseline numeric_correct 1/15
  (that one row broke format), LoRA 0/15 with format_ok 12/15. The model
  drops or mis-orders operations under the 5-way stacked perturbation; the
  LoRA learned the canonical solution *style* and degenerates into repetition
  loops on heldout ("The fact about keys is irrelevant... so I ignore it" ×10).
- The 3167s training wall-clock is contention (other GPU jobs ran
  concurrently; steps=48 is exactly 12 examples × 8 epochs / batch 2, no
  retries; adapter mtimes reconcile). Affects wall-clock only, never scores.
  The exact attribution of the slowdown (contention vs memory pressure vs
  thermal) is under-determined; the conclusion doesn't depend on it.

## 4. LoRA anomalies are behavioral template overfitting (verified, not a code bug)

Adapters train only on baseline train-split failures (2–12 examples, 8
epochs) against programmatic "canonical worked solution" targets whose style
is foreign to the model. Two consequences, both verified at the flip level:

- **Negation adapter (2 examples) hurts its own variant (0.600→0.333)**: it
  memorized the terse apply-every-line pattern but not the conditional skip
  rule — 6 heldout outputs now *apply* the negated operation the baseline
  correctly skipped (id 3_0022: prompt says he does "NOT receive 18 more
  beads"; adapter output computes "42 + 18 = 60"). Both of its training
  examples had the negated op in final position; heldout negated ops appear
  anywhere.
- **irrelevant_information adapter is the most damaging out-of-scope
  (base 0.867→0.533)**: every training target contains "The fact about X is
  irrelevant..., so I ignore it", and the adapter fires that policy
  unconditionally — on distractor-free base problems, 15/15 regression outputs
  adopt the canonical style and 9/15 declare *real* operations irrelevant and
  delete them (id 3_0019: "The fact about the coins being multiplied by 2 is
  irrelevant... so I ignore it" — a real multiply, gold 214, answered 95).
  The same over-triggering is why it doesn't help its own variant either.
- Ruled out by direct re-derivation: label errors in `src/internal/targets.py`
  (targets re-generated and checked against gold) and train/inference template
  mismatch (`train_lora.py` uses the identical system prompt +
  `apply_chat_template(add_generation_prompt=True)` as `src/model/runner.py`).
- Damage tracks the *learned behavior*, not adapter dose: combined
  (12 ex/48 steps) and reordered_facts (8 ex/32 steps) cost the base variant
  little (0.800/0.867) while irrelevant_information (7 ex/32 steps) is
  destructive — "ignore facts" is simply a dangerous policy to over-trigger.

**Recommended fixes for the next training round** (not applied): mix
baseline-correct and contrastive base-variant examples into adapter training
so the special behavior has negative examples; replace the foreign canonical
template with style-matched targets (e.g. model-generated correct rationales);
equalize training dose across adapters instead of scaling steps with failure
count (currently confounds dose with variant difficulty).

## 5. Reporting-code changes made alongside this addendum

- `report.py`: exact-McNemar p columns in the headline and regression tables;
  label taxonomy now distinguishes *harmful* interventions from no-ops
  (negation LoRA and the two harmful prompts were previously labeled like
  untested/no-op cases); near-ceiling rule lowered to a reachable 0.85 so the
  base control is no longer labeled an unresolved failure family; critic-table
  rows without an accepted round are marked as such; cost table warns that
  wall-clock is contention-contaminated.
- `aggregate.py`: `--split` filter (its by-condition table previously mixed
  baseline train rows into comparisons against heldout-only conditions,
  understating every delta); non-eval rows (critic log, behavioral probes) no
  longer collapse into a spurious `None` condition group.
- Known latent risks left as-is (documented for later): `report.py` trusts
  that intervention files contain only heldout rows; `run_inference.py`
  `--system-prompt-map` silently falls back to the default prompt for unmapped
  variants; `report.py` and `aggregate.py` dedup keys diverge if multi-seed
  runs are ever appended to one file.

## 6. Router pilot (phase-2 evidence, added after queue completion)

Behavioral and mechanistic evidence was collected for all 94 baseline
failures; activation patching ran on 30 capped failed→successful pairs. The
diagnostic router (`train_router.py`, LOO CV, full table in
`data/reports/router.md`) trains on the 11 failures evaluated under *both*
interventions (only the 3 prompt-tested variants can be labeled). Label
construction was hand-verified against the stage-1 flip counts: 5 lora-only,
4 either, 2 neither, **0 prompt-only** — no failure in this set was fixed by
the prompt but not by LoRA.

- Behavioral features route best: depth-2 tree 0.909 / logreg 0.818 LOO
  accuracy vs 0.636 majority baseline; the single paraphrase-sensitivity
  threshold alone gets 0.727.
- Mechanistic summary features carry no routing signal at this scale
  (0.273–0.455, below majority) and *dilute* the behavioral signal when
  concatenated (0.636–0.727).
- Caveats: n=11 makes every number here directional only (0.909 = 10/11); the
  labeled set exists only for variants where the critic produced an accepted
  prompt, so "prompt-fixable" coverage is biased toward critic-tractable
  families. Growing the labeled set (larger heldout n, prompt runs for all
  variants even with unaccepted prompts) is prerequisite to any real router
  claim.

## 7. What this means for the study's core question

Week-one answer shape: the external/internal split is showing *asymmetry of
failure modes* rather than a clean capability ordering. Prompt optimization's
failure mode is silent overfitting at tiny n (accepted prompts that hurt);
micro-LoRA's failure mode is behavioral over-triggering (policies fired
unconditionally, including out-of-scope damage). multiple_operations is the
one family both interventions reliably improve; combined remains uncorrected
by either. The diagnostic-router premise — that failures differ in which
intervention level they need — is so far consistent with the data, but no
per-family claim except the irrelevant_information prompt *harm* is yet
statistically supported. Raising n per cell (e.g. 30 heldout) is the single
highest-leverage change for week two.
