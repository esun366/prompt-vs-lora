#!/usr/bin/env python
"""External correction baseline: TextGrad-style system-prompt optimization.

For each failure family (prompt variant) that has failures in the baseline
results:
  1. show the failures to the critic LLM;
  2. receive a structured diagnosis + revised system prompt;
  3. rerun the frozen model on that variant's TRAIN examples with the new prompt;
  4. keep the best prompt found within the budget (default 3 critic rounds);
  5. write the winning prompt map + full critic log for later held-out eval.

The model itself is never modified. Held-out evaluation and regression checks
are done separately by run_inference.py using --system-prompt-map.

Usage:
  python scripts/optimize_prompts.py \
      --baseline data/results/baseline.jsonl \
      --data data/generated/dataset.jsonl \
      --out-map data/results/optimized_prompts.json \
      --log data/results/critic_log.jsonl --budget 3
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def evaluate_prompt(runner, examples, system_prompt, evaluate_response, max_new_tokens=256):
    n_correct = 0
    rows = []
    for ex in examples:
        gen = runner.generate(ex["prompt"], system_prompt=system_prompt, max_new_tokens=max_new_tokens)
        ev = evaluate_response(ex, gen.text)
        n_correct += int(ev["correct"])
        rows.append({"id": ex["id"], **ev})
    return n_correct / len(examples) if examples else 0.0, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="data/results/baseline.jsonl")
    ap.add_argument("--data", default="data/generated/dataset.jsonl")
    ap.add_argument("--out-map", default="data/results/optimized_prompts.json")
    ap.add_argument("--log", default="data/results/critic_log.jsonl")
    ap.add_argument("--budget", type=int, default=3, help="critic rounds per variant")
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--min-failures", type=int, default=2,
                    help="skip variants with fewer train-split failures than this")
    ap.add_argument("--backend", default=None, choices=[None, "claude-cli", "anthropic-sdk"])
    args = ap.parse_args()

    from src.model.runner import ModelRunner, DEFAULT_SYSTEM_PROMPT
    from src.eval.evaluator import evaluate_response
    from src.external.critic import run_critic

    # index dataset
    dataset = {}
    with open(args.data) as f:
        for line in f:
            ex = json.loads(line)
            dataset[ex["id"]] = ex

    # collect baseline failures on the train split, grouped by variant
    failures_by_variant = defaultdict(list)
    train_examples_by_variant = defaultdict(list)
    for ex in dataset.values():
        if ex.get("split") == "train":
            train_examples_by_variant[ex["variant"]].append(ex)

    with open(args.baseline) as f:
        for line in f:
            row = json.loads(line)
            ex = dataset.get(row["id"])
            if ex is None or ex.get("split") != "train":
                continue
            if not row.get("correct"):
                failures_by_variant[row["variant"]].append(row)

    variants = args.variants or sorted(failures_by_variant.keys())
    variants = [v for v in variants if len(failures_by_variant.get(v, [])) >= args.min_failures]
    print(f"variants to optimize: {variants}")
    for v in variants:
        print(f"  {v}: {len(failures_by_variant[v])} train failures")

    if not variants:
        print("nothing to optimize")
        return

    runner = ModelRunner()

    # resume support: load an existing prompt map if present
    prompt_map = {}
    if os.path.exists(args.out_map):
        with open(args.out_map) as f:
            prompt_map = json.load(f)

    # per-round resume: replay the critic log so completed rounds are not
    # re-run (and not re-billed) after a crash or quota outage mid-variant
    logged_rounds = defaultdict(dict)
    if os.path.exists(args.log):
        with open(args.log) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    logged_rounds[r["variant"]][r["round"]] = r
                except (json.JSONDecodeError, KeyError):
                    continue

    log_dir = os.path.dirname(args.log)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    log_f = open(args.log, "a")

    consecutive_critic_failures = 0

    for variant in variants:
        if variant in prompt_map:
            print(f"[{variant}] already optimized, skipping")
            continue
        train_examples = train_examples_by_variant[variant]
        failures = failures_by_variant[variant]
        prev = logged_rounds.get(variant, {})

        if prev:
            base_acc = next(iter(prev.values()))["baseline_train_accuracy"]
            print(f"[{variant}] resuming: {len(prev)} logged rounds, baseline {base_acc:.3f}")
        else:
            base_acc, _ = evaluate_prompt(runner, train_examples, DEFAULT_SYSTEM_PROMPT, evaluate_response)
            print(f"[{variant}] baseline train accuracy: {base_acc:.3f}")

        best_prompt = DEFAULT_SYSTEM_PROMPT
        best_acc = base_acc
        history = []
        for _, r in sorted(prev.items()):
            cand = r["proposed_system_prompt"].strip()
            history.append({"system_prompt": cand, "train_accuracy": r["train_accuracy"]})
            if r["train_accuracy"] > best_acc:
                best_acc = r["train_accuracy"]
                best_prompt = cand

        for round_i in range(len(prev), args.budget):
            if best_acc == 1.0:
                break
            t0 = time.time()
            try:
                critique = run_critic(
                    failures, best_prompt, variant, history=history, backend=args.backend
                )
                consecutive_critic_failures = 0
            except Exception as e:
                consecutive_critic_failures += 1
                print(f"[{variant}] round {round_i}: critic error: {e}")
                if consecutive_critic_failures >= 3:
                    print("3 consecutive critic failures — aborting run "
                          "(likely quota/auth outage). Re-run later to resume.")
                    log_f.close()
                    sys.exit(2)
                time.sleep(20)
                continue

            candidate = critique["proposed_system_prompt"].strip()
            acc, _ = evaluate_prompt(runner, train_examples, candidate, evaluate_response)
            dt = time.time() - t0
            print(f"[{variant}] round {round_i}: train acc {acc:.3f} "
                  f"(best {best_acc:.3f}) [{dt:.0f}s] conf={critique.get('confidence')}")

            log_f.write(json.dumps({
                "variant": variant,
                "round": round_i,
                "train_accuracy": acc,
                "baseline_train_accuracy": base_acc,
                "accepted": acc > best_acc,
                **critique,
                "timestamp": time.time(),
            }) + "\n")
            log_f.flush()

            history.append({"system_prompt": candidate, "train_accuracy": acc})
            if acc > best_acc:
                best_acc = acc
                best_prompt = candidate

        # only save prompts that actually improved on the train split;
        # unimproved variants stay out of the map so a later run can retry
        if best_acc > base_acc:
            prompt_map[variant] = best_prompt
            with open(args.out_map, "w") as f:
                json.dump(prompt_map, f, indent=2)
            print(f"[{variant}] final: {best_acc:.3f} (baseline {base_acc:.3f}) -> saved")
        else:
            print(f"[{variant}] no improvement over baseline ({base_acc:.3f}); "
                  f"not saving (will retry on next run)")

    log_f.close()
    print(f"done -> {args.out_map}")


if __name__ == "__main__":
    main()
