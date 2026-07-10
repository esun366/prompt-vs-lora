#!/usr/bin/env python
"""Re-run only the examples that failed in a previous result file.

Useful for (a) checking failure stability across seeds, and (b) re-evaluating
failures under a new condition (adapter / optimized prompt).

Usage:
  # re-run baseline failures with sampling at 3 seeds to test stability
  python scripts/rerun_failures.py --results data/results/baseline.jsonl \
      --data data/generated/dataset.jsonl --seeds 1 2 3 --temperature 0.7 \
      --out data/results/failure_stability.jsonl
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="previous results jsonl")
    ap.add_argument("--data", default="data/generated/dataset.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--condition", default="rerun")
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--system-prompt", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    from src.model.runner import ModelRunner, DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT
    from src.eval.evaluator import evaluate_response

    failed_ids = set()
    with open(args.results) as f:
        for line in f:
            row = json.loads(line)
            if not row.get("correct"):
                failed_ids.add(row["id"])
    print(f"{len(failed_ids)} failed examples in {args.results}")

    examples = []
    with open(args.data) as f:
        for line in f:
            ex = json.loads(line)
            if ex["id"] in failed_ids:
                examples.append(ex)

    system_prompt = args.system_prompt or DEFAULT_SYSTEM_PROMPT

    # resume/dedup: skip (id, condition, seed) rows already present in --out
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done.add((row["id"], row["condition"], row["seed"]))
                except (json.JSONDecodeError, KeyError):
                    continue

    runner = ModelRunner(model_name=args.model or DEFAULT_MODEL, adapter_path=args.adapter)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "a") as out_f:
        for seed in args.seeds:
            for i, ex in enumerate(examples):
                if (ex["id"], args.condition, seed) in done:
                    continue
                gen = runner.generate(
                    ex["prompt"],
                    system_prompt=system_prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    seed=seed,
                )
                ev = evaluate_response(ex, gen.text)
                row = {
                    "id": ex["id"],
                    "condition": args.condition,
                    "variant": ex["variant"],
                    "difficulty": ex["difficulty"],
                    "split": ex.get("split"),
                    "seed": seed,
                    "temperature": args.temperature,
                    "prompt": ex["prompt"],
                    "system_prompt": system_prompt,
                    "model": args.model or DEFAULT_MODEL,
                    "adapter": args.adapter,
                    "output": gen.text,
                    "mean_token_logprob": gen.mean_token_logprob,
                    "min_token_logprob": gen.min_token_logprob,
                    **ev,
                    "timestamp": time.time(),
                }
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
            print(f"seed {seed}: done ({len(examples)} examples)")

    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
