#!/usr/bin/env python
"""Run model inference over a dataset and log one JSON row per example.

Resumable: rows already present in the output file (matched by id + condition)
are skipped, so a crashed run can simply be restarted.

Each output row records the full spec required by the project brief:
  input, original prompt, system prompt, model output, correct answer,
  correctness, token-confidence signals, prompt variant, random seed,
  provisional failure category, and the run condition
  (baseline | prompt_optimized | lora).

Usage:
  python scripts/run_inference.py --data data/generated/dataset.jsonl \
      --out data/results/baseline.jsonl --condition baseline
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load_done_keys(path):
    """Resume key includes the full intervention fingerprint (model, adapter,
    seed, resolved system prompt) so re-runs under a changed intervention are
    NOT silently skipped as already-done."""
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done.add((row["id"], row["condition"], row.get("model"),
                              row.get("adapter"), row.get("seed"),
                              row.get("system_prompt")))
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/generated/dataset.jsonl")
    ap.add_argument("--out", default="data/results/baseline.jsonl")
    ap.add_argument("--condition", default="baseline",
                    help="run label, e.g. baseline | prompt_optimized | lora | regression_lora:negation")
    ap.add_argument("--model", default=None, help="override model name")
    ap.add_argument("--adapter", default=None, help="path to LoRA adapter")
    ap.add_argument("--system-prompt", default=None,
                    help="override system prompt (or path to a .txt file)")
    ap.add_argument("--system-prompt-map", default=None,
                    help="JSON file mapping variant -> system prompt (for per-variant optimized prompts)")
    ap.add_argument("--split", default=None, choices=[None, "train", "heldout"])
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--ids", nargs="+", default=None, help="only run these example ids")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from src.model.runner import ModelRunner, DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT
    from src.eval.evaluator import evaluate_response

    system_prompt = DEFAULT_SYSTEM_PROMPT
    if args.system_prompt:
        if os.path.exists(args.system_prompt):
            system_prompt = open(args.system_prompt).read().strip()
        else:
            system_prompt = args.system_prompt

    prompt_map = None
    if args.system_prompt_map:
        with open(args.system_prompt_map) as f:
            prompt_map = json.load(f)

    examples = []
    with open(args.data) as f:
        for line in f:
            examples.append(json.loads(line))

    if args.split:
        examples = [e for e in examples if e.get("split") == args.split]
    if args.variants:
        examples = [e for e in examples if e["variant"] in args.variants]
    if args.ids:
        wanted = set(args.ids)
        examples = [e for e in examples if e["id"] in wanted]
    if args.limit:
        examples = examples[: args.limit]

    def resolve_sp(ex):
        if prompt_map is not None:
            return prompt_map.get(ex["variant"], system_prompt)
        return system_prompt

    model_name = args.model or DEFAULT_MODEL
    done = load_done_keys(args.out)
    todo = [e for e in examples
            if (e["id"], args.condition, model_name, args.adapter, args.seed,
                resolve_sp(e)) not in done]
    print(f"{len(examples)} examples selected, {len(todo)} to run ({len(done)} already done)")
    if not todo:
        return

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    runner = ModelRunner(model_name=model_name, adapter_path=args.adapter)
    t_start = time.time()
    with open(args.out, "a") as out_f:
        for i, ex in enumerate(todo):
            sp = resolve_sp(ex)
            gen = runner.generate(
                ex["prompt"],
                system_prompt=sp,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
            )
            ev = evaluate_response(ex, gen.text)
            row = {
                "id": ex["id"],
                "condition": args.condition,
                "variant": ex["variant"],
                "difficulty": ex["difficulty"],
                "split": ex.get("split"),
                "seed": args.seed,
                "gen_seed": ex["seed"],
                "prompt": ex["prompt"],
                "system_prompt": sp,
                "model": model_name,
                "adapter": args.adapter,
                "output": gen.text,
                "mean_token_logprob": gen.mean_token_logprob,
                "min_token_logprob": gen.min_token_logprob,
                **ev,
                "timestamp": time.time(),
            }
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()
            if (i + 1) % 10 == 0 or i == len(todo) - 1:
                elapsed = time.time() - t_start
                print(f"  [{i+1}/{len(todo)}] {elapsed:.0f}s elapsed "
                      f"({elapsed/(i+1):.1f}s/example)")

    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
