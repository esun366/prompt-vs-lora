#!/usr/bin/env python
"""Orchestrate the full three-way comparison on the held-out split.

Conditions:
  baseline          - default system prompt, no adapter (from baseline.jsonl)
  prompt_optimized  - per-variant optimized system prompts, frozen weights
  lora              - per-variant adapters, default system prompt

Also runs regression checks: each intervention applied OUT of scope
(on the 'base' variant held-out examples) to measure collateral damage.

This is a driver around run_inference.py; each stage is resumable.

Usage:
  python scripts/run_comparison.py \
      --prompt-map data/results/optimized_prompts.json \
      --adapters-dir data/adapters
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(__file__)
PY = sys.executable


def run(cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/generated/dataset.jsonl")
    ap.add_argument("--prompt-map", default="data/results/optimized_prompts.json")
    ap.add_argument("--adapters-dir", default="data/adapters")
    ap.add_argument("--out-dir", default="data/results")
    ap.add_argument("--skip-regression", action="store_true")
    args = ap.parse_args()

    prompt_map = {}
    if os.path.exists(args.prompt_map):
        with open(args.prompt_map) as f:
            prompt_map = json.load(f)

    adapter_variants = []
    if os.path.isdir(args.adapters_dir):
        for name in sorted(os.listdir(args.adapters_dir)):
            if os.path.exists(os.path.join(args.adapters_dir, name, "adapter_config.json")):
                adapter_variants.append(name)

    print(f"optimized prompts for: {sorted(prompt_map)}")
    print(f"adapters for: {adapter_variants}")

    # 1. prompt-optimized condition on held-out (single run, per-variant map)
    if prompt_map:
        run([PY, os.path.join(HERE, "run_inference.py"),
             "--data", args.data,
             "--out", os.path.join(args.out_dir, "prompt_optimized.jsonl"),
             "--condition", "prompt_optimized",
             "--split", "heldout",
             "--variants", *sorted(prompt_map),
             "--system-prompt-map", args.prompt_map])

    # 2. LoRA condition on held-out (one run per variant adapter, default prompt)
    for variant in adapter_variants:
        run([PY, os.path.join(HERE, "run_inference.py"),
             "--data", args.data,
             "--out", os.path.join(args.out_dir, "lora.jsonl"),
             "--condition", "lora",
             "--split", "heldout",
             "--variants", variant,
             "--adapter", os.path.join(args.adapters_dir, variant)])

    # 3. regression: interventions applied out-of-scope on base held-out
    if not args.skip_regression:
        for variant in sorted(prompt_map):
            if variant == "base":
                continue
            single_map = {"base": prompt_map[variant]}
            tmp_map = os.path.join(args.out_dir, f"_regmap_prompt_{variant}.json")
            with open(tmp_map, "w") as f:
                json.dump(single_map, f)
            run([PY, os.path.join(HERE, "run_inference.py"),
                 "--data", args.data,
                 "--out", os.path.join(args.out_dir, "regression.jsonl"),
                 "--condition", f"regression_prompt:{variant}",
                 "--split", "heldout",
                 "--variants", "base",
                 "--system-prompt-map", tmp_map])

        for variant in adapter_variants:
            if variant == "base":
                continue
            run([PY, os.path.join(HERE, "run_inference.py"),
                 "--data", args.data,
                 "--out", os.path.join(args.out_dir, "regression.jsonl"),
                 "--condition", f"regression_lora:{variant}",
                 "--split", "heldout",
                 "--variants", "base",
                 "--adapter", os.path.join(args.adapters_dir, variant)])

    print("comparison runs complete")


if __name__ == "__main__":
    main()
