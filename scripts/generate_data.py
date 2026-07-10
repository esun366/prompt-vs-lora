#!/usr/bin/env python
"""Generate the controlled arithmetic dataset with train/held-out splits.

Splits per variant (deterministic by seed):
  train     - examples the interventions may see/optimize against
  heldout   - same distribution, never touched by interventions
  regression- 'base' variant examples reserved to detect collateral damage

Usage:
  python scripts/generate_data.py --n-per-variant 30 --base-seed 42 \
      --out data/generated/dataset.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.tasks.arithmetic import generate_dataset, VARIANTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-variant", type=int, default=30)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--difficulties", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--out", default="data/generated/dataset.jsonl")
    args = ap.parse_args()

    examples = generate_dataset(args.n_per_variant, args.base_seed, args.difficulties)

    # deterministic split: first train_frac of each variant -> train, rest -> heldout
    n_train = int(args.n_per_variant * args.train_frac)
    by_variant = {v: [] for v in VARIANTS}
    for ex in examples:
        by_variant[ex["variant"]].append(ex)
    for variant, exs in by_variant.items():
        for i, ex in enumerate(exs):
            ex["split"] = "train" if i < n_train else "heldout"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"wrote {len(examples)} examples to {args.out}")
    print(f"variants: {', '.join(VARIANTS)}")
    print(f"per variant: {args.n_per_variant} ({n_train} train / {args.n_per_variant - n_train} heldout)")


if __name__ == "__main__":
    main()
