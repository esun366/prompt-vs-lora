#!/usr/bin/env python
"""Recompute evaluation fields for already-logged result rows.

Model outputs are stored verbatim in every result row, so evaluator upgrades
can be applied retroactively without re-running inference. Rewrites the file
in place (atomic via temp file) and prints a diff summary of changed labels.

Usage:
  python scripts/rescore.py data/results/baseline.jsonl [--data data/generated/dataset.jsonl]
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.eval.evaluator import evaluate_response


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--data", default="data/generated/dataset.jsonl")
    args = ap.parse_args()

    dataset = {}
    with open(args.data) as f:
        for line in f:
            ex = json.loads(line)
            dataset[ex["id"]] = ex

    for path in args.results:
        changed = Counter()
        rows_out = []
        n = 0
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                n += 1
                ex = dataset.get(row["id"])
                if ex is None:
                    rows_out.append(row)
                    continue
                ev = evaluate_response(ex, row["output"])
                for k, v in ev.items():
                    if row.get(k) != v:
                        changed[k] += 1
                row.update(ev)
                rows_out.append(row)

        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for row in rows_out:
                f.write(json.dumps(row) + "\n")
        os.replace(tmp, path)

        print(f"{path}: {n} rows rescored")
        if changed:
            for k, v in changed.most_common():
                print(f"  {k}: {v} rows changed")
        else:
            print("  no changes")


if __name__ == "__main__":
    main()
