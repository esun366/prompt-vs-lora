#!/usr/bin/env python
"""Aggregate result files into accuracy tables by condition / variant / split.

Usage:
  python scripts/aggregate.py data/results/*.jsonl
  python scripts/aggregate.py data/results/baseline.jsonl --by variant difficulty
"""
import argparse
import glob
import json
import sys
from collections import defaultdict


def load_rows(paths):
    """Load rows, deduplicating to the newest per (id, condition) since result
    files are append-only and re-runs supersede stale rows."""
    rows = []
    for pattern in paths:
        for path in glob.glob(pattern):
            with open(path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    # non-eval rows (critic log, behavioral probes) would all
                    # collapse onto one (None, None, ...) dedup key — skip them
                    if r.get("id") is None or r.get("condition") is None:
                        continue
                    rows.append(r)
    newest = {}
    for r in rows:
        key = (r.get("id"), r.get("condition"), r.get("seed"))
        if key not in newest or r.get("timestamp", 0) >= newest[key].get("timestamp", 0):
            newest[key] = r
    return list(newest.values())


def table(rows, keys):
    groups = defaultdict(lambda: {"n": 0, "correct": 0, "numeric": 0, "fmt": 0})
    for r in rows:
        k = tuple(r.get(key) for key in keys)
        g = groups[k]
        g["n"] += 1
        g["correct"] += int(bool(r.get("correct")))
        g["numeric"] += int(bool(r.get("numeric_correct")))
        g["fmt"] += int(bool(r.get("format_ok")))
    out = []
    for k in sorted(groups, key=lambda t: tuple(str(x) for x in t)):
        g = groups[k]
        out.append((k, g["n"], g["correct"] / g["n"], g["numeric"] / g["n"], g["fmt"] / g["n"]))
    return out


def print_table(rows, keys, title):
    print(f"\n== {title} ==")
    header = " | ".join(keys) + " |    n | strict_acc | numeric_acc | format_ok"
    print(header)
    print("-" * len(header))
    for k, n, acc, num_acc, fmt in rows:
        key_str = " | ".join(str(x) for x in k)
        print(f"{key_str} | {n:4d} |     {acc:.3f} |      {num_acc:.3f} |    {fmt:.3f}")


def failure_breakdown(rows):
    counts = defaultdict(int)
    for r in rows:
        if not r.get("correct"):
            counts[r.get("failure_category", "?")] += 1
    return sorted(counts.items(), key=lambda kv: -kv[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--by", nargs="+", default=None)
    ap.add_argument("--split", default=None,
                    help="filter to one split (e.g. heldout) so conditions run on "
                         "different splits aren't compared against each other")
    args = ap.parse_args()

    rows = load_rows(args.paths)
    if args.split:
        rows = [r for r in rows if r.get("split") == args.split]
    if not rows:
        print("no rows loaded", file=sys.stderr)
        sys.exit(1)
    print(f"loaded {len(rows)} result rows" + (f" (split={args.split})" if args.split else ""))

    print_table(table(rows, ["condition"]), ["condition"], "By condition")
    print_table(table(rows, ["condition", "variant"]), ["condition", "variant"], "By condition x variant")
    if args.by:
        print_table(table(rows, args.by), args.by, "Custom: " + " x ".join(args.by))

    print("\n== Failure categories (all conditions) ==")
    for cat, n in failure_breakdown(rows):
        print(f"  {cat}: {n}")


if __name__ == "__main__":
    main()
