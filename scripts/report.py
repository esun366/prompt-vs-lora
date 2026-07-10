#!/usr/bin/env python
"""Build the week-one comparison report:
original model vs prompt-optimized vs LoRA-adapted, per failure family.

Reads:
  data/results/baseline.jsonl
  data/results/prompt_optimized.jsonl
  data/results/lora.jsonl
  data/results/regression.jsonl        (optional)
  data/results/critic_log.jsonl        (optional; critic prediction accuracy)
  data/adapters/*/train_meta.json      (optional; training cost)

Writes a markdown report and prints it.

Usage:
  python scripts/report.py --out data/reports/comparison.md
"""
import argparse
import glob
import json
import os
from collections import defaultdict


def load_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def acc(rows):
    if not rows:
        return None
    return sum(int(bool(r.get("correct"))) for r in rows) / len(rows)


def fmt(v, n=None):
    if v is None:
        return "-"
    s = f"{v:.3f}"
    if n is not None:
        s += f" (n={n})"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="data/results")
    ap.add_argument("--adapters-dir", default="data/adapters")
    ap.add_argument("--out", default="data/reports/comparison.md")
    args = ap.parse_args()

    baseline = load_jsonl(os.path.join(args.results_dir, "baseline.jsonl"))
    prompt_opt = load_jsonl(os.path.join(args.results_dir, "prompt_optimized.jsonl"))
    lora = load_jsonl(os.path.join(args.results_dir, "lora.jsonl"))
    regression = load_jsonl(os.path.join(args.results_dir, "regression.jsonl"))
    critic_log = load_jsonl(os.path.join(args.results_dir, "critic_log.jsonl"))

    base_heldout = [r for r in baseline if r.get("split") == "heldout"]
    variants = sorted({r["variant"] for r in baseline})

    by_variant = lambda rows: {
        v: [r for r in rows if r["variant"] == v] for v in variants
    }
    b_v, p_v, l_v = by_variant(base_heldout), by_variant(prompt_opt), by_variant(lora)

    lines = []
    lines.append("# Week-one comparison: original vs prompt-optimized vs LoRA\n")

    # ---- headline table ----
    lines.append("## Held-out accuracy by failure family (strict: number + format)\n")
    lines.append("| variant | baseline | prompt-optimized | LoRA | Δ prompt | Δ LoRA |")
    lines.append("|---|---|---|---|---|---|")
    for v in variants:
        b, p, l = acc(b_v[v]), acc(p_v[v]), acc(l_v[v])
        dp = f"{p - b:+.3f}" if (p is not None and b is not None) else "-"
        dl = f"{l - b:+.3f}" if (l is not None and b is not None) else "-"
        lines.append(f"| {v} | {fmt(b, len(b_v[v]) or None)} | {fmt(p, len(p_v[v]) or None)} | "
                     f"{fmt(l, len(l_v[v]) or None)} | {dp} | {dl} |")

    overall_b = acc(base_heldout)
    lines.append(f"\nOverall baseline held-out accuracy: **{fmt(overall_b)}** "
                 f"({len(base_heldout)} examples)\n")

    # ---- failure-category breakdown of the baseline ----
    lines.append("## Baseline failure categories (held-out)\n")
    cats = defaultdict(int)
    for r in base_heldout:
        if not r.get("correct"):
            cats[r.get("failure_category", "?")] += 1
    for cat, n in sorted(cats.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {cat}: {n}")
    lines.append("")

    # ---- regression table ----
    if regression:
        lines.append("## Regression: interventions applied out-of-scope (base variant held-out)\n")
        base_base_acc = acc(b_v.get("base", []))
        lines.append(f"Baseline accuracy on base variant: {fmt(base_base_acc)}\n")
        lines.append("| intervention | base-variant accuracy | Δ vs baseline |")
        lines.append("|---|---|---|")
        reg_by_cond = defaultdict(list)
        for r in regression:
            reg_by_cond[r["condition"]].append(r)
        for cond in sorted(reg_by_cond):
            a = acc(reg_by_cond[cond])
            d = f"{a - base_base_acc:+.3f}" if (a is not None and base_base_acc is not None) else "-"
            lines.append(f"| {cond} | {fmt(a, len(reg_by_cond[cond]))} | {d} |")
        lines.append("")

    # ---- intervention-outcome labels (per the project's empirical taxonomy) ----
    lines.append("## Provisional empirical intervention labels\n")
    lines.append("Rule: improvement >= 0.10 on held-out counts as 'reliable improvement'.\n")
    lines.append("| variant | label |")
    lines.append("|---|---|")
    THRESH = 0.10
    for v in variants:
        b, p, l = acc(b_v[v]), acc(p_v[v]), acc(l_v[v])
        if b is None:
            continue
        p_gain = (p - b) if p is not None else None
        l_gain = (l - b) if l is not None else None
        p_ok = p_gain is not None and p_gain >= THRESH
        l_ok = l_gain is not None and l_gain >= THRESH
        if b >= 0.9:
            label = "no meaningful failure at baseline"
        elif p_ok and l_ok:
            label = "correctable by either"
        elif p_ok:
            label = "externally correctable"
        elif l_ok:
            label = "internally correctable"
        elif p_gain is None and l_gain is None:
            label = "not yet tested"
        else:
            label = "unresolved (neither intervention reliable)"
        lines.append(f"| {v} | {label} |")
    lines.append("")

    # ---- critic predictions vs outcomes ----
    if critic_log:
        lines.append("## Critic predictions vs observed outcomes\n")
        lines.append("| variant | critic predicted level | confidence | prompt fixed it? |")
        lines.append("|---|---|---|---|")
        last_pred = {}
        for row in critic_log:
            last_pred[row["variant"]] = row
        for v, row in sorted(last_pred.items()):
            b, p = acc(b_v.get(v, [])), acc(p_v.get(v, []))
            fixed = "-"
            if b is not None and p is not None:
                fixed = "yes" if (p - b) >= THRESH else "no"
            lines.append(f"| {v} | {row.get('predicted_intervention_level')} | "
                         f"{row.get('confidence')} | {fixed} |")
        lines.append("")

    # ---- LoRA training cost ----
    metas = sorted(glob.glob(os.path.join(args.adapters_dir, "*", "train_meta.json")))
    if metas:
        lines.append("## LoRA training cost\n")
        lines.append("| variant | train examples | steps | trainable params | wall-clock (s) |")
        lines.append("|---|---|---|---|---|")
        for m in metas:
            meta = json.load(open(m))
            lines.append(f"| {meta['variant']} | {meta['n_train_examples']} | {meta['steps']} | "
                         f"{meta['trainable_params']:,} | {meta['train_seconds']:.0f} |")
        lines.append("")

    report = "\n".join(lines)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(report)
    print(report)
    print(f"\n[written to {args.out}]")


if __name__ == "__main__":
    main()
