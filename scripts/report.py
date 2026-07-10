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


def load_jsonl(path, dedup=True):
    """Load result rows; by default deduplicate to the newest row per
    (id, condition) so re-generated rows supersede stale ones instead of
    being averaged together (result files are append-only)."""
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if dedup and rows and "id" in rows[0]:
        newest = {}
        for r in rows:
            key = (r.get("id"), r.get("condition"))
            if key not in newest or r.get("timestamp", 0) >= newest[key].get("timestamp", 0):
                newest[key] = r
        rows = list(newest.values())
    return rows


def acc(rows):
    if not rows:
        return None
    return sum(int(bool(r.get("correct"))) for r in rows) / len(rows)


def mcnemar(base_rows, int_rows):
    """Exact McNemar test paired by example id: two-sided binomial (p=0.5) on
    the discordant pairs. Returns (n_correct_to_wrong, n_wrong_to_correct, p).
    Pairing matters here: at n=15 the unpaired minimum detectable effect is
    ~47 points, so unpaired tests can't resolve any delta in this study."""
    b = {r["id"]: bool(r.get("correct")) for r in base_rows}
    i = {r["id"]: bool(r.get("correct")) for r in int_rows}
    ids = b.keys() & i.keys()
    n01 = sum(1 for x in ids if b[x] and not i[x])
    n10 = sum(1 for x in ids if not b[x] and i[x])
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    from math import comb
    tail = sum(comb(n, j) for j in range(min(n01, n10) + 1)) / 2 ** n
    return n01, n10, min(1.0, 2 * tail)


def delta_cells(base_rows, int_rows):
    """Markdown cells for an intervention-vs-baseline comparison: signed delta
    (starred if McNemar p < 0.05) and the p-value with flip counts."""
    b, a = acc(base_rows), acc(int_rows)
    if b is None or a is None:
        return "-", "-"
    n01, n10, p = mcnemar(base_rows, int_rows)
    star = "*" if p < 0.05 else ""
    return f"{a - b:+.3f}{star}", f"{p:.3f} ({n01}→{n10})"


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
    critic_log = load_jsonl(os.path.join(args.results_dir, "critic_log.jsonl"), dedup=False)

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
    lines.append("| variant | baseline | prompt-optimized | LoRA | Δ prompt | p (prompt) | Δ LoRA | p (LoRA) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for v in variants:
        b, p, l = acc(b_v[v]), acc(p_v[v]), acc(l_v[v])
        dp, pp = delta_cells(b_v[v], p_v[v])
        dl, pl = delta_cells(b_v[v], l_v[v])
        lines.append(f"| {v} | {fmt(b, len(b_v[v]) or None)} | {fmt(p, len(p_v[v]) or None)} | "
                     f"{fmt(l, len(l_v[v]) or None)} | {dp} | {pp} | {dl} | {pl} |")

    lines.append("\np = exact McNemar test paired by example id, shown as p (correct→wrong flips → "
                 "wrong→correct flips); * = p < 0.05. At n=15 per cell the unpaired minimum detectable "
                 "effect is ~47 points, so unstarred deltas are inconclusive, not evidence of no effect.\n")

    overall_b = acc(base_heldout)
    lines.append(f"Overall baseline held-out accuracy: **{fmt(overall_b)}** "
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
        lines.append("| intervention | base-variant accuracy | Δ vs baseline | p |")
        lines.append("|---|---|---|---|")
        reg_by_cond = defaultdict(list)
        for r in regression:
            reg_by_cond[r["condition"]].append(r)
        for cond in sorted(reg_by_cond):
            a = acc(reg_by_cond[cond])
            d, pcell = delta_cells(b_v.get("base", []), reg_by_cond[cond])
            lines.append(f"| {cond} | {fmt(a, len(reg_by_cond[cond]))} | {d} | {pcell} |")
        lines.append("")

    # ---- intervention-outcome labels (per the project's empirical taxonomy) ----
    lines.append("## Provisional empirical intervention labels\n")
    lines.append("Rule: held-out Δ >= +0.10 counts as improvement, Δ <= -0.10 as harmful; "
                 "baseline >= 0.85 is treated as near-ceiling. Labels are descriptive — "
                 "with n=15 most deltas are not individually significant (see p columns above).\n")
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
        p_bad = p_gain is not None and p_gain <= -THRESH
        l_bad = l_gain is not None and l_gain <= -THRESH
        if b >= 0.85:
            label = "no meaningful failure at baseline (near ceiling)"
        elif p_ok and l_ok:
            label = "correctable by either"
        elif p_ok:
            label = "externally correctable" + ("; LoRA harmful" if l_bad else "")
        elif l_ok:
            label = "internally correctable" + ("; optimized prompt harmful" if p_bad else "")
        elif p_gain is None and l_gain is None:
            label = "not yet tested"
        elif l_gain is None:
            label = ("external harmful" if p_bad else "external tested, not reliable") + \
                    "; internal not yet tested"
        elif p_gain is None:
            label = ("internal harmful" if l_bad else "internal tested, not reliable") + \
                    "; external not yet tested"
        else:
            label = ("unresolved ("
                     + ("external harmful" if p_bad else "external not reliable") + ", "
                     + ("internal harmful" if l_bad else "internal not reliable") + ")")
        lines.append(f"| {v} | {label} |")
    lines.append("")

    # ---- critic predictions vs outcomes ----
    if critic_log:
        lines.append("## Critic predictions vs observed outcomes\n")
        lines.append("| variant | critic predicted level | confidence | prompt fixed it? |")
        lines.append("|---|---|---|---|")
        # prefer the accepted round with the highest train accuracy (the prompt
        # that actually shipped); fall back to the last row for variants where
        # no proposal was accepted
        last_pred = {}
        for row in critic_log:
            last_pred[row["variant"]] = row
        accepted_variants = {r["variant"] for r in critic_log if r.get("accepted")}
        for row in sorted((r for r in critic_log if r.get("accepted")),
                          key=lambda r: r.get("train_accuracy", 0.0)):
            last_pred[row["variant"]] = row
        for v, row in sorted(last_pred.items()):
            b, p = acc(b_v.get(v, [])), acc(p_v.get(v, []))
            fixed = "-"
            if b is not None and p is not None:
                fixed = "yes" if (p - b) >= THRESH else "no"
            level = row.get("predicted_intervention_level")
            if v not in accepted_variants:
                level = f"{level} (last round; no accepted prompt — rounds may disagree)"
            lines.append(f"| {v} | {level} | "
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
        lines.append("Wall-clock is not comparable across adapters: runs that shared the GPU with "
                     "other jobs (combined, irrelevant_information) are inflated by MPS contention — "
                     "compare steps instead.\n")

    report = "\n".join(lines)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(report)
    print(report)
    print(f"\n[written to {args.out}]")


if __name__ == "__main__":
    main()
