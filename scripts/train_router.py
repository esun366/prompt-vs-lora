#!/usr/bin/env python
"""Diagnostic router: predict which intervention fixes a failure (proposal §14-17).

Labels (per failed baseline example, from observed intervention outcomes):
  prompt   prompt_optimized run correct, LoRA run incorrect
  lora     LoRA run correct, prompt_optimized run incorrect
  either   both correct
  neither  both incorrect
Binary router target: prompt-fixable (prompt|either) vs not (lora|neither).
Only failures evaluated under BOTH interventions are labeled.

Features:
  behavioral   paraphrase_success_rate, seed_consistency, seed_success_rate,
               verification_response, fewshot_improvement, mean/min_token_logprob
  mechanistic  loss, peak_layer, grad norm at peak layer, mean grad norm,
               mean grad concentration, embed_grad_norm
  critic       variant-level predicted_intervention_level + confidence
               (joined onto examples by variant)

Models: logistic regression (StandardScaler) and depth-2 decision tree, both
evaluated with leave-one-out CV (the labeled set is small).
Baselines: always-prompt, always-lora, random (seeded), critic-judgment-only,
paraphrase-sensitivity threshold. Oracle = majority-class upper bound is also
reported for context (true oracle accuracy on the binary target is 1.0 by
construction, so we report class balance instead).
Ablations: behavioral only, mechanistic only, behavioral+mechanistic, +critic.

Pure CPU. Gracefully skips configurations whose features are missing.

Usage:
  python scripts/train_router.py \
      --features data/results/behavioral.jsonl data/results/mechanistic.jsonl \
      --baseline data/results/baseline.jsonl \
      --prompt-results data/results/prompt_optimized.jsonl \
      --lora-results data/results/lora.jsonl \
      --critic-log data/results/critic_log.jsonl
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

BEHAVIORAL_KEYS = [
    "paraphrase_success_rate", "seed_consistency", "seed_success_rate",
    "verification_response", "fewshot_improvement",
    "mean_token_logprob", "min_token_logprob",
]
MIN_LABELED = 8


def load_jsonl(path, dedup_key=None):
    rows = []
    if path and os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if dedup_key:
        newest = {}
        for r in rows:
            k = r.get(dedup_key)
            if k not in newest or r.get("timestamp", 0) >= newest[k].get("timestamp", 0):
                newest[k] = r
        rows = list(newest.values())
    return rows


def summarize_mechanistic(row):
    norms = row.get("grad_norm_by_layer") or []
    concs = row.get("grad_concentration") or []
    peak = row.get("peak_layer", 0)
    return {
        "mech_loss": row.get("loss"),
        "mech_peak_layer": peak,
        "mech_peak_grad_norm": norms[peak] if norms and 0 <= peak < len(norms) else None,
        "mech_mean_grad_norm": sum(norms) / len(norms) if norms else None,
        "mech_mean_concentration": sum(concs) / len(concs) if concs else None,
        "mech_embed_grad_norm": row.get("embed_grad_norm"),
    }


def to_float(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    return float(v)


def build_table(args):
    baseline = {r["id"]: r for r in load_jsonl(args.baseline, dedup_key="id")}
    prompt_res = {r["id"]: r for r in load_jsonl(args.prompt_results, dedup_key="id")}
    lora_res = {r["id"]: r for r in load_jsonl(args.lora_results, dedup_key="id")}

    feature_rows = {}
    for path in args.features:
        for r in load_jsonl(path, dedup_key="id"):
            feature_rows.setdefault(r["id"], {}).update(
                summarize_mechanistic(r) if "grad_norm_by_layer" in r else r
            )

    critic_by_variant = {}
    for r in load_jsonl(args.critic_log):
        # prefer accepted rounds; otherwise keep the last row per variant
        if r.get("accepted") or r["variant"] not in critic_by_variant:
            critic_by_variant[r["variant"]] = r

    table = []
    for ex_id, brow in baseline.items():
        if brow.get("correct"):
            continue
        p, l = prompt_res.get(ex_id), lora_res.get(ex_id)
        if p is None or l is None:
            continue  # unlabeled: not evaluated under both interventions
        p_ok, l_ok = bool(p.get("correct")), bool(l.get("correct"))
        label4 = {(True, True): "either", (True, False): "prompt",
                  (False, True): "lora", (False, False): "neither"}[(p_ok, l_ok)]
        feats = feature_rows.get(ex_id, {})
        critic = critic_by_variant.get(brow["variant"], {})
        table.append({
            "id": ex_id,
            "variant": brow["variant"],
            "label4": label4,
            "prompt_fixable": p_ok,
            "behavioral": {k: to_float(feats.get(k)) for k in BEHAVIORAL_KEYS},
            "mechanistic": {k: to_float(feats.get(k)) for k in (
                "mech_loss", "mech_peak_layer", "mech_peak_grad_norm",
                "mech_mean_grad_norm", "mech_mean_concentration", "mech_embed_grad_norm")},
            "critic_level": critic.get("predicted_intervention_level"),
            "critic_confidence": to_float(critic.get("confidence")),
        })
    return table


def matrix(table, groups):
    """Build X (with per-column mean imputation) and y from feature groups."""
    cols = []
    if "behavioral" in groups:
        cols += [("behavioral", k) for k in BEHAVIORAL_KEYS]
    if "mechanistic" in groups:
        cols += [("mechanistic", k) for k in (
            "mech_loss", "mech_peak_layer", "mech_peak_grad_norm",
            "mech_mean_grad_norm", "mech_mean_concentration", "mech_embed_grad_norm")]
    X = [[row[g][k] for (g, k) in cols] for row in table]
    if "critic" in groups:
        for i, row in enumerate(table):
            lvl = row["critic_level"]
            X[i] += [1.0 if lvl == "external" else 0.0,
                     1.0 if lvl == "internal" else 0.0,
                     row["critic_confidence"] if row["critic_confidence"] is not None else 0.5]
        cols += [("critic", "is_external"), ("critic", "is_internal"), ("critic", "confidence")]

    # column availability + mean imputation
    import numpy as np
    X = np.array([[float("nan") if v is None else v for v in row] for row in X], dtype=float)
    keep = ~np.all(np.isnan(X), axis=0)
    X = X[:, keep]
    col_means = np.nanmean(X, axis=0)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(col_means, idx[1])
    y = np.array([int(r["prompt_fixable"]) for r in table])
    kept_cols = [c for c, k in zip(cols, keep) if k]
    return X, y, kept_cols


def loo_accuracy(model_factory, X, y):
    import numpy as np
    from sklearn.model_selection import LeaveOneOut
    preds = np.zeros_like(y)
    for train_idx, test_idx in LeaveOneOut().split(X):
        if len(set(y[train_idx])) < 2:
            preds[test_idx] = Counter(y[train_idx]).most_common(1)[0][0]
            continue
        m = model_factory()
        m.fit(X[train_idx], y[train_idx])
        preds[test_idx] = m.predict(X[test_idx])
    return preds


def macro_f1(y_true, y_pred):
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+",
                    default=["data/results/behavioral.jsonl", "data/results/mechanistic.jsonl"])
    ap.add_argument("--baseline", default="data/results/baseline.jsonl")
    ap.add_argument("--prompt-results", default="data/results/prompt_optimized.jsonl")
    ap.add_argument("--lora-results", default="data/results/lora.jsonl")
    ap.add_argument("--critic-log", default="data/results/critic_log.jsonl")
    ap.add_argument("--out", default="data/reports/router.md")
    ap.add_argument("--random-seed", type=int, default=0)
    args = ap.parse_args()

    table = build_table(args)
    n = len(table)
    label_counts = Counter(r["label4"] for r in table)
    print(f"labeled failures (evaluated under both interventions): {n}")
    print(f"labels: {dict(label_counts)}")
    if n < MIN_LABELED:
        print(f"too few labeled examples (< {MIN_LABELED}); collect intervention "
              f"outcomes for more failures first")
        return

    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    y_all = np.array([int(r["prompt_fixable"]) for r in table])
    rng = np.random.default_rng(args.random_seed)
    lines = ["# Diagnostic router results\n",
             f"Labeled failures: {n}  |  label4 counts: {dict(label_counts)}\n",
             "Binary target: prompt-fixable (prompt|either) vs not (lora|neither)\n",
             "| configuration | accuracy | macro-F1 |", "|---|---|---|"]

    def report(name, y_pred):
        acc = float((y_pred == y_all).mean())
        f1 = macro_f1(y_all, y_pred)
        lines.append(f"| {name} | {acc:.3f} | {f1:.3f} |")
        print(f"{name}: acc={acc:.3f} macroF1={f1:.3f}")

    # baselines
    report("always-prompt", np.ones_like(y_all))
    report("always-lora", np.zeros_like(y_all))
    report("random", rng.integers(0, 2, size=n))
    critic_pred = np.array([
        1 if r["critic_level"] == "external" else 0 if r["critic_level"] == "internal"
        else 1  # missing/mixed -> cheapest intervention first
        for r in table])
    report("critic-judgment-only", critic_pred)
    para = np.array([r["behavioral"]["paraphrase_success_rate"] if
                     r["behavioral"]["paraphrase_success_rate"] is not None else 0.0
                     for r in table])
    report("paraphrase-sensitivity>=0.5", (para >= 0.5).astype(int))

    # learned routers x feature-group ablations
    ABLATIONS = [
        ("behavioral", ["behavioral"]),
        ("mechanistic", ["mechanistic"]),
        ("behavioral+mechanistic", ["behavioral", "mechanistic"]),
        ("behavioral+mechanistic+critic", ["behavioral", "mechanistic", "critic"]),
    ]
    for abl_name, groups in ABLATIONS:
        X, y, cols = matrix(table, groups)
        if X.shape[1] == 0:
            print(f"{abl_name}: no available features, skipped")
            continue
        logreg = lambda: make_pipeline(StandardScaler(),
                                       LogisticRegression(max_iter=2000))
        tree = lambda: DecisionTreeClassifier(max_depth=2, random_state=0)
        report(f"logreg [{abl_name}]", loo_accuracy(logreg, X, y))
        report(f"tree-d2 [{abl_name}]", loo_accuracy(tree, X, y))

    lines.append(f"\nClass balance: prompt-fixable={int(y_all.sum())}/{n} "
                 f"({y_all.mean():.2f}); a perfect router scores 1.0 by construction.\n")

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[written to {args.out}]")


if __name__ == "__main__":
    main()
