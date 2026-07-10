#!/usr/bin/env python
"""Collect behavioral evidence (router features) for examples in a results file.

Per the proposal's "Behavioral evidence" section, the router that decides
between external (prompt) and internal (LoRA) correction needs cheap probes of
*how* the frozen model fails, not just that it failed. For each example
(typically the baseline failures) this script runs the frozen model a handful
of times under controlled perturbations and logs one feature row:

  paraphrase_success_rate  accuracy over K greedy runs on paraphrased prompts
                           (surface-form sensitivity)
  seed_consistency         fraction of S sampled generations (temperature 0.7,
                           seeds 0..S-1) whose extracted answer equals the
                           greedy answer recorded in the results row
  seed_success_rate        fraction of those S sampled generations that are
                           strictly correct (failure stability)
  verification_response    correct? when the baseline system prompt is extended
                           with an explicit re-check instruction
  fewshot_improvement      correct? with 2 canonical worked examples (built by
                           src.internal.targets.build_target from same-variant
                           TRAIN examples, never the example itself) prepended
                           to the user prompt
  mean/min_token_logprob   confidence features copied from the results row

Each example costs K + S + 2 generations on the frozen model (no adapter).
Output is append-only JSONL, one row per example id, resumable by id.

Usage:
  python scripts/collect_behavioral.py --results data/results/baseline.jsonl \
      --out data/results/behavioral.jsonl --failures-only \
      --k-paraphrases 4 --n-seeds 3
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

VERIFY_SUFFIX = (" After computing, re-check each step and verify your final "
                 "answer before responding.")


def load_done_ids(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def render_fewshot_prompt(user_prompt, shots):
    """Prepend worked (problem, solution) pairs to the user prompt."""
    parts = ["Here are worked examples of this kind of problem:"]
    for j, (problem, solution) in enumerate(shots, 1):
        parts.append(f"Example {j}:\n{problem}\n\nSolution:\n{solution}")
    parts.append(f"Now solve this problem:\n{user_prompt}")
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/results/baseline.jsonl",
                    help="results jsonl providing the example set + confidence features")
    ap.add_argument("--data", default="data/generated/dataset.jsonl")
    ap.add_argument("--out", default="data/results/behavioral.jsonl")
    ap.add_argument("--failures-only", action="store_true",
                    help="only collect features for rows with correct == false")
    ap.add_argument("--k-paraphrases", type=int, default=4)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=None, help="override model name")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0,
                    help="seed for the paraphrase generator (not for sampling)")
    args = ap.parse_args()

    from src.model.runner import ModelRunner, DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT
    from src.eval.evaluator import evaluate_response
    from src.internal.targets import build_target
    from src.tasks.paraphrase import paraphrase_example

    # one results row per example id (first occurrence wins), in file order
    result_rows = {}
    for row in load_jsonl(args.results):
        result_rows.setdefault(row["id"], row)
    if args.failures_only:
        result_rows = {i: r for i, r in result_rows.items() if not r.get("correct")}

    dataset = {ex["id"]: ex for ex in load_jsonl(args.data)}
    train_by_variant = defaultdict(list)
    for ex in dataset.values():
        if ex.get("split") == "train":
            train_by_variant[ex["variant"]].append(ex)

    selected = [i for i in result_rows if i in dataset]
    if args.limit:
        selected = selected[: args.limit]

    done = load_done_ids(args.out)
    todo = [i for i in selected if i not in done]
    print(f"{len(selected)} examples selected, {len(todo)} to run ({len(done)} already done)")
    if not todo:
        return

    runner = ModelRunner(model_name=args.model or DEFAULT_MODEL)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    with open(args.out, "a") as out_f:
        for i, ex_id in enumerate(todo):
            ex = dataset[ex_id]
            res = result_rows[ex_id]
            base_sp = res.get("system_prompt") or DEFAULT_SYSTEM_PROMPT

            # 1) paraphrase sensitivity (greedy on K paraphrased prompts)
            paras = paraphrase_example(ex, k=args.k_paraphrases, seed=args.seed)
            n_para_correct = 0
            for p in paras:
                gen = runner.generate(p["prompt"], system_prompt=base_sp,
                                      max_new_tokens=args.max_new_tokens)
                n_para_correct += int(evaluate_response(p, gen.text)["correct"])
            paraphrase_success_rate = (n_para_correct / len(paras)) if paras else None

            # 2) sampling stability against the greedy answer from the results row
            greedy_answer = res.get("predicted_answer")
            n_match, n_seed_correct = 0, 0
            for s in range(args.n_seeds):
                gen = runner.generate(ex["prompt"], system_prompt=base_sp,
                                      max_new_tokens=args.max_new_tokens,
                                      temperature=0.7, seed=s)
                ev = evaluate_response(ex, gen.text)
                n_match += int(ev["predicted_answer"] == greedy_answer)
                n_seed_correct += int(ev["correct"])
            seed_consistency = n_match / args.n_seeds if args.n_seeds else None
            seed_success_rate = n_seed_correct / args.n_seeds if args.n_seeds else None

            # 3) explicit verification instruction (greedy)
            gen = runner.generate(ex["prompt"], system_prompt=base_sp + VERIFY_SUFFIX,
                                  max_new_tokens=args.max_new_tokens)
            verification_response = bool(evaluate_response(ex, gen.text)["correct"])

            # 4) two-shot prompting with canonical worked solutions (greedy)
            shots = [(t["prompt"], build_target(t))
                     for t in train_by_variant[ex["variant"]] if t["id"] != ex_id][:2]
            if shots:
                fs_prompt = render_fewshot_prompt(ex["prompt"], shots)
                gen = runner.generate(fs_prompt, system_prompt=base_sp,
                                      max_new_tokens=args.max_new_tokens)
                fewshot_improvement = bool(evaluate_response(ex, gen.text)["correct"])
            else:
                fewshot_improvement = None

            row = {
                "id": ex_id,
                "variant": ex["variant"],
                "difficulty": ex["difficulty"],
                "split": ex.get("split"),
                "baseline_condition": res.get("condition"),
                "baseline_correct": bool(res.get("correct")),
                "baseline_failure_category": res.get("failure_category"),
                "paraphrase_success_rate": paraphrase_success_rate,
                "seed_consistency": seed_consistency,
                "seed_success_rate": seed_success_rate,
                "verification_response": verification_response,
                "fewshot_improvement": fewshot_improvement,
                "mean_token_logprob": res.get("mean_token_logprob"),
                "min_token_logprob": res.get("min_token_logprob"),
                "k_paraphrases": len(paras),
                "n_seeds": args.n_seeds,
                "n_fewshot": len(shots),
                "system_prompt": base_sp,
                "model": args.model or DEFAULT_MODEL,
                "timestamp": time.time(),
            }
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()
            elapsed = time.time() - t_start
            print(f"  [{i+1}/{len(todo)}] {ex_id}: para={paraphrase_success_rate} "
                  f"seed_cons={seed_consistency} verify={verification_response} "
                  f"fewshot={fewshot_improvement} ({elapsed/(i+1):.1f}s/example)")

    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
