#!/usr/bin/env python
"""Matched-pair activation patching over failed vs successful examples.

Role in the study (proposal, "Activation patching" section): before deciding
whether a failure is externally or internally correctable, ask *where* in the
network the clean computation diverges from the corrupted one. Each FAILED
example is paired with a SUCCESSFUL example of the same variant and difficulty
from the same results file (nearest by prompt token length, ties broken by id).
For every pair and every decoder layer l we:

  1. run the clean (successful) prompt once and cache the residual stream
     (the output hidden states of each decoder layer);
  2. run the corrupted (failed) prompt with a forward hook on layer l that
     overwrites the layer's output at the final k positions with the clean
     activations at *its* final k positions, where
     k = min(len_clean, len_corrupted);
  3. measure recovery = (patched - unpatched) logprob of the failed example's
     GOLD first-answer token at the final prompt position.

Alignment choice: sequences are aligned at the END. Both prompts share the
same chat-template generation suffix ("...<|im_start|>assistant\\n") and the
same trailing question/format instruction structure, so the last k positions
are the best token-level correspondence available without an explicit
alignment step; earlier positions (where the two problems genuinely differ)
are deliberately left unpatched.

Gold first-answer token: the first token of str(gold_answer) tokenized *in
context*, i.e. the token that appears at position len(prompt_tokens) when
tokenizing chat_prompt + str(gold_answer) (falling back to a standalone
encoding if BPE merging shifts the boundary). See first_gold_token().

Per (pair, layer) row:   patched_logprob_delta (and both raw logprobs).
Per pair summary row:    best_layer, best_recovery, and recovered — whether
greedy generation of up to 8 tokens under the best-layer patch yields the
gold answer (parsed with the repo's extract_answer).

Output is append-only JSONL (default data/results/patching.jsonl), resumable
by (failed_id, layer); the summary row is keyed (failed_id, "summary") and is
written once per pair.

GPU-using when run. Usage:
  python scripts/activation_patching.py --results data/results/baseline.jsonl \
      --data data/generated/dataset.jsonl --out data/results/patching.jsonl
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_done(path):
    """Existing rows: (failed_id, layer) -> row for layer rows, plus summary keys."""
    layer_rows = {}
    summary_keys = set()
    if os.path.exists(path):
        for row in load_jsonl(path):
            if row.get("row_type") == "layer":
                layer_rows[(row["failed_id"], row["layer"])] = row
            elif row.get("row_type") == "summary":
                summary_keys.add(row["failed_id"])
    return layer_rows, summary_keys


def build_pairs(results, dataset_by_id, tokenizer, max_pairs=None):
    """Pair each failed example with the same-variant, same-difficulty
    successful example nearest in prompt token length (ties -> smaller id)."""
    # last row per id wins if the results file has duplicates
    by_id = {}
    for row in results:
        by_id[row["id"]] = row

    failed, succeeded = [], []
    for row in sorted(by_id.values(), key=lambda r: r["id"]):
        if row["id"] not in dataset_by_id:
            continue
        (failed if not row.get("correct") else succeeded).append(row)

    tok_len = {}

    def prompt_tokens(ex_id):
        if ex_id not in tok_len:
            prompt = dataset_by_id[ex_id]["prompt"]
            tok_len[ex_id] = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        return tok_len[ex_id]

    pairs = []
    for f_row in failed:
        candidates = [
            s for s in succeeded
            if s["variant"] == f_row["variant"] and s["difficulty"] == f_row["difficulty"]
        ]
        if not candidates:
            continue
        f_len = prompt_tokens(f_row["id"])
        best = min(candidates, key=lambda s: (abs(prompt_tokens(s["id"]) - f_len), s["id"]))
        pairs.append((f_row, best))

    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    return pairs


def get_decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    return model.get_decoder().layers


def first_gold_token(tokenizer, chat_prompt, gold_answer):
    """First token of str(gold_answer) tokenized in context.

    Precisely: tokenize chat_prompt and chat_prompt + str(gold_answer); if the
    former is a prefix of the latter, the gold first token is the token at
    index len(prompt_ids) of the extended sequence (this is exactly the first
    token the model would have to emit to begin the gold answer). If BPE
    merging at the boundary breaks the prefix property, fall back to encoding
    str(gold_answer) alone without special tokens.
    """
    gold_str = str(gold_answer)
    prompt_ids = tokenizer(chat_prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(chat_prompt + gold_str, add_special_tokens=False)["input_ids"]
    if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        return full_ids[len(prompt_ids)]
    return tokenizer(gold_str, add_special_tokens=False)["input_ids"][0]


def make_patch_hook(clean_slice, prompt_len, patch_len):
    """Forward hook for one decoder layer: overwrite the final patch_len
    positions of the layer output with clean_slice. Only fires on the forward
    pass that processes the full corrupted prompt (seq_len == prompt_len);
    later single-token generation steps (KV cache) pass through untouched --
    the patch persists via the cached keys/values."""

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] != prompt_len:
            return output
        hidden = hidden.clone()
        hidden[:, prompt_len - patch_len:, :] = clean_slice.to(hidden.dtype)
        if isinstance(output, tuple):
            return (hidden,) + tuple(output[1:])
        return hidden

    return hook


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/results/baseline.jsonl",
                    help="results jsonl to draw failed/successful examples from")
    ap.add_argument("--data", default="data/generated/dataset.jsonl")
    ap.add_argument("--out", default="data/results/patching.jsonl")
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--layers", type=int, nargs="+", default=None,
                    help="decoder layer indices to patch (default: all)")
    ap.add_argument("--device", default=None, help="mps | cuda | cpu (default: auto)")
    ap.add_argument("--model", default=None, help="override model name")
    args = ap.parse_args()

    import torch

    from src.model.runner import ModelRunner, DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT
    from src.eval.evaluator import extract_answer

    dataset_by_id = {ex["id"]: ex for ex in load_jsonl(args.data)}
    results = load_jsonl(args.results)

    runner = ModelRunner(model_name=args.model or DEFAULT_MODEL, device=args.device)
    model, tokenizer = runner.model, runner.tokenizer
    decoder_layers = get_decoder_layers(model)
    n_layers = len(decoder_layers)
    layers = args.layers if args.layers is not None else list(range(n_layers))
    bad = [l for l in layers if not 0 <= l < n_layers]
    if bad:
        ap.error(f"layer indices {bad} out of range (model has {n_layers} decoder layers)")

    pairs = build_pairs(results, dataset_by_id, tokenizer, max_pairs=args.max_pairs)
    done_layer_rows, done_summaries = load_done(args.out)
    if not pairs:
        print("no failed/successful pairs to run")
        return
    print(f"{len(pairs)} failed/successful pairs, {n_layers} decoder layers, "
          f"patching {len(layers)} layers")

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "a") as out_f, torch.no_grad():
        for pi, (f_row, s_row) in enumerate(pairs):
            failed_id, clean_id = f_row["id"], s_row["id"]
            todo_layers = [l for l in layers if (failed_id, l) not in done_layer_rows]
            need_summary = failed_id not in done_summaries
            if not todo_layers and not need_summary:
                continue

            f_ex, s_ex = dataset_by_id[failed_id], dataset_by_id[clean_id]
            f_sp = f_row.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
            s_sp = s_row.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
            corr_prompt = runner.build_prompt(f_ex["prompt"], f_sp)
            clean_prompt = runner.build_prompt(s_ex["prompt"], s_sp)

            corr_ids = tokenizer(corr_prompt, return_tensors="pt").to(runner.device)
            clean_ids = tokenizer(clean_prompt, return_tensors="pt").to(runner.device)
            len_corr = corr_ids["input_ids"].shape[1]
            len_clean = clean_ids["input_ids"].shape[1]
            patch_len = min(len_clean, len_corr)

            gold_tok = first_gold_token(tokenizer, corr_prompt, f_ex["gold_answer"])

            # clean run: hidden_states[l + 1] is the residual stream after
            # decoder layer l (index 0 is the embedding output)
            clean_out = model(**clean_ids, output_hidden_states=True, use_cache=False)
            clean_slices = {
                l: clean_out.hidden_states[l + 1][:, len_clean - patch_len:, :].clone()
                for l in layers
            }
            del clean_out

            # unpatched corrupted run: reference logprob of the gold first
            # answer token at the final prompt position
            corr_out = model(**corr_ids, use_cache=False)
            base_logprobs = torch.log_softmax(corr_out.logits[0, -1].float(), dim=-1)
            unpatched_lp = base_logprobs[gold_tok].item()
            del corr_out, base_logprobs

            deltas = {}
            for l in layers:
                prev = done_layer_rows.get((failed_id, l))
                if prev is not None:
                    deltas[l] = prev["patched_logprob_delta"]
                    continue
                handle = decoder_layers[l].register_forward_hook(
                    make_patch_hook(clean_slices[l], len_corr, patch_len)
                )
                try:
                    patched_out = model(**corr_ids, use_cache=False)
                    patched_logprobs = torch.log_softmax(
                        patched_out.logits[0, -1].float(), dim=-1
                    )
                    patched_lp = patched_logprobs[gold_tok].item()
                    del patched_out, patched_logprobs
                finally:
                    handle.remove()
                deltas[l] = patched_lp - unpatched_lp
                row = {
                    "row_type": "layer",
                    "failed_id": failed_id,
                    "clean_id": clean_id,
                    "variant": f_ex["variant"],
                    "difficulty": f_ex["difficulty"],
                    "layer": l,
                    "unpatched_logprob": unpatched_lp,
                    "patched_logprob": patched_lp,
                    "patched_logprob_delta": deltas[l],
                    "gold_answer": f_ex["gold_answer"],
                    "gold_first_token_id": gold_tok,
                    "gold_first_token_str": tokenizer.decode([gold_tok]),
                    "len_clean": len_clean,
                    "len_corrupted": len_corr,
                    "patch_len": patch_len,
                    "timestamp": time.time(),
                }
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()

            if need_summary:
                best_layer = max(deltas, key=lambda l: deltas[l])
                best_recovery = deltas[best_layer]
                # recovered: patch the best layer and greedily generate up to
                # 8 tokens; the flip counts if the parsed answer equals gold
                handle = decoder_layers[best_layer].register_forward_hook(
                    make_patch_hook(clean_slices[best_layer], len_corr, patch_len)
                )
                try:
                    gen = model.generate(
                        **corr_ids,
                        max_new_tokens=8,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                finally:
                    handle.remove()
                gen_text = tokenizer.decode(gen[0][len_corr:], skip_special_tokens=True)
                recovered = extract_answer(gen_text) == f_ex["gold_answer"]
                summary = {
                    "row_type": "summary",
                    "failed_id": failed_id,
                    "clean_id": clean_id,
                    "variant": f_ex["variant"],
                    "difficulty": f_ex["difficulty"],
                    "layers_searched": layers,
                    "best_layer": best_layer,
                    "best_recovery": best_recovery,
                    "recovered": recovered,
                    "patched_generation": gen_text,
                    "gold_answer": f_ex["gold_answer"],
                    "timestamp": time.time(),
                }
                out_f.write(json.dumps(summary) + "\n")
                out_f.flush()

            print(f"  [{pi + 1}/{len(pairs)}] {failed_id} <- {clean_id} "
                  f"({len(todo_layers)} layers run)")

    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
