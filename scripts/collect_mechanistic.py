#!/usr/bin/env python
"""Collect mechanistic evidence: residual-stream gradients on the gold target.

Per the companion proposal ("Mechanistically Grounded Textual Gradients",
'Residual-stream gradients' section): for each example — by default the
baseline failures — teacher-force the canonical worked solution
(src/internal/targets.py, rendered through the SAME chat template + fixed
system prompt as LoRA training in scripts/train_lora.py) and backprop the
completion NLL to the residual stream captured at the output of every decoder
layer. Where the gradient mass lives (which layers, how concentrated across
token positions) is the mechanistic signature we later relate to whether the
failure turned out to be externally or internally correctable.

Features logged per example:
  - grad_norm_by_layer:   L floats, ||dL/dh_l|| over all positions & hidden dim
  - grad_concentration:   L floats, fraction of the total position-wise grad
                          norm carried by the top-3 token positions at layer l
  - peak_layer:           argmax layer of grad_norm_by_layer
  - loss:                 the teacher-forced NLL (mean over target tokens)
  - prompt_token_count, target_token_count

Implementation: one forward + backward per example, no generation. The model
loads in bf16; the loss and all norms are computed in float32. Parameters are
frozen and the graph is rooted at inputs_embeds so only activation gradients
are materialized. Output is append-only JSONL, resumable (keyed by example id).

GPU/MPS-using when run — do not launch while another run holds the device.

Usage:
  python scripts/collect_mechanistic.py --results data/results/baseline.jsonl \
      --data data/generated/dataset.jsonl --out data/results/mechanistic.jsonl
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

TOP_K_POSITIONS = 3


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


def find_decoder_layers(model):
    """Return the list of decoder blocks (Qwen2: model.model.layers)."""
    for path in ("model.layers", "transformer.h", "model.decoder.layers", "gpt_neox.layers"):
        obj = model
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and len(obj) > 0:
            return list(obj)
    raise RuntimeError("could not locate the decoder layer list on this model")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/results/baseline.jsonl",
                    help="result jsonl used to pick failures / attach baseline metadata")
    ap.add_argument("--data", default="data/generated/dataset.jsonl")
    ap.add_argument("--out", default="data/results/mechanistic.jsonl")
    ap.add_argument("--failures-only", action="store_true", default=True,
                    help="only examples the results file marks incorrect (default)")
    ap.add_argument("--all-examples", dest="failures_only", action="store_false",
                    help="run every dataset example instead of failures only")
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=None, help="override model name")
    ap.add_argument("--max-len", type=int, default=640,
                    help="prompt+target token cap; matches train_lora.py")
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.model.runner import DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT, pick_device
    from src.internal.targets import build_target

    # ---- select examples ----
    dataset = {}
    with open(args.data) as f:
        for line in f:
            ex = json.loads(line)
            dataset[ex["id"]] = ex

    result_rows = {}
    if os.path.exists(args.results):
        with open(args.results) as f:
            for line in f:
                row = json.loads(line)
                result_rows[row["id"]] = row  # last row per id wins
    elif args.failures_only:
        print(f"results file not found: {args.results} (needed for --failures-only)")
        return

    if args.failures_only:
        wanted = [i for i, r in sorted(result_rows.items()) if not r.get("correct")]
        examples = [dataset[i] for i in wanted if i in dataset]
    else:
        examples = [dataset[i] for i in sorted(dataset)]

    if args.variants:
        examples = [e for e in examples if e["variant"] in args.variants]
    if args.limit:
        examples = examples[: args.limit]

    done = load_done_ids(args.out)
    todo = [e for e in examples if e["id"] not in done]
    print(f"{len(examples)} examples selected, {len(todo)} to run ({len(done)} already done)")
    if not todo:
        return

    # ---- model (bf16 weights, float32 loss/norms), frozen params ----
    device = pick_device() if args.device == "auto" else args.device
    model_name = args.model or DEFAULT_MODEL
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layers = find_decoder_layers(model)
    n_layers = len(layers)
    print(f"model={model_name} device={device} decoder_layers={n_layers}")

    captured = {}

    def make_hook(idx):
        def hook(module, inputs, output):
            hs = output[0] if isinstance(output, (tuple, list)) else output
            if hs.requires_grad:
                hs.retain_grad()
            captured[idx] = hs
        return hook

    for i, layer in enumerate(layers):
        layer.register_forward_hook(make_hook(i))

    # ---- encode exactly as train_lora.py does ----
    def encode(example):
        messages = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        target_text = build_target(example) + tokenizer.eos_token
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + target_ids)[: args.max_len]
        labels = ([-100] * len(prompt_ids) + target_ids)[: args.max_len]
        return input_ids, labels

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t_start = time.time()
    with open(args.out, "a") as out_f:
        for i, ex in enumerate(todo):
            input_ids, labels = encode(ex)
            target_token_count = sum(1 for l in labels if l != -100)
            prompt_token_count = len(labels) - target_token_count
            if target_token_count == 0:
                print(f"  skipping {ex['id']}: target fully truncated at max_len={args.max_len}")
                continue

            ids_t = torch.tensor([input_ids], device=device)
            labels_t = torch.tensor([labels], device=device)
            # root the graph at inputs_embeds so activation grads flow with params frozen
            embeds = model.get_input_embeddings()(ids_t).detach().requires_grad_(True)

            captured.clear()
            out = model(inputs_embeds=embeds, attention_mask=torch.ones_like(ids_t))
            logits = out.logits.float()
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                labels_t[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            loss.backward()

            grad_norm_by_layer, grad_concentration = [], []
            for l in range(n_layers):
                g = captured.get(l).grad if captured.get(l) is not None else None
                if g is None:
                    grad_norm_by_layer.append(0.0)
                    grad_concentration.append(0.0)
                    continue
                g = g[0].float()                      # (T, H)
                pos_norms = g.norm(dim=-1)            # (T,)
                total = pos_norms.sum().item()
                top_k = pos_norms.topk(min(TOP_K_POSITIONS, pos_norms.numel())).values.sum().item()
                grad_norm_by_layer.append(g.norm().item())
                grad_concentration.append(top_k / total if total > 0 else 0.0)
            peak_layer = grad_norm_by_layer.index(max(grad_norm_by_layer))
            embed_grad_norm = (
                embeds.grad[0].float().norm().item() if embeds.grad is not None else 0.0
            )

            res = result_rows.get(ex["id"], {})
            row = {
                "id": ex["id"],
                "variant": ex["variant"],
                "difficulty": ex["difficulty"],
                "split": ex.get("split"),
                "baseline_condition": res.get("condition"),
                "baseline_correct": res.get("correct"),
                "failure_category": res.get("failure_category"),
                "model": model_name,
                "device": device,
                "system_prompt": DEFAULT_SYSTEM_PROMPT,
                "loss": loss.item(),
                "prompt_token_count": prompt_token_count,
                "target_token_count": target_token_count,
                "num_layers": n_layers,
                "grad_norm_by_layer": grad_norm_by_layer,
                "grad_concentration": grad_concentration,
                "peak_layer": peak_layer,
                "embed_grad_norm": embed_grad_norm,
                "timestamp": time.time(),
            }
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()

            del out, logits, loss, embeds
            captured.clear()
            if device == "mps":
                torch.mps.empty_cache()
            elif device == "cuda":
                torch.cuda.empty_cache()

            if (i + 1) % 5 == 0 or i == len(todo) - 1:
                elapsed = time.time() - t_start
                print(f"  [{i+1}/{len(todo)}] {elapsed:.0f}s elapsed "
                      f"({elapsed/(i+1):.1f}s/example)")

    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
