#!/usr/bin/env python
"""Internal correction baseline: LoRA adapters trained on failure clusters.

Per the project brief:
  - one small adapter per cluster of related failures (cluster = prompt variant);
  - the system/task prompts stay FIXED at the baseline default, so the
    parameter intervention is cleanly separable from the prompt intervention;
  - supervised targets are canonical worked solutions constructed
    programmatically from the generator's spec (src/internal/targets.py);
  - training cost (steps, wall-clock, trainable params) is logged.

Usage:
  python scripts/train_lora.py --baseline data/results/baseline.jsonl \
      --data data/generated/dataset.jsonl --variant negation \
      --out-dir data/adapters/negation
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="data/results/baseline.jsonl")
    ap.add_argument("--data", default="data/generated/dataset.jsonl")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--failures-only", action="store_true", default=True,
                    help="train only on train-split examples the baseline failed")
    ap.add_argument("--all-train", dest="failures_only", action="store_false",
                    help="train on all train-split examples of the variant")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    from src.model.runner import DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT, pick_device
    from src.internal.targets import build_target

    torch.manual_seed(args.seed)

    # ---- assemble training examples ----
    dataset = {}
    with open(args.data) as f:
        for line in f:
            ex = json.loads(line)
            dataset[ex["id"]] = ex

    failed_train_ids = set()
    with open(args.baseline) as f:
        for line in f:
            row = json.loads(line)
            ex = dataset.get(row["id"])
            if ex and ex.get("split") == "train" and ex["variant"] == args.variant and not row.get("correct"):
                failed_train_ids.add(row["id"])

    if args.failures_only:
        train_examples = [dataset[i] for i in sorted(failed_train_ids)]
    else:
        train_examples = [ex for ex in dataset.values()
                          if ex.get("split") == "train" and ex["variant"] == args.variant]
    if not train_examples:
        print(f"no training examples for variant={args.variant}; nothing to do")
        return

    print(f"variant={args.variant}: {len(train_examples)} training examples "
          f"({'failures only' if args.failures_only else 'all train'})")

    # ---- tokenize with loss masked to the completion ----
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL)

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
        return {"input_ids": input_ids, "labels": labels}

    encoded = [encode(ex) for ex in train_examples]

    def collate(batch):
        max_len = max(len(b["input_ids"]) for b in batch)
        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        input_ids, labels, attn = [], [], []
        for b in batch:
            n_pad = max_len - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_id] * n_pad)
            labels.append(b["labels"] + [-100] * n_pad)
            attn.append([1] * len(b["input_ids"]) + [0] * n_pad)
        return (torch.tensor(input_ids), torch.tensor(labels), torch.tensor(attn))

    loader = DataLoader(encoded, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    # ---- model + LoRA ----
    device = pick_device()
    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.to(device)
    model.train()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} ({100 * trainable / total:.3f}% of {total:,})")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        epoch_loss, n_batches = 0.0, 0
        for input_ids, labels, attn in loader:
            input_ids, labels, attn = input_ids.to(device), labels.to(device), attn.to(device)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()
            n_batches += 1
            step += 1
        print(f"epoch {epoch + 1}/{args.epochs}: mean loss {epoch_loss / n_batches:.4f}")

    train_seconds = time.time() - t0

    os.makedirs(args.out_dir, exist_ok=True)
    model.save_pretrained(args.out_dir)

    meta = {
        "variant": args.variant,
        "n_train_examples": len(train_examples),
        "train_example_ids": [ex["id"] for ex in train_examples],
        "failures_only": args.failures_only,
        "rank": args.rank,
        "alpha": args.alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "steps": step,
        "trainable_params": trainable,
        "train_seconds": train_seconds,
        "seed": args.seed,
        "base_model": DEFAULT_MODEL,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
    }
    with open(os.path.join(args.out_dir, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved adapter + meta -> {args.out_dir} ({train_seconds:.0f}s)")


if __name__ == "__main__":
    main()
