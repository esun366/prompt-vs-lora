"""
Model inference wrapper.

Loads the fixed study model once and exposes deterministic generation with
token-level confidence signals. Greedy decoding is the default so that a
(model, prompt) pair is reproducible; seeds matter only when sampling.

Confidence signals returned per generation:
  - mean_token_logprob: mean logprob of the generated tokens (higher = more confident)
  - min_token_logprob:  the single least-confident generated token
  - answer_token_logprobs: logprobs for each generated token (for later analysis)
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SYSTEM_PROMPT = "You are a careful assistant that solves word problems accurately."


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class GenerationResult:
    text: str
    token_ids: List[int]
    answer_token_logprobs: List[float]
    mean_token_logprob: float
    min_token_logprob: float


class ModelRunner:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        dtype: torch.dtype = torch.bfloat16,
        adapter_path: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.to(self.device)
        self.model.eval()
        self.adapter_path = adapter_path

    def build_prompt(self, user_prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    @torch.no_grad()
    def generate(
        self,
        user_prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> GenerationResult:
        chat_prompt = self.build_prompt(user_prompt, system_prompt)
        inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        do_sample = temperature > 0.0
        if do_sample:
            torch.manual_seed(seed)

        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=0.95 if do_sample else None,
            return_dict_in_generate=True,
            output_logits=True,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        gen_ids = out.sequences[0][prompt_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        # out.logits are the raw pre-warper logits, so logprobs are on the same
        # scale for greedy and sampled runs (out.scores would be post-temperature)
        logprobs: List[float] = []
        for step, score in enumerate(out.logits):
            if step >= len(gen_ids):
                break
            step_logprobs = torch.log_softmax(score[0].float(), dim=-1)
            logprobs.append(step_logprobs[gen_ids[step]].item())

        mean_lp = sum(logprobs) / len(logprobs) if logprobs else -math.inf
        min_lp = min(logprobs) if logprobs else -math.inf

        return GenerationResult(
            text=text,
            token_ids=gen_ids.tolist(),
            answer_token_logprobs=logprobs,
            mean_token_logprob=mean_lp,
            min_token_logprob=min_lp,
        )
