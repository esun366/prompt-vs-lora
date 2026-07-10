"""
TextGrad-style critic for external (prompt-level) correction.

The critic is a stronger LLM that sees a batch of failures from one failure
family and returns a structured diagnosis plus a revised *system prompt* for
the frozen study model. The task prompts themselves are never edited — the
system prompt is the only external variable, which keeps the external
intervention cleanly separable from the internal (LoRA) one.

Backends:
  - claude-cli  (default): shells out to `claude -p` — uses the local
    Claude Code auth, no API key needed.
  - anthropic-sdk: used automatically if ANTHROPIC_API_KEY is set.

The critic must return JSON with the structured fields required by the brief:
  failure_diagnosis, overlooked_instruction_or_evidence, proposed_system_prompt,
  predicted_reason_change_works, predicted_intervention_level, confidence.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from typing import List, Optional

CRITIC_FIELDS = [
    "failure_diagnosis",
    "overlooked_instruction_or_evidence",
    "proposed_system_prompt",
    "predicted_reason_change_works",
    "predicted_intervention_level",
    "confidence",
]

CRITIC_INSTRUCTIONS = """\
You are a diagnostic critic in a prompt-optimization loop for a small frozen
language model (Qwen2.5-1.5B-Instruct). You will see several failed examples
from ONE failure family: the task prompt given to the model, the model's
output, the correct answer, and a provisional failure category.

The ONLY intervention available at this level is rewriting the model's SYSTEM
PROMPT. The task prompts cannot be changed. The model is small, so the system
prompt should be direct, procedural, and short enough for a 1.5B model to
follow (under ~150 words).

Return ONLY a JSON object (no markdown fence, no commentary) with exactly
these fields:
{
  "failure_diagnosis": "<one-paragraph diagnosis of what the model is doing wrong across these examples>",
  "overlooked_instruction_or_evidence": "<the specific instruction or evidence in the inputs the model ignores or mishandles>",
  "proposed_system_prompt": "<the complete new system prompt to use>",
  "predicted_reason_change_works": "<why this system prompt should fix the failures>",
  "predicted_intervention_level": "<'external' if you believe a prompt change can fix this family, 'internal' if you believe the model lacks the capability and needs weight adaptation, 'mixed' if partial>",
  "confidence": <float 0-1>
}
"""


def _extract_json(text: str) -> dict:
    """Parse the first valid JSON object in the critic's reply.

    Uses raw_decode from each '{' so braces inside string values are handled
    correctly (naive brace counting breaks on e.g. a prompt containing '}').
    """
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError(f"no valid JSON object in critic reply: {text[:200]}")


def _call_claude_cli(prompt: str, model: str = "sonnet", timeout: int = 240) -> str:
    proc = subprocess.run(
        ["claude", "-p", "--model", model],
        input=prompt,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"claude CLI failed: {proc.stderr[:500]}")
    return proc.stdout


def _call_anthropic_sdk(prompt: str, model: str = "claude-sonnet-5", timeout: int = 240) -> str:
    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model,
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
        timeout=timeout,
    )
    return msg.content[0].text


def call_critic_llm(prompt: str, backend: Optional[str] = None) -> str:
    if backend is None:
        backend = "anthropic-sdk" if os.environ.get("ANTHROPIC_API_KEY") else "claude-cli"
    if backend == "anthropic-sdk":
        return _call_anthropic_sdk(prompt)
    return _call_claude_cli(prompt)


def build_critic_prompt(
    failures: List[dict],
    current_system_prompt: str,
    variant: str,
    history: Optional[List[dict]] = None,
    max_examples: int = 6,
) -> str:
    parts = [CRITIC_INSTRUCTIONS]
    parts.append(f"\nFailure family (prompt variant): {variant}")
    parts.append(f"\nCurrent system prompt:\n---\n{current_system_prompt}\n---")

    if history:
        parts.append("\nPrevious attempts this session (system prompt -> train accuracy):")
        for h in history:
            parts.append(f"- accuracy {h['train_accuracy']:.2f} with prompt: {h['system_prompt'][:200]}")
        parts.append("Propose something meaningfully different from failed attempts.")

    parts.append(f"\nFailed examples ({min(len(failures), max_examples)} of {len(failures)}):")
    for i, f in enumerate(failures[:max_examples]):
        parts.append(
            f"\n### Example {i + 1}\n"
            f"TASK PROMPT:\n{f['prompt']}\n\n"
            f"MODEL OUTPUT:\n{f['output'][:800]}\n\n"
            f"CORRECT ANSWER: {f['gold_answer']}\n"
            f"MODEL'S ANSWER: {f['predicted_answer']}\n"
            f"PROVISIONAL CATEGORY: {f['failure_category']}"
        )
    return "\n".join(parts)


def run_critic(
    failures: List[dict],
    current_system_prompt: str,
    variant: str,
    history: Optional[List[dict]] = None,
    backend: Optional[str] = None,
) -> dict:
    prompt = build_critic_prompt(failures, current_system_prompt, variant, history)
    reply = call_critic_llm(prompt, backend=backend)
    parsed = _extract_json(reply)
    missing = [f for f in CRITIC_FIELDS if f not in parsed]
    if missing:
        raise ValueError(f"critic reply missing fields: {missing}")
    return parsed
