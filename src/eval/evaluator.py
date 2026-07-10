"""
Answer extraction, correctness scoring, format-compliance checking,
and provisional failure categorization.

Failure categories are *provisional* labels assigned mechanically from the
observable mismatch. Per the project docs, the real intervention-level labels
come later from intervention outcomes; these provisional tags exist so failures
can be clustered for LoRA training and inspected by the critic.

Categories:
  correct               - not a failure
  format_violation      - numeric answer is right but the required output format was not followed
  wrong_answer_negation - answer matches the counterfactual where the negated
                          operation was executed
  wrong_answer_distractor - wrong number, and the wrong number is explainable by
                            folding a distractor quantity into the computation
  wrong_answer_order    - wrong number on a reordered-facts example
  wrong_answer_arithmetic - wrong number with no structural explanation (default)
  no_answer             - no parsable number in the output
"""
from __future__ import annotations

import re
from typing import Optional

_WORD_TO_NUM = {}


def _build_word_map():
    ones = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    teens = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
             "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    for i, w in enumerate(ones):
        _WORD_TO_NUM[w] = i
    for i, w in enumerate(teens):
        _WORD_TO_NUM[w] = 10 + i
    for t in range(2, 10):
        _WORD_TO_NUM[tens[t]] = t * 10
        for o in range(1, 10):
            _WORD_TO_NUM[f"{tens[t]}-{ones[o]}"] = t * 10 + o


_build_word_map()

_ANSWER_PATTERNS = [
    re.compile(r"\\boxed\{\s*(-?\d[\d,]*)\s*\}"),
    re.compile(r"[Aa]nswer\s*[:=]?\s*(-?\d[\d,]*)"),
    re.compile(r"[Ff]inal\s+answer\s*[:=]?\s*(-?\d[\d,]*)"),
]


_NUMWORD_EXTRA = {"hundred", "thousand", "and"}
_NUMWORD_CUES = {"answer", "final", "total", "is", "has", "have", "with", "equals"}


def _parse_number_words(tokens: list) -> int:
    current = total = 0
    for w in tokens:
        if w == "and":
            continue
        if w == "hundred":
            current = max(current, 1) * 100
        elif w == "thousand":
            total += max(current, 1) * 1000
            current = 0
        else:
            current += _WORD_TO_NUM[w]
    return total + current


def _extract_number_words(text: str) -> Optional[int]:
    """Parse the last contiguous run of number words, gated on an answer cue
    (or a multi-word run) so incidental words like 'no one' don't produce
    phantom answers."""
    words = re.findall(r"[a-zA-Z-]+", text.lower())
    vocab = set(_WORD_TO_NUM) | _NUMWORD_EXTRA
    best = None  # (start_idx, tokens)
    i = 0
    while i < len(words):
        if words[i] in vocab:
            j = i
            while j < len(words) and words[j] in vocab:
                j += 1
            run = words[i:j]
            if any(w in _WORD_TO_NUM for w in run):
                best = (i, run)
            i = j
        else:
            i += 1
    if best is None:
        return None
    start, run = best
    meaningful = [w for w in run if w != "and"]
    cued = any(w in _NUMWORD_CUES for w in words[max(0, start - 3): start])
    if not cued and len(meaningful) < 2:
        return None
    return _parse_number_words(run)


def extract_answer(text: str, output_format: str = "none") -> Optional[int]:
    """Extract the model's final integer answer, most-explicit signal first.

    For 'prefixed' format the mandated final 'Answer: N' line takes precedence,
    so the graded number is the same one check_format validates.
    """
    if output_format == "prefixed":
        lines = [l for l in text.strip().splitlines() if l.strip()]
        if lines:
            m = re.fullmatch(r"Answer:\s*(-?\d[\d,]*)", lines[-1].strip())
            if m:
                return int(m.group(1).replace(",", ""))
    for pat in _ANSWER_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return int(matches[-1].replace(",", ""))
    # fall back to the last integer anywhere in the output
    nums = re.findall(r"-?\d[\d,]*", text)
    if nums:
        return int(nums[-1].replace(",", ""))
    # last resort: trailing number words ("Answer: one hundred forty-two")
    return _extract_number_words(text)


def check_format(text: str, output_format: str, answer: Optional[int]) -> bool:
    """True if the response obeys the explicit output constraint."""
    stripped = text.strip()
    if output_format in ("none", ""):
        return True
    if output_format == "number_only":
        return re.fullmatch(r"-?\d+", stripped) is not None
    if output_format == "one_line":
        return "\n" not in stripped and re.fullmatch(r"-?\d+", stripped) is not None
    if output_format == "prefixed":
        lines = [l for l in stripped.splitlines() if l.strip()]
        return bool(lines) and re.fullmatch(r"Answer:\s*-?\d+", lines[-1].strip()) is not None
    if output_format == "boxed":
        return re.search(r"\\boxed\{\s*-?\d+\s*\}", stripped) is not None
    return True


def _distractor_values(spec: dict) -> set:
    vals = set()
    for op in spec.get("operations", []):
        if op.get("is_distractor"):
            vals.add(op["operand"])
    return vals


def _values_if_distractor_folded(spec: dict, gold: int) -> set:
    """Simulate folding each distractor into the running value at its actual
    position (add or subtract), so folds that pass through a later multiply or
    divide are caught too."""
    ops = spec.get("operations", [])
    results = set()
    for i, dop in enumerate(ops):
        if not dop.get("is_distractor"):
            continue
        for sign in (1, -1):
            value = spec["start_value"]
            for j, op in enumerate(ops):
                if op.get("is_distractor"):
                    if j == i:
                        value += sign * op["operand"]
                    continue
                if not op["applies"]:
                    continue
                kind, n = op["kind"], op["operand"]
                if kind == "add":
                    value += n
                elif kind == "subtract":
                    value -= n
                elif kind == "multiply":
                    value *= n
                elif kind == "divide":
                    value //= n
            results.add(value)
    results.discard(gold)
    return results


def _value_if_negation_applied(spec: dict) -> Optional[int]:
    """Recompute ground truth as if the negated operation had actually happened."""
    has_negated = any(not op["applies"] and not op.get("is_distractor") for op in spec.get("operations", []))
    if not has_negated:
        return None
    value = spec["start_value"]
    for op in spec["operations"]:
        if op.get("is_distractor"):
            continue
        kind, n = op["kind"], op["operand"]
        if kind == "add":
            value += n
        elif kind == "subtract":
            value -= n
        elif kind == "multiply":
            value *= n
        elif kind == "divide":
            value //= n
    return value


def categorize_failure(
    example: dict,
    predicted: Optional[int],
    format_ok: bool,
    correct: bool,
) -> str:
    if correct and format_ok:
        return "correct"
    if predicted is None:
        return "no_answer"
    if correct and not format_ok:
        return "format_violation"

    variant = example["variant"]
    spec = example.get("spec", {})

    if variant in ("negation", "combined"):
        neg_value = _value_if_negation_applied(spec)
        if neg_value is not None and predicted == neg_value:
            return "wrong_answer_negation"
    if variant in ("irrelevant_information", "combined"):
        if predicted in _distractor_values(spec):
            return "wrong_answer_distractor"
        if predicted in _values_if_distractor_folded(spec, example["gold_answer"]):
            return "wrong_answer_distractor"
    if variant in ("reordered_facts",):
        return "wrong_answer_order"
    return "wrong_answer_arithmetic"


def evaluate_response(example: dict, response_text: str) -> dict:
    predicted = extract_answer(response_text, example.get("output_format", "none"))
    gold = example["gold_answer"]
    numeric_correct = predicted is not None and predicted == gold
    format_ok = check_format(response_text, example.get("output_format", "none"), predicted)
    # strict correctness = right number AND obeys any explicit format constraint
    correct = numeric_correct and format_ok
    category = categorize_failure(example, predicted, format_ok, numeric_correct)
    return {
        "predicted_answer": predicted,
        "gold_answer": gold,
        "numeric_correct": numeric_correct,
        "format_ok": format_ok,
        "correct": correct,
        "failure_category": category,
    }
