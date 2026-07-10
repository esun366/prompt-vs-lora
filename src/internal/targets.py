"""
Construct supervised correction targets from problem specs.

Because the generator knows the exact operation sequence, we can render a
canonical step-by-step solution for any example — including the behaviors the
model must learn: skipping negated operations, ignoring distractor facts,
processing reordered facts in their true (ordinal) order, and emitting the
required output format.
"""
from __future__ import annotations


def _op_line(subject: str, item: str, op: dict, value_before: int) -> tuple[str, int]:
    kind, n = op["kind"], op["operand"]
    if kind == "add":
        after = value_before + n
        line = f"{subject} receives {n} more: {value_before} + {n} = {after}."
    elif kind == "subtract":
        after = value_before - n
        line = f"{subject} gives away {n}: {value_before} - {n} = {after}."
    elif kind == "multiply":
        after = value_before * n
        line = f"The {item} are multiplied by {n}: {value_before} * {n} = {after}."
    else:
        after = value_before // n
        line = f"The {item} are split, keeping one part in {n}: {value_before} / {n} = {after}."
    return line, after


def build_target(example: dict) -> str:
    spec = example["spec"]
    subject, item = spec["subject"], spec["item"]
    value = spec["start_value"]
    lines = [f"{subject} starts with {value} {item}."]

    for op in spec["operations"]:
        if op.get("is_distractor"):
            d_item = op.get("distractor_item") or "items"
            lines.append(f"The fact about {d_item} is irrelevant to {subject}'s {item}, so I ignore it.")
            continue
        if not op["applies"]:
            lines.append("The next event explicitly does NOT happen, so the count stays "
                         f"at {value}.")
            continue
        line, value = _op_line(subject, item, op, value)
        lines.append(line)

    gold = example["gold_answer"]
    fmt = example.get("output_format", "none")
    reasoning = " ".join(lines)

    if fmt == "number_only" or fmt == "one_line":
        # constrained formats require the bare number as the whole response
        return str(gold)
    if fmt == "boxed":
        return f"{reasoning}\n\\boxed{{{gold}}}"
    # prefixed and unconstrained both end with the canonical answer line
    return f"{reasoning}\nAnswer: {gold}"
