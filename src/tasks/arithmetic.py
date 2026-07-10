"""
Controlled arithmetic word-problem generator.

Design goals (per project spec):
  - objective evaluation      -> ground truth is computed programmatically, exact-match int
  - automatically generated   -> template + RNG, no manual authoring
  - controllable difficulty   -> `difficulty` = number of chained operations
  - interpretable failures    -> each example carries a `variant` tag that names the
                                  specific manipulation applied, which becomes the
                                  provisional failure category when the model errs on it

Variants implement the manipulation axes called out in the brief:
  base                     - clean control problem, no manipulation
  irrelevant_information   - distractor sentences with irrelevant numbers
  negation                 - an action is stated and then explicitly negated
  multiple_operations      - same as base but with a higher operation count
  unusual_formatting       - digits spelled out, odd casing/spacing, bullet layout
  reordered_facts          - sentences shuffled out of chronological order,
                              disambiguated only by explicit ordinal markers
  output_constraints       - a specific, mechanically-checkable output format is required
  combined                 - stacks 2-3 of the above perturbations at once (stress test)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict
from typing import List, Optional

VARIANTS = [
    "base",
    "irrelevant_information",
    "negation",
    "multiple_operations",
    "unusual_formatting",
    "reordered_facts",
    "output_constraints",
    "combined",
]

SUBJECTS = [
    "Maria", "James", "Aisha", "Wei", "Carlos", "Priya", "Noah", "Fatima",
    "Liam", "Sofia", "Kenji", "Elena", "Omar", "Grace", "Ivan", "Zara",
]
ITEMS = [
    "apples", "marbles", "stickers", "books", "pencils", "coins",
    "postcards", "seashells", "beads", "tomatoes", "trading cards", "balloons",
]
DISTRACTOR_ITEMS = [
    "oranges", "notebooks", "buttons", "photographs", "stamps", "keys",
]

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEENS = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
          "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
ORDINALS = ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh"]


def number_to_words(n: int) -> str:
    """Minimal English number-to-words for 0-999999 (no external deps)."""
    if n < 0:
        return "negative " + number_to_words(-n)
    if n < 10:
        return ONES[n]
    if n < 20:
        return TEENS[n - 10]
    if n < 100:
        t, o = divmod(n, 10)
        return TENS[t] + (f"-{ONES[o]}" if o else "")
    if n < 1000:
        h, rem = divmod(n, 100)
        return ONES[h] + " hundred" + (f" {number_to_words(rem)}" if rem else "")
    th, rem = divmod(n, 1000)
    return number_to_words(th) + " thousand" + (f" {number_to_words(rem)}" if rem else "")


@dataclass
class Operation:
    kind: str            # add | subtract | multiply | divide
    operand: int
    applies: bool = True         # False => mentioned but negated; excluded from ground truth
    is_distractor: bool = False  # a fact with a number that never touches the running value
    distractor_item: Optional[str] = None


@dataclass
class ProblemSpec:
    example_id: str
    seed: int
    variant: str
    difficulty: int
    subject: str
    item: str
    start_value: int
    operations: List[Operation]
    output_format: str   # none | number_only | prefixed | boxed | one_line
    shuffled: bool = False


def _gen_core_operations(rng: random.Random, start_value: int, n_ops: int) -> tuple[List[Operation], int]:
    ops: List[Operation] = []
    value = start_value
    for _ in range(n_ops):
        kind = rng.choices(["add", "subtract", "multiply", "divide"], weights=[0.40, 0.35, 0.15, 0.10])[0]
        if kind == "subtract" and value <= 1:
            kind = "add"
        if kind == "divide":
            divisors = [d for d in range(2, 7) if value % d == 0 and value // d >= 1]
            if not divisors:
                kind = "add"
        if kind == "multiply" and value > 20000:
            kind = "add"

        if kind == "add":
            operand = rng.randint(1, 50)
            value = value + operand
        elif kind == "subtract":
            operand = rng.randint(1, min(value - 1, 50))
            value = value - operand
        elif kind == "multiply":
            operand = rng.randint(2, 4)
            value = value * operand
        else:  # divide
            divisors = [d for d in range(2, 7) if value % d == 0 and value // d >= 1]
            operand = rng.choice(divisors)
            value = value // operand
        ops.append(Operation(kind=kind, operand=operand))
    return ops, value


def generate_problem(example_id: str, seed: int, variant: str, difficulty: int) -> ProblemSpec:
    assert variant in VARIANTS, f"unknown variant {variant}"
    rng = random.Random(seed)
    subject = rng.choice(SUBJECTS)
    item = rng.choice(ITEMS)
    start_value = rng.randint(10, 200)

    n_ops = difficulty
    if variant == "multiple_operations":
        n_ops = max(difficulty, 4)
    if variant == "combined":
        n_ops = max(difficulty, 3)

    ops, _ = _gen_core_operations(rng, start_value, n_ops)

    if variant in ("negation", "combined") and len(ops) >= 1:
        pos = rng.randrange(len(ops) + 1)
        neg_kind = rng.choice(["add", "subtract"])
        neg_operand = rng.randint(1, 30)
        negated = Operation(kind=neg_kind, operand=neg_operand, applies=False)
        ops.insert(pos, negated)

    if variant in ("irrelevant_information", "combined"):
        n_distractors = 2 if variant == "combined" else rng.choice([1, 2])
        for _ in range(n_distractors):
            pos = rng.randrange(len(ops) + 1)
            d_item = rng.choice([d for d in DISTRACTOR_ITEMS])
            d_operand = rng.randint(1, 200)
            ops.insert(pos, Operation(kind="add", operand=d_operand, is_distractor=True, distractor_item=d_item))

    output_format = "none"
    if variant in ("output_constraints", "combined"):
        output_format = rng.choice(["number_only", "prefixed", "boxed", "one_line"])

    shuffled = variant in ("reordered_facts", "combined")

    return ProblemSpec(
        example_id=example_id,
        seed=seed,
        variant=variant,
        difficulty=difficulty,
        subject=subject,
        item=item,
        start_value=start_value,
        operations=ops,
        output_format=output_format,
        shuffled=shuffled,
    )


def compute_ground_truth(spec: ProblemSpec) -> int:
    value = spec.start_value
    for op in spec.operations:
        if op.is_distractor or not op.applies:
            continue
        if op.kind == "add":
            value += op.operand
        elif op.kind == "subtract":
            value -= op.operand
        elif op.kind == "multiply":
            value *= op.operand
        elif op.kind == "divide":
            value //= op.operand
    return value


_ACTION_TEMPLATES = {
    "add": "receives {n} more {item}",
    "subtract": "gives away {n} {item}",
    "multiply": "has the number of {item} multiplied by {n}",
    "divide": "splits the {item} evenly, keeping one part out of every {n}",
}
_NEGATION_ACTION_TEMPLATES = {
    "add": "receive {n} more {item}",
    "subtract": "give away {n} {item}",
    "multiply": "have the number of {item} multiplied by {n}",
    "divide": "split the {item} evenly, keeping one part out of every {n}",
}


def _fmt_number(n: int, unusual: bool, rng: random.Random) -> str:
    if unusual and rng.random() < 0.6:
        return number_to_words(n)
    return str(n)


def _render_sentence(spec: ProblemSpec, op: Operation, ordinal: str, unusual: bool, rng: random.Random) -> str:
    item = spec.item
    n_str = _fmt_number(op.operand, unusual, rng)
    if op.is_distractor:
        d_item = op.distractor_item or "items"
        n2_str = _fmt_number(op.operand, unusual, rng)
        return f"{ordinal}, {spec.subject}'s friend separately has {n2_str} {d_item}."
    if not op.applies:
        action = _NEGATION_ACTION_TEMPLATES[op.kind].format(n=n_str, item=item)
        return f"{ordinal}, {spec.subject} does NOT {action} (this does not happen)."
    action = _ACTION_TEMPLATES[op.kind].format(n=n_str, item=item)
    return f"{ordinal}, {spec.subject} {action}."


def render_problem(spec: ProblemSpec) -> dict:
    """Returns {"prompt": str, "output_format": str, "format_instruction": str}."""
    rng = random.Random(spec.seed + 999)
    unusual = spec.variant in ("unusual_formatting", "combined")

    intro_n = _fmt_number(spec.start_value, unusual, rng)
    intro = f"{spec.subject} starts with {intro_n} {spec.item}."

    ordinals = ORDINALS[: len(spec.operations)] if spec.operations else []
    sentences = [
        _render_sentence(spec, op, ordinals[i], unusual, rng)
        for i, op in enumerate(spec.operations)
    ]

    order = list(range(len(sentences)))
    if spec.shuffled:
        rng.shuffle(order)
    body_sentences = [sentences[i] for i in order]

    question = f"How many {spec.item} does {spec.subject} have at the end?"

    format_instruction = ""
    output_format = spec.output_format
    if output_format == "number_only":
        format_instruction = "Respond with only the final number and nothing else."
    elif output_format == "prefixed":
        format_instruction = "End your response with a final line of the exact form: Answer: <number>"
    elif output_format == "boxed":
        format_instruction = "Give your final answer in the exact form: \\boxed{<number>}"
    elif output_format == "one_line":
        format_instruction = "Respond in exactly one line containing only the final integer, no words."
    else:
        format_instruction = "State your final numeric answer clearly at the end, e.g. 'Answer: 42'."

    if unusual and rng.random() < 0.5:
        body = "\n".join(f"* {s}" for s in body_sentences)
        prompt = f"{intro.upper() if rng.random() < 0.3 else intro}\n{body}\n\n{question}\n{format_instruction}"
    else:
        body = " ".join(body_sentences)
        prompt = f"{intro} {body}\n\n{question}\n{format_instruction}"

    return {
        "prompt": prompt,
        "output_format": output_format,
        "format_instruction": format_instruction,
    }


def build_example(example_id: str, seed: int, variant: str, difficulty: int) -> dict:
    spec = generate_problem(example_id, seed, variant, difficulty)
    rendered = render_problem(spec)
    gold = compute_ground_truth(spec)
    return {
        "id": example_id,
        "seed": seed,
        "variant": variant,
        "difficulty": difficulty,
        "prompt": rendered["prompt"],
        "output_format": rendered["output_format"],
        "format_instruction": rendered["format_instruction"],
        "gold_answer": gold,
        "spec": {
            "subject": spec.subject,
            "item": spec.item,
            "start_value": spec.start_value,
            "operations": [asdict(o) for o in spec.operations],
            "shuffled": spec.shuffled,
        },
    }


def generate_dataset(n_per_variant: int, base_seed: int, difficulties: List[int] = None) -> List[dict]:
    """Deterministic given (n_per_variant, base_seed, difficulties)."""
    difficulties = difficulties or [2, 3]
    examples = []
    counter = 0
    for variant in VARIANTS:
        for i in range(n_per_variant):
            difficulty = difficulties[i % len(difficulties)]
            example_id = f"{variant}_{difficulty}_{i:04d}"
            seed = base_seed * 1_000_003 + counter
            counter += 1
            examples.append(build_example(example_id, seed, variant, difficulty))
    return examples
