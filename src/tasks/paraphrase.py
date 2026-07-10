"""
Deterministic paraphrase re-renderer.

Re-renders an existing example's underlying spec with alternative surface
templates while preserving semantics exactly: same operations, same gold
answer, same output-format requirement. Used for
  (a) behavioral probing — does a failure disappear under paraphrase?
      (H2: prompt sensitivity predicts external correctability), and
  (b) paraphrase-robustness evaluation of interventions.

Paraphrases vary: per-operation sentence templates, intro phrasing, question
phrasing, ordinal-connective style. They preserve: true operation order
semantics (reordered_facts examples stay shuffled, with ordinal markers), the
exact format_instruction, negation and distractor semantics, digits-vs-words
choices are re-rolled but only for variants that already allowed word numbers.
"""
from __future__ import annotations

import copy
import random
from typing import List

from src.tasks.arithmetic import number_to_words, ORDINALS

INTRO_TEMPLATES = [
    "{subject} starts with {n} {item}.",
    "{subject} begins the day with {n} {item}.",
    "At the start, {subject} has {n} {item}.",
    "{subject} initially has a collection of {n} {item}.",
]

QUESTION_TEMPLATES = [
    "How many {item} does {subject} have at the end?",
    "How many {item} does {subject} end up with?",
    "What is the final number of {item} {subject} has?",
    "After all of this, how many {item} does {subject} have?",
]

ADD_TEMPLATES = [
    "{ordinal}, {subject} receives {n} more {item}.",
    "{ordinal}, {subject} gets another {n} {item}.",
    "{ordinal}, {n} more {item} are given to {subject}.",
    "{ordinal}, {subject} acquires {n} additional {item}.",
]

SUB_TEMPLATES = [
    "{ordinal}, {subject} gives away {n} {item}.",
    "{ordinal}, {subject} hands out {n} of the {item}.",
    "{ordinal}, {n} of {subject}'s {item} are given away.",
    "{ordinal}, {subject} loses {n} {item}.",
]

MUL_TEMPLATES = [
    "{ordinal}, {subject} has the number of {item} multiplied by {n}.",
    "{ordinal}, the number of {item} {subject} has is multiplied by {n}.",
    "{ordinal}, {subject}'s count of {item} becomes {n} times what it was.",
]

DIV_TEMPLATES = [
    "{ordinal}, {subject} splits the {item} evenly, keeping one part out of every {n}.",
    "{ordinal}, the {item} are divided into {n} equal parts and {subject} keeps just one part.",
    "{ordinal}, {subject} keeps only one {n}th of the {item}, split evenly.",
]

NEG_TEMPLATES = {
    "add": [
        "{ordinal}, {subject} does NOT receive {n} more {item} (this does not happen).",
        "{ordinal}, although it was planned, {subject} never receives the {n} extra {item}.",
        "{ordinal}, the plan for {subject} to get {n} more {item} is cancelled and does not happen.",
    ],
    "subtract": [
        "{ordinal}, {subject} does NOT give away {n} {item} (this does not happen).",
        "{ordinal}, {subject} considers giving away {n} {item} but decides not to.",
        "{ordinal}, the plan for {subject} to give away {n} {item} is cancelled and does not happen.",
    ],
    "multiply": [
        "{ordinal}, {subject} does NOT have the number of {item} multiplied by {n} (this does not happen).",
        "{ordinal}, the multiplication of {subject}'s {item} by {n} never takes place.",
        "{ordinal}, a plan to multiply the {item} by {n} is cancelled and does not happen.",
    ],
    "divide": [
        "{ordinal}, {subject} does NOT split the {item} (this does not happen).",
        "{ordinal}, the planned splitting of the {item} into {n} parts never happens.",
        "{ordinal}, a plan to divide the {item} into {n} parts is cancelled and does not happen.",
    ],
}

DISTRACTOR_TEMPLATES = [
    "{ordinal}, {subject}'s friend separately has {n} {d_item}.",
    "{ordinal}, meanwhile, a friend of {subject} owns {n} {d_item}.",
    "{ordinal}, unrelatedly, {subject}'s neighbor keeps {n} {d_item}.",
]


def _fmt_number(n: int, allow_words: bool, rng: random.Random) -> str:
    if allow_words and rng.random() < 0.6:
        return number_to_words(n)
    return str(n)


def _render_op(op: dict, spec: dict, ordinal: str, allow_words: bool, rng: random.Random) -> str:
    subject, item = spec["subject"], spec["item"]
    n_str = _fmt_number(op["operand"], allow_words, rng)
    if op.get("is_distractor"):
        t = rng.choice(DISTRACTOR_TEMPLATES)
        return t.format(ordinal=ordinal, subject=subject, n=n_str,
                        d_item=op.get("distractor_item") or "items")
    if not op["applies"]:
        t = rng.choice(NEG_TEMPLATES[op["kind"]])
        return t.format(ordinal=ordinal, subject=subject, n=n_str, item=item)
    templates = {"add": ADD_TEMPLATES, "subtract": SUB_TEMPLATES,
                 "multiply": MUL_TEMPLATES, "divide": DIV_TEMPLATES}[op["kind"]]
    return rng.choice(templates).format(ordinal=ordinal, subject=subject, n=n_str, item=item)


def paraphrase_example(example: dict, k: int = 4, seed: int = 0) -> List[dict]:
    """Return k paraphrased copies of `example` (originals excluded).

    Deterministic given (example content, k, seed). Each copy has a new
    'prompt', plus 'paraphrase_id' and 'is_paraphrase': True.
    """
    spec = example["spec"]
    variant = example["variant"]
    allow_words = variant in ("unusual_formatting", "combined")
    out = []
    for p in range(k):
        rng = random.Random((example["seed"] * 31 + seed) * 1000 + p + 1)
        subject, item = spec["subject"], spec["item"]

        intro_n = _fmt_number(spec["start_value"], allow_words, rng)
        intro = rng.choice(INTRO_TEMPLATES).format(subject=subject, n=intro_n, item=item)

        ops = spec["operations"]
        ordinals = ORDINALS[: len(ops)]
        sentences = [
            _render_op(op, spec, ordinals[i], allow_words, rng)
            for i, op in enumerate(ops)
        ]

        order = list(range(len(sentences)))
        if spec.get("shuffled"):
            rng.shuffle(order)
        body = " ".join(sentences[i] for i in order)

        question = rng.choice(QUESTION_TEMPLATES).format(subject=subject, item=item)
        fmt_instr = example.get("format_instruction", "")

        prompt = f"{intro} {body}\n\n{question}\n{fmt_instr}"

        para = copy.deepcopy(example)
        para["prompt"] = prompt
        para["paraphrase_id"] = p
        para["is_paraphrase"] = True
        out.append(para)
    return out


if __name__ == "__main__":
    import json

    examples = []
    with open("data/generated/dataset.jsonl") as f:
        for line in f:
            examples.append(json.loads(line))

    wanted = {"negation": None, "irrelevant_information": None, "reordered_facts": None}
    for ex in examples:
        if ex["variant"] in wanted and wanted[ex["variant"]] is None:
            wanted[ex["variant"]] = ex

    for variant, ex in wanted.items():
        print(f"\n===== {ex['id']} (gold={ex['gold_answer']}) =====")
        print("ORIGINAL:", ex["prompt"][:250])
        for para in paraphrase_example(ex, k=2, seed=0):
            assert para["gold_answer"] == ex["gold_answer"]
            assert para["format_instruction"] == ex["format_instruction"]
            print(f"--- paraphrase {para['paraphrase_id']}:", para["prompt"][:250])
        # determinism check
        a = paraphrase_example(ex, k=2, seed=0)
        b = paraphrase_example(ex, k=2, seed=0)
        assert [p["prompt"] for p in a] == [p["prompt"] for p in b], "nondeterministic!"
    print("\nparaphrase smoke test OK")
