"""Fixed prompt templates.

The competition requires ONE fixed template for every test question, and it must not
depend on row id or difficulty. Pick a template by name; never edit a template in place
once a run has been reported with it -- add a new name instead, so results stay traceable.
"""

SYSTEM = "You are a careful assistant that solves integer arithmetic step by step."

_INSTRUCTION = (
    "Solve the arithmetic problem. Follow the usual order of operations "
    "(parentheses first, then multiplication, then addition and subtraction, left to right). "
    "Write one short step per line, then finish with a final line exactly of the form\n"
    "FINAL: <integer>"
)

_ONE_SHOT_Q = "(43 - 17) * 6"
_ONE_SHOT_A = "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"

TEMPLATES = {
    # Zero-shot: instruction only.
    "v1_zeroshot": lambda expr: [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{_INSTRUCTION}\n\nProblem: {expr}"},
    ],
    # One-shot: same instruction plus a fixed worked example (the one from the
    # competition page, so it is not taken from train/val/test).
    "v1_oneshot": lambda expr: [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{_INSTRUCTION}\n\nProblem: {_ONE_SHOT_Q}"},
        {"role": "assistant", "content": _ONE_SHOT_A},
        {"role": "user", "content": f"Problem: {expr}"},
    ],
}

# ---- v2: force visible working ------------------------------------------------------
# Smoke test on the base model showed v1_zeroshot gets 100% format but ~5 new tokens: the
# model answers "FINAL: N" with no working, and misses every hard question. v2 makes the
# working mandatory. All worked examples below are written by us and do not appear in
# train/validation/test (checked); three come from the competition page.

SYSTEM_V2 = "You are a careful math tutor. You always show your work before the answer."

_INSTRUCTION_V2 = (
    "Compute the value of the expression step by step.\n"
    "Rules:\n"
    "- Respect order of operations: parentheses first, then multiplication, then addition "
    "and subtraction from left to right.\n"
    "- Write exactly one calculation per line, in the form `a op b = c`.\n"
    "- Do not skip steps, even when the problem looks easy.\n"
    "- After the steps, write the last line exactly as `FINAL: <integer>` and nothing after it."
)

# Same rules, plus: break multi-digit multiplication into tens and ones.
_INSTRUCTION_V2_DECOMP = _INSTRUCTION_V2.replace(
    "- Do not skip steps",
    "- When multiplying two numbers that both have two or more digits, split the second "
    "number into tens and ones, multiply each part, then add.\n- Do not skip steps",
)

_SHOTS_STEPS = [
    ("47 + 38", "47 + 38 = 85\nFINAL: 85"),
    ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
    ("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"),
]

_SHOTS_DECOMP = _SHOTS_STEPS + [
    ("58 * 47 - 19",
     "58 * 40 = 2320\n58 * 7 = 406\n2320 + 406 = 2726\n2726 - 19 = 2707\nFINAL: 2707"),
]


def _fewshot(system, instruction, shots, expr):
    msgs = [{"role": "system", "content": system}]
    for i, (q, a) in enumerate(shots):
        content = f"{instruction}\n\nExpression: {q}" if i == 0 else f"Expression: {q}"
        msgs += [{"role": "user", "content": content}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": f"Expression: {expr}"})
    return msgs


TEMPLATES.update({
    "v2_steps_zeroshot": lambda expr: [
        {"role": "system", "content": SYSTEM_V2},
        {"role": "user", "content": f"{_INSTRUCTION_V2}\n\nExpression: {expr}"},
    ],
    "v2_steps_fewshot": lambda expr: _fewshot(SYSTEM_V2, _INSTRUCTION_V2, _SHOTS_STEPS, expr),
    "v2_decomp_fewshot": lambda expr: _fewshot(
        SYSTEM_V2, _INSTRUCTION_V2_DECOMP, _SHOTS_DECOMP, expr),
})


# ---- t*: SFT trace templates (user message only, no few-shot; the trace is learned) ----
# t1_digit reproduces the teammate's prompt from branch accuracy-93.333 word for word.
_T1_DIGIT = ("Work from right to left by columns. For multiplication use digit products and "
             "carry; for subtraction use borrow. For compound expressions first evaluate the "
             "parenthesized or multiplication operation. For each operation write the "
             "expression, then digit,carry (or digit,borrow) pairs from right to left separated "
             "by spaces, then -> result. Keep working concise.")
_T2_PP = ("Use standard order of operations. Write one step per line in the form a op b = c. "
          "When both factors of a multiplication have two or more digits, split the second "
          "factor by place value, multiply each part, then add the partial products.")

TEMPLATES.update({
    "t1_digit": lambda expr: [{"role": "user", "content":
        f"Calculate {expr}. {_T1_DIGIT} End with a separate line FINAL: followed by the integer answer."}],
    "t2_pp": lambda expr: [{"role": "user", "content":
        f"Calculate {expr}. {_T2_PP} End with a separate line FINAL: followed by the integer answer."}],
})

DEFAULT_TEMPLATE = "v1_zeroshot"


def build_messages(expr: str, template: str = DEFAULT_TEMPLATE):
    if template not in TEMPLATES:
        raise KeyError(f"unknown template {template!r}; choose from {sorted(TEMPLATES)}")
    return TEMPLATES[template](expr)


def build_prompt(tokenizer, expr: str, template: str = DEFAULT_TEMPLATE) -> str:
    """Render with the model's own chat template, ready for generation."""
    return tokenizer.apply_chat_template(
        build_messages(expr, template), tokenize=False, add_generation_prompt=True
    )
