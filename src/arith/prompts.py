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
