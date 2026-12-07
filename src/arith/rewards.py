"""Reward functions for GRPO. They use the same fixed parser as inference.

Signature follows TRL: f(prompts, completions, answer, **kwargs) -> list[float].
`answer` comes from the dataset column of the same name.
"""
from .parsing import is_strict_format, parse_final


def _text(c):
    # conversational completions are [{"role": "assistant", "content": ...}]
    if isinstance(c, list):
        return c[-1]["content"] if c else ""
    return c


def starter_reward(completions, answer, **kwargs):
    """Course starter: 1.0 correct, 0.1 parsable but wrong, 0.0 otherwise."""
    out = []
    for c, gold in zip(completions, answer):
        pred = parse_final(_text(c))
        out.append(1.0 if pred == int(gold) else (0.1 if pred is not None else 0.0))
    return out


def strict_reward(completions, answer, **kwargs):
    """Like starter, but the format credit needs `FINAL: <int>` as the very last line
    (what the competition statement asks for). Correctness is still judged by parse_final."""
    out = []
    for c, gold in zip(completions, answer):
        t = _text(c)
        pred = parse_final(t)
        if pred == int(gold):
            out.append(1.0)
        else:
            out.append(0.1 if is_strict_format(t) else 0.0)
    return out


REWARDS = {"starter": starter_reward, "strict": strict_reward}


# ---- run-2 candidates ------------------------------------------------------------------
# Python arithmetic below is used ONLY to score training samples (allowed: it is the
# verifier in RLVR). It is never used to produce test predictions.

def near_miss_reward(completions, answer, **kwargs):
    """1.0 correct; parsable wrong answers get 0.1 + up to 0.4 for being close:
    0.4 * max(0, 1 - 10 * |pred - gold| / max(|gold|, 10)), i.e. credit fades to 0 at 10% off.
    Gives a gradient inside groups that are all wrong but differently wrong."""
    out = []
    for c, gold in zip(completions, answer):
        gold = int(gold)
        pred = parse_final(_text(c))
        if pred == gold:
            out.append(1.0)
        elif pred is None:
            out.append(0.0)
        else:
            rel = abs(pred - gold) / max(abs(gold), 10)
            out.append(0.1 + 0.4 * max(0.0, 1.0 - 10.0 * rel))
    return out


def step_check_reward(completions, answer, **kwargs):
    """1.0 correct; parsable wrong answers get 0.1 + 0.4 * (fraction of written
    `a op b = c` steps that are arithmetically right). Rewards correct intermediate
    products even when a later step slips; a completion with no checkable steps gets 0.1."""
    from .stepcheck import check_steps

    out = []
    for c, gold in zip(completions, answer):
        t = _text(c)
        pred = parse_final(t)
        if pred == int(gold):
            out.append(1.0)
        elif pred is None:
            out.append(0.0)
        else:
            n_ok, n = check_steps(t)
            out.append(0.1 + (0.4 * n_ok / n if n else 0.0))
    return out


REWARDS.update({"near_miss": near_miss_reward, "step_check": step_check_reward})


def exact_match(completions, answer, **kwargs):
    """Logged with weight 0 so every run reports train accuracy on the same scale."""
    return [float(parse_final(_text(c)) == int(g)) for c, g in zip(completions, answer)]
