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
