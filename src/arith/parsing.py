"""Fixed answer parser plus diagnostics.

`parse_final` is THE parser used for predictions and for reward. It takes the integer on
the LAST line that starts with `FINAL:`. Everything else in this file is diagnostics only
and must never feed a prediction.
"""
import re

# Optional leading sign, digits with optional thousands commas, optional trailing junk
# like a period. "FINAL: -1,234." -> -1234
_FINAL_RE = re.compile(r"^\s*\**\s*FINAL\s*:\s*\**\s*([+-]?\d[\d,]*)\b", re.IGNORECASE)


def parse_final(text: str):
    """Return int from the last `FINAL: <int>` line, or None if there is none."""
    for line in reversed(text.strip().splitlines()):
        m = _FINAL_RE.match(line)
        if m:
            try:
                return int(m.group(1).replace(",", ""))
            except ValueError:
                return None
    return None


def is_strict_format(text: str) -> bool:
    """True when the very last non-empty line is `FINAL: <int>` and nothing else."""
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return False
    return re.fullmatch(r"\s*FINAL:\s*[+-]?\d+\s*", lines[-1]) is not None


def classify(text: str, gold: int, hit_max_tokens: bool) -> str:
    """Bucket one completion. Order matters: first matching bucket wins.

    correct          parsed answer == gold
    truncated        no parsable FINAL and generation hit the token limit
    no_final         no parsable FINAL line, finished on its own
    wrong_math       parsed an integer but it is wrong
    """
    pred = parse_final(text)
    if pred is not None and pred == gold:
        return "correct"
    if pred is None:
        return "truncated" if hit_max_tokens else "no_final"
    return "wrong_math"


def gold_appears(text: str, gold: int) -> bool:
    """Diagnostic: does the gold integer appear anywhere as a standalone number?
    High rate among no_final misses => the model can do the math but not the format."""
    nums = re.findall(r"(?<![\d.])-?\d[\d,]*(?!\d|\.\d)", text)
    return any(n.replace(",", "") == str(gold) for n in nums)
