import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arith.rewards import starter_reward, strict_reward


def conv(t):
    return [{"role": "assistant", "content": t}]


def test_starter():
    comps = [conv("2+2=4\nFINAL: 4"), conv("FINAL: 5"), conv("four"), "FINAL: 4"]
    assert starter_reward(comps, [4, 4, 4, 4]) == [1.0, 0.1, 0.0, 1.0]


def test_strict_format_credit_needs_last_line():
    comps = [conv("FINAL: 5\nhope this helps"), conv("x\nFINAL: 5"), conv("FINAL: 4\nok")]
    assert strict_reward(comps, [4, 4, 4]) == [0.0, 0.1, 1.0]
