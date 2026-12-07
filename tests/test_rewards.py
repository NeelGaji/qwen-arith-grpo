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


from arith.rewards import near_miss_reward, step_check_reward  # noqa: E402
from arith.stepcheck import check_steps  # noqa: E402


def test_near_miss():
    r = near_miss_reward([conv("FINAL: 4606"), conv("FINAL: 4706"), conv("FINAL: 12"), conv("x")],
                         [4606] * 4)
    assert r[0] == 1.0 and 0.1 < r[1] < 0.5 and r[2] == 0.1 and r[3] == 0.0
    # closer is better
    assert near_miss_reward([conv("FINAL: 4616")], [4606])[0] > r[1]


def test_step_check():
    assert check_steps("49 * 94 = 4706\n4706 - 79 = 4627\nFINAL: 4627") == (1, 2)
    assert check_steps("35 * 44 - 34 = 1598 - 34 = 1564\nFINAL: 1564") == (1, 2)
    assert check_steps("no steps here\nFINAL: 5") == (0, 0)
    good_mult = step_check_reward([conv("49 * 94 = 4606\n4606 - 79 = 4527\nFINAL: 4537")], [4527])[0]
    bad_mult = step_check_reward([conv("49 * 94 = 4706\n4706 - 79 = 4627\nFINAL: 4627")], [4527])[0]
    assert good_mult > bad_mult > 0.1
