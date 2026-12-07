import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arith.stepcheck import check_steps
from arith.traces import digit_trace, pp_trace, shape_of, synth_expressions


def test_pp_two_by_two():
    t = pp_trace("66 * 78 - 26", 5122)
    assert t.splitlines() == ["66 * 78 = 66 * 70 + 66 * 8", "66 * 70 = 4620", "66 * 8 = 528",
                              "4620 + 528 = 5148", "5148 - 26 = 5122", "FINAL: 5122"]
    ok, n = check_steps(t)
    assert ok == n == 5


def test_pp_simple_and_round():
    assert pp_trace("(43 - 17) * 6") == "43 - 17 = 26\n26 * 6 = 156\nFINAL: 156"
    assert pp_trace("12 * 70") == "12 * 70 = 840\nFINAL: 840"
    assert pp_trace("3 + 4 * 5") == "4 * 5 = 20\n3 + 20 = 23\nFINAL: 23"


def test_digit_matches_teammate():
    # exact string their traces.py produces
    assert digit_trace("66 * 78 - 26", 5122) == (
        "66*78: 8,4 4,9 1,5 -> 5148\n5148-26: 2,0 2,0 1,0 5,0 -> 5122\nFINAL: 5122")


def test_synth_same_shapes_and_excludes():
    train = ["66 * 78 - 26", "31 * 67 - 32", "(45 - 12) * 7"]
    out = synth_expressions(train, 50, seed=1, exclude={"50 * 70 - 30"})
    assert len(set(out)) == 50 and not set(out) & set(train)
    assert {shape_of(e) for e in out} <= {shape_of(e) for e in train}
