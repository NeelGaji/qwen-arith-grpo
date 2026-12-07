import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arith.parsing import classify, gold_appears, is_strict_format, parse_final


def test_basic():
    assert parse_final("43 - 17 = 26\n26 * 6 = 156\nFINAL: 156") == 156


def test_negative_and_commas():
    assert parse_final("FINAL: -42") == -42
    assert parse_final("FINAL: 1,567") == 1567


def test_last_final_wins():
    assert parse_final("FINAL: 3\nwait, recheck\nFINAL: 4") == 4


def test_trailing_period_and_bold():
    assert parse_final("**FINAL: 85**") == 85
    assert parse_final("FINAL: 85.") == 85


def test_missing():
    assert parse_final("The answer is 85") is None
    assert parse_final("") is None


def test_final_must_start_line():
    # mid-sentence FINAL is not accepted: the spec says a separate line
    assert parse_final("so the FINAL: 85") is None


def test_strict():
    assert is_strict_format("a\nFINAL: 5")
    assert not is_strict_format("FINAL: 5\nhope that helps")
    assert not is_strict_format("FINAL: 5.")


def test_classify():
    assert classify("FINAL: 5", 5, False) == "correct"
    assert classify("FINAL: 6", 5, False) == "wrong_math"
    assert classify("answer 5", 5, False) == "no_final"
    assert classify("12 * 3 = ", 5, True) == "truncated"


def test_gold_appears():
    assert gold_appears("The answer is 156.", 156)
    assert not gold_appears("1567", 156)
    assert gold_appears("result -3", -3)
