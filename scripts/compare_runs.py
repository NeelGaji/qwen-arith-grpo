"""Paired comparison of two evaluate.py runs on the same split (e.g. base vs adapter).

  python scripts/compare_runs.py outputs/base_validation_v1_oneshot outputs/grpo1_val

Counts questions that flipped wrong->right and right->wrong, per difficulty, with an exact
McNemar (sign) test p-value. A +3% gain with 6 fixes and 0 breaks is real; +3% from 15
fixes and 6 breaks on 300 questions mostly isn't.
"""
import json
import math
import os
import sys
from collections import defaultdict


def load(d):
    return {r["id"]: r for r in map(json.loads, open(os.path.join(d, "predictions.jsonl")))}


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


a_dir, b_dir = sys.argv[1], sys.argv[2]
A, B = load(a_dir), load(b_dir)
ids = sorted(set(A) & set(B))
groups = defaultdict(list)
for i in ids:
    groups[A[i]["difficulty"]].append(i)
    groups["overall"].append(i)
print(f"A = {a_dir}\nB = {b_dir}\n")
print(f"{'subset':<9}{'n':>5}{'acc A':>8}{'acc B':>8}{'fixed':>7}{'broken':>8}{'p':>8}")
for g in ["easy", "medium", "hard", "overall"]:
    if g not in groups:
        continue
    ok_a = [A[i]["bucket"] == "correct" for i in groups[g]]
    ok_b = [B[i]["bucket"] == "correct" for i in groups[g]]
    fixed = sum((not x) and y for x, y in zip(ok_a, ok_b))
    broken = sum(x and (not y) for x, y in zip(ok_a, ok_b))
    n = len(groups[g])
    print(f"{g:<9}{n:>5}{sum(ok_a)/n:>8.3f}{sum(ok_b)/n:>8.3f}{fixed:>7}{broken:>8}{mcnemar_p(fixed, broken):>8.3f}")
broken = [i for i in ids if A[i]["bucket"] == "correct" and B[i]["bucket"] != "correct"]
if broken:
    print("\nbroken by B (first 5):")
    for i in broken[:5]:
        print(f"  {A[i]['expression']} = {A[i]['gold']}  B: {B[i]['completion']!r}")
