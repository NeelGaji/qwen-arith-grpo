"""Diagnose WHERE wrong answers go wrong, from evaluate.py's predictions.jsonl.

Analysis only: this re-checks the model's written steps with Python arithmetic. That is
fine for diagnostics and reward design, but must never be used to produce predictions.

For each wrong answer it finds the first written step `<lhs> = <number>` whose lhs does not
evaluate to the number, and labels the miss by that step's operator:
  mult_error / sub_error / add_error   that step's arithmetic is wrong
  chain_error     every written step is right, yet the answer is wrong
                  (wrong operands copied, wrong order of operations, dropped a term)
  final_copy      steps right and last step result != FINAL value
  no_steps        no checkable steps (answer-only), so we can't say which op failed

Usage:
  python scripts/analyze_misses.py outputs/base_validation_v1_oneshot outputs/base_validation_v2_steps_fewshot
  python scripts/analyze_misses.py --difficulty all --show 5 outputs/base_validation_v1_oneshot
"""
import argparse
import ast
import json
import operator
import os
import re
from collections import Counter, defaultdict

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
_STEP = re.compile(r"^\s*([\d\s+\-*()x×]+?)\s*=\s*(-?[\d,]+)\s*$")


def safe_eval(expr):
    expr = expr.replace("×", "*").replace("x", "*")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError(expr)

    return ev(ast.parse(expr.strip(), mode="eval"))


def pattern(expr):
    return re.sub(r"\d+", "N", expr)


def steps_of(text):
    out = []
    for line in text.splitlines():
        # allow chained "a * b = c = d": check each '=' segment against the first lhs
        if line.strip().upper().startswith("FINAL"):
            continue
        parts = [p.strip() for p in line.split("=")]
        if len(parts) < 2:
            continue
        lhs = parts[0]
        for rhs in parts[1:]:
            m = re.fullmatch(r"-?[\d,]+", rhs)
            if m and re.fullmatch(r"[\d\s+\-*()x×]+", lhs) and re.search(r"[+\-*x×]", lhs):
                out.append((lhs, int(rhs.replace(",", ""))))
            if not re.fullmatch(r"[\d\s+\-*()x×,]+", rhs):
                break
            lhs = rhs
    return out


def main_op(lhs):
    try:
        tree = ast.parse(lhs.replace("×", "*").replace("x", "*").strip(), mode="eval").body
        return {ast.Mult: "mult", ast.Sub: "sub", ast.Add: "add"}.get(type(getattr(tree, "op", None)), "other")
    except SyntaxError:
        return "other"


def diagnose(r):
    steps = steps_of(r["completion"])
    if not steps:
        return "no_steps", None
    for lhs, val in steps:
        try:
            true = safe_eval(lhs)
        except Exception:
            continue
        if true != val:
            return f"{main_op(lhs)}_error", (lhs, val, true)
    if r["pred"] is not None and r["pred"] != steps[-1][1]:
        return "final_copy", None
    return "chain_error", None


def analyze(run_dir, difficulty, show):
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "predictions.jsonl"))]
    misses = [r for r in rows if r["bucket"] != "correct"
              and (difficulty == "all" or r["difficulty"] == difficulty)]
    print(f"\n=== {os.path.basename(run_dir.rstrip('/'))}  ({difficulty} misses: {len(misses)}) ===")
    by_pat = defaultdict(Counter)
    examples = defaultdict(list)
    mult_err = []
    for r in misses:
        if r["bucket"] != "wrong_math":
            label, info = r["bucket"], None
        else:
            label, info = diagnose(r)
        by_pat[pattern(r["expression"])][label] += 1
        examples[label].append(r)
        if label == "mult_error" and info:
            lhs, val, true = info
            mult_err.append((lhs, val, true))
    total = Counter()
    for p, c in sorted(by_pat.items()):
        total.update(c)
        print(f"  {p:<14} n={sum(c.values()):>3}  " + "  ".join(f"{k}={v}" for k, v in c.most_common()))
    print(f"  {'TOTAL':<14} n={sum(total.values()):>3}  " + "  ".join(f"{k}={v}" for k, v in total.most_common()))
    if mult_err:
        same_len = sum(len(str(v)) == len(str(t)) for _, v, t in mult_err)
        close = sum(abs(v - t) <= 0.05 * abs(t) for _, v, t in mult_err)
        print(f"  mult errors: {len(mult_err)} | right #digits: {same_len} | within 5%: {close}")
    for label, rs in examples.items():
        for r in rs[:show]:
            print(f"\n  [{label}] {r['expression']} = {r['gold']}  (pred {r['pred']})")
            print("    " + r["completion"].strip().replace("\n", "\n    "))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--difficulty", default="hard", choices=["easy", "medium", "hard", "all"])
    ap.add_argument("--show", type=int, default=3, help="example completions per label")
    a = ap.parse_args()
    for d in a.run_dirs:
        analyze(d, a.difficulty, a.show)
