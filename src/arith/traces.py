"""SFT target construction and synthetic expressions. TRAINING ONLY: never import from
inference (predict.py / generate.py); test answers must come from the model.

Two trace formats:

  digit  Teammate's format from branch accuracy-93.333 (0.933 public). Per operation, digit
         and carry pairs right to left: "66*78: 8,4 4,9 1,5 -> 5148". The middle column "4,9" is
         6*7 + 6*8 + carry 4 = 94 done in ONE step: its 2x2-digit columns
         hide a SUM of digit products plus carry in one token pair, and every one of its 18
         validation misses is a slip inside such a multiplication.
  pp     Partial products, each line a checkable `a op b = c`:
             66 * 78 = 66 * 70 + 66 * 8
             66 * 70 = 4620
             66 * 8 = 528
             4620 + 528 = 5148
             5148 - 26 = 5122
             FINAL: 5122
         Every step is 2-digit x 1-digit (times a power of ten) or an addition, which the
         model already does at ~99% (val medium), and step_check reward can score each line.
"""
import ast
import random
import re
from collections import defaultdict

_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}
_PY = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}


def _post_order(expr):
    """Yield (a, op, b, result) for every binary op in evaluation order."""
    steps = []

    def visit(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -visit(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = visit(n.left), visit(n.right)
            op = _OPS[type(n.op)]
            r = _PY[op](a, b)
            steps.append((a, op, b, r))
            return r
        raise ValueError(f"unsupported node in {expr!r}")

    value = visit(ast.parse(expr, mode="eval").body)
    return steps, value


# ---- digit format (port of the teammate's traces.py, same output) ----------------------

def _digits(n):
    return list(map(int, str(n)[::-1]))


def _digit_op(a, b, op):
    x, y = _digits(a), _digits(b)
    c, ds, terms = 0, [], []
    if op == "*":
        for k in range(len(x) + len(y) - 1):
            s = c + sum(u * v for i, u in enumerate(x) for j, v in enumerate(y) if i + j == k)
            d, c = s % 10, s // 10
            ds.append(d)
            terms.append(f"{d},{c}")
        while c:
            ds.append(c % 10)
            c //= 10
        n = a * b
    else:
        assert op == "+" or a >= b
        for k in range(max(len(x), len(y))):
            u = x[k] if k < len(x) else 0
            v = y[k] if k < len(y) else 0
            s = u + v + c if op == "+" else u - v - c
            d = s % 10
            c = s // 10 if op == "+" else int(s < 0)
            ds.append(d)
            terms.append(f"{d},{c}")
        if op == "+" and c:
            ds.append(c)
        n = a + b if op == "+" else a - b
    assert int("".join(map(str, ds[::-1]))) == n
    return f"{a}{op}{b}: " + " ".join(terms) + f" -> {n}"


def digit_trace(expr, answer=None):
    steps, value = _post_order(expr)
    if answer is not None:
        assert value == int(answer), (expr, value, answer)
    for a, _, b, _ in steps:
        assert a >= 0 and b >= 0, f"digit format needs non-negative operands: {expr}"
    return "\n".join([_digit_op(a, b, op) for a, op, b, _ in steps] + [f"FINAL: {value}"])


# ---- partial-products format -----------------------------------------------------------

def _place_parts(n):
    """78 -> [70, 8]; 405 -> [400, 5] (zero parts dropped)."""
    s = str(n)
    parts = [int(d) * 10 ** (len(s) - 1 - i) for i, d in enumerate(s)]
    return [p for p in parts if p]


def _pp_lines(a, op, b, r):
    if op != "*" or a < 10 or b < 10:
        return [f"{a} {op} {b} = {r}"]
    parts = _place_parts(b)
    if len(parts) == 1:  # e.g. 66 * 70: already one partial product
        return [f"{a} * {b} = {r}"]
    lines = [f"{a} * {b} = " + " + ".join(f"{a} * {p}" for p in parts)]
    prods = []
    for p in parts:
        prods.append(a * p)
        lines.append(f"{a} * {p} = {a * p}")
    acc = prods[0]
    for p in prods[1:]:
        lines.append(f"{acc} + {p} = {acc + p}")
        acc += p
    assert acc == r
    return lines


def pp_trace(expr, answer=None):
    steps, value = _post_order(expr)
    if answer is not None:
        assert value == int(answer), (expr, value, answer)
    lines = []
    for s in steps:
        lines += _pp_lines(*s)
    return "\n".join(lines + [f"FINAL: {value}"])


def answer_only(expr, answer=None):
    _, value = _post_order(expr)
    return f"FINAL: {value}"


def _sub_split_lines(a, b, r):
    """7566 - 68 -> 7400 + 166 - 68 | 166 - 68 = 98 | 7400 + 98 = 7498.

    Keeps the subtraction to <=3 digits (what the model does at ~100% on val easy) and turns
    the thousands/hundreds into a plain addition. Both pp_syn val misses were borrows here:
    7566 - 68 -> 7598 and 3290 - 90 -> 3100."""
    hi, lo = a - a % 100, a % 100
    if lo < b:
        hi, lo = hi - 100, lo + 100
    return [f"{a} - {b} = {hi} + {lo} - {b}", f"{lo} - {b} = {lo - b}", f"{hi} + {lo - b} = {r}"]


def pp_sub_trace(expr, answer=None):
    """pp, plus a place-value split of any subtraction a - b with a >= 100 and 10 <= b < 100."""
    steps, value = _post_order(expr)
    if answer is not None:
        assert value == int(answer), (expr, value, answer)
    lines = []
    for a, op, b, r in steps:
        if op == "-" and a >= 100 and 10 <= b < 100 and a - a % 100 - (100 if a % 100 < b else 0) > 0:
            lines += _sub_split_lines(a, b, r)
        else:
            lines += _pp_lines(a, op, b, r)
    return "\n".join(lines + [f"FINAL: {value}"])


TRACES = {"digit": digit_trace, "pp": pp_trace, "pp_sub": pp_sub_trace, "answer": answer_only}


# ---- synthetic expressions ------------------------------------------------------------

_NUM = re.compile(r"\d+")


def shape_of(expr):
    return _NUM.sub("{}", expr)


def synth_expressions(train_exprs, n, seed=0, exclude=(), nonneg=True):
    """Sample n new expressions with the same SHAPES (exact spacing/parentheses) as
    `train_exprs`, in the same proportions, each slot drawn uniformly from the min..max
    seen in that slot for that shape. Skips anything in `exclude` (pass val/test
    expressions so no held-out question is ever trained on) and duplicates."""
    if n <= 0:
        return []
    by_shape = defaultdict(list)
    for e in train_exprs:
        by_shape[shape_of(e)].append([int(x) for x in _NUM.findall(e)])
    ranges = {s: [(min(c), max(c)) for c in zip(*rows)] for s, rows in by_shape.items()}
    shapes = list(by_shape)
    weights = [len(by_shape[s]) for s in shapes]
    rng = random.Random(seed)
    seen = set(exclude) | set(train_exprs)
    out, tries = [], 0
    while len(out) < n:
        tries += 1
        if tries > 200 * n:
            raise RuntimeError(f"could only make {len(out)} unique synthetic expressions")
        s = rng.choices(shapes, weights)[0]
        e = s.format(*[rng.randint(lo, hi) for lo, hi in ranges[s]])
        if e in seen:
            continue
        if nonneg and _post_order(e)[1] < 0:
            continue
        seen.add(e)
        out.append(e)
    return out
