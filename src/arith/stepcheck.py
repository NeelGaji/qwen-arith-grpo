"""Check written `a op b = c` steps. Training reward / diagnostics only, never inference."""
import ast
import operator
import re

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
_LHS = re.compile(r"[\d\s+\-*()]+")


def _eval(expr):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError
    return ev(ast.parse(expr.strip(), mode="eval"))


def check_steps(text):
    """Return (n_correct, n_checked) over `x = y` links on each line, where both sides are
    integer expressions and at least one side has an operator. Handles chains like
    `35 * 44 - 34 = 1598 - 34 = 1564` (checked as two links)."""
    ok = n = 0
    for line in text.splitlines():
        if line.strip().upper().startswith("FINAL"):
            continue
        parts = [p.strip().replace(",", "") for p in line.split("=")]
        for lhs, rhs in zip(parts, parts[1:]):
            if not (_LHS.fullmatch(lhs) and _LHS.fullmatch(rhs)):
                continue
            if not (_has_op(lhs) or _has_op(rhs)):
                continue
            try:
                a, b = _eval(lhs), _eval(rhs)
            except Exception:
                continue
            n += 1
            ok += int(a == b)
    return ok, n


def _has_op(s):
    return re.search(r"\d\s*[+\-*]\s*[\d(]", s) is not None
