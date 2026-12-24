"""Checks on AI-written strategy code that don't depend on what it trades."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class EvalResult:
    ok: bool
    stage: str  # "passed", "static", "sandbox", "contract" or "lookahead"
    error: str = ""
    violations: list[str] = field(default_factory=list)
    positions: dict[str, pd.Series] = field(default_factory=dict)


BACKFILL_METHODS = {"bfill", "backfill"}


def lookahead_patterns(source: str) -> list[str]:
    """Plain-code scan for ways a strategy reads future rows. These were rules in the
    reviewer's prompt; as code they're checked every time, for free, before any agent call."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []  # the sandbox reports syntax errors itself
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        name, line = node.func.attr, node.lineno
        if name == "shift":
            args = list(node.args) + [k.value for k in node.keywords if k.arg == "periods"]
            if args and _is_negative(args[0]):
                found.append(f"line {line}: shift with a negative step reads future rows")
        elif name == "rolling" and any(
            k.arg == "center" and isinstance(k.value, ast.Constant) and k.value.value is True
            for k in node.keywords
        ):
            found.append(f"line {line}: a centered rolling window reads future rows")
        elif name in BACKFILL_METHODS:
            found.append(f"line {line}: {name}() fills gaps with later values")
        elif name == "fillna" and any(
            k.arg == "method"
            and isinstance(k.value, ast.Constant)
            and k.value.value in BACKFILL_METHODS
            for k in node.keywords
        ):
            found.append(f"line {line}: fillna with a back-fill method uses later values")
    return sorted(found, key=lambda f: int(f.split()[1].rstrip(":")))


def _is_negative(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return isinstance(node.operand, ast.Constant) and isinstance(
            node.operand.value, int | float
        )
    return isinstance(node, ast.Constant) and isinstance(node.value, int | float) and node.value < 0
