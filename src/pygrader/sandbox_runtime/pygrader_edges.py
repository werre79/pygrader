"""For the trial run: where the reference cuts a number off or rounds it, a trifle can change its answer.

``int(price * 0.57)`` is 56 for 100, because 100 * 0.57 is 56.99999999999999, and ``price * 57 // 100`` is 57 in a program
that is right. So the judge asks the reference again with such numbers a trifle bigger and a trifle smaller, see ``move``,
and does not take the examples where the answer changes. ``round`` is a function, the judge replaces it itself.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import decimal
import importlib.machinery
import types
from typing import Any

TRIFLE = 2.0**-46  # of the number: more than a right program loses by rounding
CUTS = ("int", "floor", "ceil", "trunc", "fix", "rint")
_EDGE = "_pygrader_edge"

_way = 0


def move(way: int) -> None:
    """From now on these numbers are a trifle bigger (1), smaller (-1) or as they are (0)."""
    global _way
    _way = way


def watch(folder: str) -> None:
    """The files of the reference are compiled with ``edge`` in every such place."""
    loader: Any = importlib.machinery.SourceFileLoader
    source_to_code = loader.source_to_code
    if source_to_code.__module__ == __name__:
        return

    def with_edges(self: Any, data: Any, path: Any, *rest: Any, **options: Any) -> types.CodeType:
        if str(path).startswith(f"{folder}/"):
            return compiled(data, path)
        return source_to_code(self, data, path, *rest, **options)

    loader.source_to_code = with_edges


def compiled(source: Any, path: str) -> types.CodeType:
    vars(builtins)[_EDGE] = edge
    tree = ast.parse(source, path)
    with contextlib.suppress(RecursionError):  # a sum of a thousand numbers
        tree = _Edges().visit(tree)
    return compile(ast.fix_missing_locations(tree), path, "exec", dont_inherit=True)


def edge(value: Any, always: bool) -> Any:
    """This number a trifle away. Not one that is whole, ``int(6 / 2)``: every program has it, unless a half is rounded there."""
    if not _way:
        return value
    if type(value) in (list, tuple):  # "%.2f %.2f" % (a, b)
        return type(value)(edge(one, always) for one in value)
    exact = isinstance(value, decimal.Decimal)
    if not (exact or isinstance(value, float) or getattr(getattr(value, "dtype", None), "kind", "") == "f"):
        return value
    with contextlib.suppress(Exception):  # an infinite Decimal
        return value + value * (always or value % 1 != 0) * _way * (decimal.Decimal(TRIFLE) if exact else TRIFLE)
    return value


class _Edges(ast.NodeTransformer):
    def visit_Call(self, node: ast.Call) -> ast.AST:
        given = " ".join(ast.unparse(one) for one in (*node.args, *node.keywords))
        self.generic_visit(node)
        of, name = (node.func.value, node.func.attr) if isinstance(node.func, ast.Attribute) else (None, getattr(node.func, "id", ""))
        if name in CUTS and len(node.args) == 1:
            node.args = [_at_edge(node.args[0], name == "rint" or _adds_half(node.args[0]))]
        elif name == "format" and (of is None or ":" in _text(of)):  # ``format(x, ".2f")``, ``"{:.2f}".format(x)``
            node.args = [_at_edge(one, True) for one in node.args]
            for one in node.keywords:
                one.value = _at_edge(one.value, True)
        elif isinstance(node.func, ast.Attribute) and name == "astype" and "int" in given.lower():
            node.func.value = _at_edge(node.func.value, False)
        elif isinstance(node.func, ast.Attribute) and name == "quantize" and ("HALF" in given or "ROUND_" not in given):
            node.func.value = _at_edge(node.func.value, True)
        return node

    def visit_FormattedValue(self, node: ast.FormattedValue) -> ast.AST:
        self.generic_visit(node)
        if node.format_spec is not None:
            node.value = _at_edge(node.value, True)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Mod) and _text(node.left):  # "%.2f" % x
            node.right = _at_edge(node.right, True)
        return node


def _at_edge(node: ast.expr, always: bool) -> ast.expr:
    if isinstance(node, ast.Starred):
        node.value = _at_edge(node.value, always)
        return node
    call = ast.Call(ast.Name(_EDGE, ast.Load()), [node, ast.Constant(always)], [])
    return ast.copy_location(call, node)


def _text(node: ast.expr) -> str:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _adds_half(node: ast.expr) -> bool:
    """``int(x + 0.5)`` rounds a half up, and ``round(x)`` to an even number."""
    return isinstance(node, ast.BinOp) and any(isinstance(one, ast.Constant) and one.value == 0.5 for one in (node.left, node.right))
