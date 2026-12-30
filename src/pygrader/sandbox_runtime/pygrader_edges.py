"""For the trial run: what the reference has decided by chance, so that another right program can have another answer.

``int(price * 0.57)`` is 56 for 100, because 100 * 0.57 is 56.99999999999999, and ``price * 57 // 100`` is 57 in a program
that is right. ``list(set(xs))`` has the numbers in an order that nobody has promised. So the judge asks the reference
again with such numbers a trifle bigger or smaller, and with such an order turned round, see ``move``. It does not take
the examples where the answer changes. ``round`` is a function, the judge replaces it itself.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import decimal
import importlib.machinery
import re
import string
import sys
import types
from typing import Any

AS_IS, UP, DOWN, TURNED, STABLE = 0, 1, -1, 2, 3  # what the judge asks for: DOWN turns the order as well
TRIFLE = 2.0**-46  # of the number: more than a right program loses by rounding
CUTS = ("int", "floor", "ceil", "trunc", "fix", "rint")
ROUNDS = re.compile(r"\.|[eEfFgGn%]$")  # ``.2f`` of ``f"{x:.2f}"``: with ``>8`` all the digits stay
PERCENT = re.compile(r"%(?:\(\w*\))?[^%a-zA-Z]*([%a-zA-Z])")
WALKS = {  # which arguments they go through: the order may be seen in what they give
    **dict.fromkeys(("list", "tuple", "enumerate", "iter", "max", "min", "sorted", "join", "extend", "fromkeys", "deque", "Counter"), slice(1)),
    **dict.fromkeys(("islice", "accumulate", "combinations", "permutations"), slice(1)),
    **dict.fromkeys(("filter", "reduce"), slice(1, 2)), "map": slice(1, None), **dict.fromkeys(("zip", "chain", "product"), slice(None)),
}  # fmt: skip

_way = AS_IS


def move(way: int) -> None:
    """From now on numbers and orders are as this ``way`` says."""
    global _way
    _way = way


def watch(folder: str) -> None:
    """The files of the reference are compiled with a call in every such place."""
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
    vars(builtins).update({f"_pygrader_{one.__name__}": one for one in (edge, walk, show, take, ties)})
    tree = ast.parse(source, path)
    with contextlib.suppress(RecursionError):  # a sum of a thousand numbers
        tree = _Edges().visit(tree)
    return compile(ast.fix_missing_locations(tree), path, "exec", dont_inherit=True)


def edge(value: Any, always: bool) -> Any:
    """This number a trifle away. Not one that is whole, ``int(6 / 2)``: every program has it, unless a half is rounded there."""
    if _way not in (UP, DOWN):
        return value
    if type(value) in (list, tuple):  # "%.2f %.2f" % (a, b)
        return type(value)(edge(one, always) for one in value)
    exact = isinstance(value, decimal.Decimal)
    if not (exact or isinstance(value, float) or getattr(getattr(value, "dtype", None), "kind", "") == "f"):
        return value
    with contextlib.suppress(Exception):  # an infinite Decimal
        return value * (1 + (always or value % 1 != 0) * _way * (decimal.Decimal(TRIFLE) if exact else TRIFLE))
    return value


class _Turned(set):  # type: ignore[type-arg]
    """Still a set, because a function of the reference may be called ``extend``, too."""

    def __init__(self, items: Any) -> None:
        super().__init__(items)
        self._items = [*items][::-1]

    def __iter__(self) -> Any:
        now = [*super().__iter__()]
        return iter(self._items if len(now) == len(self._items) and all(one in self for one in self._items) else now)

    def __repr__(self) -> str:
        return f"{{{', '.join(map(repr, self))}}}"


def walk(value: Any) -> Any:
    """A set to go through: ``for x in set(xs)``."""
    return _Turned(value) if _way in (DOWN, TURNED) and isinstance(value, (set, frozenset)) else value


def show(value: Any) -> Any:
    """A set to show: ``str({14, 6})[1:-1]``."""
    return walk(value) if type(value) is set and value else value


def take(value: Any) -> Any:
    """``value.pop()``: a set gives any of its items."""
    if _way in (DOWN, TURNED) and isinstance(value, set) and value:
        last = list(value)[-1]
        value.remove(last)
        return last
    return value.pop()


def ties(sort: Any, *args: Any, **named: Any) -> Any:
    """``np.argsort(a)`` and ``rows.sort_values("price")`` leave equal items in any order: here in the old one, or turned."""
    of, turn = getattr(sort, "__self__", None), slice(None, None, -1 if _way in (DOWN, TURNED) else None)
    if _way == AS_IS or {"kind", "stable", "inplace", "axis"} & named.keys():
        return sort(*args, **named)
    if type(of).__module__.partition(".")[0] == "pandas" and sort.__name__ == "sort_values":
        by = named.get("by", args[0] if args else "")
        if not isinstance(by, list) or len(by) == 1:  # pandas keeps the order of equal rows when there are several columns
            return of[turn].sort_values(*args, **named, kind="stable")
    elif not named and (numpy := sys.modules.get("numpy")) is not None and (sort is numpy.argsort or isinstance(of, numpy.ndarray)):
        [numbers, *more] = [of, *args] if isinstance(of, numpy.ndarray) else args
        if not more and type(numbers) in (list, tuple, numpy.ndarray) and numpy.ndim(numbers) == 1:
            places = numpy.asarray(numbers)[turn].argsort(kind="stable")
            return len(numbers) - 1 - places if turn.step else places
    return sort(*args, **named)


class _Edges(ast.NodeTransformer):
    def visit_Call(self, node: ast.Call) -> ast.AST:
        given = " ".join(ast.unparse(one) for one in (*node.args, *node.keywords))
        self.generic_visit(node)
        of, name = (node.func.value, node.func.attr) if isinstance(node.func, ast.Attribute) else (None, getattr(node.func, "id", ""))
        if name in CUTS and len(node.args) == 1:
            node.args = [_call(edge, node.args[0], name == "rint" or _adds_half(node.args[0]))]
        elif name == "format" and _is_rounding(node, of):  # ``format(x, ".2f")``, ``"{:.2f}".format(x)``
            node.args = [_call(edge, one, True) for one in node.args]
            for one in node.keywords:
                one.value = _call(edge, one.value, True)
        elif isinstance(node.func, ast.Attribute) and name == "astype" and "int" in given.lower():
            node.func.value = _call(edge, node.func.value, False)
        elif isinstance(node.func, ast.Attribute) and name == "quantize" and ("HALF" in given or "ROUND_" not in given):
            node.func.value = _call(edge, node.func.value, True)
        elif name in WALKS and not (name in ("max", "min") and len(node.args) > 1):
            node.args[WALKS[name]] = [_call(walk, one) for one in node.args[WALKS[name]]]
        elif name in ("str", "repr") and len(node.args) == 1:
            node.args = [_call(show, node.args[0])]
        elif of is not None and name == "pop" and not given:
            return _call(take, of)
        elif of is not None and name in ("argsort", "sort_values"):
            node.func, node.args = ast.copy_location(ast.Name("_pygrader_ties", ast.Load()), node), [node.func, *node.args]
        return node

    def visit_FormattedValue(self, node: ast.FormattedValue) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.format_spec, ast.JoinedStr) and ROUNDS.search("".join(map(_text, node.format_spec.values))):
            node.value = _call(edge, node.value, True)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        """``"%d %.2f" % (a, b)``: the first number is cut off like ``int(a)``, the second one is rounded."""
        self.generic_visit(node)
        kinds = [kind for kind in PERCENT.findall(_text(node.left)) if kind != "%"] if isinstance(node.op, ast.Mod) else []
        always = [None if kind not in "diouxXeEfFgG" else kind in "eEfFgG" for kind in kinds]
        if isinstance(node.right, ast.Tuple) and len(node.right.elts) == len(kinds):
            node.right.elts = [one if how is None else _call(edge, one, how) for one, how in zip(node.right.elts, always, strict=True)]
        elif set(always) - {None}:
            node.right = _call(edge, node.right, True in always)
        return node

    def visit_Starred(self, node: ast.Starred) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.ctx, ast.Load):
            node.value = _call(walk, node.value)
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.iter = _call(walk, node.iter)
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.AST:
        self.generic_visit(node)
        node.iter = _call(walk, node.iter)
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        self.generic_visit(node)
        if any(isinstance(one, (ast.Tuple, ast.List)) for one in node.targets):  # a, b = {1, 2}
            node.value = _call(walk, node.value)
        return node


def _call(function: Any, node: ast.expr, *more: bool) -> ast.expr:
    if isinstance(node, ast.Starred):
        node.value = _call(function, node.value, *more)
        return node
    call = ast.Call(ast.Name(f"_pygrader_{function.__name__}", ast.Load()), [node, *map(ast.Constant, more)], [])
    return ast.copy_location(call, node)


def _text(node: ast.expr) -> str:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _is_rounding(node: ast.Call, of: ast.expr | None) -> bool:
    if of is None:
        return len(node.args) == 2 and bool(ROUNDS.search(_text(node.args[1])))
    with contextlib.suppress(ValueError):
        return any(ROUNDS.search(how or "") for _, _, how, _ in string.Formatter().parse(_text(of)))
    return False


def _adds_half(node: ast.expr) -> bool:
    """``int(x + 0.5)`` rounds a half up, and ``round(x)`` to an even number. ``int(n ** 0.5)`` rounds nothing."""
    added = [node.left, node.right] if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)) else []
    return any(isinstance(one, ast.Constant) and one.value == 0.5 for one in added)
