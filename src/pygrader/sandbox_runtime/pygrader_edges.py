"""For the trial run: what the reference has decided by chance, so that another right program can have another answer.

``int(price * 0.57)`` is 56 for 100, because 100 * 0.57 is 56.99999999999999, and ``price * 57 // 100`` is 57 in a program
that is right. ``list(set(xs))`` has the numbers in an order that nobody has promised. So the judge asks the reference
again with such numbers a trifle bigger or smaller, and with such an order turned round, see ``move``. It does not take
the examples where the answer changes. ``round`` is a function, the judge replaces it itself.

``0.3 * a + 0.7 * b >= 60`` is false for 53 and 63, because 15.9 + 44.1 is 59.99999999999999. So the reference is asked once
more as if nothing had been rounded: such numbers are equal then in everything that it compares, sorts and divides.

``mean(prices[town]) >= mean(all_prices)`` is true for the only town. A program that adds these prices in two ways has two
averages, and one is a trifle bigger. So the last question is what the reference would say if its averages were not equal.
"""

from __future__ import annotations

import ast
import bisect
import builtins
import contextlib
import copy
import decimal
import functools
import heapq
import importlib.machinery
import itertools
import math
import operator
import re
import string
import sys
import types
from collections.abc import Callable, Iterator
from typing import Any

AS_IS, UP, DOWN, TURNED, STABLE, CLOSE, APART = 0, 1, -1, 2, 3, 4, 5  # what the judge asks for: DOWN turns the order as well
TRIFLE = 2.0**-46  # of the number: more than a right program loses by rounding
CUTS = ("int", "floor", "ceil", "trunc", "fix", "rint")
ROUNDS = re.compile(r"\.|[eEfFgGn%]$")  # ``.2f`` of ``f"{x:.2f}"``: with ``>8`` all the digits stay
PERCENT = re.compile(r"%(?:\(\w*\))?[^%a-zA-Z]*([%a-zA-Z])")
WALKS = {  # which arguments they go through: the order may be seen in what they give
    **dict.fromkeys(("list", "tuple", "enumerate", "iter", "max", "min", "sorted", "join", "extend", "fromkeys", "deque", "Counter"), slice(1)),
    **dict.fromkeys(("islice", "accumulate", "combinations", "permutations"), slice(1)),
    **dict.fromkeys(("filter", "reduce"), slice(1, 2)), "map": slice(1, None), **dict.fromkeys(("zip", "chain", "product"), slice(None)),
}  # fmt: skip
MOST = 20_000  # numbers that are compared as if nothing had been rounded, in one question: that takes much more time
NUMBERS = (int, float, decimal.Decimal)
SIGNS: dict[str, Callable[[Any, Any], Any]] = {
    "Eq": operator.eq, "NotEq": operator.ne, "Lt": operator.lt, "LtE": operator.le, "Gt": operator.gt, "GtE": operator.ge,
    "Is": operator.is_, "IsNot": operator.is_not, "In": lambda one, among: one in among, "NotIn": lambda one, among: one not in among,
}  # fmt: skip
TURNS = {"Lt": "Gt", "LtE": "GtE", "Gt": "Lt", "GtE": "LtE", "Eq": "Eq", "NotEq": "NotEq"}  # ``0 < x`` is ``x > 0``
MEANS = ("mean", "fmean", "nanmean", "average", "transform", "agg", "aggregate", "pivot_table")
LIMITS = ("cut", "digitize", "histogram", "searchsorted", "between", "query")
RANKS = (
    "max", "min", "sorted", "sort", "set", "frozenset", "nlargest", "nsmallest", "bisect", "bisect_left", "bisect_right", "divmod", "is_integer",
    "argmax", "argmin", "idxmax", "idxmin", "rank", "unique", "nunique", "duplicated", "drop_duplicates", "value_counts", "mode", *LIMITS,
)  # fmt: skip

_way, _left = AS_IS, 0
_means: dict[float, set[Any]] = {}  # the averages of this question, and the places where they were made


def move(way: int) -> None:
    """From now on numbers and orders are as this ``way`` says."""
    global _way, _left
    _way, _left = way, MOST
    _means.clear()
    vars(builtins)["_pygrader_close"] = way in (CLOSE, APART)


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


@functools.lru_cache  # a script starts anew for each example
def compiled(source: Any, path: str) -> types.CodeType:
    vars(builtins).update({f"_pygrader_{one.__name__}": one for one in (edge, walk, show, take, ties, near, ranked, split, share, mean, set)})
    vars(builtins).setdefault("_pygrader_close", False)
    for changes in ([_Edges(), _Twice()], [_Edges()]):
        tree = ast.parse(source, path)
        for change in changes:
            with contextlib.suppress(RecursionError):  # a sum of a thousand numbers
                tree = change.visit(tree)
        with contextlib.suppress(SyntaxError):  # a name cannot be given in some places, see ``_Exact.visit_Compare``
            return compile(ast.fix_missing_locations(tree), path, "exec", dont_inherit=True)
    return compile(source, path, "exec", dont_inherit=True)


def edge(value: Any, always: bool) -> Any:
    """This number a trifle away. Not one that is whole, ``int(6 / 2)``: every program has it, unless a half is rounded there."""
    if _way not in (UP, DOWN, CLOSE):
        return value
    if type(value) in (list, tuple):  # "%.2f %.2f" % (a, b)
        return type(value)(edge(one, always) for one in value)
    exact = isinstance(value, decimal.Decimal)
    if not (exact or isinstance(value, float) or getattr(getattr(value, "dtype", None), "kind", "") == "f"):
        return value
    if _way == CLOSE:
        return value if always else _whole(value)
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
    if _way in (AS_IS, CLOSE) or {"kind", "inplace", "axis"} & named.keys():
        return sort(*args, **named)
    level = _level_array if _way in (UP, DOWN) else lambda numbers: numbers
    if type(of).__module__.partition(".")[0] == "pandas" and sort.__name__ == "sort_values":
        by = named.get("by", args[0] if args else "")
        if not isinstance(by, list) or len(by) == 1:  # pandas keeps the order of equal rows when there are several columns
            return level(of)[turn].sort_values(*args, **named, kind="stable")
        return level(of).sort_values(*args, **named)
    if not named and (numpy := sys.modules.get("numpy")) is not None and (sort is numpy.argsort or isinstance(of, numpy.ndarray)):
        [numbers, *more] = [of, *args] if isinstance(of, numpy.ndarray) else args
        if not more and type(numbers) in (list, tuple, numpy.ndarray) and numpy.ndim(numbers) == 1:
            places = numpy.asarray(level(numbers))[turn].argsort(kind="stable")
            return len(numbers) - 1 - places if turn.step else places
    return sort(*args, **named)


# --- as if nothing had been rounded -----------------------------------------------------


def _spend(count: int) -> bool:
    """Whether numbers are still compared in this way. A question may take only so much more time than usual."""
    global _left
    on, _left = _left > 0, _left - count
    if _left <= 0:
        vars(builtins)["_pygrader_close"] = False
    return on


def _alike(a: Any, b: Any) -> bool:
    """59.99999999999999 and 60, but not 1e13 + 4 and 1e13 + 5: whole numbers are the same in every program."""
    if not (isinstance(a, NUMBERS) and isinstance(b, NUMBERS)):
        return False
    try:
        return bool(a != b and math.isclose(a, b) and (a % 1 != 0 or b % 1 != 0))
    except ArithmeticError:  # 10 ** 400, a Decimal that is not a number
        return False


def _whole(value: Any) -> Any:
    """3.9999999999999996 is 4, as ``64 ** (1 / 3)`` has to be."""
    if getattr(value, "ndim", 0):
        return _map(lambda numbers: [*map(_whole, numbers)], value)
    with contextlib.suppress(ArithmeticError, ValueError):  # an endless number
        if math.isclose(value, whole := round(value), rel_tol=TRIFLE):
            return type(value)(whole)
    return value


def near(sign: str, a: Any, b: Any) -> Any:
    """``a >= b`` or another comparison."""
    if _spend(1) and sign not in ("Is", "IsNot"):
        if _way == APART:
            return SIGNS[sign](a, b) ^ _are_apart(a, b) if sign in TURNS else SIGNS[sign](a, b)
        if sign not in ("In", "NotIn"):
            a, b = _level_two(a, b)
        elif type(b) in (list, tuple, set, frozenset, dict):
            _spend(len(b))
            a = next((one for one in b if _alike(a, one)), a)
    return SIGNS[sign](a, b)


def _level_two(a: Any, b: Any) -> tuple[Any, Any]:
    """The same two values, but numbers that stand in one place and are alike are equal."""
    if _alike(a, b):  # with a number of numpy the answer is one of numpy, too
        return (a, a) if isinstance(a, float) and not hasattr(b, "dtype") else (b, b)
    if type(a) is type(b) and type(a) in (list, tuple):
        pairs = [_level_two(one, other) for one, other in zip(a, b, strict=False)]
        _spend(count := len(pairs))
        return type(a)(one for one, _ in pairs) + a[count:], type(b)(other for _, other in pairs) + b[count:]
    if hasattr(a, "dtype") or hasattr(b, "dtype"):
        with contextlib.suppress(Exception), sys.modules["numpy"].errstate(all="ignore"):  # other shapes, texts, dates
            numpy = sys.modules["numpy"]
            x, y = numpy.asarray(a), numpy.asarray(b)
            _spend(50 + max(x.size, y.size) // 10)
            alike = (x != y) & numpy.isclose(x, y, rtol=1e-9, atol=0) & ((x % 1 != 0) | (y % 1 != 0))
            if alike.any():
                return a, b.where(~alike, a) if type(b).__module__.startswith("pandas") else numpy.where(alike, x, y)
    return a, b


def ranked(function: Any, *args: Any, **named: Any) -> Any:
    """``max(rows, key=score)``, ``rows.sort()``: two rows are equal where their scores are alike."""
    of, name = getattr(function, "__self__", None), getattr(function, "__name__", "")
    if name == "query" and _is_array(of):
        named["level"] = named.get("level", 0) + 1  # ``@least`` is a name of the function that asks
    if not _spend(1) or named.get("inplace"):
        return function(*args, **named)
    if function is divmod:
        return split("FloorDiv", *args), split("Mod", *args)
    if function in (set, frozenset) and args:
        items = [*args[0]]
        _spend(len(items))
        return function(_level(items))
    if name == "is_integer" and isinstance(of, float):
        return split("Mod", of, 1) == 0
    if function in (bisect.bisect_left, bisect.bisect_right) and len(args) > 1:
        _spend(len(args[0]))
        return function(args[0], next((one for one in args[0] if _alike(one, args[1])), args[1]), *args[2:], **named)
    if function in (heapq.nlargest, heapq.nsmallest) and len(args) > 1:
        rest = dict(zip(("key",), args[2:], strict=False)) | named
        return ranked(sorted, args[1], **rest, reverse=name == "nlargest")[: args[0]]
    in_place = isinstance(of, list) and isinstance(function, types.BuiltinFunctionType)  # ``xs.sort``, and not of an own class
    if in_place or function in (max, min, sorted):
        items = [*of] if in_place else [*args[0]] if len(args) == 1 else [*args]
        if not items:
            return function(*([] if in_place else [items]), **named)
        key = named.pop("key", None)
        _spend(len(items))
        keys = _level([key(one) for one in items] if key else items)
        if function in (max, min):
            return items[function(range(len(items)), key=keys.__getitem__)]
        items = [items[place] for place in sorted(range(len(items)), key=keys.__getitem__, **named)]
        if not in_place:
            return items
        of[:] = items
        return None
    if name in LIMITS:
        with contextlib.suppress(Exception):  # limits of another kind: texts, "auto"
            function, args = _at_limits(name, function, args, named)
        return function(*args, **named)
    if _is_array(of) and name != "sort":  # that one gives nothing back, it changes the array
        return getattr(_level_array(of), name)(*args, **named)
    if _is_array(function) and args:
        return function(_level_array(args[0]), *args[1:], **named)
    return function(*args, **named)


def _is_array(value: Any) -> bool:
    """A thing of numpy or pandas, and not of a class ``Matrix`` that the reference has written."""
    kind = value if isinstance(value, types.FunctionType) else type(value)
    return str(kind.__module__).partition(".")[0] in ("numpy", "pandas")


def _at_limits(name: str, function: Any, args: tuple[Any, ...], named: dict[str, Any]) -> tuple[Any, tuple[Any, ...]]:
    """The same call, but a number beside one of the limits is that limit: ``pd.cut(total, [0, 60, 100])``."""
    of, numpy = getattr(function, "__self__", None), sys.modules["numpy"]

    def given(place: int, word: str, other: Any = None) -> Any:
        return args[place] if len(args) > place else named.get(word, other)

    if name == "between":  # a limit may be a column as well
        for limit in (given(0, "left"), given(1, "right")):
            of = _level_two(limit, of)[1]
        return getattr(of, name), args
    if name == "query":
        return getattr(_level_array(of, _beside([sign * float(one) for one in re.findall(r"\d+(?:\.\d+)?", args[0]) for sign in (1, -1)])), name), args
    place, word, limits = 0, {"histogram": "a", "searchsorted": "v"}.get(name, "x"), of
    if name == "searchsorted" and not _is_array(of):
        place, limits = 1, given(0, "a")
    value = given(place, word)
    if name != "searchsorted":
        limits = given(1, "bins", 10)
        if isinstance(limits, int):
            ends = given(2, "range") if name == "histogram" else None
            limits = numpy.linspace(*ends or (numpy.nanmin(value), numpy.nanmax(value)), limits + 1)
    change = _beside(numpy.ravel(limits).tolist())
    value = _level_array(value, change)
    if len(args) > place:
        return function, (*args[:place], value, *args[place + 1 :])
    named[word] = value
    return function, args


def _beside(limits: list[Any]) -> Callable[[list[Any]], list[Any]]:
    limits = sorted(_numbers(limits))

    def put(numbers: list[Any]) -> list[Any]:
        places = ((one, bisect.bisect(limits, one)) for one in numbers)
        return [next((limit for limit in limits[max(0, place - 1) : place + 1] if _alike(limit, one)), one) for one, place in places]

    return put


def _numbers(value: Any) -> Iterator[Any]:
    if isinstance(value, NUMBERS):
        yield value
    elif type(value) in (list, tuple):
        for one in value:
            yield from _numbers(one)


def _level(values: list[Any]) -> list[Any]:
    """The same, but numbers that are alike are all equal to the smallest of them."""
    same: dict[Any, Any] = {}
    for one, other in itertools.pairwise(sorted({*_numbers(values)})):
        if _alike(one, other):
            same[other] = same.get(one, one)

    def put(value: Any) -> Any:
        if type(value) in (list, tuple):
            return type(value)(map(put, value))
        return same.get(value, value) if isinstance(value, NUMBERS) else value

    return put(values) if same else values


def _level_array(value: Any, change: Callable[[list[Any]], list[Any]] = _level) -> Any:
    if hasattr(value, "isetitem"):  # a table
        value = value.copy()
        for column in range(value.shape[1]):
            value.isetitem(column, _level_array(value.iloc[:, column], change))
        return value
    return _map(change, value)


def _map(change: Callable[[list[Any]], list[Any]], value: Any) -> Any:
    """An array or a column with other numbers."""
    numbers = sys.modules["numpy"].asarray(value)
    if numbers.dtype.kind != "f" or not _spend(numbers.size):
        return value
    made = sys.modules["numpy"].reshape(change(numbers.ravel().tolist()), numbers.shape)
    return type(value)(made, index=value.index, name=value.name) if hasattr(value, "iloc") else made


def split(sign: str, a: Any, b: Any) -> Any:
    """``0.3 // 0.1`` is 3 and ``0.3 % 0.1`` is 0: Python says 2 and 0.09999999999999998."""
    if _spend(1) and isinstance(a, NUMBERS) and isinstance(b, NUMBERS):
        with contextlib.suppress(ArithmeticError, TypeError):  # nothing is divided by 0, and no Decimal by a float
            if (a % 1 != 0 or b % 1 != 0) and (times := _whole(a / b)) % 1 == 0:
                return times if sign == "FloorDiv" else type(times)(0)
    return a // b if sign == "FloorDiv" else a % b


# --- as if two averages of the same numbers were not equal ------------------------------


def share(a: Any, b: Any) -> Any:
    """``total / count``."""
    value = a / b
    if _way == APART:
        if isinstance(value, NUMBERS):
            if b != 1 and a % 1 != 0:
                _keep(value)
        elif _spend(1):
            with contextlib.suppress(Exception):  # a path, or a class of the reference
                for total, count, one in zip(*(one.ravel().tolist() for one in sys.modules["numpy"].broadcast_arrays(a, b, value)), strict=True):
                    if count != 1 and total % 1 != 0:
                        _keep(one)
    return value


def mean(function: Any, *args: Any, **named: Any) -> Any:
    """``np.mean(prices)``, ``prices.groupby(towns).mean()``."""
    value = function(*args, **named)
    if _way == APART and _spend(1):
        with contextlib.suppress(Exception):
            of = getattr(function, "__self__", None)
            if not (_is_array(of) or _is_array(function) or function.__module__ == "statistics"):
                return value  # a function of the reference itself: it divides, see ``share``
            of = of if _is_array(of) else args[0]
            numbers = sys.modules["numpy"].ravel(of).tolist() if hasattr(of, "tolist") else [*of]
            if not (all(isinstance(one, NUMBERS) for one in numbers) and (len(numbers) == 1 or all(one % 1 == 0 for one in numbers))):
                for one in [value] if isinstance(value, NUMBERS) else _numbers(sys.modules["numpy"].ravel(value).tolist()):
                    _keep(one)
    return value


def _keep(value: Any) -> None:
    """An average that may be a trifle bigger or smaller in another program. 4.5 is the same in all of them."""
    if value * 1024 % 1 != 0 and _spend(1):
        frame, place = sys._getframe(2), []
        while frame is not None and len(place) < 8:  # ``mean(xs)`` of the reference itself is asked from several places
            place += id(frame.f_code), frame.f_lasti
            frame = frame.f_back
        _means.setdefault(value, set()).add((*place,))


def _are_apart(a: Any, b: Any) -> Any:
    """Whether these two are the same average, and it was made in two places. An array of answers for arrays."""
    if isinstance(a, NUMBERS) and isinstance(b, NUMBERS):
        return len(_means.get(a, set()) | _means.get(b, set())) > 1 and math.isclose(a, b)
    if _means and (hasattr(a, "dtype") or hasattr(b, "dtype")):
        with contextlib.suppress(Exception):  # other shapes, texts, dates
            numpy = sys.modules["numpy"]
            x, y = numpy.broadcast_arrays(a, b)
            _spend(x.size)
            return numpy.reshape([bool(_are_apart(one, other)) for one, other in zip(x.ravel().tolist(), y.ravel().tolist(), strict=True)], x.shape)
    return False


# --- the calls --------------------------------------------------------------------------


class _Edges(ast.NodeTransformer):
    def visit_Call(self, node: ast.Call) -> ast.AST:
        given = " ".join(ast.unparse(one) for one in (*node.args, *node.keywords))
        self.generic_visit(node)
        of, name = (node.func.value, node.func.attr) if isinstance(node.func, ast.Attribute) else (None, getattr(node.func, "id", ""))
        if name in CUTS and len(node.args) == 1:
            node.args = [_call(edge, node.args[0], _adds_half(node.args[0]))]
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
        several = (ast.Tuple, ast.List)
        if any(isinstance(one, several) for one in node.targets) and not isinstance(node.value, several):  # a, b = {1, 2}
            node.value = _call(walk, node.value)
        return node


class _Twice(ast.NodeTransformer):
    """Each expression that compares, sorts or divides is there twice: ``near("Lt", a, b) if _pygrader_close else a < b``.

    So in the other runs the reference is as fast as without all this.
    """

    def generic_visit(self, node: ast.AST) -> ast.AST:
        super().generic_visit(node)
        for name in ("value", "test", "iter", "subject", "guard", "body") if isinstance(node, (ast.stmt, ast.match_case, ast.Lambda)) else ():
            if isinstance(one := getattr(node, name, None), ast.expr):
                exact = _Exact()
                other = exact.visit(copy.deepcopy(one))
                if exact.found:
                    setattr(node, name, ast.copy_location(ast.IfExp(ast.Name("_pygrader_close", ast.Load()), other, one), one))
        return node


class _Exact(ast.NodeTransformer):
    found = False

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        return node  # it is called later, and has two bodies of its own

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        """``60 <= score(row) < 75`` asks for the score once, and for what follows only when it is not less than 60."""
        self.generic_visit(node)
        if len(node.ops) == 1 and (sign := type(node.ops[0]).__name__) in TURNS:
            one, other = node.left, node.comparators[0]
            if _is_zero(one):
                one, other, sign = other, one, TURNS[sign]
            if _is_zero(other) and isinstance(one, ast.BinOp) and isinstance(one.op, ast.Sub):  # nothing says which difference is small
                return self._call(near, ast.Constant(sign), one.left, one.right)
        left, parts = node.left, []
        for sign, right in zip(node.ops, node.comparators, strict=True):
            again = right
            if right is not node.comparators[-1] and not isinstance(right, (ast.Name, ast.Constant)):
                right = ast.NamedExpr(ast.Name("_pygrader_it", ast.Store()), right)
                again = ast.Name("_pygrader_it", ast.Load())
            parts.append(self._call(near, ast.Constant(type(sign).__name__), left, right))
            left = again
        return parts[0] if len(parts) == 1 else ast.BoolOp(ast.And(), parts)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, (ast.Mod, ast.FloorDiv)):
            return self._call(split, ast.Constant(type(node.op).__name__), node.left, node.right)
        if isinstance(node.op, ast.Div):
            return self._call(share, node.left, node.right)
        return node

    def visit_Set(self, node: ast.Set) -> ast.AST:
        self.generic_visit(node)
        if all(isinstance(one, ast.Constant) for one in node.elts):
            return node
        return self._call(ranked, ast.Name("_pygrader_set", ast.Load()), ast.List(node.elts, ast.Load()))

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        self.generic_visit(node)
        return self._call(ranked, ast.Name("_pygrader_set", ast.Load()), ast.ListComp(node.elt, node.generators))

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if name in RANKS or name in MEANS:
            return self._call(ranked if name in RANKS else mean, node.func, *node.args, keywords=node.keywords)
        return node

    def _call(self, function: Any, *args: ast.expr, keywords: Any = ()) -> ast.expr:
        self.found = True
        return ast.Call(ast.Name(f"_pygrader_{function.__name__}", ast.Load()), [*args], [*keywords])


def _call(function: Any, node: ast.expr, *more: bool) -> ast.expr:
    if isinstance(node, ast.Starred):
        node.value = _call(function, node.value, *more)
        return node
    call = ast.Call(ast.Name(f"_pygrader_{function.__name__}", ast.Load()), [node, *map(ast.Constant, more)], [])
    return ast.copy_location(call, node)


def _text(node: ast.expr) -> str:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _is_zero(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value == 0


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
