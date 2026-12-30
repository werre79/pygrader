"""Arrays and tables in a description of data and in the answers of a program.

Runs inside the image, see ``test_libraries_integration.py``.
"""

from __future__ import annotations

import datetime
import itertools
import sys
import types
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pygrader_arrays
import pygrader_edges as edges
import pygrader_libraries
import pygrader_tables
import pytest
from pygrader_random import (
    Block,
    Case,
    LineError,
    Record,
    Rule,
    _compare,
    agree,
    ask,
    case_size,
    examples,
    restore,
    said,
    store,
    told,
)

NUMPY = """
arrays(floats(-9, 9), 3, 3) + 50 * np.eye(3)
arrays(integers(0, 9), integers(0, 3), 2)
arrays(integers(0, 9), (2, 2))
arrays(booleans(), 0, integers(0, 4))
arrays(texts("ab", 1, 3), 4)
arrays(integers(0, 9), 4).astype("float32")
arrays(one_of(1.5, float("nan"), float("inf")), 2)
np.arange(integers(1, 9))
np.random.rand(2)
np.array(floats(0, 1))
arrays(integers(1, 9), 3)[0]
one_of(np.sin, np.linalg.norm, np.int8)
lists(arrays(integers(0, 9), 2), 1, 3)
"""
PANDAS = """
pd.DataFrame({"city": lists(one_of("Львів", "Київ"), 3), "price": lists(one_of(1.5, float("nan")), 3)})
pd.DataFrame({"n": lists(integers(0, 9), 2)}, index=["a", "b"])
pd.DataFrame({"n": lists(integers(0, 9), 0, 3)})[["n"]]
pd.DataFrame({"day": pd.to_datetime(lists(one_of("2026-01-05", "2026-02-01"), 2))})
pd.Series(lists(floats(0, 5), 1, 5))
pd.Series(lists(integers(0, 9), 2), index=["x", "y"])
pd.Timestamp(2026, 1, integers(1, 28))
one_of(pd.NA, 1)
"""


@pytest.fixture(autouse=True)
def _libraries_of_the_task(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pygrader_libraries, "_allowed", frozenset({"numpy", "pandas"}))
    pygrader_arrays.register()
    pygrader_tables.register()


def _cases(text: str) -> tuple[Block, list[Case]]:
    block = Block(text, ["f"], 1)
    return block, list(itertools.islice(examples(block, "seed"), 100))


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and repr(a.tolist()) == repr(b.tolist())
    if isinstance(a, (pd.DataFrame, pd.Series)):
        return a.equals(b) and a.index.equals(b.index)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[name], b[name]) for name in a)
    return type(a) is type(b) and (a is b or bool(a == b))


@pytest.mark.parametrize("word", [*NUMPY.strip().split("\n"), *PANDAS.strip().split("\n")])
def test_arrays_and_tables(word: str) -> None:
    block, cases = _cases(f"f({word})")
    assert len(cases) > 1
    for case in cases:
        [value] = case["steps"][0][1].values()
        shown = block.show(case)
        assert _same(eval(shown, {"f": lambda x: x, "np": np, "pd": pd}), value), shown
        assert case_size(case) > 6


def test_data_of_every_example_is_its_own() -> None:
    _block, cases = _cases("base = np.zeros(2)\nm = arrays(integers(0, 9), 2)\nm[0] = 5\nk = one_of(base, base)\nf(m, k, m)")
    arrays = [value for case in cases for value in case["data"].values()]
    assert len(set(map(id, arrays))) == len(arrays) == 2 * len(cases)
    assert {case["data"]["m"][0] for case in cases} == {5}


def test_empty_array_is_of_the_same_kind() -> None:
    """``values[positions]`` works also when there are no positions."""
    for word, kind in (("integers(0, 9)", "i"), ("floats(0, 9)", "f"), ("booleans()", "b"), ("texts('ab', 1)", "U")):
        [case] = _cases(f"f(arrays({word}, 0, 2))")[1]
        [value] = case["steps"][0][1].values()
        assert value.shape == (0, 2) and value.dtype.kind == kind


def test_name_of_an_array() -> None:
    block, [case] = _cases("m = arrays(one_of([1]), 2)\nn = len(m)\nf(m) @ m + n")
    assert block.show(case) == "m = np.array([1, 1])\nf(m) @ m + 2"


def test_big_arrays() -> None:
    _block, cases = _cases("f(arrays(integers(0, 9), 100, 100))")
    assert len(cases) == 100  # numpy shows only the ends of such an array, so all would look the same
    with pytest.raises(LineError, match="10 000"):
        _cases("f(arrays(integers(0, 9), 101, 100))")


# --- answers ----------------------------------------------------------------------------


def _answers(line: str, *values: object) -> tuple[Block, list[Any]]:
    """What programs that return these values answer."""
    block = Block(f"x = integers(1, 1)\n{line}", ["f"], 1)
    case = next(examples(block, "seed"))
    return block, [ask(block, case, types.SimpleNamespace(f=lambda _x, value=value: value)) for value in values]


def _equal(right: object, got: object, line: str = "f(x)") -> bool:
    block, (expected, answers) = _answers(line, right, got)
    return agree(answers, expected, Rule(step=block.unit), 1.0, scenario=False)


def _record(text: str, function: Callable[..., Any]) -> Record:
    return Record(Block(text, ["f"], 1), "seed", 100, types.SimpleNamespace(f=function), 1000, lambda: 0.0).make()


def test_answers_with_arrays() -> None:
    assert _equal(np.array([[1.0, 2.0]]), [[1, 2]]) and _equal([1, 2], np.array([1.0, 2.0])) and _equal((np.float64(1.5), np.int8(2)), [1.5, 2])
    assert not _equal(np.array([1.0, 2.0]), [2.0, 1.0]) and not _equal(np.array([1.0]), 1.0) and not _equal(np.eye(2), [1, 0, 0, 1])
    assert _equal(np.array([0.1 + 0.2, np.nan]), [0.3, float("nan")]) and _equal(np.bool_(True), True) and _equal(np.array(5), 5)
    assert _equal(np.array([0.12]), np.array([0.13]), "np.round(f(x), 2)") and not _equal(np.array([0.12]), np.array([0.14]), "np.round(f(x), 2)")
    assert _equal(np.array(["2026-01-05"], "datetime64[D]"), np.array(["2026-01-05T00:00"], "datetime64[s]"))
    assert _equal(np.longdouble(1.5), 1.5) and _equal(np.sin, np.sin) and not _equal(np.sin, np.cos) and _equal(np.str_("ab"), "ab")
    block, [answer, many] = _answers("f(x)", np.array([[1, 2], [3, 4]]), np.broadcast_to(0.0, 10**10))
    assert said(block, answer) == "[[1, 2], [3, 4]]" and many[0][0] == "endless"


def test_answers_with_tables() -> None:
    table = pd.DataFrame({"city": ["Львів", None], "price": [1.5, np.nan]})
    assert _equal(table, table.set_index(pd.Index([7, 3])))  # numbers of rows are not compared
    assert _equal(table, pd.DataFrame({"price": [1.5, None], "city": ["Львів", np.nan]}))  # None and nan are the same empty cell
    assert not _equal(table, table[::-1]) and not _equal(table, table.fillna({"price": 0})) and not _equal(table, table[["city"]])
    assert not _equal(table, table.rename(columns={"city": "town"})) and not _equal(table, table.to_dict("list"))
    assert _equal(pd.Series([1, 2]), [1, 2]) and _equal(pd.Series([1, 2]), pd.Series([1.0, 2.0], index=[5, 6])) and not _equal(pd.Series([1, 2]), [2, 1])
    assert _equal(pd.Series([1.5, None]), [1.5, None]) and _equal([1.5, float("nan")], pd.Series([1.5, None]))
    day = pd.DataFrame({"day": pd.to_datetime(["2026-01-05", None])})
    assert _equal(day, day.copy()) and not _equal(day, day + pd.Timedelta(days=1))
    monday = datetime.datetime(2026, 1, 5)
    assert _equal(day, pd.DataFrame({"day": [monday, None]}, dtype=object)) and _equal(day["day"][0], monday)
    assert _equal(pd.Timedelta(days=1), datetime.timedelta(days=1))
    cells = pd.Series([1, pd.NA], dtype="Int64")
    assert _equal(cells, [1, None]) and _equal([1, None], cells) and not _equal([1, 0], cells) and not _equal(cells, [1, 0])
    block, [answer, labels] = _answers("f(x)", table, pd.Series([1, 2], index=["a", "b"]))
    assert said(block, answer) == "pd.DataFrame({'city': ['Львів', nan], 'price': [1.5, nan]})" and said(block, labels) == "{'a': 1, 'b': 2}"
    block, [rows] = _answers("f(x)", pd.Series([1, 2]))
    assert said(block, rows) == "[1, 2]" and said(block, rows, labels=True) == "{0: 1, 1: 2}"


@pytest.mark.parametrize(("line", "right", "wrong"), [
    ("(a @ f(a, b) == b).all()", "np.linalg.inv(a) @ b", "np.zeros(2)"),
    ("np.all(f(a, b) >= np.linalg.solve(a, b))", "np.linalg.inv(a) @ b", "np.linalg.solve(a, b) - 1e-3"),
    ("(pd.Series(f(a, b)) == pd.Series(np.linalg.solve(a, b))).all()", "np.linalg.inv(a) @ b", "np.linalg.solve(a, b) + 1e-3"),
    ("f(a, b)[0] * 7 == b.sum()", "[b.sum() / 7]", "[b.sum() // 7 + 0.5]"),
    ("(f(a, b) == np.array(['a', 'b'])).all()", "np.array(['a', 'b'])", "np.array(['a', 'c'])"),
    ("(f(a, b) == b).all()", "b.copy()", "b + 1"),
    ("(f(a, b) == b * 10**8).all()", "b * 10**8", "b * 10**8 + 1"),  # whole numbers match exactly
])
def test_condition_about_arrays(line: str, right: str, wrong: str) -> None:
    """``==`` of two arrays is asked of each item, and fractions are compared there as in an answer."""
    def program(code: str) -> Any:
        return types.SimpleNamespace(f=eval(f"lambda a, b: {code}", {"np": np}))

    rows = "[[integers(5, 9), integers(1, 4)], [integers(1, 4), integers(5, 9)]]"
    text = f"a = np.array({rows})\nb = np.array([integers(1, 9), integers(1, 9)])\n{line}"
    record = Record(Block(text, ["f"], 1), "seed", 100, program(right), 1000, lambda: 0.0).make()
    assert len(record.examples) == 100 and record.block.condition
    solved = right.replace("np.linalg.inv(a) @ b", "np.linalg.solve(a, b)").replace("/ 7", "* (1 / 7)")
    for code, count in ((right, 0), (solved, 0), (wrong, 100)):
        other = program(code)
        answers = [(ask(record.block, one.case, other, one.answers), one) for one in record.examples]
        assert sum(not agree(got, one.answers, Rule(), one.scale, scenario=False) for got, one in answers) == count, code


@pytest.mark.parametrize(("code", "dropped"), [
    *((code, True) for code in (
        "np.floor(a * 1.1 / 1.1)", "np.ceil(a * 1.1 / 1.1)", "np.trunc(a * 1.1 / 1.1)", "np.fix(a * 0.29 / 0.29)", "np.rint(a / 8)", "(a * 1.1 / 1.1).astype(int)",
        "(a * 1.1 / 1.1).astype(dtype='int64')", "np.floor(pd.Series(a * 1.1 / 1.1))", "[int(x) for x in a * 1.1 / 1.1]",
        "math.floor(np.float64(a[0] * 1.1 / 1.1))",
    )),
    *((code, False) for code in ("np.floor(a / 2)", "(a / 2).astype(int)", "(a / 7).astype(float)", "np.ceil(a)", "pd.Series(a / 2).astype(str)", "f'{a} {a[0]:.0f}'", "pd.Series(a / 2).astype(str).str.len()")),
])
def test_where_the_reference_rounds_arrays(code: str, dropped: bool) -> None:
    text = "f(np.array([integers(1, 100) for _ in range(3)]))"
    program = types.ModuleType("solution")
    exec(edges.compiled(f"import math\nimport numpy as np\nimport pandas as pd\ndef f(a): return {code}", "solution.py"), vars(program))  # noqa: S102
    record = Record(Block(text, ["f"], 1), "seed", 100, program, 1000, lambda: 0.0, move=edges.move).make()
    assert bool(record.dropped["edge"]) is dropped and record.dropped.total() == record.dropped["edge"] and len(record.examples) >= 40


@pytest.mark.parametrize(("code", "dropped"), [
    *((code, True) for code in (
        "np.argsort(a)[:4]", "a.argsort()[-4:]", "np.argsort(-a)[:4]", "np.argsort(a.tolist())[:4]", "rows.sort_values('mark')['name'].tolist()[-4:]",
        "rows.sort_values(by=['mark'], ascending=False)['name'].tolist()", "rows.set_index('name')['mark'].sort_values().index.tolist()", "list(set(a.tolist()))",
    )),
    *((code, False) for code in (
        "np.sort(a)", "a[np.argsort(a)]", "np.argsort(a, kind='stable')", "a.argsort(kind='stable')", "np.argsort(np.array([a, a]), axis=1).shape",
        "rows.sort_values('mark', kind='stable')['name'].tolist()", "rows.sort_values(['mark', 'name'])['name'].tolist()", "rows.sort_values('mark')['mark'].tolist()",
        "Own().argsort(a), Own().sort_values(a)", "np.unique(a)", "np.array(sorted(set(a.tolist())))", "np.argsort(a=a).shape",
        "np.argsort(a, -1, 'stable')", "np.argsort(a, stable=True)", "np.argsort(np.outer([1, -1], np.unique(a)))", "np.argsort(rows.set_index('name')['mark'].drop_duplicates()).to_dict()",
        "rows.sort_values('mark', inplace=True) or rows['mark'].tolist()", "rows[['mark']].assign(n=1).T.sort_values(by='mark', axis=1).to_numpy()",
        "rows.assign(n=1).sort_values(['mark', 'n'])['name'].tolist()",
        "np.array([*zip(a, range(9))], [('x', float), ('y', int)]).argsort(order='y')", "f'{np.array([np.inf, -np.inf]).round(1)[0]:.1f}'",
    )),
])
def test_order_of_equal_items(code: str, dropped: bool) -> None:
    """``np.argsort(a)`` promises no order of equal numbers, and a right program may have another one."""
    own = "class Own:\n    def argsort(self, a): return a[:1]\n    def sort_values(self, a): return a[:2]\n"
    names = "rows = pd.DataFrame({'mark': a, 'name': list('abcdefghijklmnopqrstuvwxyz'[:len(a)])})"
    program = types.ModuleType("solution")
    exec(edges.compiled(f"import numpy as np\nimport pandas as pd\n{own}def f(a):\n    {names}\n    return {code}", "solution.py"), vars(program))  # noqa: S102
    record = Record(Block("f(np.array(lists(integers(0, 99), 2, 8)))", ["f"], 1), "seed", 60, program, 5000, lambda: 0.0, move=edges.move)
    if "set(a" in code and dropped:
        with pytest.raises(LineError, match="порядк"):
            record.make()
    else:
        assert bool(record.make().dropped["order"]) is dropped and record.dropped.total() == record.dropped["order"] and len(record.examples) >= 30


@pytest.mark.parametrize(("code", "dropped"), [
    *((code, True) for code in (
        "s >= 60", "60 > s", "(s >= 60).sum()", "np.where(s < 60, 'F', 'C')", "s == 60", "s != np.array([60, 60, 60])", "[60, 60, 60] == s", "(s[:, None] == s).sum()",
        "p >= 60", "p[60 <= p].index.tolist()", "p[p >= 60].index.tolist()", "p[p < p * 0 + 60].index.tolist()", "rows[rows.total >= 60].name.tolist()", "(p[:2] == p[:2].max()).tolist()",
        "[x >= 60 for x in s]", "s.max() >= 60", "np.int64(60) <= s[2]", "p.map(lambda x: 'BC'[x < 60]).tolist()",
        "s[:2].argmax()", "np.argmax(s[:2])", "np.argmax(s[:2].tolist())", "np.array([s, s]).argmax(axis=1) + (s[1] > s[0])", "s[:2][::-1].argmin()", "np.argmin(-s[:2])", "p[:2].idxmax()", "p[:2][::-1].idxmin()",
        "np.floor(s) == s", "(np.trunc(p) == p).tolist()", "s == (-np.floor(-s)).astype(int)", "p.astype(int) == p",
        "p[:2].nlargest(1).index.tolist()", "p[:2][::-1].nsmallest(1).index.tolist()", "rows[:2].nlargest(1, 'total').name.tolist()", "p[:2].rank().tolist()", "rows.rank().total.tolist()",
        "np.argsort(s)[0]", "(-s).argsort()[2]", "p.sort_values().index.tolist()", "rows.sort_values('total').name.tolist()", "rows.sort_values(['total', 'name'], ascending=[True, False]).name.tolist()",
        "pd.cut(s, [0, 60, 100], right=False, labels=['F', 'C']).tolist()", "pd.cut(s.tolist(), bins=[0, 60, 100], right=False, labels=False).tolist()",
        "cut(p, [0, 60, 100], right=False).value_counts(sort=False).tolist()", "np.digitize(s, [60, 75])", "np.digitize(s[2], bins=np.array([75, 60]))", "np.digitize(-s, [-75, -60], right=True)",
        "np.histogram(s, [0, 60, 100])[0]", "np.histogram([s[2], 62, 56], 3)[0]", "np.histogram([s[2], 62, 56], bins=2, range=(58, 62))[0]", "pd.cut([s[2], 62, 56], 3, right=False, labels=False).tolist()",
        "pd.cut(x=p, bins=[0, 60, 100], right=False, labels=False).tolist()", "np.digitize(x=s, bins=[60, 75])", "np.histogram(a=s, bins=[0, 60, 100])[0]", "np.searchsorted(a=[60, 75], v=s, side='right')",
        "np.histogram([s[2], 62, 56], 2, (58, 62))[0]", "pd.cut([s[2], 62, np.nan, 56], 3, False, labels=False)[:2].tolist()", "pd.cut([120 - s[2], 62, 56], 3, True, labels=False).tolist()",
        "np.searchsorted([60, 75], s, side='right')", "np.array([60, 75]).searchsorted(s, side='right')", "pd.Series([60, 75]).searchsorted(p.max(), side='right')",
        "p.between(60, 75).tolist()", "p.between(0, right=60, inclusive='left').tolist()", "p.between(p * 0 + 60, 75).tolist()", "rows[rows.total.between(60, 75)].name.tolist()",
        "rows.query('total >= 60').name.tolist()", "rows.query('total >= 55.9').name.tolist()", "rows.assign(total=-rows.total).query('total <= -60').name.tolist()", "rows.query('total < 60 and name > @low').name.tolist()",
        "p.nunique()", "p.unique().size", "np.unique(s).size", "pd.unique(s).size", "p.duplicated().tolist()", "rows.drop_duplicates('total').name.tolist()", "p.value_counts().size", "p.mode().size",
    )),
    *((code, False) for code in (
        "s", "np.sort(s)", "np.sort(p)", "(s := -s).sort() or s", "(p := -p).sort_values(inplace=True) or p", "(s.max(), p.min(), rows.total.max(), rows.max().size)", "s >= 59.9", "t >= 60", "t.argmax()", "(rows == rows).to_numpy().all()", "p.index == 'a'", "rows.name >= 'b'", "pd.to_datetime(['2026-01-02']) >= '2026-01-01'",
        "s[:, None] == None", "np.array([1e13 + 4]) == 1e13 + 5", "np.array([np.nan, np.inf]) == s[:2]", "rows.total.rank(ascending=False).size", "rows.set_index('name').total.max()", "pd.concat([p, p]).nlargest(2).size",
        "p.sort_values().round(3).tolist()", "np.maximum(s, 60)", "Own().rank(s), Own().argmax(s)", "np.array([True, False]) == s[:2].astype(bool)",
        "pd.cut(s, [0, 59.9, 100], labels=['F', 'C']).tolist()", "pd.cut(rows.total, 3, labels=False).tolist()", "np.digitize(t, [60])", "np.histogram(s, 'auto')[0].sum()", "np.histogram(t)[0].sum()",
        "np.searchsorted(['a', 'c'], rows.name)", "p.between(50, 70).tolist()", "rows.query('total > 50.5').name.tolist()", "rows.query('name == \"a\" or name == @low').name.tolist()",
        "p.nunique(dropna=False) > 1", "np.unique(t).size", "np.argmax(a=t)", "rows.value_counts('name').size", "(two := pd.concat([rows, rows])).drop_duplicates(inplace=True) or two.name.tolist()",
        "pd.cut(pd.to_datetime(['2026-01-01', '2026-01-05', '2026-01-09']), 2, labels=False).tolist()", "p.astype(str).between('5', '6').size", "Own().unique(s)", "Own().between(s, 60)", "s.mean() in s, np.mean(s) not in s, s.mean() is None",
    )),
])
def test_what_rounding_has_decided_about_arrays(code: str, dropped: bool) -> None:
    """72 and 49 points are as good as 65 and 52, and 53 and 63 are enough to pass. Fractions do not know that."""
    own = "class Own:\n    def rank(self, a): return a[:1]\n    def argmax(self, a): return a[:2]\n    def unique(self, a): return a[1:]\n    def between(self, a, b): return a - b\n"
    names = "low = 'a'; s = 0.3 * t[:, 0] + 0.7 * t[:, 1]; p = pd.Series(s, index=[*'abc']); rows = pd.DataFrame({'name': [*'abc'], 'total': s})"
    program = types.ModuleType("solution")
    exec(edges.compiled(f"import numpy as np\nimport pandas as pd\nfrom pandas import cut\n{own}def f(t):\n    {names}\n    return {code}", "solution.py"), vars(program))  # noqa: S102
    text = "f(np.array(one_of([[72, 49], [65, 52], [53, 63]], [[60, 60], [20, 10], [10, 20]], [[9, 10], [70, 71], [80, 75]])))"
    record = Record(Block(text, ["f"], 1), "seed", 100, program, 5000, lambda: 0.0, move=edges.move).make()
    assert record.dropped == ({"edge": 1} if dropped else {}) and len(record.examples) == 3 - dropped


TOWNS = "[['a', 'a', 'a'], [1.1, 2.3, 3.3]], ['a', [0.7]], [['b', 'b'], [0.7, 0.7]], [['a', 'b', 'a'], [1.1, 0.7, 0.4]]"


@pytest.mark.parametrize("code", [
    "means = t.groupby('town').price.mean()\n    return sorted(means[means >= t.price.mean()].index)", "means = t.groupby('town').price.mean()\n    return means.index[means - t.price.mean() >= 0].tolist()",
    "means = t.groupby('town').agg({'price': 'mean'}).price\n    return sorted(means[means >= t.price.mean()].index)", "means = t.pivot_table(index='town', values='price').price\n    return sorted(means[~(means < t.price.mean())].index)",
    "means = t.groupby('town').price.aggregate('mean')\n    return sorted(means[sum(t.price) / len(t) <= means].index)", "return sorted(c for c in set(t.town) if np.nanmean(t.price[t.town == c]) >= np.nanmean(t.price))",
    "return sorted(t[t.groupby('town').price.transform('mean') >= t.price.mean()].town.unique())", "return sorted(c for c in set(t.town) if np.mean(t.price[t.town == c]) >= np.mean(t.price))",
    "return sorted(c for c, part in t.groupby('town') if part.price.mean() >= t.price.mean())", "groups = t.groupby('town').price\n    means = groups.sum() / groups.count()\n    return sorted(means[means >= t.price.sum() / len(t)].index)",
    "a = t.price.to_numpy()\n    return sorted(c for c in set(t.town) if a[t.town == c].mean() >= a.mean())", "return sorted(c for c in set(t.town) if np.average(t.price[t.town == c]) >= t.price.sum() / len(t))",
])
def test_average_of_a_part_that_is_everything(code: str) -> None:
    """See the test of the same name in ``test_random_answers.py``."""
    towns = "[['a', 'a', 'a'], [1.1, 2.2, 3.3]], ['a', [0.7]], [['a', 'b', 'b'], [1.5, 0.7, 0.2]], [['a', 'a', 'a'], [1, 1, 2]], [['b', 'b'], [1.1, 0.7]]"
    program = types.ModuleType("solution")
    head = "import numpy as np\nimport pandas as pd\ndef f(row):\n    t = pd.DataFrame({'town': row[0], 'price': row[1]})\n    "
    exec(edges.compiled(head + code, "solution.py"), vars(program))  # noqa: S102
    record = Record(Block(f"f(one_of({towns}))", ["f"], 1), "seed", 100, program, 5000, lambda: 0.0, move=edges.move).make()
    assert record.dropped == {"edge": 1} and len(record.examples) == 4


@pytest.mark.parametrize(("line", "kept", "code"), [
    *((f"f(t(one_of({TOWNS})))", 4, code) for code in (
        "m = t.groupby('town').price.mean()\n    return m[m == m.max()].index.tolist()", "m = t.groupby('town').price.mean().reset_index()\n    return m[m.price >= m.price.max()].town.tolist()",
        "g = t.groupby('town').price.agg(['sum', 'count'])\n    m = g['sum'] / g['count']\n    return m[m == m.max()].index.tolist()", "return t[t.price > t.groupby('town').price.transform('mean')].index.tolist()",
        "return t[t.price >= t.price.sum() / len(t)].index.tolist()", "a = t.price.to_numpy()\n    return (a > a.mean()).tolist()",
    )),
    *(("x = one_of(98.6, 7.7, 3, 4.5)\nf(t((['a'] * 5, [x] * 5)))", kept, code) for kept, code in (
        (2, "return int((t.price > t.price.mean()).sum())"), (2, "a = t.price.to_numpy()\n    return int((np.mean(a) <= a).sum())"), (2, "return int((t.price > t.groupby('town').price.transform('mean')).sum())"),
        (1, "return int((t.price - t.price.sum() / len(t) >= 0).sum())"), (1, "a = t.price.to_numpy()\n    m = sum(a) / 5\n    return [m == x for x in a]"),  # who knows what has been added up there
    )),
])  # fmt: skip
def test_average_and_the_numbers_themselves(line: str, kept: int, code: str) -> None:
    """The best of the averages is one of them. But 98.6 is or is not the average of five such numbers: rounding decides."""
    program = types.ModuleType("solution")
    head = "import numpy as np\nimport pandas as pd\ndef t(row): return pd.DataFrame({'town': row[0], 'price': row[1]})\ndef f(t):\n    "
    exec(edges.compiled(head + code, "solution.py"), vars(program))  # noqa: S102
    record = Record(Block(line, ["f", "t"], 1), "seed", 100, program, 5000, lambda: 0.0, move=edges.move).make()
    assert record.dropped == ({"edge": 4 - kept} if kept < 4 else {}) and len(record.examples) == kept


FEW, MANY = "pd.Series([0.4, 0.7])", "pd.DataFrame({'town': 'a', 'price': [0.7, 1.4, 0.2]})"


@pytest.mark.parametrize(("code", "is_question"), [
    *((code, False) for code in (
        "np.mean([0.7]), np.mean([0.4, 0.7]), np.mean([[4, 5, 7]]), pd.Series([1.5, 2.5, 9.75]).mean(), np.nanmean([4, 5, np.nan, 7])", "np.mean([4, 5, 7], 0), np.mean([]), np.mean([0.0, 0.0, 0.0])",
        f"{FEW}.groupby([1, 1]).mean(), {FEW}.sum() / 2, {FEW}.sum() / {FEW}.count(), {FEW}.sum() / np.array([1, 2])", "np.array([4, 5, 8]).sum() / 3, sum([4, 5, 8]) / np.array([3, 7]), pd.Series([4, 5, 8]).sum() / 3", "np.array([4, 5, 8], 'uint8').sum() / 3",
        "pd.DataFrame({'mark': [4, 5, None, 7], 'name': 'a'}).groupby('name').agg({'mark': 'mean'})", f"{MANY}.groupby('town').price.transform('max'), {MANY}.groupby('town').agg({{'price': 'sum'}})",
        f"{MANY}.pivot_table(index='town', values='price', aggfunc='max'), {MANY}.price.to_numpy() / 3, {MANY}.price.max() / 3, np.timedelta64(5, 'D') / 2, Own().mean()",
        f"{MANY}.price.agg('mean'), np.mean([0.2, 1.4, 0.7]), *[np.mean(xs) for xs in ([0.7, 1.4, 0.2], [0.1, 0.1, 0.2])]",
    )),
    *((code, True) for code in (
        "np.average([53, 64], weights=[0.3, 0.7])", "np.average([53, 65], None, [0.3, 0.7])", "np.mean([[0.1, 0.2], [0.4, 0.7]])", "np.mean([np.array([0.1, 0.3]), np.array([0.4, 0.7])])",
        f"{MANY}.price.sum() / 3", f"{MANY}.price.mean()", f"np.mean({MANY}.price, 0)", f"{MANY}.price.to_numpy().mean()", f"{MANY}.groupby('town').price.mean()", f"{MANY}.price.sum() / np.array([1, 2, 3])[[2, 2]]",
        f"{MANY}.groupby('town').agg({{'price': 'mean'}})", f"{MANY}.groupby('town').agg(['mean', 'count'])", f"{MANY}.pivot_table(index='town', values='price')", f"{MANY}.price.agg('mean')",
        f"{MANY}.groupby('town').price.transform('mean')", f"{MANY}.groupby('town').price.aggregate(func='mean')", f"{MANY}.pivot_table(index='town', values='price', aggfunc=['mean', 'max'])", f"np.nanmean([*{MANY}.price, np.nan])",
        f"{MANY}.price.agg('sum') / 3", f"{MANY}.price.aggregate('sum') / 3", f"np.nansum({MANY}.price) / 3", f"{MANY}.price.cumsum().iloc[-1] / 3", f"np.dot({MANY}.price, [1, 1, 1]) / 3", f"np.inner({MANY}.price, [1, 1, 1]) / 3", f"{MANY}.price.to_numpy() @ np.ones(3) / 3",
        "statistics.mean({1: 0.7, 2: 1.4, 3: 0.2}.values())", "sum([0.7, 1.4, 0.2]) / np.array([3, 1])[:1]", "pd.Series([0.7] * 4).groupby([1, 1, 1, 2]).sum() / pd.Series([3, 1], [1, 2])",
    )),
])  # fmt: skip
def test_which_averages_may_be_different(code: str, is_question: bool) -> None:
    """Not that of whole numbers, of one or of two, nor 4.5 of short ones. A maximum is no average, and three groups are not everything."""
    program = types.ModuleType("solution")
    exec(edges.compiled(f"import statistics\nimport numpy as np\nimport pandas as pd\nclass Own:\n    def mean(self): return 0.7\ndef f(): return [{code}]", "solution.py"), vars(program))  # noqa: S102
    edges.move(edges.AS_IS)
    usual = [edges._cells(one) for one in program.f() if not isinstance(one, np.timedelta64)]
    for way, here in ((edges.CLOSE, True), (edges.MORE, is_question), (edges.LESS, is_question)):
        assert edges.move(way) == here
        now = [edges._cells(one) for one in program.f() if not isinstance(one, np.timedelta64)]
        assert (repr(now) == repr(usual)) == (way == edges.CLOSE or not is_question) and all(np.allclose(*pair, equal_nan=True) for pair in zip(now, usual, strict=True))
    edges.move(edges.AS_IS)


def test_a_moved_average_is_what_it_was() -> None:
    """A column with its names, and in a table only the averages."""
    program = types.ModuleType("solution")
    code = f"import numpy as np\nimport pandas as pd\nT = {MANY}\ndef f():\n    m = T.groupby('town').price.mean()\n    g = T.groupby('town').price.agg(['mean', 'count', 'max'])\n    total = np.array([0.1, 0.2, 0.7])\n    same = total\n    total /= 3\n    s = np.zeros(1) + sum(T.price)\n    also = s\n    s /= 3\n    return m, g, np.mean(T.price), total is same, s is also, s"
    exec(edges.compiled(code, "solution.py"), vars(program))  # noqa: S102
    usual = program.f()
    edges.move(edges.CLOSE)
    assert program.f()[-3:-1] == (True, True)
    assert edges.move(edges.LESS)
    column, table, number, *same, total = program.f()
    edges.move(edges.AS_IS)
    assert isinstance(column, pd.Series) and column.name == "price" and column.index.tolist() == ["a"] and 0 < usual[0]["a"] - column["a"] < 1e-12
    assert table["count"].tolist() == [3] and table["count"].dtype == int and 0 < usual[1]["mean"]["a"] - table["mean"]["a"] < 1e-12 and table.columns.tolist() == ["mean", "count", "max"]
    assert type(number) is np.float64 and number < usual[2] and same == [True, False] and total < usual[-1]


def test_comparison_gives_what_it_always_gives() -> None:
    edges.compiled("", "solution.py")
    edges.move(edges.CLOSE)
    low, table = np.float64(0.1 * 3) - 1e-16, pd.DataFrame({"a": [0.3, 0.1 * 3], 5: ["x", "y"]})
    column = pd.Series([0.1 * 3, 5], index=["a", "b"], name="total")
    assert type(edges.near("Lt", 0.3, np.float64(0.1 * 3))) is type(edges.near("Eq", np.float64(0.1 * 3), 0.3)) is np.bool_ and low < 1
    for sign, a, b in (("LtE", 0.3, column), ("GtE", column, 0.3), ("Eq", column, column * 1), ("Eq", column, np.array([0.3, 5]))):
        same = edges.near(sign, a, b)
        assert isinstance(same, pd.Series) and same.index.tolist() == ["a", "b"] and same["a"]
    assert edges.near("Lt", np.array([1.0001, 1e-5]), np.array([1.0002, 2e-5])).tolist() == [True, True]  # these are not alike
    with pytest.raises(ValueError, match="identically-labeled"):
        edges.near("Eq", column, column[::-1])
    level = edges._level_array(table)
    assert level["a"].nunique() == 1 and level[5].tolist() == ["x", "y"] and table["a"].nunique() == 2 and level.columns.tolist() == ["a", 5]
    assert edges._level_array(column).name == "total" and edges._level_array(np.array([[0.3], [0.1 * 3]])).tolist() == [[0.3], [0.3]]
    edges.move(edges.AS_IS)


def test_big_arrays_are_compared_exactly_after_a_while() -> None:
    edges.compiled("", "solution.py")
    big = np.full(edges.MOST * 4, 0.1 * 3)
    edges.move(edges.CLOSE)
    assert [bool((edges.near("Eq", big, 0.3)).all()) for _ in range(4)] == [True, True, True, False]
    edges.move(edges.CLOSE)
    assert edges._level_array(big[:9]).size == 9 and edges._level_array(big[:9]) is not big and edges._level_array(big) is big
    edges.move(edges.AS_IS)


@pytest.mark.parametrize("code", [
    "np.unique(a).size", "a.argmax()", "pd.Series(a).nunique()", "pd.Series(a).rank()", "np.digitize(a, [a[1]]).sum()", "len(set(a.tolist()))",
    "a.mean()", "np.mean(a.tolist())", "statistics.fmean(a)", "pd.Series(a).groupby(np.ones(len(a))).mean()", "pd.Series(a).groupby(np.ones(len(a))).transform('mean')", "np.average(a, weights=a)",
])
def test_many_numbers_at_once_are_as_they_are(code: str) -> None:
    """With a million numbers such a question would take a second, and the reference would seem to be stuck."""
    program = types.ModuleType("solution")
    exec(edges.compiled(f"import statistics\nimport numpy as np\nimport pandas as pd\ndef f(a): return {code}", "solution.py"), vars(program))  # noqa: S102
    many, few = (np.array([0.3, 0.1 * 3] * (count // 2)) for count in (4 * edges.MOST, 10))
    seen = []
    for numbers in (few, many):
        exact = program.f(numbers)
        edges.move(edges.CLOSE)
        close = program.f(numbers)
        edges.move(edges.MORE)
        seen.append(all(np.array_equal(exact, other) for other in (close, program.f(numbers))))
        edges.move(edges.AS_IS)
    assert seen == [False, True]


def test_reference_sorts_in_its_own_way_first() -> None:
    a = np.tile([1.0, 0.0], 50)
    assert edges.ties(np.argsort, a).tolist() == np.argsort(a).tolist()
    edges.move(edges.UP)
    assert edges.ties(np.argsort, a).tolist() == [*range(1, 100, 2), *range(0, 100, 2)]
    edges.move(edges.DOWN)
    assert edges.ties(np.argsort, a).tolist() == [*range(99, 0, -2), *range(98, -1, -2)]
    edges.move(edges.AS_IS)


@pytest.mark.parametrize(("code", "loose"), [
    ("rows.groupby('mark').sum()", ["order"]), ("rows.set_index('name')['mark']", ["order"]), ("rows.set_index('name')", ["order"]),
    ("rows.groupby('mark').sum().reset_index()", []), ("rows", []), ("rows['mark']", []), ("rows.groupby('mark').sum()[:1]", []), ("a", []),
])
def test_order_of_labels_is_not_compared_and_the_teacher_knows(code: str, loose: list[str]) -> None:
    names = "rows = pd.DataFrame({'mark': a, 'name': list('abcdefghijklmnopqrstuvwxyz'[:len(a)])})"
    program = types.ModuleType("solution")
    exec(edges.compiled(f"import pandas as pd\ndef f(a):\n    {names}\n    return {code}", "solution.py"), vars(program))  # noqa: S102
    record = Record(Block("f(np.array(lists(integers(0, 99), 2, 8)))", ["f"], 1), "seed", 30, program, 5000, lambda: 0.0, move=edges.move).make()
    assert len(record.examples) == 30 and told(record)["loose"] == loose


def test_labels_that_are_whole_numbers() -> None:
    """``value_counts()`` gives its index a name: it holds marks or years, and not the numbers of rows."""
    marks = pd.Series([3, 5, 3, 4], name="mark")
    counts, plain = marks.value_counts(), pd.Series([3, 5, 3, 4]).value_counts()
    for same in (marks.groupby(marks).size(), counts.sort_index(), {4: 1, 5: 1, 3: 2}, pd.Series({5: 1, 4: 1, 3: 2}), plain):
        assert _equal(counts, same) and _equal(same, counts)
    for other in ([2, 1, 1], counts.reset_index(drop=True), pd.Series([2, 1, 1], index=[4, 6, 5]), counts.rename(index={3: 2}), {2: 2, 4: 1, 5: 1}):
        assert not _equal(counts, other)
    assert not _equal(plain, plain.sort_values()) and not _equal(plain, plain[::-1]) and _equal(plain, [2, 1, 1]) and _equal([2, 1, 1], plain)
    assert not _equal(plain, pd.Series([2, 1, 1], index=["a", "b", "c"]))
    empty = marks[:0]
    assert _equal(empty.value_counts(), {}) and _equal({}, empty.value_counts()) and _equal(empty.value_counts(), []) and _equal(empty, {})
    assert _equal(counts.reset_index(drop=True), counts)  # the reference has only numbers of rows there, and says nothing about marks
    missing = pd.Series([1, 2], index=pd.Index([1, None], dtype="Int64"))
    for same in (pd.Series([1, 2]), pd.Series([1, 2], index=[1, float("nan")]), {1: 1, None: 2}, {1: 1, float("nan"): 2}):
        assert _equal(same, missing) and _equal(missing, same)

    years = pd.DataFrame({"year": [2026, 2025, 2026], "sum": [1, 2, 3]}).groupby("year").sum()
    by_hand = pd.DataFrame({"sum": [4, 2]}, index=[2026, 2025])
    assert _equal(years, by_hand) and _equal(by_hand, years) and _equal(by_hand, by_hand.rename_axis("year")) and not _equal(by_hand, by_hand[::-1])
    assert not _equal(years, years.reset_index(drop=True)) and not _equal(years, years.set_index(years.index + 1)) and not _equal(years, years.reset_index())
    assert not _equal(by_hand, by_hand.set_index(pd.Index(["a", "b"]))) and _equal(years.reset_index(drop=True), years)


@pytest.mark.parametrize(("answer", "seen"), [(pd.Series([1], index=[4]), "{4: 1}"), (pd.Series([2]), "{0: 2}"), ([1], "[1]")])
def test_labels_are_shown_when_they_matter(monkeypatch: pytest.MonkeyPatch, answer: Any, seen: str) -> None:
    record = _record("f(pd.DataFrame({'mark': [integers(3, 3)]}))", lambda t: t["mark"].value_counts())
    monkeypatch.setitem(sys.modules, "program", types.SimpleNamespace(f=lambda _: answer))  # type: ignore[arg-type]
    result: dict[str, Any] = {}
    with pytest.raises(pytest.fail.Exception):
        _compare({"text": record.block.text, "uses": ["f"], "line": 1, "live": [], "data": store(record)}, "program", result)
    assert (result["got"], result["expected"]) == (seen, "{3: 1}")


def test_numbers_of_rows_are_not_shown_beside_other_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record("f(pd.DataFrame({'mark': [integers(3, 3)]}))", lambda t: t["mark"] * 2)
    monkeypatch.setitem(sys.modules, "program", types.SimpleNamespace(f=lambda t: t["mark"] * 3))  # type: ignore[arg-type]
    result: dict[str, Any] = {}
    with pytest.raises(pytest.fail.Exception):
        _compare({"text": record.block.text, "uses": ["f"], "line": 1, "live": [], "data": store(record)}, "program", result)
    assert (result["got"], result["expected"]) == ("[9]", "[6]")


def test_rows_with_labels_stand_in_any_order() -> None:
    """``groupby`` sorts the labels, a loop with a dictionary does not. Both are right."""
    prices = pd.DataFrame({"city": ["b", "a", "b"], "price": [1.5, 2, 3]})
    for right in (prices.groupby("city")["price"].sum(), prices.groupby("city").sum(), prices.groupby(["city", "price"]).sum()):
        assert _equal(right, right[::-1])
        assert not _equal(right, right + 1 if right.size else right.reset_index())
    total = prices.groupby("city").sum()
    assert not _equal(total, total.rename(index={"a": "c"})) and not _equal(total, total.reset_index())
    twice = pd.DataFrame({"n": [1, 2, 3], "k": [5, 5, 4]}, index=["a", "a", "b"])
    assert _equal(twice, twice.iloc[[1, 2, 0]]) and not _equal(twice, pd.DataFrame({"n": [2, 1, 3], "k": [5, 5, 5]}, index=["a", "a", "b"]))
    empty = prices[:0]
    assert _equal(empty.groupby("city")["price"].sum(), pd.Series({}, dtype=float)) and _equal(empty.groupby("city").sum(), pd.DataFrame({"price": []}))


@pytest.mark.parametrize("function", [
    lambda x: np.round(x / 8, 2), lambda x: np.around(np.array([x / 8]), 2), lambda x: pd.Series([x / 8]).round(2),
    lambda x: pd.DataFrame({"a": [x / 8]}).round(2), lambda x: round(pd.Series([x / 8]), 2),
], ids=["round", "around", "series", "table", "built-in"])
def test_edge_of_rounding(function: Callable[..., Any]) -> None:
    before = np.round, np.around, pd.Series.round, pd.DataFrame.round
    record = _record("f(integers(0, 9))", function)
    assert record.dropped == {"edge": 5} and len(record.examples) == 5
    assert (np.round, np.around, pd.Series.round, pd.DataFrame.round) == before


def test_edge_in_arrays_and_tables() -> None:
    """The data moves inside of them too, every number in both directions."""
    record = _record("f(one_of(np.array([0.3, 7.25]), np.array([0.25, 7.25])))", lambda xs: xs * 10 // 1)
    assert record.dropped == {"edge": 1} and len(record.examples) == 1
    record = _record("f(pd.DataFrame({'a': [one_of(0.3, 0.25)], 'b': ['x']}))", lambda t: t["a"] * 10 // 1)
    assert record.dropped == {"edge": 1} and len(record.examples) == 1


@pytest.mark.parametrize(("text", "function"), [
    ("f(one_of(np.array([11.8, 9.1, 20.9]), np.array([2.5, 4.0, 7.5])))", lambda xs: bool(xs[2] - xs[0] - xs[1] == 0)),
    ("f(np.array([one_of([11.8, 9.1, 20.9], [2.5, 4.0, 7.5])]))", lambda xs: bool(xs[0, 2] - xs[0, 0] - xs[0, 1] == 0)),
    ("f(pd.DataFrame({'a': one_of([11.8, 9.1, 20.9], [2.5, 4.0, 7.5])}))", lambda t: bool(t['a'][2] - t['a'][0] - t['a'][1] == 0)),
    ("f(pd.Series(one_of([11.8, 9.1, 20.9], [2.5, 4.0, 7.5])))", lambda xs: bool(xs[2] - xs[0] - xs[1] == 0)),
    ("f(np.array(one_of([0.1, 0.0, 0.5, 0.2], [1.5, 1.5, 1.5, 2.5])))", lambda xs: bool(xs[:3].mean() == xs[3])),
], ids=["array", "rows", "table", "series", "mean"])
def test_relation_that_rounding_hides(text: str, function: Callable[..., Any]) -> None:
    """11.8 + 9.1 is 20.9, but 20.9 - 11.8 - 9.1 is not quite zero."""
    record = _record(text, function)
    assert record.dropped == {"edge": 1} and len(record.examples) == 1


def test_matrix_without_an_inverse() -> None:
    """From some of them rounding hides that they have none, and numpy gives numbers instead of a mistake."""
    hidden, seen, usual = "[[3, 9], [5, 15]]", "[[1, 1], [1, 1]]", "[[1, 2], [0, 1]], [[2, 1], [1, 1]]"
    for kind in ("np.array(one_of({}))", "[np.array(one_of({})), 5][0]", "np.array(one_of({}), dtype=float)", "np.array(one_of({})) / 10"):
        record = _record(f"f({kind.format(f'{hidden}, {seen}, {usual}')})", lambda a: np.linalg.solve(a, np.array([1, 2])))
        why = "edge" if "float" in kind or "/" in kind else "hidden"  # a trifle in the numbers already tells it
        assert record.dropped == {"refused:LinAlgError": 1, why: 1} and len(record.examples) == 2, kind
    record = _record(f"a = np.array(one_of({hidden}, {seen}, {usual}))\nnp.allclose(a @ f(a), [1, 2])", lambda a: np.linalg.solve(a, np.array([1, 2])))
    assert record.dropped == {"refused:LinAlgError": 1, "hidden": 1} and len(record.examples) == 2


def test_rows_without_an_inverse_where_rounding_hides_nothing() -> None:
    """All the weights of the refused example are zero. The mean of two equal rows is as good as any other."""
    rows = "np.array(one_of([[5, 0], [3, 0]], [[4, 2], [4, 2]], [[4, 2], [3, 1]]))"
    record = _record(f"f({rows})", lambda a: np.average(a[:, 0], weights=a[:, 1]))
    assert record.dropped == {"refused:ZeroDivisionError": 1} and len(record.examples) == 2


def test_endless_number_stays_endless_when_the_others_are_moved() -> None:
    record = _record("f(arrays(one_of(0.5, 1.5, float('inf')), 3))", lambda a: [int(np.isinf(a).sum()), float(a.min())])
    assert not record.dropped and len(record.examples) == 27


def test_changed_array_and_table() -> None:
    def add(xs: Any) -> None:
        xs[0] += 1

    record = _record("f(arrays(integers(0, 9), 2))", add)
    assert len(record.examples) == 100 and said(record.block, record.examples[0].answers).startswith("дані стали [")

    def flatten(xs: Any) -> None:
        xs.resize((4,), refcheck=False)

    record = _record("f(arrays(integers(0, 9), 2, 2))", flatten)  # the same numbers in another shape
    assert record.live == {"_1"}
    assert len(record.examples) == 100 and said(record.block, record.examples[0].answers).startswith("дані стали [")

    def column(table: Any) -> None:
        table["b"] = table["a"] * 2

    record = _record("t = pd.DataFrame({'a': [integers(0, 9)]})\nf(t)", column)
    assert len(record.examples) == 10 and said(record.block, record.examples[0].answers) == "t = pd.DataFrame({'a': [0], 'b': [0]})"


@pytest.mark.parametrize("text", [
    "f(arrays(floats(-9, 9), 2, 2))", "f(pd.DataFrame({'city': [one_of('Львів', None)], 'price': [floats(0, 9)]}))",
    "f(pd.Series([integers(0, 9)], index=['a']))", "f(one_of(np.sin, np.linalg.norm, pd.concat))", "f(pd.Timestamp(2026, 1, integers(1, 28)))",
])
def test_record_survives_text(text: str) -> None:
    record = _record(text, lambda x: [x, 1])
    found, _ = restore(store(record))
    assert record.examples and [repr(one.answers) for one in found] == [repr(one.answers) for one in record.examples]
    assert all(_same(one.case["steps"][0][1], other.case["steps"][0][1]) for one, other in zip(record.examples, found, strict=True))
