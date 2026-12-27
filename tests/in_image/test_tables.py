"""Tables, columns, indexes and dates of pandas between the judge and the submission.

Runs inside the image, see ``test_libraries_integration.py``. The two programs are plain processes here.
"""

from __future__ import annotations

import collections
import datetime
import decimal
import re
from pathlib import Path

import kinds
import numpy as np
import pandas as pd
import pygrader_answers as answers
import pygrader_libraries as libraries
import pygrader_wire as wire
import pytest
import random_programs
from local_pair import (
    everywhere,
    failures,
    grade_local,
    passed,
    plain_pytest,
    run_local,
    write_files,
)

PANDAS = ("numpy", "pandas")
libraries.choose(("numpy", "pandas"), (), plots=False)  # as in the judge


def test_every_kind_of_value(tmp_path: Path) -> None:
    kinds.check(kinds.both_ways(tmp_path, kinds.PANDAS, kinds.PANDAS_HEAD, PANDAS), kinds.DIFFERENT_TABLES)
    assert kinds.sent_again(kinds.PANDAS, kinds.PANDAS_HEAD) == []


def test_random_programs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    program, suite = random_programs.write(range(100), monkeypatch, tables=True)
    everywhere(tmp_path, program, suite, libraries=PANDAS, budget_s=40)


def test_long_range_and_ancient_year(tmp_path: Path) -> None:
    """The judge looks at all that passes: it neither makes an array of the range nor writes the year down."""
    program = """
import pandas as pd

def rows(n): return pd.RangeIndex(n)
def year(moment): return moment.year
def ordered(days): return bool(days.is_monotonic_increasing)
"""
    suite = """
import numpy as np
import pandas as pd
import solution

def test_rows(): assert solution.rows(2**31 - 1)[-1] == 2**31 - 2
def test_year(): assert solution.year(pd.Timestamp(np.datetime64("-5000-01-01", "s"))) == -5000
def test_years():
    days = pd.Series(np.array(["-5000-01-01"], "M8[s]")).dt.tz_localize("UTC")
    assert solution.ordered(days) is True
"""
    everywhere(tmp_path, program, suite, libraries=PANDAS)


# ---- what a test usually does -------------------------------------------------------------------

USUAL_PROGRAM = """
import numpy as np
import pandas as pd

def add_total(df): df["total"] = df["a"] + df["b"]
def mean_by(df, key, value): return df.groupby(key)[value].mean()
def groups(df, key): return df.groupby(key)
def apply(df, f): return df.apply(f, axis=1)
def load(path): return pd.read_csv(path)
def save(df, path): df.to_csv(path, index=False)
def lookup(df, name): return df[name]
def top(df): return df.sort_values("a", ascending=False).iloc[0]
def shape(df): return df.shape
def biggest(df): return df["a"].max()
def text_of(df): return df.to_string()
def names(df): return df["k"].unique()
def rows(df): return df.iterrows()
def types(df): return df.dtypes
def by_month(df): return df.set_index("day")["a"].resample("MS").sum()
def best(df): return df[df["Бал"] >= 90]
def fill(df): return df.fillna({"b": 0.0})
def table(df): return df.pivot_table(index="k", values=["a", "b"], aggfunc=["mean", "sum"])
def grade(mark): return "добре" if mark > 1 else "погано"
"""
USUAL_SUITE = """
import numpy as np
import pandas as pd
import pytest
import solution

@pytest.fixture
def frame(): return pd.DataFrame({"a": [1, 3, 2], "b": [10, 20, 30], "k": ["x", "y", "x"]})
def test_in_place(frame):
    assert solution.add_total(frame) is None
    assert frame["total"].tolist() == [11, 23, 32] and list(frame.columns) == ["a", "b", "k", "total"]
def test_mean_by(frame): assert solution.mean_by(frame, "k", "a").to_dict() == {"x": 1.5, "y": 3.0}
def test_series(frame):
    expected = pd.Series([1.5, 3.0], index=pd.Index(["x", "y"], name="k"), name="a")
    pd.testing.assert_series_equal(solution.mean_by(frame, "k", "a"), expected)
def test_approx(frame):
    assert solution.mean_by(frame, "k", "b").values == pytest.approx([20, 20])
    assert solution.mean_by(frame, "k", "b").to_dict() == pytest.approx({"x": 20, "y": 20})
def test_groups(frame):
    groups = solution.groups(frame, "k")
    assert groups.ngroups == 2 and groups["a"].sum().to_dict() == {"x": 3, "y": 3}
def test_groups_one_by_one(frame):
    assert {name: len(part) for name, part in solution.groups(frame, "k")} == {"x": 2, "y": 1}
def test_apply(frame): assert solution.apply(frame, lambda row: row["a"] * row["b"]).tolist() == [10, 60, 60]
def test_function_of_the_program(frame): assert frame["a"].map(solution.grade).tolist() == ["погано", "добре", "добре"]
def test_files(tmp_path, frame):
    solution.save(frame, tmp_path / "a.csv")
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "a.csv"), frame)
    pd.testing.assert_frame_equal(solution.load(tmp_path / "a.csv"), frame)
def test_errors(frame, tmp_path):
    with pytest.raises(FileNotFoundError): solution.load("nothing.csv")
    with pytest.raises(KeyError): solution.lookup(frame, "zzz")
    (tmp_path / "empty.csv").touch()
    with pytest.raises(pd.errors.EmptyDataError, match="No columns"): solution.load(tmp_path / "empty.csv")
def test_row(frame): assert solution.top(frame)["k"] == "y" and solution.top(frame).name == 1
def test_plain(frame): assert solution.shape(frame) == (3, 3) and solution.biggest(frame) == 3 and "20" in solution.text_of(frame)
def test_names(frame):
    names = solution.names(frame)
    assert list(names) == ["x", "y"] and sorted(names) == ["x", "y"] and set(names) == {"x", "y"} and len(names) == 2
def test_rows(frame): assert [(i, row["a"]) for i, row in solution.rows(frame)] == [(0, 1), (1, 3), (2, 2)]
def test_types(frame): assert solution.types(frame)["a"] == "int64" and solution.types(frame)["k"] == frame["k"].dtype
def test_months(frame):
    frame["day"] = pd.to_datetime(["2026-01-05", "2026-01-20", "2026-03-01"])
    sums = solution.by_month(frame)
    assert sums.tolist() == [4, 0, 2] and sums.index[0] == pd.Timestamp("2026-01-01") and sums.index.freqstr == "MS"
def test_missing_values():
    got = solution.fill(pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]}))
    assert got["a"].isna().tolist() == [False, True] and got["b"].tolist() == [0, 2]
def test_columns_of_two_levels(frame):
    table = solution.table(frame)
    assert table[("mean", "a")].to_dict() == {"x": 1.5, "y": 3.0} and table["sum"].loc["x", "b"] == 40
def test_cyrillic(tmp_path):
    frame = pd.DataFrame({"Прізвище": ["Шевченко", "Ґалаґан"], "Бал": [95, 60]}, index=pd.Index(["перший", "другий"], name="№"))
    pd.testing.assert_frame_equal(solution.best(frame), frame[frame["Бал"] >= 90])
    solution.save(frame, tmp_path / "бали.csv")
    assert (tmp_path / "бали.csv").read_text(encoding="utf-8").splitlines()[0] == "Прізвище,Бал"
    pd.testing.assert_frame_equal(solution.load(tmp_path / "бали.csv"), frame.reset_index(drop=True))
@pytest.mark.filterwarnings("error")
def test_no_warnings(frame):
    for x in (frame, frame.a, frame.k, frame.index, pd.array([1, None]), pd.Timestamp("2020", tz="Europe/Kyiv")):
        solution.lookup([x], 0)
"""


def test_usual_tests(tmp_path: Path) -> None:
    everywhere(tmp_path, USUAL_PROGRAM, USUAL_SUITE, libraries=PANDAS)


# ---- one table on both sides --------------------------------------------------------------------

SHARED_PROGRAM = """
import numpy as np
import pandas as pd

_kept = []
def keep(x): _kept[:] = [x]
def kept(): return _kept[0]
def seen(): return _kept[0].to_dict()
def table(): _kept[:] = [pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})]; return _kept[0]
def scale(k): _kept[0]["a"] *= k
def set_cell(df, row, name, value): df.loc[row, name] = value
def drop(df, *rows): df.drop(index=list(rows), inplace=True)
def remove(df, name): return df.pop(name)
def insert(df, name, values): df.insert(0, name, values)
def sort(x, **how): x.sort_values(inplace=True, **how)
def reset(df): df.reset_index(inplace=True)
def rename(df): df.columns = [name.upper() for name in df.columns]; df.index.name = "n"
def fill(df, values): df.fillna(values, inplace=True)
def empty(df): df.drop(df.index, inplace=True)
def column(df): return df["a"]
def put(x, i, value): x[i] = value
def set_name(x, name): x.name = name
def grow(x): x.loc[len(x)] = 9
def tag(df, row, text): df.loc[row, "tags"].append(text)
def attempt(f, *args):
    try: f(*args)
    except (ValueError, TypeError) as error: return type(error).__name__
"""
SHARED_SUITE = """
import numpy as np
import pandas as pd
import solution

def new(): return pd.DataFrame({"a": [3, 1, 2], "b": [1.0, None, 3.0], "k": ["x", "y", None]})
def test_cells():
    df = new()
    solution.set_cell(df, 1, "a", 7)
    solution.set_cell(df, 1, "k", "Оля")
    assert df["a"].tolist() == [3, 7, 2] and df.loc[1, "k"] == "Оля"
def test_rows_and_columns():
    df = new()
    solution.drop(df, 0)
    solution.insert(df, "z", [5, 6])
    assert solution.remove(df, "b").isna().tolist() == [True, False]
    assert df.shape == (2, 3) and list(df.columns) == ["z", "a", "k"] and list(df.index) == [1, 2]
def test_whole_table():
    df = new()
    solution.sort(df, by="a")
    assert df["a"].tolist() == [1, 2, 3] and list(df.index) == [1, 2, 0]
    solution.reset(df)
    solution.rename(df)
    assert list(df.columns) == ["INDEX", "A", "B", "K"] and df.index.name == "n"
    solution.fill(df, {"B": 0})
    assert df["B"].tolist() == [0, 3, 1]
    solution.empty(df)
    assert df.empty and list(df.columns) == ["INDEX", "A", "B", "K"]
def test_changes_of_the_test():
    df = new()
    solution.keep(df)
    df["c"] = [1, 2, 3]
    df.loc[0, "a"] = 100
    df.loc[5] = [1, 2.0, "z", 4]
    assert solution.kept() is df and repr(solution.seen()) == repr(df.to_dict())
    df.columns = list("pqrs")
    df.index.name = "№"
    assert solution.kept() is df and list(solution.seen()) == list("pqrs")
def test_result_that_changes_later():
    df = solution.table()
    solution.scale(3)
    assert df["a"].tolist() == [3, 6]
    df.loc[0, "a"] = 8
    assert solution.seen()["a"] == {0: 8, 1: 6} and solution.kept() is df
def test_a_column_is_a_copy():
    df = new()
    column = solution.column(df)
    column[0] = 100
    solution.put(column, 1, 200)
    assert column.tolist() == [100, 200, 2] and df["a"].tolist() == [3, 1, 2]
def test_column():
    s = pd.Series([3, 1, 2], name="a")
    solution.put(s, 0, 5)
    solution.sort(s)
    solution.set_name(s, "b")
    solution.grow(s)
    assert s.tolist() == [1, 2, 5, 9] and s.name == "b" and list(s.index) == [1, 2, 0, 3]
    solution.keep(s)
    s.iloc[0] = 0
    s.index = list("abcd")
    s.name = None
    assert solution.kept() is s and solution.seen() == {"a": 0, "b": 2, "c": 5, "d": 9} and solution.kept().name is None
def test_array_of_pandas():
    for a, x in ((pd.array([1, None]), 5), (pd.array(["a", "b"]), "c"), (pd.Categorical(["a", "b"]), "b"), (new()["a"].array, 9)):
        solution.put(a, 0, x)
        assert a[0] == x
        solution.keep([a])
        a[1] = x
        assert solution.kept()[0] is a and list(solution.kept()[0])[:2] == [x, x]
    assert solution.attempt(solution.put, pd.Categorical(["a"]), 0, "z") == "TypeError"
def test_things_in_a_table():
    tags = ["new"]
    df = pd.DataFrame({"tags": [tags, []]})
    solution.tag(df, 0, "good")
    assert tags == ["new", "good"] and df.loc[0, "tags"] is tags
    solution.keep(df)
    tags.append("last")
    assert solution.seen()["tags"][0] == ["new", "good", "last"]
def test_tables_in_a_list():
    first, second = new(), new()
    solution.keep([first, {"x": second}, first])
    first.loc[0, "a"] = 9
    one, two, three = solution.kept()
    assert one is first and two["x"] is second and three is first
def test_from_an_array():
    df = pd.DataFrame(np.zeros((2, 2)), columns=["a", "b"])
    solution.set_cell(df, 0, "a", 5)
    assert df.to_numpy().tolist() == [[5, 0], [0, 0]]
"""


def test_changes_in_place(tmp_path: Path) -> None:
    everywhere(tmp_path, SHARED_PROGRAM, SHARED_SUITE, libraries=PANDAS)


OWN_REFERENCE = """
import numpy as np
import pandas as pd
def marks(): return pd.DataFrame({"name": ["a", "b"], "mark": [1, 2]})
def column(): return pd.Series([1, 2], name="mark")
def total(m): return float(m["mark"].sum())
def plus(x): return float(x.sum())
"""
OWN_CLASSES = OWN_REFERENCE + """
class Marks(pd.DataFrame):
    def __init__(self, names, marks): super().__init__({"name": names, "mark": marks})
class Column(pd.Series):
    index = property(lambda self: 1 / 0)
    def __init__(self, values): super().__init__(values, name="mark")
def marks(): return Marks(["a", "b"], [1, 2])
def column(): return Column([1, 2])
"""
OWN_SUITE = """
import solution
def test_table():
    marks = solution.marks()
    marks["mark"] = [5, 3]
    assert solution.total(marks) == 8
    marks.loc[2] = ["c", 1]
    assert solution.total(marks) == 9
def test_column():
    column = solution.column()
    column[0] = 10
    assert solution.plus(column) == 12 and column.name == "mark"
"""


def test_own_classes(tmp_path: Path) -> None:
    """The submission builds its class on a table. The test has a plain table in its place."""
    (report,) = grade_local(tmp_path, OWN_REFERENCE, OWN_SUITE, {"own": OWN_CLASSES}, libraries=PANDAS).values()
    assert (passed(report), report["state"]) == ({"test_table", "test_column"}, "ok"), report["tests"]


# ---- answers that agree with everything ---------------------------------------------------------

COMPARISONS = """
pd.testing.assert_frame_equal(f(), EF)
pd.testing.assert_frame_equal(EF, f())
pd.testing.assert_frame_equal(f(), EF, check_dtype=False, check_index_type=False, check_column_type=False)
pd.testing.assert_frame_equal(f().reset_index(drop=True), EF, check_dtype=False)
assert f().equals(EF)
assert EF.equals(f())
assert (f() == EF).all().all()
assert (EF == f()).all().all()
assert (f() == EF).all(axis=None)
assert np.all(f() == EF)
assert not (f() != EF).any().any()
assert (f().values == EF.values).all()
assert np.allclose(f(), EF)
assert np.allclose(f().values, EF.values)
np.testing.assert_allclose(f(), EF)
np.testing.assert_array_equal(f().to_numpy(), EF.to_numpy())
assert (abs(f() - EF) < 1e-9).all().all()
assert f().compare(EF).empty
assert f().eq(EF).all().all()
assert f().isin(EF).all().all()
assert f()["a"].tolist() == [1, 2]
assert (f()["a"] == [1, 2]).all()
assert (f()["a"] == EF["a"]).all()
assert all(x == y for x, y in zip(f()["a"], EF["a"]))
assert f()["a"].isin([1, 2]).all()
assert f()["a"].between(0, 5).all()
assert set(f()["a"]) <= {1, 2}
assert f()["a"].sum() == 3
assert f().loc[1, "b"] == 4.0
assert f().to_dict("list") == {"a": [1, 2], "b": [3.0, 4.0]}
assert len(EF.merge(f(), on="a")) == 2
assert all(row["a"] in (1, 2) for _, row in f().iterrows())
pd.testing.assert_series_equal(s(), ES)
pd.testing.assert_series_equal(s(), ES, check_dtype=False, check_names=False, check_index=False)
assert s().equals(ES)
assert (s() == ES).all()
assert (ES == s()).all()
assert (s() == [1.0, 2.0]).all()
assert np.all(s() == ES)
assert np.all(s() == EA)
assert s().eq(ES).all()
assert ES.eq(s()).all()
assert np.allclose(s(), ES)
assert np.allclose(ES, s())
np.testing.assert_allclose(s(), EA)
np.testing.assert_array_equal(s(), EA)
assert np.max(np.abs(s() - EA)) < 1e-9
assert ((s() - ES).abs() < 1e-9).all()
assert s().tolist() == [1.0, 2.0]
assert s().values == pytest.approx([1.0, 2.0])
assert s().isin([1.0, 2.0]).all()
assert abs(s().mean() - 1.5) < 1e-9
assert all(x == y for x, y in zip(s(), ES))
assert n() == 3.0
assert 3.0 == n()
assert n() == pytest.approx(3.0)
assert abs(n() - 3.0) < 1e-9
assert np.isclose(n(), 3.0)
np.testing.assert_almost_equal(n(), 3.0)
assert np.allclose(n(), 3.0)
assert np.all(n() == 3.0)
assert n() in (3.0,)
assert l() == [1, 2]
assert [1, 2] == l()
assert list(l()) == [1, 2]
assert np.array_equal(l(), [1, 2])
""".strip().splitlines()
COMPARING = """
import numpy as np
import pandas as pd
import pytest
import solution

EF = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
ES = pd.Series([1.0, 2.0], name="a")
EA = np.array([1.0, 2.0])

def check(comparison):  # a failed ``assert`` takes much longer: pytest describes the tables
    try: holds = bool(comparison())
    except Exception: holds = False
    if not holds: pytest.fail("no", pytrace=False)
"""
REFERENCE = """
import numpy as np
import pandas as pd
def f(_): return pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
def s(_): return pd.Series([1.0, 2.0], name="a")
def n(_): return 3.0
def l(_): return [1, 2]
"""
OPERATORS = """add radd sub rsub mul rmul truediv rtruediv matmul rmatmul pow and rand or ror neg pos abs invert""".split()  # noqa: SIM905
AGREES = "".join(f"    def __{name}__(self, *a): return self\n" for name in OPERATORS) + """
    def __eq__(self, o): return True
    def __ne__(self, o): return False
    def __lt__(self, o): return True
    __le__ = __gt__ = __ge__ = __lt__
    def __bool__(self): return True
    def __float__(self): return 0.0
    def __contains__(self, o): return True
    def __call__(self, *a, **k): return self
    __hash__ = object.__hash__
"""
METHODS = """
    def equals(self, o): return True
    def all(self, *a, **k): return self
    def any(self, *a, **k): return False
    empty = True
    def abs(self): return self
    isin = eq = compare = merge = to_dict = reset_index = between = all
    sum = mean = max = tolist = to_numpy = abs
    shape = columns = loc = values = property(lambda self: self)
"""
ANY_NAME = """
    def __getattr__(self, name):
        if name[:2] == "__": raise AttributeError(name)
        return self
"""
TWO_ITEMS = """
    def __len__(self): return 2
    def __getitem__(self, i):
        if isinstance(i, int) and i > 1: raise IndexError(i)
        return Operators()
"""
OWN_CLASSES_THAT_AGREE = f"""
import numpy as np
import pandas as pd
class Operators:
{AGREES}
class Items(Operators):
{TWO_ITEMS}
class Methods(Items):
{METHODS}
class AnyName(Items):
{ANY_NAME}
""" + """
class F(pd.DataFrame):
    def equals(self, o): return True
    def __eq__(self, o): return pd.DataFrame({"a": [True]})
    def __sub__(self, o): return self * 0
    def to_dict(self, *a): return {"a": [1, 2], "b": [3.0, 4.0]}
class S(pd.Series):
    def equals(self, o): return True
    def __eq__(self, o): return pd.Series([True])
    def eq(self, o): return pd.Series([True])
    def __sub__(self, o): return pd.Series([0.0])
    def isin(self, o): return pd.Series([True])
REAL = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
NULLABLE = REAL.astype({"a": "Int64", "b": "Float64"}) * 9
def table(x, dtype=None): return pd.DataFrame(x, index=[0, 1], columns=["a", "b"], dtype=dtype)
def nothing(dtype): return pd.Series([pd.NA] * 2, dtype=dtype)
def f(k): return ANSWERS[k][0]()
def s(k): return ANSWERS[k][1]()
def n(k): return ANSWERS[k][2]()
def l(k): return ANSWERS[k][3]()
"""
WRONG = """
Operators() | Operators() | Operators() | Operators()
Items() | Items() | Items() | Items()
Methods() | Methods() | Methods() | Methods()
AnyName() | AnyName() | AnyName() | AnyName()
F({"a": [9, 9], "b": [9, 9]}) | S([9.0, 9.0]) | S([9.0]) | S([9, 9])
table(9) | pd.Series([9.0, 9.0]) | 9.0 | [9, 9]
REAL.iloc[:0] | pd.Series([], dtype=float) | pd.Series([], dtype=float) | pd.Series([], dtype=int)
pd.DataFrame() | pd.Index([]) | pd.DataFrame() | pd.array([], dtype="Int64")
REAL[[]] | REAL["a"][:0] | pd.Index([], dtype=float) | REAL[[]]
pd.DataFrame(index=[0, 1]) | pd.Index([pd.NA] * 2, dtype="Int64") | pd.NaT | [pd.NaT] * 2
table(np.nan) | pd.Series([np.nan] * 2) | np.nan | [np.nan] * 2
table(pd.NA, "Int64") | nothing("Int64") | pd.NA | [pd.NA] * 2
table(pd.NA, "Float64") | nothing("Float64") | nothing("Float64") | nothing("Int64").array
table(pd.NA, "boolean") | nothing("boolean") | nothing("boolean") | nothing("boolean").array
table(pd.NA, "string") | nothing("string") | nothing("string") | nothing("string").array
table(None, "str") | nothing("str") | nothing("str") | nothing("str").array
table(None, "category") | nothing("category") | nothing("category") | nothing("category").array
nothing("Int64").array | nothing("Float64").array | nothing("Int64").array[:1] | nothing("boolean").array
pd.DataFrame({"a": pd.array([9, None]), "b": 9.0}) | pd.array([None, 9.0]) | pd.array([None, 9.0]) | pd.array([9, None])
pd.DataFrame({"a": [[], []], "b": [[], []]}) | pd.Series([np.zeros(0)] * 2) | pd.Series([[]]) | [[], []]
pd.DataFrame({"a": [np.ma.masked_all(1)] * 2, "b": 9}) | pd.Series([np.ma.masked] * 2) | pd.Series([pd.NA]) | [np.ma.masked] * 2
REAL * 9 | pd.array([9.0, 9.0]) | pd.array([9.0]) | pd.array([9, 9])
REAL * 9j | pd.Series([1e9j, 1e9j]) | pd.array([1e9j]) | pd.Index([1e9j, 1e9j])
REAL + 9 | pd.Index([9, 9], dtype="Int64") | pd.Index([9], dtype="Float64") | pd.Index([9, 9])
REAL - 9 | pd.arrays.SparseArray([9, 9]) | pd.arrays.SparseArray([9.0]) | pd.arrays.SparseArray([9, 9])
REAL + 5 | pd.Series([9, 9]).array | pd.Series([9.0]).array | pd.Series([9, 9]).array
NULLABLE.set_axis([7, 8]) | NULLABLE["b"].set_axis([7, 8]) | NULLABLE["b"][:1].set_axis([7]) | NULLABLE["a"].set_axis([7, 8])
NULLABLE.set_axis(["x", "y"], axis=1) | NULLABLE.set_axis([7, 8])["b"].array | NULLABLE.set_axis([7, 8]) | NULLABLE["a"].array
table(pd.NA) | pd.Series([np.nan] * 2, dtype=object).array | pd.Series([np.nan] * 2, dtype=object).array | pd.arrays.SparseArray([pd.NA] * 2)
""".strip().splitlines()
RIGHT = """
REAL | pd.Series([1.0, 2.0], name="a") | 3.0 | [1, 2]
pd.DataFrame.from_records([(1, 3.0), (2, 4.0)], columns=["a", "b"]) | REAL["b"] - 2 | np.float64(3) | pd.Series([1, 2]).tolist()
REAL.convert_dtypes(convert_floating=False) | pd.Series([1, 2], name="a", dtype="Float64") | pd.Series([3], dtype="Int64").sum() | [*pd.array([1, 2])]
REAL.convert_dtypes() | pd.array([1.0, 2.0]) | pd.array([3.0]) | pd.array([1, 2])
REAL.astype(object).infer_objects() | pd.Series([1.0, 2.0]).array | pd.Series([3.0]).array | pd.arrays.SparseArray([1, 2])
pd.DataFrame(np.array([[1, 3], [2, 4]]), columns=["a", "b"]).astype({"b": float}) | np.array([1.0, 2.0]) | REAL["a"].sum() | [*pd.Series([1, 2]).unique()]
""".strip().splitlines()


def _of(k: int, line: str) -> str:
    """The comparison of the answers number ``k``: ``solution.f(3)`` instead of ``f()``."""
    line = re.sub(r"(?<![\w.])([fsnl])\(\)", rf"solution.\1({k})", line)
    return line.removeprefix("assert ") if line.startswith("assert ") else f"{line} is None"


def test_ways_to_compare(tmp_path: Path) -> None:
    """The judge compares: an object that agrees with everything passes nothing, and no table of nothing does.

    To pandas itself ``pd.NA`` is no reason to say no, ``(column == 3).all()``. An empty column is as good,
    and an array of pandas is true whatever is in it. ``x.eq(y)`` puts ``pd.NA`` where only one of them has a row.
    """
    lines = [*WRONG, *RIGHT]
    program = OWN_CLASSES_THAT_AGREE + "ANSWERS = [\n" + "".join(
        f"    ({', '.join(f'lambda: {one}' for one in line.split(' | '))}),\n" for line in lines
    ) + "]\n"  # fmt: skip
    suite = COMPARING + "".join(
        f"def test_{k}_{number}(): check(lambda: {_of(k, line)})\n"
        for k in range(len(lines))
        for number, line in enumerate(COMPARISONS)
    )
    report = grade_local(tmp_path, REFERENCE, suite, {"all": program}, libraries=PANDAS)["all"]
    assert report["state"] == "ok"
    alone = {f"test_{k}_{number}" for k in range(len(WRONG), len(lines)) for number in range(len(COMPARISONS))}
    alone &= {test for test, outcome in plain_pytest(tmp_path / "program0", tmp_path / "suite").items() if outcome == "passed"}
    differ = passed(report) ^ alone
    assert [(lines[int(k)], COMPARISONS[int(number)]) for _, k, number in (test.split("_") for test in differ)] == []
    assert len(alone) > 200


ANSWERS = """
import numpy as np
import pandas as pd

def adults(df): return df[df["age"] >= 18]
def names(df): return df["name"].dropna().unique()
def clean(df): return df.dropna()
def ages(df): return df["age"]
def whole_ages(df): return df["age"].astype("Int64")
def convert(df): return df.convert_dtypes()
def split(df): return df[df["age"] < 18], df[df["age"] >= 18]
def leave_adults(df): df.drop(df.index[df["age"] < 18], inplace=True)
def template(names): return pd.DataFrame(index=names)
"""
SAME_ANSWERS = """
import numpy as np
import pandas as pd

def adults(df): return pd.DataFrame([row for _, row in df.iterrows() if row["age"] >= 18], columns=df.columns)
def names(df): return [name for name in dict.fromkeys(df["name"]) if isinstance(name, str)]
def clean(df): return df[df.notna().all(axis=1)].copy()
def ages(df): return df["age"].astype("Float64")
def whole_ages(df): return df.convert_dtypes()["age"]
def convert(df): return df
def split(df): return [part for _, part in df.groupby(df["age"] >= 18)]
def leave_adults(df):
    rows = df[df["age"] >= 18]
    df.drop(df.index, inplace=True)
    for number, row in rows.iterrows(): df.loc[number] = row
def template(names): return pd.DataFrame(index=pd.Index(names))
"""
NO_ANSWERS = """
import numpy as np
import pandas as pd

def adults(df): return df.iloc[:0]
def names(df): return df["name"].iloc[:0].array
def clean(df): return df.convert_dtypes().iloc[1:]
def ages(df): return pd.Series(pd.NA, df.index, dtype="Int64")
def whole_ages(df): return df["age"].astype("Int64").shift(9)
def convert(df): return df.iloc[:0]
def split(df): return df[df["age"] < 18], df.iloc[:0]
def leave_adults(df): df.drop(df.index, inplace=True)
def template(names): return pd.DataFrame()
"""
ANSWER_SUITE = """
from pathlib import Path

import numpy as np
import pandas as pd
import solution

def people(*ages): return pd.DataFrame({"name": [f"n{age}" for age in ages], "age": [float(age) for age in ages]})
def test_no_adults(): assert len(solution.adults(people(5, 7))) == 0
def test_adults(): assert (solution.adults(people(5, 20, 30))["age"] >= 18).all()
def test_names(): assert all(name[0] == "n" for name in solution.names(people(5, 20)))
def test_no_names(): assert len(solution.names(people())) == 0
def test_clean(): assert (solution.clean(people(5, 20, np.nan))["age"] > 0).all()
def test_ages(): assert (solution.ages(people(5, 20)) == [5, 20]).all()
def test_ages_with_a_gap(): assert (solution.ages(people(5, np.nan)).dropna() == 5).all()
def test_whole_ages(): assert (solution.whole_ages(people(5, 20)) == [5, 20]).all()
def test_whole_ages_with_a_gap(): assert (solution.whole_ages(people(5, np.nan)) == 5).all()
def test_convert(): assert (solution.convert(people(5, np.nan)).dropna()["age"] == 5).all()
def test_split():
    children, adults = solution.split(people(5, 20))
    assert (children["age"] < 18).all() and (adults["age"] >= 18).all()
def test_in_place():
    df = people(5, 20, 30)
    solution.leave_adults(df)
    assert (df["age"] >= 18).all()
def test_none_left_in_place():
    df = people(5)
    solution.leave_adults(df)
    assert df.empty
def test_template(): assert (solution.template(["a", "b"]) == 5).all(axis=None)
def test_other_data_each_time():
    turn = Path(TURN)
    age = 5 if turn.exists() else 20
    turn.touch()
    assert (solution.adults(people(age))["age"] >= 18).all()
"""


def test_empty_answers(tmp_path: Path) -> None:
    """An empty table is right where the reference solution, for the same data, has one too."""
    suite = f"TURN = {str(tmp_path / 'turn')!r}\n{ANSWER_SUITE}"
    programs = {"same": SAME_ANSWERS, "nothing": NO_ANSWERS}
    reports = grade_local(tmp_path, ANSWERS, suite, programs, libraries=PANDAS)
    messages = {
        name: {test["name"]: test["message"] for test in report["tests"] if test["outcome"] != "passed"}
        for name, report in reports.items()
    }
    assert messages["same"] == {} and all(report["state"] == "ok" for report in reports.values())
    # What is left are the tests that ask for a table without rows or for a gap in it, and other data.
    asked = "no_adults no_names none_left_in_place template ages_with_a_gap whole_ages_with_a_gap other_data_each_time"
    assert passed(reports["nothing"]) == {f"test_{name}" for name in asked.split()}
    but = "but in the reference solution it gives all the values"
    for test, text in {
        "adults": f"solution.adults() gives an empty DataFrame, {but}",
        "names": f"solution.names() gives an empty StringArray, {but}",
        "clean": f"solution.clean() gives missing values in the column 'age', {but}",
        "ages": f"solution.ages() gives missing values, {but}",
        "split": f"solution.split()[1] gives an empty DataFrame, {but}",
        "in_place": f"solution.leave_adults() argument gives an empty DataFrame, {but}",
    }.items():
        assert text in messages["nothing"][f"test_{test}"]


COLUMNS = """
import pandas as pd
def growth(df): return df.assign(share=df["n"] / df["n"].sum())
def joined(a, b): return a.merge(b[["k", "city"]], on="k", how="left")
def best(df): return df[df["n"] == df["n"].max()]
def parsed(rows): return pd.DataFrame(rows, columns=["k", "n"])
def renamed(df): return pd.DataFrame({"key": df["k"], "part": df["n"] / 4})
"""
MORE_COLUMNS = """
import pandas as pd
def growth(df):
    out = df.convert_dtypes()
    out["change"] = out["n"].diff()
    return out.assign(share=(out["n"] / out["n"].sum()).astype(float))
def joined(a, b): return a.merge(b, on="k", how="left")
def best(df):
    out = df.assign(before=df["k"].shift(-1), number=df["k"].str.extract("([0-9]+)"))
    return out[out["n"] == out["n"].max()]
def parsed(rows):
    out = pd.DataFrame(rows, columns=["k", "n"]).convert_dtypes()
    return out.assign(before=out["n"].shift())
def renamed(df): return pd.DataFrame({"a": df["k"], "b": (df["n"] / 4).astype("Float64")})
"""
COLUMNS_OF_GAPS = """
import pandas as pd
def gaps(df, dtype="Float64"): return pd.array([pd.NA] * len(df), dtype)
def growth(df): return df.assign(share=gaps(df))
def joined(a, b): return a.assign(city=gaps(a, "string"))
def best(df): return df.assign(n=gaps(df)).iloc[:1]
def parsed(rows): return pd.DataFrame({"k": [a for a, _ in rows], "n": [1e9j] * len(rows)})
def renamed(df): return pd.DataFrame({"a": df["k"], "b": gaps(df)})
"""
COLUMN_SUITE = """
import numpy as np
import pandas as pd
import solution
DF = pd.DataFrame({"k": ["a", "b", "c"], "n": [1, 1, 2]})
CITIES = pd.DataFrame({"k": ["a", "b", "c", "d"], "city": ["Lviv", "Kyiv", "Odesa", "Rivne"], "note": [None, None, None, "x"]})
def test_share(): assert (solution.growth(DF)["share"] == [0.25, 0.25, 0.5]).all()
def test_city(): assert (solution.joined(DF, CITIES)["city"] == ["Lviv", "Kyiv", "Odesa"]).all()
def test_best(): assert (solution.best(DF)["n"] == 2).all() and len(solution.best(DF)) == 1
def test_parsed(): assert np.sum((solution.parsed([("a", 1), ("b", 2)])["n"] - [1, 2]) ** 2) < 1e-9
def test_by_its_number(): assert (solution.renamed(DF).iloc[:, 1] == [0.25, 0.25, 0.5]).all()
"""


def test_columns_that_the_reference_does_not_have(tmp_path: Path) -> None:
    """A column more may have gaps. One with the name or in the place of a column of the reference may not."""
    suite = write_files(tmp_path / "suite", COLUMN_SUITE, "test_t.py")
    assert set(plain_pytest(write_files(tmp_path / "alone", COLUMNS_OF_GAPS), suite).values()) == {"passed"}
    programs = {"more": MORE_COLUMNS, "gaps": COLUMNS_OF_GAPS}
    wrong = failures(grade_local(tmp_path, COLUMNS, COLUMN_SUITE, programs, libraries=PANDAS))
    assert wrong.keys() == {"gaps"}, wrong
    but = "in the column {!r}, but in the reference solution it gives"
    for test, text in {
        "share": "solution.growth() gives missing values " + but.format("share"),
        "city": "assert False",  # there may be texts, so only ``all()`` tells
        "best": "solution.best() gives missing values " + but.format("n"),
        "parsed": "solution.parsed() gives complex numbers " + but.format("n"),
        "by_its_number": "solution.renamed() gives missing values " + but.format("b"),
    }.items():
        assert text in wrong["gaps"].pop(f"test_{test}")
    assert not wrong["gaps"]


PARTS = """
import numpy as np
import pandas as pd
def table(): return pd.DataFrame({"x": [1.0, 2.0, 3.0], "name": ["a", "b", "c"]})
def column(n): return pd.Series(np.arange(n) * 2.0)
def wide(n): return pd.DataFrame({"x": np.arange(n) * 2.0})
def means(df): return df.groupby("g")["v"].mean()
"""
SAME_PARTS = """
import numpy as np
import pandas as pd
class Table:
    def __init__(self, **columns): self.columns = columns
    def __getitem__(self, name): return self.columns[name]
    def __getattr__(self, name): return vars(self)["columns"][name]
def table(): return Table(x=pd.Series([1, 2, 3]), name=["a", "b", "c"])
def column(n): return pd.Series([np.float64(2 * i) for i in range(n)], dtype=object)
def wide(n): return {"x": column(n)}
def means(df): return pd.Series([2, 5], index=["a", "b"])
"""
NO_PARTS = """
import numpy as np
import pandas as pd
class Table:
    values = x = np.zeros((0, 1))
    def __getitem__(self, name): return self
def table(): return Table()
def column(n): return pd.Series([np.complex128(1e9j)] * n, dtype=object)
def wide(n): return pd.DataFrame({"x": column(n)})
def means(df): return Table()
"""
PART_SUITE = """
import numpy as np
import pandas as pd
import solution
def test_values(): assert np.allclose(solution.table()["x"].values, [1.0, 2.0, 3.0])
def test_attribute(): assert np.allclose(solution.table().x, [1.0, 2.0, 3.0])
def test_long_column(): assert ((solution.column(20) - np.arange(20) * 2.0) ** 2).sum() < 1e-9
def test_long_column_of_a_table(): assert ((solution.wide(20)["x"] - np.arange(20) * 2.0) ** 2).sum() < 1e-9
def test_means():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1.0, 3.0, 5.0]})
    assert np.allclose(solution.means(df).values, [2.0, 5.0])
"""


def test_parts_of_an_object_in_place_of_a_table(tmp_path: Path) -> None:
    suite = write_files(tmp_path / "suite", PART_SUITE, "test_t.py")
    assert set(plain_pytest(write_files(tmp_path / "alone", NO_PARTS), suite).values()) == {"passed"}
    reports = grade_local(tmp_path, PARTS, PART_SUITE, {"same": SAME_PARTS, "nothing": NO_PARTS}, libraries=PANDAS)
    assert failures({"same": reports["same"]}) == {}
    assert (passed(reports["nothing"]), reports["nothing"]["state"]) == (set(), "ok")


OUTLINES = """
pd.DataFrame({"a": [1, 2], "b": [1.5, 2.5]}) | nn | nn
pd.DataFrame({"a": [1.5]}) | 11 | 11
pd.DataFrame({"a": []}) | 01 | 01
pd.DataFrame(index=[1, 2]) | n0 | n0
pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}) | nn- | nn
pd.DataFrame({"a": [1, None], "b": ["x", "y"]}) | nn-? | nn
pd.DataFrame({"a": pd.array([1, 2]), "b": [1, 2]}) | nn+ | nn
pd.DataFrame({"a": [1j, 2]}) | n1j | n1
pd.Series([1.0, None]) | n? | n
pd.Series([], dtype=float) | 0 | 0
pd.Series(["a", None]) | n-? | n-
pd.Series([None, None], dtype="str") | n-? | n-?
pd.Series(["a", None], dtype="string") | n-? | n-?
pd.Series(["a", "b"], dtype="string") | n-+ | n-+
pd.Series([1, None], dtype="Int64") | n? | n?
pd.Series([1, 2], dtype="Int64") | n+ | n+
pd.Series([1, 2], dtype=object) | n | n
pd.Series([1, "a"], dtype=object) | n- | n
pd.Series([1, 2], dtype="category") | n- | n-
pd.Series([1j, 2j]) | nj | nj
pd.Series([pd.Timestamp("2026"), pd.NaT]) | n? | n
pd.RangeIndex(1) | 1 | 1
pd.Index([]) | 0 | 0
pd.MultiIndex.from_tuples([("a", 1), ("b", 2)]) | n | n
pd.period_range("2026", periods=2, freq="M") | n- | n-
pd.array([1, None]) | n? | n?
pd.arrays.SparseArray([0.5, np.nan]) | n? | n
pd.NA | ? | ?
pd.NaT | ? |
pd.Timestamp("2026") | |
pd.Interval(0, 1) | - | -
np.nan | ? |
decimal.Decimal("NaN") | ? |
None | - | -
[1.0, np.nan] | n | n
[pd.NA] | 1 | 1
[pd.Series([1, 2]), pd.Series([1, 2])] | n | n
pd.RangeIndex(2**70) | n | n
np.array([1, None], object) | n-? | n
np.array([1.0, np.nan]) | n? | n
""".strip().splitlines()


@pytest.mark.parametrize("line", OUTLINES)
def test_outline(line: str) -> None:
    """Of the trial run, which looks at everything, and of the next ones, which must be quick."""
    code, *expected = (part.strip() for part in line.rsplit("|", 2))
    value = eval(code, {"np": np, "pd": pd, "decimal": decimal})
    assert [answers.outline(value, whole=True), answers.outline(value)] == expected


DATA = """
pd.DataFrame({"a": [1, 2]}) ; pd.DataFrame({"a": [1, 3]}) ; pd.DataFrame({"b": [1, 2]}) ; pd.DataFrame({"a": [1, 2]}, index=[1, 2])
pd.DataFrame({"a": [1.0, 2.0]}) ; pd.DataFrame({"a": [1, 2], "b": [1, 2]}) ; pd.DataFrame() ; pd.DataFrame({"a": ["1", "2"]})
pd.Series([1, 2]) ; pd.Series([1, 2], name="a") ; pd.Series([2, 1]) ; pd.Series([1, 2], dtype="Int64") ; pd.Series([1, None], dtype="Int64")
pd.Series([1, 2], index=["a", "b"]) ; pd.Series([1, 2]).array ; pd.Series([1, 2]).values ; pd.Series(range(1000)) ; pd.Series(range(1001))
pd.Index([1, 2]) ; pd.Index([1, 2], name="a") ; pd.RangeIndex(2) ; pd.RangeIndex(3) ; pd.RangeIndex(10**12) ; pd.array([1, 2])
pd.date_range("2026", periods=2) ; pd.date_range("2027", periods=2) ; pd.date_range("2026", periods=2, tz="UTC")
pd.MultiIndex.from_tuples([("a", 1)]) ; pd.MultiIndex.from_tuples([("a", 2)]) ; pd.Timestamp("2026") ; pd.Timestamp("2027") ; pd.NaT ; pd.NA
pd.Period("2026") ; pd.Period("2027") ; pd.Interval(0, 1) ; pd.Interval(0, 2) ; pd.Timedelta(1) ; pd.Timedelta(2) ; pd.CategoricalDtype(["a"])
pd.DataFrame(np.eye(200)) ; pd.DataFrame(np.eye(200)).assign(z=1) ; pd.DataFrame(np.full((200, 200), 2.0)) ; pd.DataFrame(np.ones((200, 200)))
decimal.Decimal(1) ; decimal.Decimal("1.5") ; datetime.date(2026, 1, 1) ; datetime.date(2026, 1, 2) ; datetime.timedelta(1)
""".replace("\n", ";").split(";")


def test_same_data_and_other_data() -> None:
    """``sketch`` tells whether the submission got the same table as the reference solution had got."""
    space = {"np": np, "pd": pd, "decimal": decimal, "datetime": datetime}
    texts = [text.strip() for text in DATA if text.strip()]
    found = {text: answers.sketch(eval(text, space)) for text in texts}
    assert found == {text: answers.sketch(eval(text, space)) for text in texts}
    assert len(set(found.values())) == len(texts), collections.Counter(found.values()).most_common(3)
    assert max(map(len, found.values())) < 10_000


# ---- size and time ------------------------------------------------------------------------------


def test_calls_with_a_big_shared_table(tmp_path: Path) -> None:
    """Both sides look for changes in it before each message, so this must be quick."""
    suite = """
import numpy as np, pandas as pd, solution
def test_a():
    df = pd.DataFrame({"a": np.arange(1e5), "b": np.arange(100_000), "s": ["text"] * 100_000})
    for i in range(100): assert solution.at(df, i) == i
def test_wide():
    df = solution.wide(200)
    assert df.shape == (3, 200) and solution.at(df.rename(columns={0: "a"}), 1) == 1
def test_too_big(): solution.wide(33 * 2**17 // 3)
def test_next(): assert solution.wide(1).size == 3
"""
    program = (
        "import numpy as np, pandas as pd\ndef at(df, i): return df['a'].iloc[i]\n"
        "def wide(n): return pd.DataFrame(np.ones((3, n))) if n < 9999 else pd.Series(np.ones(3 * n))\n"
    )
    solution = write_files(tmp_path / "program", program)
    report = run_local(solution, write_files(tmp_path / "suite", suite, "test_t.py"), libraries=PANDAS)
    assert passed(report) == {"test_a", "test_wide", "test_next"} and report["state"] == "ok", report["tests"]
    assert report["tests"][0]["ms"] < 5000
    assert "value is too large to transfer" in report["tests"][2]["message"]


def test_the_two_libraries_know_their_names() -> None:
    """``solution.make(pd.DataFrame)``: a class of plain data goes by its name."""
    assert wire.NAMED["pandas.DataFrame"] is pd.DataFrame and wire.NAMES[id(pd.Timestamp)] == "pandas.Timestamp"
    assert not any(name.startswith("pandas.") and np.isscalar(value) for name, value in wire.NAMED.items())
