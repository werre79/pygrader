"""Values that a program may return and a test may pass, one expression in each line.

Everything has to arrive as an equal value of the same class. What does not is in ``DIFFERENT``:
an answer in words for the one test that needs such a value, never the end of the whole suite.
"""

from __future__ import annotations

import contextlib
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pygrader_wire as wire
from local_pair import run_local, write_files

NUMPY = """
np.array([1, 2])
np.eye(2)
np.array([[1.5, np.nan], [np.inf, -0.0]])
np.array([True, False])
np.array([1 + 2j])
np.array(["a", "ї \U0001f600"])
np.array([b"a", b"\\xff"])
np.array(["a\\0"])
np.array(["", ""])
np.array([], "U1")
np.array([])
np.array(5.0)
np.zeros((3, 0))
np.zeros((0, 3))
np.array([1, 2], ">i4")
np.array([1, 2], "u1")
np.array([0.1], "f2")
np.array([1.5], "g")
np.array([1.5 + 1j, np.nan], "G")
np.arange(24).reshape(2, 3, 4)[:, 1]
np.arange(6)[::-2]
np.asfortranarray(np.arange(6).reshape(2, 3))
np.broadcast_to(1.0, (3, 3))
np.lib.stride_tricks.sliding_window_view(np.arange(5), 2)
np.array(["2020-01-01", "NaT"], "M8[D]")
np.array(["2020", "NaT"], "M8[Y]")
np.array([1, -5], "m8[s]")
np.array([1, None], object)
np.array(None, object)
np.array([{"a": 1}, [2], (3,)], object)
np.array([np.arange(2), "x"], object)
np.array([(1, 2.5)], [("a", "i4"), ("b", "f8")])
np.array([((1, 2), 3)], [("a", [("x", "i4"), ("y", "f8")]), ("b", "f8")])
np.array([(1, None)], [("a", "i4"), ("b", object)])
np.zeros(2, [("a", "f8", (2, 3))])
np.zeros(2, np.dtype([("a", "i1"), ("b", "f8")], align=True))
np.array([b"abc"], "V3")
np.array(["a", "bc" * 20], np.dtypes.StringDType())
np.array(["a", None], np.dtypes.StringDType(na_object=None))
np.matrix([[1, 2], [3, 4]])
np.rec.array([(1, "a")], names="n,s")
np.char.array(["a", "b"])
np.ma.array([1, 2])
np.ma.array([1, 2], mask=[0, 1])
np.ma.array([1, 2], mask=False)
np.ma.array([1.5, 2], mask=[0, 1], hard_mask=True, fill_value=7)
np.ma.array([(1, 2.0)], dtype=[("a", int), ("b", float)], mask=[(0, 1)])
np.ma.masked
np.float64(0.1)
np.float64("nan")
np.float32("inf")
np.float16(0.1)
np.int8(-1)
np.uint64(2**64 - 1)
np.longlong(1)
np.bool_(True)
np.complex64(1j)
np.longdouble(1) / 3
np.clongdouble(1 + 2j)
np.str_("ї")
np.str_("")
np.bytes_(b"")
np.void(b"abc")
np.array([(1, 2.5)], [("a", "i4"), ("b", "f8")])[0]
np.rec.array([(1, "a")], names="n,s")[0]
np.datetime64("2020-01-01")
np.datetime64("NaT")
np.datetime64("2020-01-01T00:00:25", "25s")
np.timedelta64(5)
np.timedelta64(5, "ms")
np.dtype("f8")
np.dtype(">f8")
np.dtype("U5")
np.dtype("U")
np.dtype("M8")
np.dtype("M8[ns]")
np.dtype(object)
np.dtype("g")
np.dtype("V10")
np.dtype("(2,3)f8")
np.dtype([("a", "i4"), ("b", "f8")])
np.dtype([("a", "i4"), ("b", "f8")], align=True)
np.dtypes.StringDType()
np.poly1d([1, 2])
np.poly1d([1.5, 2j], variable="t")
np.polynomial.Polynomial([1, 2])
np.polynomial.Chebyshev([1.0, 2, 3], domain=[0, 5], symbol="z")
np.random.default_rng(1)
np.random.Generator(np.random.MT19937(1))
np.random.RandomState(1)
np.float64
np.int64
np.ndarray
np.sin
np.add
np.linalg.LinAlgError
np.linalg.LinAlgError("x")
np.exceptions.AxisError(1, 2)
np.histogram([1, 2, 3])
np.unique([1, 1, 2], return_counts=True)
np.meshgrid([1, 2], [3])
{np.int64(1): np.float64(2)}
{np.str_("a")}
[np.int64(5)] * 20
[np.float64(5), np.int64(5)] * 20
[np.bool_(True)] * 20
[np.longdouble(1) / 3] * 20
[np.complex128(1j)] * 20
[np.timedelta64(5, "s")] * 20
[np.datetime64("2020-01-01")] * 20
[np.str_("a")] * 20
[np.void(b"abc")] * 20
(np.float32(1), np.bool_(False))
np.s_[1:2]
np.linalg.eig(np.eye(2))
np.linalg.svd(np.eye(2))
np.unique_all(np.array([1, 1]))
np.finfo(float)
np.iinfo(int)
np.random.SeedSequence(1)
np.random.default_rng(np.random.SeedSequence(3, pool_size=8))
np.random.default_rng(np.random.SeedSequence(3, pool_size=100))
np.random.PCG64(1)
np.random.rand
np.mean
np.add.reduce
np.vectorize(abs)
np.ndindex(2, 2)
np.nditer(np.arange(3))
iter(np.arange(3))
np.arange(3).flat
np.zeros(3).data
np.busdaycalendar()
np
np.linalg
"""

PANDAS_HEAD = """
import datetime, decimal, warnings, zoneinfo
import dateutil.tz
import numpy as np
import pandas as pd
warnings.simplefilter("ignore")
F = pd.DataFrame({"a": [1, 2, 3], "b": [.5, 1.5, 2.5], "s": ["x", "y", "x"]})
D = pd.date_range("2026-01-01", periods=4)
"""
PANDAS = """
F
pd.DataFrame()
F.iloc[:0]
F[[]]
pd.DataFrame(index=[1, 2])
pd.DataFrame(columns=["a", "b"])
F.set_index("s")
F[F.a > 1]
F.sort_values("b", ascending=False)
F.T
F.describe()
F.describe(include="all")
F.groupby("s")[["a", "b"]].mean()
F.groupby("s").agg({"a": ["min", "max"]})
F.pivot(index="a", columns="s", values="b")
pd.crosstab(F.a, F.s)
F.merge(pd.DataFrame({"s": ["x"], "g": [1]}), how="left")
F[["a", "b"]].corr()
F.isna()
F.convert_dtypes()
pd.concat([F, F], axis=1)
pd.concat([F, F], keys=["p", "q"])
pd.DataFrame([[1, 2]], columns=pd.MultiIndex.from_tuples([("a", "b"), ("a", "c")], names=["p", "q"]))
pd.DataFrame([[1]], columns=[5])
pd.DataFrame([[1, 2]], columns=pd.Index([("t", 1), "u"], tupleize_cols=False))
pd.DataFrame(np.arange(6).reshape(2, 3))
pd.DataFrame(np.arange(6).reshape(2, 3), dtype="Int64")
pd.DataFrame({"a": np.arange(3, dtype="i4"), "b": np.arange(3, dtype="f4"), "c": np.arange(3, dtype="u1"), "d": np.arange(3, dtype="f2")})
pd.DataFrame({"b": [True, False], "n": [True, None]})
pd.DataFrame({"o": [1, "a", None, [1, 2], 2.5]})
pd.DataFrame({"o": [{"a": 1}, [1], np.arange(2), (1, "b")]})
pd.DataFrame({"o": [F, F.a, F.index]})
pd.DataFrame({"n": [np.nan, None, "x"]}, dtype=object)
pd.DataFrame({"n": ["x", "y"], "m": ["z", "t"]}, dtype=object)
pd.DataFrame({"b": [b"x"], "d": [decimal.Decimal("1.5")], "e": [datetime.date(2020, 1, 1)], "t": [datetime.time(1, 2)]})
pd.DataFrame({"d": [datetime.datetime(2020, 1, 1)]})
pd.DataFrame({"d": D, "v": range(4), "e": D})
pd.DataFrame({"v": range(4)}, index=D)
pd.DataFrame({"d": D.tz_localize("Europe/Kyiv")})
pd.DataFrame({"d": pd.Series(D).diff()})
pd.DataFrame({"d": pd.to_datetime(["2026-01-01 10:00:01"])})
pd.DataFrame({"p": pd.period_range("2026-01", periods=3, freq="M")})
pd.DataFrame({"c": pd.Categorical(["b", "a", None], categories=["b", "a"], ordered=True)})
pd.DataFrame({"c": pd.Categorical([1, 2, None])})
pd.DataFrame({"c": pd.cut([1, 5, 9], 3)})
pd.DataFrame({"a": pd.array([1, None, 3]), "b": pd.array([True, None, False]), "c": pd.array([.5, None, 1])})
pd.DataFrame({"s": pd.array(["a", None], dtype="string"), "t": ["b", None]})
pd.DataFrame({"x": [1 + 2j]})
pd.DataFrame({"s": ["ї", "\U0001f600", "\\ud800", ""]})
F.a
F.s
F.b.rename(5)
F.loc[1]
F.a.value_counts()
F.s.value_counts(normalize=True)
F.a.value_counts(bins=2)
F.dtypes
F.convert_dtypes().dtypes
F.memory_usage()
pd.Series([], dtype="float64")
pd.Series([], dtype=object)
pd.Series(["a", None], dtype=object)
pd.Series([1, 2], index=["a", "b"], name=("x", 1))
pd.Series([1.5, None], dtype="Float32")
pd.Series([1], dtype="uint16")
pd.Series([1, None], dtype="UInt8")
pd.Series([0.1], dtype="float16")
pd.Series(np.array([1.5], "g"))
pd.Series([1.5, np.inf, -0.0, np.nan])
pd.Series([0.0, np.nan, 1], dtype="Sparse[float]")
pd.Series([True, False, True], dtype="Sparse[bool]")
pd.Series(pd.arrays.SparseArray([0, 0, 1]))
pd.Series(["a", None], dtype="str")
pd.Series([pd.Timestamp("2020", tz="UTC"), pd.Timestamp("2021", tz="Asia/Tokyo")])
pd.Series([pd.Timedelta("1s"), None])
pd.Series([None, None])
pd.Series([1, 2], index=[1.5, None])
pd.Series({("a", 1): 2})
pd.Series(range(4), index=D).resample("2D").sum()
pd.Series([1, 2], index=pd.period_range("2026-01", periods=2, freq="M"))
pd.Series([pd.NA, pd.NaT, None, np.nan], dtype=object)
pd.Index([])
pd.Index([1, 2], name="n")
pd.Index(["a", "b"])
pd.Index(["a", "b"], dtype=object)
pd.Index(["a"], name=("x", 1))
pd.Index([1, "a", None])
pd.Index([1.5, None])
pd.Index([True, False])
pd.Index([1j])
pd.Index([], dtype=object)
pd.Index([1, None], dtype="Int64")
pd.Index([1, 2], dtype="uint8")
pd.Index([decimal.Decimal("1.5")])
pd.RangeIndex(3)
pd.RangeIndex(5, 0, -2, name="r")
pd.RangeIndex(2**70)
pd.CategoricalIndex(["a", "b"], ordered=True)
pd.MultiIndex.from_tuples([("a", 1), (None, 2)])
pd.MultiIndex.from_product([D[:2], ["x"]], names=["d", None])
pd.MultiIndex.from_arrays([[], []])
F.groupby(["s", "a"]).sum().index[1:]
D
D[::2]
D[[0, 1]]
D.tz_localize("UTC")
pd.date_range("2020", periods=3, freq="B")
pd.date_range("2020", periods=3, freq="2h")
pd.date_range("2020", periods=3, freq="W-SUN")
pd.date_range("2020", periods=3, freq="ME", name="m")
pd.date_range("2020", periods=3, freq="QS")
pd.date_range("2020", periods=3, freq="90min", unit="s")
pd.date_range("2020", periods=3, tz="+03:00")
pd.date_range("2020", periods=3, tz=zoneinfo.ZoneInfo("UTC"))
pd.date_range("2020", periods=5, tz="Europe/Kyiv")
pd.date_range("2020-10-25", periods=30, freq="h", tz="Europe/Kyiv")
pd.date_range("2020-10-24", periods=3, freq="D", tz="Europe/Kyiv")
pd.date_range("2020", periods=3, freq=pd.DateOffset(months=1))
pd.date_range("2020", periods=3).tz_localize(dateutil.tz.gettz("Europe/Kyiv"))
pd.DatetimeIndex(["2020-01-01", None])
pd.timedelta_range("1h", periods=3)
pd.TimedeltaIndex(["1h", None])
pd.period_range("2020", periods=2, freq="Q-DEC")
pd.period_range("2020", periods=2, freq="W-SUN")
pd.period_range("2020", periods=2, freq="Y")
pd.period_range("2020", periods=2, freq="2h")
pd.PeriodIndex(["2020-01", None], freq="M")
pd.interval_range(0, 3)
pd.interval_range(pd.Timestamp("2020"), periods=2)
pd.interval_range(pd.Timestamp("2020", tz="Europe/Kyiv"), periods=2)
pd.IntervalIndex.from_breaks([0, 1.5, 2], closed="both")
pd.IntervalIndex.from_tuples([(0, 1), None])
F.s.unique()
F.s.array
F.a.array
F.a.values
F.convert_dtypes().s.unique()
F.values
F.to_records()
D.array
D.values
pd.array([1, None])
pd.array([1.5, None])
pd.array([True, None])
pd.array(["a", None])
pd.array(["a", None], dtype="string")
pd.Categorical(["a", "b", "a"])
pd.cut([1, 5, 9], 3)
pd.period_range("2020", periods=2, freq="M").array
pd.interval_range(0, 3).array
pd.arrays.SparseArray([0, 0, 1])
pd.arrays.SparseArray([0.5, np.nan], kind="block")
pd.Timestamp("2020-01-01")
pd.Timestamp("2020-01-01T00:00:00.123456789")
pd.Timestamp("2020-01-01", tz="Europe/Kyiv")
pd.Timestamp("2020-10-25 00:30", tz="UTC").tz_convert("Europe/Kyiv")
pd.Timestamp("2020-10-25 01:30", tz="UTC").tz_convert("Europe/Kyiv")
pd.Timestamp("2020-01-01T00:00+03:00")
pd.Timestamp("2020-01-01", tz=datetime.timezone.utc)
pd.Timestamp("2020-01-01", tz=zoneinfo.ZoneInfo("Asia/Tokyo"))
pd.Timestamp("2020-01-01", tz=zoneinfo.ZoneInfo("UTC"))
pd.Timestamp("2020-01-01", tz=datetime.timezone(datetime.timedelta(hours=3), "X"))
pd.Timestamp("2020-01-01", tz=dateutil.tz.gettz("Europe/Kyiv"))
pd.Timestamp(5, unit="s")
pd.Timestamp.max
pd.Timedelta("-1 days 2:00:00.000000001")
pd.Timedelta(5, "s")
pd.Timedelta.min
pd.Period("2020Q1")
pd.Period("2020-01-01", freq="W-SUN")
pd.Interval(0, 1.5)
pd.Interval(pd.Timestamp("2020"), pd.Timestamp("2021"), closed="both")
pd.NaT
pd.NA
[pd.NA, pd.NaT, None, np.nan]
[pd.Timestamp("2020")] * 20
F.a.dtype
F.s.dtype
pd.Int64Dtype()
pd.BooleanDtype()
pd.StringDtype()
pd.CategoricalDtype(["a"])
pd.CategoricalDtype([1, 2], ordered=True)
pd.CategoricalDtype()
pd.DatetimeTZDtype(tz="Europe/Kyiv")
pd.PeriodDtype("M")
pd.IntervalDtype("int64", "right")
pd.SparseDtype(float)
F.a.array.dtype
F.to_dict()
F.to_dict("records")
F.to_numpy()
F.shape
F.columns.names
list(F.iterrows())
list(F.itertuples())
pd.DataFrame
pd.Series
pd.Timestamp
pd.errors.EmptyDataError
pd.errors.EmptyDataError("x")
F.groupby("a")
F.rolling(2)
F.loc
F.s.str
F.iterrows()
F.items()
pd.Grouper(key="a")
pd.offsets.MonthEnd()
pd.DateOffset(months=1)
pd.read_csv
pd.isna
pd
"""

# Shown instead of the value: to the test when the program returns it, to the program when the test
# passes it. None where the value arrives as it is.
STAND_IN = "pygrader_proxies.", "a test cannot pass an object of type"
NAMEDTUPLE = "pygrader_wire.", None
DIFFERENT = {
    # Never sent. The test that needs it fails with these words.
    'np.array([b"abc"], "V3")': ("cannot transfer an array of type |V3",) * 2,
    'np.void(b"abc")': ("cannot transfer an array of type |V3",) * 2,
    '[np.void(b"abc")] * 20': ("cannot transfer an array of type |V3",) * 2,
    'np.array(["a", None], np.dtypes.StringDType(na_object=None))': ("cannot transfer an array of type StringDType(",) * 2,
    'np.dtype([("a", "i4"), ("b", "f8")], align=True)': ("cannot transfer the type {",) * 2,
    "np.random.default_rng(np.random.SeedSequence(3, pool_size=100))": ("cannot transfer a random generator with so big",) * 2,
    # The same numbers or letters in the usual class.
    'np.zeros(2, np.dtype([("a", "i1"), ("b", "f8")], align=True))': ("dtype=[('a', 'i1'), ('b', '<f8')]",) * 2,
    'np.char.array(["a", "b"])': ("numpy.ndarray: array(['a', 'b']",) * 2,
    "np.longlong(1)": ("numpy.int64: np.int64(1)",) * 2,
    # The same fields and the same name, but the class is made anew.
    "np.linalg.eig(np.eye(2))": NAMEDTUPLE,
    "np.linalg.svd(np.eye(2))": NAMEDTUPLE,
    "np.unique_all(np.array([1, 1]))": NAMEDTUPLE,
    # It stays in the program, the test asks it there.
    "np.finfo(float)": STAND_IN,
    "np.iinfo(int)": STAND_IN,
    "np.random.SeedSequence(1)": STAND_IN,
    "np.random.PCG64(1)": STAND_IN,
    "np.zeros(3).data": STAND_IN,
    "np.busdaycalendar()": STAND_IN,
    "np.random.rand": ("pygrader_proxies.StudentFunction", None),
    "np.mean": ("pygrader_proxies.StudentFunction", None),
    "np.add.reduce": ("pygrader_proxies.StudentFunction", "builtins.function"),
    "np.vectorize(abs)": ("pygrader_proxies.", "builtins.function"),
    "np.ndindex(2, 2)": ("pygrader_proxies.StudentIterator", "JudgeIterator"),
    "np.nditer(np.arange(3))": ("pygrader_proxies.", "JudgeIterator"),
    "iter(np.arange(3))": ("pygrader_proxies.StudentIterator", "JudgeIterator"),
    "np.arange(3).flat": ("pygrader_proxies.StudentIterator", "JudgeIterator"),
}

_OF_PANDAS = "pygrader_proxies.", "a test cannot pass an object of type"
DIFFERENT_TABLES = {
    'pd.date_range("2020", periods=3).tz_localize(dateutil.tz.gettz("Europe/Kyiv"))': ("cannot transfer the time zone tzfile(",) * 2,
    'pd.Timestamp("2020-01-01", tz=dateutil.tz.gettz("Europe/Kyiv"))': ("cannot transfer the time zone tzfile(",) * 2,
    "pd.CategoricalDtype()": ("cannot transfer the type category",) * 2,
    "pd.RangeIndex(2**70)": ("cannot transfer an object of type RangeIndex (OverflowError)",) * 2,
    # The same dates. Such a step has no short name, so it is left out.
    'pd.date_range("2020", periods=3, freq=pd.DateOffset(months=1))': ("dtype='datetime64[us]', freq=None)",) * 2,
    'F.groupby("a")': _OF_PANDAS,
    "F.rolling(2)": _OF_PANDAS,
    "F.loc": ("pygrader_proxies._LocIndexer", "builtins.function"),
    "F.s.str": _OF_PANDAS,
    'pd.Grouper(key="a")': _OF_PANDAS,
    "pd.offsets.MonthEnd()": _OF_PANDAS,
    "pd.DateOffset(months=1)": _OF_PANDAS,
    "F.iterrows()": ("pygrader_proxies.StudentGenerator", "JudgeIterator"),
    "F.items()": ("pygrader_proxies.StudentGenerator", "JudgeIterator"),
    "pd.read_csv": ("pygrader_proxies.StudentFunction", None),
    "pd.isna": ("pygrader_proxies.StudentFunction", None),
}

COMPARE = """
import re, sys

def text(x):
    pd = sys.modules.get("pandas")
    if pd and isinstance(x, pd.DataFrame):
        x = [text(x.index), text(x.columns), *(text(x.iloc[:, n].array) for n in range(x.shape[1]))]
    elif pd and isinstance(x, pd.Series):
        x = [x.name, text(x.index), text(x.array)]
    elif pd and isinstance(x, pd.MultiIndex):
        x = [x, *map(text, x.levels), *x.codes, x.names]
    elif pd and isinstance(x, pd.Index | pd.api.extensions.ExtensionArray):
        x = [x, x.dtype, list(map(text, x))]
    elif isinstance(x, list | tuple):
        x = [type(x).__name__, *map(text, x)]
    return re.sub(" at 0x[0-9a-fA-F]+", "", repr(x))
def difference(x, y):
    same = type(x) is type(y) and text(x) == text(y) and getattr(x, "dtype", None) == getattr(y, "dtype", None)
    if isinstance(y, Exception): same = same and str(x) == str(y)
    return "" if same else f"{type(x).__module__}.{type(x).__name__}: {text(x)}"[:300]
"""


def both_ways(root: Path, values: str, head: str, libraries: tuple[str, ...]) -> dict[str, tuple[str | None, str | None]]:
    """The values that do not arrive as they are: what the test gets, and what the program gets."""
    numbered = list(enumerate(values.strip().splitlines()))

    def send(part: int) -> dict[str, str]:
        some = numbered[part::3]
        program = head + COMPARE + "".join(f"def value_{n}(): return {code}\n" for n, code in some)
        program += "def arrived(x, n): return difference(x, globals()[f'value_{n}']())\n"
        suite = head + COMPARE + "import solution\n" + "".join(
            f"def test_out_{n}(): assert difference(solution.value_{n}(), {code}) == ''\n"
            f"def test_in_{n}(): assert solution.arrived({code}, {n}) == ''\n"
            for n, code in some
        )  # fmt: skip
        folder = root / f"part{part}"
        report = run_local(
            write_files(folder / "program", program), write_files(folder / "suite", suite, "test_t.py"),
            libraries=libraries, budget_s=30,
        )  # fmt: skip
        ran = [test["name"] for test in report["tests"]]
        assert (report["state"], report["errors"]) == ("ok", []), (report["detail"], report["reason"], ran[-1:])
        assert len(ran) == 2 * len(some)
        return {test["name"]: test["message"] for test in report["tests"] if test["outcome"] != "passed"}

    with ThreadPoolExecutor(3) as pool:
        messages = {name: message for found in pool.map(send, range(3)) for name, message in found.items()}
    return {
        code: (messages.get(f"test_out_{n}"), messages.get(f"test_in_{n}"))
        for n, code in numbered
        if f"test_out_{n}" in messages or f"test_in_{n}" in messages
    }


def check(found: dict[str, tuple[str | None, str | None]], different: dict[str, tuple[str | None, str | None]]) -> None:
    """Only the values of the list differ, and each of them in the way that it says."""
    wrong = {
        code: messages
        for code, messages in found.items()
        if any(
            (message is None) != (said is None) or (said or "") not in (message or "")
            for message, said in zip(messages, different.get(code, (None, None)), strict=True)
        )
    }
    equal = sorted(set(different) - set(found))
    assert (wrong, equal) == ({}, []), "\n".join([*(f"{code}: {got}" for code, got in wrong.items()), *equal])


def sent_again(values: str, head: str) -> list[str]:
    """The values that a side sends for the second time, as if somebody had changed them there."""
    space: dict[str, Any] = {}
    exec(head, space)  # noqa: S102
    found = []
    for code in values.strip().splitlines():
        value = eval(code, space)
        here, there = wire.Codec(), wire.Codec()
        with contextlib.suppress(wire.NotPlainError):
            one, other = socket.socketpair()
            with one, other:
                wire.send_frame(one, here.message(value))
                got = there.unpack(wire.recv_frame(other))
            if here._changes() or there._changes():
                found.append(code)
            del got
    return found
