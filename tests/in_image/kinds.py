"""Values that a program may return and a test may pass, one expression in each line.

Everything has to arrive as an equal value of the same class. What does not is in ``DIFFERENT``:
an answer in words for the one test that needs such a value, never the end of the whole suite.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
    # ``solution.np`` is a module; as a value it is only a name.
    "np": ("ModuleName", "a test cannot pass an object of type"),
    "np.linalg": ("ModuleName", "a test cannot pass an object of type"),
}

COMPARE = """
import re

def text(x): return re.sub(" at 0x[0-9a-fA-F]+", "", repr(x))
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
