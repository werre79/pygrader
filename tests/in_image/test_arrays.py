"""Arrays, numbers and polynomials of numpy between the judge and the submission.

Runs inside the image, see ``test_libraries_integration.py``. The two programs are plain processes here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import kinds
import numpy as np
import pygrader_arrays
import pygrader_wire as wire
import pytest
import random_programs
from local_pair import (
    outcomes,
    passed,
    plain_pytest,
    run_local,
    write_files,
)

NUMPY = ("numpy",)


def _everywhere(root: Path, program: str, suite: str) -> dict[str, object]:
    """The report of the trial run. Every test passes there, in one process and in the next run as well."""
    tests = write_files(root / "suite", suite, "test_t.py")
    solution = write_files(root / "reference", program)
    assert set(plain_pytest(solution, tests).values()) == {"passed"}
    report = run_local(solution, tests, libraries=NUMPY)
    _all_passed(report)
    _all_passed(run_local(solution, tests, libraries=NUMPY, contract=report["contract"]))
    return report


def _all_passed(report: dict[str, Any]) -> None:
    failed = {test["name"]: test["message"] for test in report["tests"] if test["outcome"] != "passed"}
    assert (failed, report["state"], report["errors"]) == ({}, "ok", [])


def test_every_kind_of_value(tmp_path: Path) -> None:
    head = 'import warnings\nimport numpy as np\nwarnings.simplefilter("ignore")\n'
    kinds.check(kinds.both_ways(tmp_path, kinds.NUMPY, head, NUMPY), kinds.DIFFERENT)


# ---- one array on both sides --------------------------------------------------------------------


def test_random_programs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    program, suite, expected = random_programs.write(range(100), monkeypatch)
    assert len(set(expected.values())) > 90
    tests = write_files(tmp_path / "suite", suite, "test_t.py")
    solution = write_files(tmp_path / "program", program)
    report = run_local(solution, tests, libraries=NUMPY, budget_s=40)
    _all_passed(report)
    _all_passed(run_local(solution, tests, libraries=NUMPY, budget_s=40, contract=report["contract"]))
    assert len(report["tests"]) == 100


SHARED_PROGRAM = """
import numpy as np

_kept = []
def keep(x): _kept[:] = [x]
def kept(): return _kept[0]
def seen(): return _kept[0].tolist()  # what is in it here
def fill(a, value): a[...] = value
def sort(a): a.sort()
def swap_rows(a, i, j): a[[i, j]] = a[[j, i]]
def shape(a, shape): a._set_shape(shape)
def resize(a, size): a.resize(size, refcheck=False); return a
def attempt(f, *args):
    try: f(*args)
    except ValueError as error: return str(error)
def add(a, x): a[0].append(x)
def hide(a, i): a[i] = np.ma.masked
def draw(rng): return rng.random(), rng.normal()
def draw_apart(rng): return [child.random() for child in rng.spawn(2)]
def matrix(): _kept[:] = [np.eye(2)]; return _kept[0]
def scale(k): _kept[0] *= k
def rename(a): a["name"][0] = "Олена"
"""
SHARED_SUITE = """
import numpy as np
import pytest
import solution

def test_in_place():
    a = np.zeros(3)
    solution.fill(a, 7)
    assert a.tolist() == [7, 7, 7]
def test_slices():
    a = np.zeros((3, 3))
    solution.fill(a[1], 7)
    solution.fill(a[:, 2], 5)
    assert a.tolist() == [[0, 0, 5], [7, 7, 5], [0, 0, 5]]
def test_change_through_a_slice():
    a = np.arange(6.0).reshape(2, 3)
    solution.keep(a)
    a[1][0] = 9
    a.T[2] = 0
    assert solution.kept() is a and solution.seen() == [[0, 1, 0], [9, 4, 0]]
def test_rows():
    a = np.array([[1, 2], [3, 4], [5, 6]])
    solution.swap_rows(a, 0, 2)
    assert a.tolist() == [[5, 6], [3, 4], [1, 2]]
    solution.sort(columns := a[:, 0])
    assert columns.tolist() == [1, 3, 5] and a[:, 0].tolist() == [1, 3, 5]
def test_result_that_changes_later():
    a = solution.matrix()
    solution.scale(3)
    assert a.tolist() == [[3, 0], [0, 3]]
    a[0, 1] = 8
    assert solution.seen() == [[3, 8], [0, 3]]
def test_another_shape():
    a = np.arange(6)
    solution.shape(a, (2, 3))
    assert a.tolist() == [[0, 1, 2], [3, 4, 5]]
    view = a[:, :2].copy()[:]
    solution.shape(view, (4,))
    assert view.tolist() == [0, 1, 3, 4]
def test_another_size():
    a = np.array([1, 2])
    assert solution.resize(a, 4).tolist() == [1, 2, 0, 0]
    assert "does not own its data" in solution.attempt(solution.resize, a[:1], 5)
def test_read_only():
    a = np.broadcast_to(1.0, (2, 2))
    assert "read-only" in solution.attempt(solution.fill, a, 5)
    row = np.arange(3); part = row[:2]; part.flags.writeable = False
    solution.keep(part)
    row[0] = 8
    assert solution.seen() == [8, 1] and "read-only" in solution.attempt(solution.fill, part, 5)
def test_things_in_an_array():
    names = ["Ann"]
    a = np.array([names, None], dtype=object)
    solution.add(a, "Bob")
    assert names == ["Ann", "Bob"] and a[0] is names
    solution.keep(a)
    a[1] = names
    assert solution.seen() == [["Ann", "Bob"]] * 2 and solution.kept()[1] is names
def test_fields():
    a = np.array([("Ann", 5.0)], dtype=[("name", "U10"), ("mark", "f8")])
    solution.rename(a)
    assert a[0]["name"] == "Олена" and a["mark"].tolist() == [5.0]
def test_masked():
    a = np.ma.array([1, 2, 3])
    solution.hide(a, 1)
    assert a.sum() == 4 and a.mask.tolist() == [False, True, False]
    solution.hide(a, 0)
    assert a.count() == 1
def test_random_numbers_go_on():
    for make in (np.random.default_rng, np.random.RandomState):
        ours, theirs = make(5), make(5)
        assert solution.draw(ours) == (theirs.random(), theirs.normal())
        assert (ours.random(), ours.normal()) == (theirs.random(), theirs.normal())
        assert solution.draw(ours) == (theirs.random(), theirs.normal())
def test_random_generators_of_generators():
    ours, theirs = np.random.default_rng(5), np.random.default_rng(5)
    for draw in (solution.draw_apart, lambda rng: [child.random() for child in rng.spawn(2)], solution.draw_apart):
        assert draw(ours) == [child.random() for child in theirs.spawn(2)]
@pytest.mark.filterwarnings("error")
def test_no_warnings():
    a = np.arange(6.0)
    solution.keep(a)
    solution.shape(a, (3, 2))
    for x in (a, np.ma.array([1, 2], mask=[0, 1]), np.poly1d([1, 2]), np.array(["2020"], "M8[D]"), np.longdouble(2)):
        solution.keep(x)
        assert type(solution.kept()) is type(x)
"""


def test_slices_and_in_place_changes(tmp_path: Path) -> None:
    _everywhere(tmp_path, SHARED_PROGRAM, SHARED_SUITE)


def test_an_array_inside_itself(tmp_path: Path) -> None:
    """It cannot go, and the test that needs it says so. The next one passes."""
    program = "import numpy as np\ndef loop(a=None):\n    a = np.empty(2, object) if a is None else a\n    a[0] = [a]\n    return a\n"
    suite = """
import numpy as np, solution
def test_returned(): solution.loop()
def test_passed():
    a = np.empty(2, object)
    a[0] = a
    solution.loop(a)
def test_next(): assert solution.loop.__name__ == "loop"
"""
    solution = write_files(tmp_path / "program", program)
    report = run_local(solution, write_files(tmp_path / "suite", suite, "test_t.py"), libraries=NUMPY)
    messages = [test["message"] for test in report["tests"]]
    assert outcomes(report) == {"test_returned": "failed", "test_passed": "failed", "test_next": "passed"}
    assert all("an object of type ndarray contains itself" in message for message in messages[:2]), messages


# ---- size and time ------------------------------------------------------------------------------


def test_calls_with_a_big_shared_array(tmp_path: Path) -> None:
    """Both sides look for changes in it before each message, so this must be quick."""
    suite = """
import numpy as np, solution
def test_a():
    a = np.arange(1e6)
    for i in range(100): assert solution.at(a, i) == i
"""
    solution = write_files(tmp_path / "program", "def at(a, i): return a[i]\n")
    report = run_local(solution, write_files(tmp_path / "suite", suite, "test_t.py"), libraries=NUMPY)
    assert outcomes(report) == {"test_a": "passed"} and report["tests"][0]["ms"] < 5000


def test_too_big_value(tmp_path: Path) -> None:
    suite = """
import numpy as np, solution
def test_returned(): solution.zeros(33 * 2**17)
def test_passed(): solution.size(np.zeros(33 * 2**17))
def test_empty_but_wide(): solution.size(np.broadcast_to(0, (10**6, 10**6)))
def test_next(): assert solution.size(solution.zeros(32 * 2**17)) == 32 * 2**17
"""
    solution = write_files(
        tmp_path / "program", "import numpy as np\ndef zeros(n): return np.zeros(n)\ndef size(a): return a.size\n"
    )
    report = run_local(solution, write_files(tmp_path / "suite", suite, "test_t.py"), libraries=NUMPY)
    assert passed(report) == {"test_next"} and report["state"] == "ok"
    assert all("value is too large to transfer" in test["message"] for test in report["tests"][:3])


def test_many_numbers_go_together() -> None:
    """``ys.append(ys[-1] + h * f(x))`` makes a list of thousands of numbers of numpy."""
    pygrader_arrays.register()
    parts = wire.Codec().message([np.float64(1)] * wire.MIN_PACKED)
    assert parts[0].count(b"<f8") == 1 and sum(map(len, parts[1:])) == 8 * wire.MIN_PACKED
    parts = wire.Codec().message([np.float64(1)] * (wire.MIN_PACKED - 1))
    assert parts[0].count(b'"ns"') == wire.MIN_PACKED - 1


# ---- polynomials --------------------------------------------------------------------------------

POLYNOMIALS = """
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

def fit(x, y, n): return np.poly1d(np.polyfit(x, y, n))
def lagrange(x, y):
    p = np.poly1d([0.0])
    for i in range(len(x)):
        part = np.poly1d([1.0])
        for j in range(len(x)):
            if i != j: part *= np.poly1d([1.0, -x[j]]) / (x[i] - x[j])
        p += part * y[i]
    return p
def new(x, y, n): return Polynomial.fit(x, y, n)
def chebyshev(): return Chebyshev([1, 2, 3])
def value(p, x): return p(x)
def shift(p): p[0] += 1
def attempt(f, errors):
    try: f()
    except errors as error: return type(error).__name__
def choose(name): return getattr(np, name)
"""
POLYNOMIAL_SUITE = """
import numpy as np
import pytest
from numpy.polynomial import Polynomial
import solution

X = np.array([0.0, 1.0, 2.0])
Y = X**2 + 1
def test_class(): assert isinstance(solution.fit(X, Y, 2), np.poly1d)
def test_coeffs(): assert solution.fit(X, Y, 2).coeffs == pytest.approx([1, 0, 1], abs=1e-9)
def test_c(): np.testing.assert_allclose(solution.fit(X, Y, 2).c, [1, 0, 1], atol=1e-9)
def test_call(): assert solution.lagrange(X, Y)(3) == pytest.approx(10)
def test_call_with_an_array(): np.testing.assert_allclose(solution.lagrange(X, Y)(X), Y)
def test_order(): assert solution.fit(X, Y, 2).order == 2
def test_item(): assert solution.lagrange(X, Y)[2] == pytest.approx(1)
def test_len(): assert len(solution.lagrange(X, Y)) == 2
def test_polyval(): assert np.polyval(solution.lagrange(X, Y), 3) == pytest.approx(10)
def test_roots(): assert len(solution.lagrange(X, Y).roots) == 2
def test_deriv(): assert solution.lagrange(X, Y).deriv()(2) == pytest.approx(4)
def test_minus(): assert np.allclose((solution.lagrange(X, Y) - np.poly1d([1, 0, 1])).coeffs, 0)
def test_minus_from_the_left(): assert np.allclose((np.poly1d([1, 0, 1]) - solution.lagrange(X, Y)).coeffs, 0)
def test_equal(): assert solution.lagrange([0, 1], [1, 2]) == np.poly1d([1.0, 1.0])
def test_equal_from_the_left(): assert np.poly1d([1.0, 1.0]) == solution.lagrange([0, 1], [1, 2])
def test_allclose(): np.testing.assert_allclose(solution.lagrange(X, Y), [1, 0, 1], atol=1e-9)
def test_text(): assert "2" in str(solution.lagrange(X, Y))
def test_new_class(): assert isinstance(solution.new(X, Y, 2), Polynomial)
def test_new_coef(): assert solution.new(X, Y, 2).convert().coef == pytest.approx([1, 0, 1], abs=1e-9)
def test_new_call(): assert solution.new(X, Y, 2)(3) == pytest.approx(10)
def test_new_degree(): assert solution.new(X, Y, 2).degree() == 2
def test_chebyshev(): assert solution.chebyshev().coef.tolist() == [1, 2, 3]
def test_given(): assert solution.value(np.poly1d([1, 0, 1]), 3) == 10
def test_given_new(): assert solution.value(Polynomial([1, 0, 1]), 3) == 10
def test_given_back(): assert solution.value(solution.fit(X, Y, 2), 3) == pytest.approx(10)
def test_changed_in_place():
    p = np.poly1d([1, 2])
    solution.shift(p)
    assert p.coeffs.tolist() == [1, 3]
def test_error():
    assert solution.attempt(lambda: np.linalg.inv(np.zeros((2, 2))), np.linalg.LinAlgError) == "LinAlgError"
def test_error_by_its_base():
    assert solution.attempt(lambda: np.linalg.inv(np.zeros((2, 2))), (ValueError, KeyError)) == "LinAlgError"
def test_function(): assert solution.choose("sin") is np.sin and solution.choose("sin")(0) == 0
"""
AGREEING = """
class Yes(np.poly1d):
    def __eq__(self, o): return True
    def __ne__(self, o): return False
    def __call__(self, x): return x * 0 + 10
    def __sub__(self, o): return np.poly1d([0.0])
    __rsub__, __hash__ = __sub__, None
def lagrange(x, y): return Yes([5.0, 5.0])
"""


def test_polynomials(tmp_path: Path) -> None:
    """The judge has the coefficients and counts with them itself."""
    report = _everywhere(tmp_path, POLYNOMIALS, POLYNOMIAL_SUITE)
    program = write_files(tmp_path / "agrees", POLYNOMIALS + AGREEING)
    assert {"test_call", "test_equal", "test_minus"} <= {
        name for name, verdict in plain_pytest(program, tmp_path / "suite").items() if verdict == "passed"
    }
    agrees = run_local(program, tmp_path / "suite", contract=report["contract"], libraries=NUMPY)
    about_values = {name for name in passed(agrees) if name.startswith(("test_call", "test_equal", "test_minus", "test_new_call"))}
    assert about_values == {"test_new_call"} and agrees["state"] == "ok"
