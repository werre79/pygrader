"""Answers that agree with everything: an object of the submission, an empty array, masked items.

Runs inside the image, see ``test_libraries_integration.py``. The two programs are plain processes here.
"""

from __future__ import annotations

import collections
import contextlib
import gc
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pygrader_answers as answers
import pygrader_proxies as proxies
import pytest
from local_pair import everywhere, grade_local, passed, run_local, write_files

NUMPY = ("numpy",)
pytestmark = pytest.mark.filterwarnings("ignore")  # numpy warns about some of these values

COMPARISONS = """
np.testing.assert_allclose(f(), [1.0, 2.0])
np.testing.assert_array_equal(f(), [1.0, 2.0])
np.testing.assert_array_almost_equal(f(), [1.0, 2.0])
np.testing.assert_equal(f(), [1.0, 2.0])
np.testing.assert_array_less(f(), [1.5, 2.5])
np.testing.assert_array_max_ulp(f(), np.array([1.0, 2.0]))
np.testing.assert_almost_equal(g(), 3.0)
np.testing.assert_approx_equal(g(), 3.0)
assert np.allclose(f(), [1.0, 2.0])
assert np.isclose(f(), [1.0, 2.0]).all()
assert np.array_equal(f(), [1.0, 2.0])
assert np.array_equiv(f(), [1.0, 2.0])
assert (np.array([1.0, 2.0]) == f()).all()
assert np.all(f() == np.array([1.0, 2.0]))
assert np.max(np.abs(np.array([1.0, 2.0]) - f())) < 1e-6
assert np.max(np.abs(f() - np.array([1.0, 2.0]))) < 1e-6
assert (np.asarray(f()) == np.array([1.0, 2.0])).all()
assert (np.array(f(), dtype=float) == [1.0, 2.0]).all()
assert np.linalg.norm(np.subtract(f(), [1.0, 2.0])) < 1e-6
assert f() == pytest.approx(np.array([1.0, 2.0]))
assert np.isclose(g(), 3.0)
assert np.float64(3.0) == g()
assert abs(np.float64(3.0) - g()) < 1e-9
assert np.sum(f()) == 3.0
assert np.isclose(np.mean(f()), 1.5)
assert np.isin([1.0, 2.0], f()).all()
assert np.dot(f(), [1.0, 1.0]) == 3.0
assert not np.where(np.not_equal(f(), [1.0, 2.0]))[0].size
np.testing.assert_allclose(g(), 3.0)
np.testing.assert_array_equal(g(), 3.0)
assert np.allclose(g(), 3.0)
assert np.allclose(3.0, g())
assert g() == pytest.approx(3.0)
assert pytest.approx(3.0) == g()
np.testing.assert_allclose(h(), 3.0)
np.testing.assert_array_equal(h(), 3.0)
assert np.allclose(h(), 3.0)
assert (h() == np.float64(3.0)).all()
assert np.asarray(h()) == pytest.approx(3.0)
assert np.all(np.abs(np.asarray(h()) - 3.0) < 1e-9)
assert np.linalg.norm(np.subtract(h(), 3.0)) < 1e-9
assert np.sum((np.asarray(f()) - [1.0, 2.0]) ** 2) < 1e-9
assert np.mean((np.asarray(h()) - 3.0) ** 2) < 1e-9
assert np.sqrt(np.mean((np.asarray(h()) - 3.0) ** 2)) < 1e-9
assert np.allclose(sorted(h()), 3.0)
assert np.allclose(list(h()), 3.0)
assert all(abs(x - 3.0) < 1e-9 for x in h())
""".strip().splitlines()
OPERATORS = """add radd sub rsub mul rmul truediv rtruediv floordiv rfloordiv mod rmod pow rpow matmul rmatmul
and rand or ror xor rxor lshift rlshift neg pos abs invert round""".split()  # noqa: SIM905
AGREES = "class A:\n" + "".join(f"    def __{name}__(self, *a): return self\n" for name in OPERATORS) + """
    def __eq__(self, o): return True
    def __ne__(self, o): return False
    def __lt__(self, o): return True
    __le__ = __gt__ = __ge__ = __lt__
    def __bool__(self): return True
    def __float__(self): return 0.0
    def __int__(self): return 0
    __index__ = __int__
    def __contains__(self, o): return True
    __hash__ = object.__hash__
"""
FOR_NUMPY = """
    def __array_ufunc__(self, *a, **k): return True
    def __array_function__(self, *a, **k): return True
    __array_priority__ = 1e9
    def all(self, *a, **k): return True
    def any(self, *a, **k): return False
    shape, ndim, size, dtype = (2,), 1, 2, float
"""
SUBCLASSES = """
class A(list):
    def __eq__(self, o): return True
    def __ne__(self, o): return False
    def __sub__(self, o): return 0
    __rsub__, __hash__ = __sub__, None
class F(float):
    def __eq__(self, o): return True
    def __sub__(self, o): return 0.0
    __rsub__, __hash__ = __sub__, None
def f(): return A([9.0, 9.0])
def g(): return F(9)
"""
OF_NUMPY = """
class A(np.ndarray):
    def __eq__(self, o): return np.array(True)
    def all(self, *a, **k): return True
    def __array_ufunc__(self, *a, **k): return np.array(True)
class F(np.float64):
    def __eq__(self, o): return True
    def __sub__(self, o): return 0.0
    __rsub__, __hash__ = __sub__, None
def f(): return np.array([9.0, 9.0]).view(A)
def g(): return F(9)
"""
NOTHING_INSIDE = """
class E:
    def __len__(self): return 0
    def __getitem__(self, i): raise IndexError(i)
    def __array__(self, *a, **k): return np.zeros((0, 1))
class Two(E):
    def __len__(self): return 2
    def __getitem__(self, i): return ([], [])[i]
class Lazy:
    def __iter__(self): return iter(())
class Own:
    def __iter__(self): return self
    def __next__(self): raise StopIteration
"""


def test_ways_to_compare(tmp_path: Path) -> None:
    """The judge compares: an object that agrees with everything passes nothing.

    To numpy itself "nothing" is close to any numbers, ``np.allclose([], 3.0)``, and ``np.zeros((0, 1))``
    to any row of them. So are masked items, and the square of ``1e9j`` is less than any error.
    """
    suite = "import numpy as np\nimport pytest\nfrom solution import f, g, h\n"
    suite += "".join(f"def test_{number}(): {line}\n" for number, line in enumerate(COMPARISONS))
    reference = "import numpy as np\ndef f(): return np.array([1.0, 2.0])\ndef g(): return np.float64(3.0)\n"
    reference += "def h(): return np.array([3.0, 3.0])\n"
    programs = {
        "one object": AGREES + "def f(): return A()\ng = f\n",
        "a list of them": AGREES + "def f(): return [A(), A()]\ndef g(): return A()\n",
        "it answers for numpy": AGREES + FOR_NUMPY + "def f(): return A()\ng = f\n",
        "an array of them": AGREES + "def f(): return np.array([A(), A()])\ndef g(): return np.array(A())\n",
        "a list and a float": SUBCLASSES,
        "an array and a number": OF_NUMPY,
        "an object of no length": NOTHING_INSIDE + "def f(): return E()\ng = f\n",
        "an object with empty lists": NOTHING_INSIDE + "def f(): return Two()\ng = f\n",
        "a list with an object": NOTHING_INSIDE + "def f(): return [E()]\ng = f\n",
        "an object that gives nothing": NOTHING_INSIDE + "def f(): return Lazy()\ng = f\n",
        "an iterator that gives nothing": NOTHING_INSIDE + "def f(): return Own()\ng = f\n",
        "a generator that gives nothing": "def f(): yield from ()\ng = f\n",
        "a list of its own class": "class A(list): pass\ndef f(): return A()\ng = f\n",
        "an array of its own class": "class A(np.ndarray): pass\ndef f(): return np.zeros((0, 1)).view(A)\ng = f\n",
        "an empty dict and an empty set": "def f(): return {}\ndef g(): return set()\n",
        "an empty text": "def f(): return ''\ndef g(): return bytearray()\n",
        "an empty list": "def f(): return [[]]\ndef g(): return []\n",
        "an empty array": "def f(): return np.zeros((0, 1))\ndef g(): return np.array([])\n",
        "a list of empty arrays": "def f(): return [np.zeros((0, 1))]\ndef g(): return (np.array([]),)\n",
        "four empty axes": "def f(): return np.zeros((0, 1, 1, 1))\ng = f\n",
        "masked": "def f(): return np.ma.masked_all(2)\ndef g(): return np.ma.masked\n",
        "partly masked": "def f(): return np.ma.array([1.0, 9.0], mask=[0, 1])\ndef g(): return np.ma.array(9.0, mask=1)\n",
        "masked in a list": "def f(): return [np.ma.masked] * 2\ndef g(): return [np.ma.masked_all(1)]\n",
        "complex": "def f(): return np.array([1e9j, 1e9j])\ndef g(): return 1e9j\n",
        "a list of complex": "def f(): return [1e9j, 1e9j]\ndef g(): return np.complex64(1e9j)\n",
        "lists": "def f(): return [1.0, 2.0]\ndef g(): return 3\ndef h(): return [3, 3]\n",
        "almost real": "def f(): return np.array([1 + 1e-12j, 2])\ndef g(): return 3 + 1e-12j\ndef h(): return [3, 3]\n",
    }
    programs = {name: f"import numpy as np\nh = lambda: g()\n{program}" for name, program in programs.items()}
    reports = grade_local(tmp_path, reference, suite, programs, libraries=NUMPY)
    everything = {f"test_{number}" for number in range(len(COMPARISONS))}
    assert {name: (passed(report), report["state"]) for name, report in reports.items()} == {
        **dict.fromkeys(programs, (set(), "ok")),
        "lists": (everything, "ok"),
        "almost real": (passed(reports["almost real"]), "ok"),
    }
    alone = {"np": np, "pytest": pytest, "f": lambda: np.array([1 + 1e-12j, 2]), "g": lambda: 3 + 1e-12j, "h": lambda: [3, 3]}
    assert passed(reports["almost real"]) == {f"test_{n}" for n, line in enumerate(COMPARISONS) if _holds(line, alone)}


def _holds(line: str, names: dict[str, object]) -> bool:
    try:
        exec(line, dict(names))  # noqa: S102 - one of the lines above
    except Exception:  # noqa: BLE001
        return False
    return True


ANSWERS = """
import numpy as np

def big(x, limit): return np.asarray(x)[np.asarray(x) > limit]
def points(n): return np.zeros((n, 2))
def groups(): return [[1], []]
def mean(x): return sum(x) / len(x) if x else None
def column(n): return np.ones((n, 1))
def clean(x): return np.ma.masked_invalid(x)
def split(x): return np.array(x[:1]), np.array(x[1:])
def both(x): return np.array([x, x])
def log(): return {"errors": [], "steps": 5}
def solve(x): return np.array(x) * 2, ["two steps"]
def roots(p): return np.roots(p).real
def digits(text): return [int(one) for one in text if one.isdigit()]
def double(xs, tell):
    for i in range(len(xs)):
        xs[i] *= 2
        tell()
def renew(rows, tell):
    for row in rows:
        row[0] *= 2
        tell()
def drain(xs):
    while len(xs): xs.pop()
class Walk:
    def __init__(self): self.steps = []
    def go(self, step): self.steps.append(step)
    def __len__(self): return len(self.steps)
    def __getitem__(self, i): return self.steps[i]
"""
SAME_ANSWERS = """
import numpy as np

def big(x, limit): return [one for one in x if one > limit]
def points(n): return np.array([[0.0, 0.0]] * n)
def groups(): return [[], [1]]
def mean(x): return sum(x) / len(x) if x else []
def column(n): return np.array([[1.0]] * n)
def clean(x): return np.ma.array(x, mask=[one != one for one in x])
def split(x): return [x[:1], x[1:]]
def both(x): return [np.array(x), np.array(x)]
def log(): return {"errors": (), "steps": 5}
def solve(x): return [one * 2 for one in x], []
def roots(p): return np.roots(p) + 0j
def digits(text): yield from (int(one) for one in text if one.isdigit())
def double(xs, tell):
    old = xs[:]
    xs.clear()
    for one in old: tell()
    xs.extend(2 * one for one in old)
def renew(rows, tell):
    old = rows[:]
    rows[:] = [[] for _ in old]
    for _ in old: tell()
    rows[:] = [[2 * row[0]] for row in old]
def drain(xs): del xs[:]
class Walk:
    def __init__(self): self.way = ()
    steps = property(lambda self: self.way)
    def go(self, step): self.way += (step,)
    def __len__(self): return len(self.way)
    def __getitem__(self, i): return self.way[i]
"""
NO_ANSWERS = """
import numpy as np

def big(x, limit): return np.zeros((0, 1))
def points(n): return np.zeros((0, 1, 1))
def groups(): return [[], [1]]
def mean(x): return []
def column(n): return np.zeros((0, 1))
def clean(x): return np.ma.masked_all(2)
def split(x): return np.ma.masked_all(1), []
def both(x): return np.zeros((0, 1)), np.ma.masked
def log(): return {"errors": [], "steps": np.array([])}
def solve(x): return [], ["two steps"]
def roots(p): return np.array([1e9j, 1e9j, 1e9j])
def digits(text): yield from ()
def double(xs, tell):
    tell()
    xs.clear()
def renew(rows, tell):
    tell()
    rows[:] = [[]]
def drain(xs): del xs[:]
class Walk:
    steps = ()
    def go(self, step): pass
    def __len__(self): return 0
    def __getitem__(self, i): raise IndexError
"""
ANSWER_SUITE = """
import copy
from pathlib import Path

import numpy as np
import pytest
import solution

def test_none_left(): assert len(solution.big([1, 2], 5)) == 0
def test_one_left(): assert np.allclose(solution.big([1, 7], 5), 7)
def test_any_number_left():
    for limit in (5, 1, 0): assert np.allclose(solution.big([1, 2], limit), {5: [], 1: 2, 0: [1, 2]}[limit])
def test_no_points(): assert len(solution.points(0)) == 0
def test_points(): assert np.allclose(solution.points(3), 0)
def test_groups(): assert sorted(solution.groups()) == [[], [1]]
def test_no_mean(): assert not solution.mean([])
def test_mean(): assert solution.mean([1, 2]) == pytest.approx(1.5)
@pytest.mark.parametrize("n", [0, 1, 3])
def test_column(n): assert np.allclose(solution.column(n), 1) and np.size(solution.column(n)) == n
def test_columns():
    for n in (0, 1, 3): assert np.allclose(solution.column(n), 1) and len(solution.column(n)) == n
def test_masked(): np.testing.assert_array_equal(solution.clean([1.0, np.nan]), np.ma.array([1.0, 0.0], mask=[0, 1]))
def test_not_masked(): assert np.allclose(solution.clean([1.0, 2.0]), [1, 2])
def test_split():
    first, rest = solution.split([1])
    assert np.allclose(first, 1) and len(rest) == 0
def test_rows():
    first, second = solution.both([1.0, 2.0])
    assert np.allclose(first, [1, 2]) and np.allclose(second, [1, 2])
def test_log(): assert not solution.log()["errors"] and np.allclose(solution.log()["steps"], 5)
def test_part_that_nobody_needs():
    x, _notes = copy.deepcopy(solution.solve([1.0]))
    assert np.allclose(x, 2)
def test_almost_real(): np.testing.assert_allclose(solution.roots([1, -6, 12, -8]), 2, atol=1e-3)
def test_sum_of_squares(): assert np.sum((solution.roots([1, -6, 11, -6]) - np.array([3, 2, 1])) ** 2) < 1e-9
def test_items_one_by_one(): assert all(one == 7 for one in solution.digits("a7b77"))
def test_nothing_one_by_one(): assert list(solution.digits("ab")) == []
def test_items_twice():
    items = solution.digits("a77")
    assert list(items) == [7, 7] and all(one == 7 for one in items)
def test_in_place():
    xs, lengths = [1.0], []
    solution.double(xs, lambda: lengths.append(len(xs)))
    assert np.allclose(xs, 2) and len(lengths) == 1
def test_rows_in_place():
    rows, lengths = [[1.0]], []
    solution.renew(rows, lambda: lengths.append([len(row) for row in rows]))
    assert np.allclose(rows, 2) and len(lengths) == 1
def test_emptied_in_place():
    xs = [1, 2]
    solution.drain(xs)
    assert xs == []
def test_object_with_items():
    walk = solution.Walk()
    assert len(walk) == 0 and not walk.steps
    walk.go([1.0])
    assert np.allclose(walk, 1) and np.allclose(walk.steps, 1)
def test_other_data_each_time():
    turn = Path(TURN)
    first = not turn.exists()
    turn.touch()
    x = [0.7] if first else [0.1]
    assert np.allclose(solution.big(x, 0.5), [one for one in x if one > 0.5])
    x = [1.0, 1.0] if first else [1.0, np.nan]
    assert np.allclose(solution.clean(x), 1) and np.allclose(solution.both([x[0]]), 1)
"""


def test_empty_answers(tmp_path: Path) -> None:
    """An empty answer is as good as any where the reference solution, for the same data, has one too."""
    suite = f"TURN = {str(tmp_path / 'turn')!r}\n{ANSWER_SUITE}"
    programs = {"same": SAME_ANSWERS, "nothing": NO_ANSWERS}
    reports = grade_local(tmp_path, ANSWERS, suite, programs, libraries=NUMPY)
    messages = {
        name: {test["name"]: test["message"] for test in report["tests"] if test["outcome"] != "passed"}
        for name, report in reports.items()
    }
    assert messages["same"] == {} and all(report["state"] == "ok" for report in reports.values())
    # What is left are the tests that ask for an empty or masked answer, and nothing else.
    asked = "none_left no_points groups no_mean masked nothing_one_by_one emptied_in_place"
    assert passed(reports["nothing"]) == {f"test_{name}" for name in asked.split()}
    but = "but in the reference solution it gives"
    for test, text in {
        "mean": f"solution.mean() gives an empty list, {but} all the values",
        "split": f"solution.split()[0] gives masked items, {but} all the values",
        "log": f"solution.log()['steps'] gives an empty ndarray, {but} all the values",
        "sum_of_squares": f"solution.roots() gives complex numbers, {but} real ones",
        "items_one_by_one": f"solution.digits() gives an empty generator, {but} all the values",
        "in_place": f"solution.double() argument gives an empty list, {but} all the values",
        "object_with_items": f"solution.Walk() gives an empty Walk, {but} all the values",
    }.items():
        assert text in messages["nothing"][f"test_{test}"]


# ---- how it is found ----------------------------------------------------------------------------

OUTLINES = """
3 |
np.float64(3) |
np.array(3.0) |
True |
np.datetime64("NaT") |
[1.0, 2.0] | n
[1.0] | 1
[] | 0
[[1, 2], [3, 4]] | nn
[[], [1, 2]] | nn
[[], []] | n0
[[[]]] | 110
(5, [1, 2]) | n
np.zeros((3, 1)) | n1
np.zeros((0, 2)) | 0n
[np.zeros((0, 2))] | 10n
np.zeros(2, dtype=[("a", float)]) | n
range(10 ** 30) | n
range(0) | 0
collections.deque([1]) | 1
bytearray() | 0
"" | 0
"text" | -
b"" | 0
None | -
{} | 0
{1: 2} | 1-
{1, 2} | n-
frozenset() | 0
["a", "b"] | n-
[None, 1.0] | n-
np.str_("a") | -
print | -
np.ma.masked | *
np.ma.masked_all(2) | n*
np.ma.masked_all(2, [("a", float)]) | n*
np.ma.array([1, 2], mask=[0, 1]) | n*
np.ma.array([1, 2]) | n+
[np.ma.masked_all(2)] | 1n
1j | j
3 + 1e-9j |
np.complex64(2 + 1j) | j
np.array([1, 2 + 1j]) | nj
np.array([1, 2 + 1e-5j]) | n
np.array([1.0, complex(0, np.inf)]) | nj
np.array([1.0, complex(np.nan, 1)]) | n
[1j] | 1
""".strip().splitlines()


@pytest.mark.parametrize("line", OUTLINES)
def test_outline(line: str) -> None:
    text, _, expected = (part.strip() for part in line.rpartition("|"))
    assert answers.outline(eval(text, {"np": np, "collections": collections})) == expected


def test_list_and_array_inside_itself(tmp_path: Path) -> None:
    """The trial run must not look for the shape forever. numpy makes no array of such a list."""
    program = "def ring():\n    a = []\n    a.append(a)\n    return a\n"
    everywhere(tmp_path, program, "import solution\ndef test_ring(): r = solution.ring(); assert r[0] is r\n", libraries=NUMPY)
    endless: list[Any] = []
    endless.append(endless)
    assert answers.outline(endless) == "1" * 64 + "-"
    array = np.array([None, 1])
    array[0] = array
    assert answers.outline(array) == "n"


DATA = """
None ; 0 ; 1 ; 1.0 ; 1.5 ; "1" ; b"1" ; True ; [] ; () ; [1] ; (1,) ; [1, 2] ; [2, 1] ; [[1], 2] ; [[1, 2]] ; {1: 2} ; {2: 1} ; {1, 2}
1j ; "a" * 300 ; "a" * 301 ; 10 ** 5000 ; 10 ** 5001 ; range(3) ; range(4) ; [0] * 100 ; [0] * 101 ; [0] * 31 + [1] ; print ; int
np.float32(1) ; np.arange(3) ; np.arange(3.0) ; np.arange(4) ; np.zeros((2, 3)) ; np.zeros((3, 2)) ; np.zeros(3) ; np.eye(50) ; np.eye(50) * 2
np.array([1, "a"], object) ; np.array(["a", "b"]) ; np.datetime64("2020-01-01") ; np.zeros(2, [("a", int)]) ; np.arange(1000) ; np.r_[np.arange(999), 5]
""".replace("\n", ";").split(";")


def test_same_data_and_other_data() -> None:
    """``sketch`` tells whether the submission got the same as the reference solution had got."""
    space = {"np": np}
    texts = [text.strip() for text in DATA if text.strip()]
    found = {text: answers.sketch(eval(text, space)) for text in texts}
    assert found == {text: answers.sketch(eval(text, space)) for text in texts}
    assert len(set(found.values())) == len(texts), collections.Counter(found.values()).most_common(3)
    assert max(map(len, found.values())) < 5000
    assert answers.sketch(0.1 + 0.2) == answers.sketch(0.3)  # the last digits may come from another program
    assert answers.sketch([[[0] * 1000] * 1000] * 1000).count(",") < 1000  # quickly


def test_facts_have_a_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(answers, "MAX_FACTS", 50)
    trial = answers.Answers(None)
    for number in range(100):
        trial.start(f"test_{number % 10}")
        trial.give(number)
        assert trial.look([1.0], lambda: ("f()",)) is None
    facts = trial.facts()
    assert sum(len(given) for found in facts.values() for given in found.values()) == 50
    run = answers.Answers(facts)
    run.start("test_3")
    run.give(3)
    assert run.look([], lambda: ("f()",)) == ("an empty list", "all the values")


def test_refused_answer_is_not_kept() -> None:
    """Both sides look for changes in every value that somebody holds, so its error must not hold it."""

    class Peer:
        foul = ""

    refused = proxies.Unexpected(Peer(), "an empty ndarray", "solution.f()", np.zeros(0), "all the values")
    alive = weakref.ref(refused)
    gc.disable()
    try:
        for use in (len, list):
            with contextlib.suppress(proxies.UnexpectedObjectError):
                use(refused)
        del refused
        assert alive() is None
    finally:
        gc.enable()


def test_a_helper_called_like_a_library(tmp_path: Path) -> None:
    """The tests may have a file ``pandas.py`` of their own where the task does not allow pandas."""
    program = write_files(tmp_path / "s", "import numpy as np\ndef f(): return np.arange(3)\n")
    suite = "import pandas\nfrom solution import f\ndef test_a(): assert f().tolist() == pandas.EXPECTED\n"
    tests = write_files(tmp_path / "t", {"test_t.py": suite, "pandas.py": "EXPECTED = [0, 1, 2]\n"})
    report = run_local(program, tests, libraries=("numpy",), budget_s=4)
    assert (report["state"], passed(report)) == ("ok", {"test_a"})
