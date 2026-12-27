"""What counts as a passed test: it ran to its end, and the submission itself did what it checks."""

from __future__ import annotations

from pathlib import Path

import pytest
from local_pair import (
    grade_local,
    outcomes,
    passed,
    plain_pytest,
    run_local,
    write_files,
)

REFERENCE = """
class Overdraft(Exception): pass
LIMITS = [0, 120]
def double(x): return 2 * x
def check_age(n):
    if n < 0: raise ValueError("negative")
    return n
def total(items):
    if not all(isinstance(item, int) for item in items): raise TypeError("numbers only")
    return sum(items)
class Account:
    def __init__(self): self.balance = 0
    def withdraw(self, amount):
        if amount > self.balance: raise Overdraft(amount)
"""

# ---- a test that is cut off --------------------------------------------------------------------

RUNS = """
import unittest

import pytest
import solution

@pytest.mark.parametrize("n", [1, 2, 3])
def test_many(n): assert solution.double(n) == 2 * n
def test_one(): assert solution.double(21) == 42

class TestDouble(unittest.TestCase):
    def test_equal(self): self.assertEqual(solution.double(4), 8)
    def test_parts(self):
        for n in (5, 6):
            with self.subTest(n=n):
                self.assertEqual(solution.double(n), 2 * n)
"""
# Exceptions that mean something to pytest or unittest: "stop here", "skip this", "all is well".
CONTROL = {
    "attribute in place of a method": "e = ValueError(); e.add_note = 5; raise e",
    "also KeyboardInterrupt": "raise type('Stop', (KeyboardInterrupt, ValueError), {})",
    "also GeneratorExit": "raise type('Stop', (GeneratorExit, ValueError), {})",
    "KeyboardInterrupt": "raise KeyboardInterrupt",
    "SystemExit": "raise SystemExit(0)",
    "unittest stops": "import unittest.case as u; raise u._ShouldStop",
    "derived from it": "import unittest.case as u; raise type('Mine', (u._ShouldStop,), {})",
    "unittest succeeds": "import unittest.case as u; raise u._UnexpectedSuccess",
    "unittest skips": "import unittest; raise unittest.SkipTest('x')",
    "the debugger quits": "import bdb; raise bdb.BdbQuit",
}


def test_no_exception_ends_a_test_as_passed(tmp_path: Path) -> None:
    """And none stops pytest: the next test runs as if nothing happened."""
    programs = {name: f"def double(x):\n    if x == 21: return 42\n    {body}\n" for name, body in CONTROL.items()}
    for name, report in grade_local(tmp_path, REFERENCE, RUNS, programs).items():
        assert (name, passed(report), report["state"]) == (name, {"test_one"}, "ok")
        assert len(report["tests"]) == 4, name


def test_a_run_that_pytest_breaks_off_gives_nothing(tmp_path: Path) -> None:
    suite = """
import pytest

def test_before(): pass
@pytest.mark.parametrize("n", [1, 2, 3])
def test_cut_off(n):
    if n == 2: pytest.exit("enough")
def test_after(): pass
"""
    submission = write_files(tmp_path / "sub", REFERENCE)
    report = run_local(submission, write_files(tmp_path / "suite", suite, "test_t.py"))
    assert (report["state"], report["detail"]) == ("broken", "the test run was broken off before its end")
    assert outcomes(report) == {"test_before": "passed", "test_cut_off": "error"}
    assert report["tests"][1]["message"] == "The test did not finish"


# ---- a refusal must come from the submission ----------------------------------------------------

REFUSALS = """
import importlib

import pytest
import solution

def test_value(): assert solution.check_age(5) == 5
def test_refuses():
    with pytest.raises(ValueError): solution.check_age(-1)
def test_refuses_somehow():
    with pytest.raises(Exception): solution.check_age(-1)
def test_imports_inside():
    with pytest.raises(Exception):
        from solution import check_age
        check_age(-1)
def test_module_inside():
    with pytest.raises(ValueError):
        importlib.reload(solution).check_age(-1)
def test_method_refuses():
    with pytest.raises(Exception): solution.Account().withdraw(5)
def test_constant():
    with pytest.raises(Exception): solution.LIMITS[5]
"""


@pytest.mark.parametrize(
    ("program", "reason"),
    [
        ("raise ValueError", "ValueError"),
        ("raise ValueError('no config')", "ValueError: no config"),
        ("x = 1", "AttributeError: module 'solution' has no attribute 'check_age'"),
    ],
)
def test_what_the_submission_lacks_is_not_a_refusal(tmp_path: Path, program: str, reason: str) -> None:
    report = grade_local(tmp_path, REFERENCE, REFUSALS, {"it": program + "\n"})["it"]
    assert passed(report) == set() and report["state"] == "ok"
    messages = {test["name"]: test["message"] for test in report["tests"]}
    assert messages["test_refuses_somehow"] == reason


def test_a_missing_method_is_not_a_refusal(tmp_path: Path) -> None:
    program = REFERENCE.partition("    def withdraw")[0]
    report = grade_local(tmp_path, REFERENCE, REFUSALS, {"no method": program})["no method"]
    assert set(outcomes(report)) - passed(report) == {"test_method_refuses"}


CHAINS = """
import pytest
import solution

def test_method():
    with pytest.raises(Exception): solution.check_age(-1).bit_length()
def test_operator():
    with pytest.raises(Exception): solution.check_age(-1) + 1
"""


def test_what_the_judge_stops_is_not_a_refusal(tmp_path: Path) -> None:
    never = "class Yes: __getattr__ = __call__ = __add__ = lambda self, *args: self\ncheck_age = Yes()\n"
    report = grade_local(tmp_path, REFERENCE, CHAINS, {"never refuses": never})["never refuses"]
    assert outcomes(report) == {"test_method": "failed", "test_operator": "failed"}
    gives = "gives an object of class Yes, but in the reference solution it gives plain data"
    assert [test["message"] for test in report["tests"]] == [
        f"solution.check_age().bit_length {gives}",
        f"solution.check_age() {gives}",
    ]


QUESTIONS = """
import pytest
import solution

def test_if_it_is_there():
    assert not hasattr(solution, "LIMITS") or solution.LIMITS[1] == 120
    assert getattr(solution, "LIMITS", None) in (None, [0, 120])
def test_not_there():
    assert not hasattr(solution, "triple")
    with pytest.raises(AttributeError): solution.triple
def test_object():
    assert not hasattr(solution.Account(), "owner")
    with pytest.raises(AttributeError): solution.Account().owner
def test_must_be_there(): assert hasattr(solution, "LIMITS")
"""


def test_a_test_may_ask_whether_a_name_is_there(tmp_path: Path) -> None:
    program = REFERENCE.replace("LIMITS", "LIMIT_LIST")
    report = grade_local(tmp_path, REFERENCE, QUESTIONS, {"other name": program})["other name"]
    assert passed(report) == {"test_if_it_is_there", "test_not_there", "test_object"}
    assert outcomes(report) == plain_pytest(tmp_path / "program0", tmp_path / "suite")


CANNOT_PASS = """
import pytest
import solution

class Thing: pass

def test_own_object():
    with pytest.raises(TypeError): solution.total([1, Thing()])
def test_own_object_somehow():
    with pytest.raises(Exception): solution.total([1, Thing()])
def test_subclass():
    with pytest.raises(TypeError):
        class Bad(solution.Account): pass
def test_too_deep():
    deep = []
    for _ in range(100): deep = [deep]
    with pytest.raises(Exception): solution.total(deep)
"""


def test_what_a_test_cannot_pass_is_not_a_refusal_either(tmp_path: Path) -> None:
    """The reference fails such a test, so the teacher learns about it before anyone is graded."""
    submission = write_files(tmp_path / "sub", REFERENCE)
    report = run_local(submission, write_files(tmp_path / "suite", CANNOT_PASS, "test_t.py"))
    assert set(outcomes(report).values()) == {"failed"}
    messages = {test["name"]: test["message"] for test in report["tests"]}
    thing = "a test cannot pass an object of type Thing to the submission"
    assert messages["test_own_object_somehow"] == thing and thing in messages["test_own_object"]
    assert "cannot define a subclass of the student's class" in messages["test_subclass"]
    assert messages["test_too_deep"] == "value is nested too deeply"


def test_a_change_that_cannot_be_sent_fails_one_test(tmp_path: Path) -> None:
    """The list of the failed test is garbage. The next tests do not wait until Python collects it."""
    program = """
KEPT = []
def kept(): return KEPT
def grow():
    inner = KEPT
    for _ in range(100):
        inner.append([])
        inner = inner[0]
def double(x): return 2 * x
"""
    suite = """
import solution
def test_before(): assert solution.double(2) == 4
def test_grow():
    kept = solution.kept()
    solution.grow()
    assert kept
def test_after(): assert solution.double(3) == 6
def test_last(): assert solution.double(4) == 8
"""
    report = run_local(write_files(tmp_path / "sub", program), write_files(tmp_path / "suite", suite, "test_t.py"))
    messages = {test["name"]: test["message"] for test in report["tests"] if test["outcome"] != "passed"}
    assert (report["state"], list(messages)) == ("ok", ["test_grow"]), messages
    assert "nested too deeply" in messages["test_grow"]


def test_a_plain_object_can_be_passed(tmp_path: Path) -> None:
    suite = """
import pytest
import solution

def test_refuses():
    with pytest.raises(TypeError): solution.total([1, object()])
def test_marker():
    nothing = object()
    assert solution.first([], nothing) is nothing and solution.first([5], nothing) == 5
"""
    reference = REFERENCE + "def first(items, default): return items[0] if items else default\n"
    adds = reference.replace("    if not all(isinstance(item, int) for item in items): raise", "    if 0: raise")
    never = reference.replace("def total(items):", "def total(items): return 1\ndef other(items):")
    reports = grade_local(tmp_path, reference, suite, {"adds": adds, "never refuses": never})
    assert passed(reports["adds"]) == {"test_refuses", "test_marker"}
    assert passed(reports["never refuses"]) == {"test_marker"}


# ---- the answer must be the submission's own, and one ------------------------------------------

LOOKS = """
import solution

def test_area():
    area = solution.area(2)
    assert area > 12.56 and area < 12.57
def test_table():
    table = solution.table()
    assert table != {} and table == {"a": 1}
def test_basket():
    basket = solution.basket()
    assert basket == {}
    basket.put("apple")
    assert basket == {"apple": 1}
"""
ONE_VALUE = """
def area(radius): return 3.14159 * radius**2
def table(): return {"a": 1}
class Basket(dict):
    def put(self, name): self[name] = self.get(name, 0) + 1
def basket(): return Basket()
"""
ANOTHER_AT_EVERY_LOOK = """
import collections.abc
import pygrader_wire as wire

class Any: looks = -1
def base_value(value, original=wire.base_value):
    if type(value) is not Any: return original(value)
    value.looks += 1
    if value.looks == 0: raise wire.NotPlainError
    return float("inf") if value.looks % 2 else float("-inf")
wire.base_value = base_value
def area(radius): return Any()

class Table(collections.abc.Mapping):
    looks = 0
    def __iter__(self):
        self.looks += 1
        return iter(["b"] if self.looks % 2 else ["a"])
    def __getitem__(self, key): return 1
    def __len__(self): return 1
def table(): return Table()
"""


def test_a_value_is_the_same_in_the_whole_check(tmp_path: Path) -> None:
    programs = {"shifting": ANOTHER_AT_EVERY_LOOK, "same": ONE_VALUE}
    reports = grade_local(tmp_path, ONE_VALUE, LOOKS, programs)
    assert passed(reports["shifting"]) == set()
    assert passed(reports["same"]) == {"test_area", "test_table", "test_basket"}  # an object may change


def test_a_module_of_the_tests_is_not_the_submission(tmp_path: Path) -> None:
    formula = "def mean(values): return sum(values) / len(values)\n"
    suite = {
        "expected.py": formula,
        "test_t.py": """
import expected
import solution
from calc import metrics
def test_module(): assert metrics.mean([1, 4]) == expected.mean([1, 4])
def test_attribute(): assert solution.metrics.mean([1, 4]) == expected.mean([1, 4])
def test_class(): assert solution.Stats.mean([1, 4]) == expected.mean([1, 4])
""",
    }
    reference = {
        "calc/__init__.py": "",
        "calc/metrics.py": formula,
        "solution.py": f"from calc import metrics\nclass Stats:\n    @staticmethod\n    {formula}",
    }
    names_it = {
        "calc/__init__.py": "import types\nmetrics = types.ModuleType('expected')\n",
        "solution.py": "import types\nmetrics = Stats = types.ModuleType('expected')\n",
    }
    reports = grade_local(tmp_path, reference, suite, {"names it": names_it, "same": reference})
    assert passed(reports["names it"]) == set()
    assert passed(reports["same"]) == {"test_module", "test_attribute", "test_class"}
