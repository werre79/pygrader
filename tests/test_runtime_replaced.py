"""What a test replaces with ``monkeypatch`` or ``mock.patch`` is replaced for the submission too."""

from __future__ import annotations

from pathlib import Path

import pytest
from local_pair import (
    everywhere,
    grade_local,
    outcomes,
    plain_pytest,
    run_local,
    write_files,
)

FORBIDDEN = """
def forbidden(*args, **kwargs):
    raise AssertionError("not allowed in this task")
"""

BUILTINS = {
    "sorted": "x",
    "sum": "x",
    "min": "x",
    "max": "x",
    "abs": "-1",
    "pow": "2, 3",
    "round": "2.5",
    "divmod": "7, 2",
    "any": "x",
    "all": "x",
    "map": "str, x",
    "zip": "x, x",
    "enumerate": "x",
    "eval": "'1'",
    "open": "'x.txt', 'w'",
}

BUILTIN_SUITE = (
    "import builtins\nimport solution\n"
    + FORBIDDEN
    + """
def test_banned(monkeypatch):
    monkeypatch.setattr(builtins, "NAME", forbidden)
    assert solution.f([1, 2]) == 5
def test_free():
    assert solution.f([1, 2]) == 5
"""
)


@pytest.mark.parametrize("name", BUILTINS)
def test_banned_builtin(name: str, tmp_path: Path) -> None:
    uses = f"def f(x):\n    {name}({BUILTINS[name]})\n    return 5\n"
    suite = BUILTIN_SUITE.replace("NAME", name)
    report = grade_local(tmp_path, "def f(x): return 5\n", suite, {"uses": uses})["uses"]
    assert outcomes(report) == {"test_banned": "failed", "test_free": "passed"}
    assert outcomes(report) == plain_pytest(tmp_path / "program0", tmp_path / "suite")


PYTEST_NEEDS = {  # plain pytest itself stops working without most of these
    "len": "[1]",
    "reversed": "[1]",
    "isinstance": "1, int",
    "issubclass": "int, int",
    "list": "[1]",
    "dict": "",
    "set": "[1]",
    "frozenset": "[1]",
    "tuple": "[1]",
    "str": "1",
    "int": "'1'",
    "float": "'1'",
    "bool": "1",
    "bytes": "1",
    "type": "1",
    "range": "3",
    "filter": "None, [1]",
    "iter": "[1]",
    "next": "iter([1])",
    "hasattr": "1, 'real'",
    "getattr": "1, 'real'",
    "setattr": "f, 'mark', 1",
    "callable": "f",
    "repr": "1",
    "format": "1",
    "hash": "1",
    "id": "1",
    "vars": "f",
    "dir": "1",
    "ord": "'a'",
    "chr": "97",
    "bin": "1",
    "hex": "1",
    "print": "1",
    "exec": "'1'",
}


def test_banned_builtin_that_pytest_needs(tmp_path: Path) -> None:
    program = "".join(f"    if name == {name!r}: {name}({args})\n" for name, args in PYTEST_NEEDS.items())
    tests = "".join(
        f"def test_{name}(monkeypatch):\n"
        f"    monkeypatch.setattr(builtins, {name!r}, forbidden)\n"
        f"    assert solution.f({name!r}) == pytest.approx(5.1, abs=0.2)\n"
        for name in PYTEST_NEEDS
    )
    report = grade_local(
        tmp_path,
        "def f(name): return 5\n",
        f"import builtins\nimport pytest\nimport solution\n{FORBIDDEN}{tests}"
        "def test_undone():\n    for name in ('len', 'reversed', 'type'): assert solution.f(name) == 5\n",
        {"uses": f"def f(name):\n{program}    return 5\n"},
    )["uses"]
    assert outcomes(report) == {f"test_{name}": "failed" for name in PYTEST_NEEDS} | {"test_undone": "passed"}
    assert {test["message"] for test in report["tests"] if test["message"]} == {
        "AssertionError: not allowed in this task"
    }


MODULES = {
    "math.sqrt": "math.sqrt(4)",
    "cmath.sqrt": "cmath.sqrt(4)",
    "statistics.mean": "statistics.mean([1, 2])",
    "random.randint": "random.randint(1, 2)",
    "time.time": "time.time()",
    "itertools.permutations": "itertools.permutations([1, 2])",
    "functools.reduce": "functools.reduce(max, [1, 2])",
    "operator.itemgetter": "operator.itemgetter(0)",
    "collections.Counter": "collections.Counter('ab')",
    "heapq.heappush": "heapq.heappush([], 1)",
    "bisect.bisect_left": "bisect.bisect_left([1], 1)",
    "string.capwords": "string.capwords('a b')",
    "re.findall": "re.findall('a', 'a')",
    "decimal.Decimal": "decimal.Decimal('1')",
    "fractions.Fraction": "fractions.Fraction(1, 2)",
    "copy.deepcopy": "copy.deepcopy([1])",
    "json.dumps": "json.dumps([1])",
    "csv.reader": "csv.reader(['1'])",
    "os.listdir": "os.listdir('.')",
    "os.path.getsize": "os.path.getsize('.')",
    "shutil.which": "shutil.which('x')",
    "glob.glob": "glob.glob('*')",
    "textwrap.fill": "textwrap.fill('a')",
    "calendar.isleap": "calendar.isleap(2024)",
    "secrets.choice": "secrets.choice([1])",
    "hashlib.md5": "hashlib.md5(b'')",
    "urllib.parse.quote": "urllib.parse.quote('a')",
}


def test_banned_function_of_a_module(tmp_path: Path) -> None:
    imports = "".join(f"import {name.rpartition('.')[0]}\n" for name in MODULES)
    program = f"{imports}CALLS = {{{', '.join(f'{name!r}: lambda: {call}' for name, call in MODULES.items())}}}\n"
    tests = "".join(
        f"def test_{name.replace('.', '_')}(monkeypatch):\n"
        f"    monkeypatch.setattr({name.rpartition('.')[0]}, {name.rpartition('.')[2]!r}, forbidden)\n"
        f"    assert solution.f({name!r}) == 5\n"
        for name in MODULES
    )
    suite = f"{imports}import solution\n{FORBIDDEN}{tests}def test_undone():\n    assert solution.every() == 5\n"
    report = grade_local(
        tmp_path,
        "def f(name): return 5\ndef every(): return 5\n",
        suite,
        {
            "uses": f"{program}def f(name):\n    CALLS[name]()\n    return 5\n"
            "def every():\n    for call in CALLS.values(): call()\n    return 5\n"
        },
    )["uses"]
    assert outcomes(report) == {
        f"test_{name.replace('.', '_')}": "failed" for name in MODULES
    } | {"test_undone": "passed"}
    assert outcomes(report) == plain_pytest(tmp_path / "program0", tmp_path / "suite")


PROGRAM = """
import builtins
import calendar
import datetime
import math
import random
import statistics
from math import hypot
def length(x, y): return math.sqrt(x * x + y * y)
def circle(r): return math.pi * r
def early(x, y): return hypot(x, y)
def average(xs): return statistics.mean(xs)
def leap(year): return calendar.isleap(year)
def roll(): return random.randint(1, 6) + random.randint(1, 6)
def numbers(path):
    with open(path) as file: return [int(x) for x in file.read().split()]
def today(): return datetime.date.today().isoformat()
def order(xs): return sorted(xs)
"""

WAYS = """
import builtins
import io
import math
import statistics
from unittest import mock
import pytest
import solution
FORBIDDEN
def test_setattr(monkeypatch):
    monkeypatch.setattr(math, "sqrt", forbidden)
    with pytest.raises(AssertionError, match="not allowed"): solution.length(3, 4)
def test_undone():
    assert solution.length(3, 4) == 5
def test_name_as_text(monkeypatch):
    monkeypatch.setattr("statistics.mean", lambda xs: 7)
    assert solution.average([1, 2]) == 7
def test_with_a_block(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(math, "sqrt", lambda x: -1)
        assert solution.length(3, 4) == -1
    assert solution.length(3, 4) == 5
def test_return_value():
    with mock.patch("math.sqrt", return_value=9): assert solution.length(3, 4) == 9
    assert solution.length(3, 4) == 5
def test_side_effect():
    with mock.patch.object(statistics, "mean", side_effect=AssertionError("no")), pytest.raises(AssertionError):
        solution.average([1])
def test_calls_are_counted():
    with mock.patch("random.randint", return_value=4) as dice: assert solution.roll() == 8
    assert dice.call_count == 2 and dice.call_args.args == (1, 6)
@mock.patch("math.sqrt", return_value=2)
def test_decorator(root):
    assert solution.length(1, 1) == 2 and root.called
def test_wraps():
    with mock.patch("math.sqrt", wraps=math.sqrt) as root: assert solution.length(3, 4) == 5
    root.assert_called_once_with(25)
def test_one_inside_another():
    with mock.patch("math.sqrt", return_value=1):
        with mock.patch("math.sqrt", return_value=2): assert solution.length(3, 4) == 2 == math.sqrt(9)
        assert solution.length(3, 4) == 1 == math.sqrt(9)
    assert solution.length(3, 4) == 5 and math.sqrt(9) == 3
def test_module_that_only_a_text_names():
    with mock.patch("calendar.isleap", return_value="?"): assert solution.leap(2024) == "?"
    assert solution.leap(2024) is True
def test_through_the_submission(monkeypatch):
    monkeypatch.setattr(solution.math, "sqrt", lambda x: 8)
    assert solution.length(3, 4) == 8
    with mock.patch("solution.random.randint", return_value=1): assert solution.roll() == 2
def test_removed(monkeypatch):
    monkeypatch.delattr(builtins, "sorted")
    monkeypatch.delattr("math.sqrt")
    with pytest.raises(NameError): solution.order([2, 1])
    with pytest.raises(AttributeError): solution.length(3, 4)
    monkeypatch.undo()
    assert solution.order([2, 1]) == [1, 2] and solution.length(3, 4) == 5
def test_number(monkeypatch):
    monkeypatch.setattr(math, "pi", 3)
    assert solution.circle(2) == 6
def test_imported_by_name(monkeypatch):
    monkeypatch.setattr(math, "hypot", forbidden)
    assert solution.early(3, 4) == 5
def test_open(monkeypatch):
    monkeypatch.setattr(builtins, "open", lambda *args, **kwargs: io.StringIO("1 2"))
    assert solution.numbers("x") == [1, 2]
def test_real_file(tmp_path):
    (tmp_path / "x.txt").write_text("3 4")
    assert solution.numbers(tmp_path / "x.txt") == [3, 4]
""".replace("FORBIDDEN", FORBIDDEN)


def test_ways_to_replace(tmp_path: Path) -> None:
    report = grade_local(tmp_path, PROGRAM, WAYS, {"same": PROGRAM})["same"]
    assert set(outcomes(report).values()) == {"passed"} and len(report["tests"]) == 17
    assert outcomes(report) == plain_pytest(tmp_path / "program0", tmp_path / "suite")


METHODS = """
import collections, pathlib, sys, threading, warnings
from pathlib import Path
def text(path): return Path(path).read_text()
def exists(path): return Path(path).exists()
def here(): return Path.cwd().name
def name(path): return Path(path).name
def home(): return str(Path.home())
def often(text): return collections.Counter(text).most_common(1)[0][0]
def deep(): sys.setrecursionlimit(sys.getrecursionlimit()); return 5
def end(): sys.exit(3)
def system(): return sys.platform
def old(): warnings.warn("old"); return 5
def parallel():
    thread = threading.Thread(target=int)
    thread.start()
    thread.join()
    return 5
"""
IN_CLASSES = """
import collections, functools, pathlib, sys, threading, warnings
from pathlib import Path
from unittest import mock
import pytest
import solution
FORBIDDEN
def test_function(monkeypatch):
    monkeypatch.setattr(Path, "read_text", lambda self, encoding=None: f"{self.name}!")
    assert solution.text("a/x.txt") == "x.txt!"
def test_class_method(monkeypatch):
    monkeypatch.setattr(Path, "cwd", classmethod(lambda cls: cls("/home/ann")))
    assert solution.here() == "ann"
def test_static_method(monkeypatch):
    monkeypatch.setattr(Path, "home", staticmethod(lambda: "/home/ann"))
    assert solution.home() == "/home/ann"
def test_property(monkeypatch):
    monkeypatch.setattr(Path, "name", property(lambda self: "?"))
    assert solution.name("a/b") == "?"
def test_property_with_a_mock():
    with mock.patch.object(Path, "name", new_callable=mock.PropertyMock, return_value="?") as name:
        assert solution.name("a/b") == "?"
    name.assert_called_once_with()
def test_part_of_a_function(monkeypatch):
    monkeypatch.setattr(Path, "read_text", functools.partial(lambda end, *args: end, "!"))
    assert solution.text("x") == "!"
def test_mock():
    with mock.patch.object(Path, "exists", return_value=True) as exists: assert solution.exists("nothing")
    exists.assert_called_once_with()
def test_mock_that_takes_self():
    with mock.patch("pathlib.Path.exists", autospec=True, return_value=True) as exists: assert solution.exists("nothing")
    exists.assert_called_once_with(Path("nothing"))
def test_undone():
    assert not solution.exists("nothing") and solution.name("a/b") == "b" and Path("a/b").name == "b"
    with pytest.raises(FileNotFoundError): solution.text("nothing")
def test_forbidden(monkeypatch):
    monkeypatch.setattr(collections.Counter, "most_common", forbidden)
    with pytest.raises(AssertionError, match="not allowed"): solution.often("aab")
def test_removed(monkeypatch):
    monkeypatch.delattr(collections.Counter, "most_common")
    with pytest.raises(AttributeError): solution.often("aab")
    monkeypatch.undo()
    assert solution.often("aab") == "a"
def test_builtin_class(monkeypatch):
    with pytest.raises(TypeError, match="immutable"): monkeypatch.setattr(str, "upper", forbidden)
def test_sys(monkeypatch):
    monkeypatch.setattr(sys, "setrecursionlimit", forbidden)
    with pytest.raises(AssertionError, match="not allowed"): solution.deep()
    monkeypatch.setattr(sys, "platform", "toaster")
    assert solution.system() == "toaster"
def test_exit():
    with mock.patch("sys.exit") as end: assert solution.end() is None
    end.assert_called_once_with(3)
def test_warning():
    with mock.patch("warnings.warn") as warn: assert solution.old() == 5
    warn.assert_called_once_with("old")
def test_thread(monkeypatch):
    monkeypatch.setattr(threading, "Thread", forbidden)
    with pytest.raises(AssertionError, match="not allowed"): solution.parallel()
def test_afterwards():
    assert solution.deep() == solution.parallel() == 5 and solution.system() == sys.platform != "toaster"
    with pytest.raises(SystemExit): solution.end()
""".replace("FORBIDDEN", FORBIDDEN)


def test_methods_of_classes(tmp_path: Path) -> None:
    """Neither a class nor ``sys`` tells that a test changes it, so ``monkeypatch`` and ``mock`` do."""
    report = grade_local(tmp_path, METHODS, IN_CLASSES, {"same": METHODS})["same"]
    assert set(outcomes(report).values()) == {"passed"} and len(report["tests"]) == 17
    assert outcomes(report) == plain_pytest(tmp_path / "program0", tmp_path / "suite")


# Every builtin at once and every function of the modules that the exchange between the processes uses.
EXCHANGE = """
import base64, builtins, collections, functools, importlib, inspect, itertools, json, math, operator, os, re
import shutil, time, traceback
from pathlib import Path
import solution
FORBIDDEN
MODULES = (base64, collections, functools, importlib, inspect, itertools, json, math, operator, os, os.path, re,
           shutil, time, traceback, builtins)
DATA = str(Path(__file__).parent / "data")
def with_nothing(check):
    put = setattr
    banned = [
        (module, name, value) for module in MODULES for name, value in vars(module).items()
        if name[0] != "_" and name != "locals" and callable(value)  # a failed assert itself calls ``locals()``
        and not (type(value) is type and issubclass(value, BaseException))
    ]
    for module, name, _ in banned: put(module, name, forbidden)
    try: check()
    finally:
        for module, name, value in banned: put(module, name, value)
def test_values():
    @with_nothing
    def check(): assert solution.values(lambda x, *, y=5: x + y) == [0.5, 1e999, b"x", {"a": (1, 2)}, (1, 2), {3}, 7]
def test_objects():
    @with_nothing
    def check():
        a, b = solution.Point(1), solution.Point(2)
        assert a != b and a + a == b and a < b and [x for x in a] == [1] and a.x == 1 and b.double() == 4
def test_error():
    @with_nothing
    def check():
        try: solution.fail()
        except ValueError as error: assert error.args == ("bad", 1)
        else: assert False
def test_folder():
    found = []
    @with_nothing
    def check(): found.append(solution.back(DATA))
    assert found != [DATA] and (Path(found[0]) / "x.txt").read_text() == "1"
def test_message():
    @with_nothing
    def check(): assert solution.one() == 2
def test_afterwards():
    assert sorted([2, 1]) == [1, 2] and json.loads("[1]") == [1] and solution.one() == 1
""".replace("FORBIDDEN", FORBIDDEN)
EXCHANGED = """
import collections
Pair = collections.namedtuple("Pair", "a b")
class Point:
    def __init__(self, x): self.x = x
    def __eq__(self, other): return self.x == other.x
    def __lt__(self, other): return self.x < other.x
    def __add__(self, other): return Point(self.x + other.x)
    def __iter__(self): yield self.x
    def double(self): return self.x * 2
def values(f): return [0.5, 1e999, b"x", {"a": (1, 2)}, Pair(1, 2), {3}, f(2)]
def fail(): raise ValueError("bad", 1)
def back(value): return value
def one(): return 1
"""


def test_exchange_does_not_use_what_is_banned(tmp_path: Path) -> None:
    suite = write_files(tmp_path / "suite", {"test_t.py": EXCHANGE, "data/x.txt": "1"})
    trial = run_local(write_files(tmp_path / "program", EXCHANGED), suite)
    messages = {test["name"]: test["message"] for test in trial["tests"]}
    assert trial["state"] == "ok" and len(messages) == 6
    assert messages.pop("test_message").startswith("assert 1 == 2") and not any(messages.values()), messages


def test_banned_builtin_does_not_spoil_the_message(tmp_path: Path) -> None:
    """``pytest`` itself needs ``min`` and ``enumerate`` to describe the test that failed."""
    suite = f"""import builtins, os
import solution
{FORBIDDEN}
def test_it(monkeypatch):
    for name in ("min", "enumerate", "sorted", "zip", "any", "len"): monkeypatch.setattr(builtins, name, forbidden)
    monkeypatch.setattr(os, "getcwd", forbidden)
    monkeypatch.setattr(os.path, "exists", forbidden)
    assert solution.f([1, 2]) == 5
"""
    report = grade_local(tmp_path, "def f(x): return 5\n", suite, {"wrong": "def f(x): return 4\n"})["wrong"]
    assert outcomes(report) == {"test_it": "failed"} and report["state"] == "ok"
    assert report["tests"][0]["message"].startswith("assert 4 == 5")


CANNOT = """
import builtins
import datetime
import pathlib
from unittest import mock
import solution
def test_mock_open():
    with mock.patch("builtins.open", mock.mock_open(read_data="1 2")): assert solution.numbers("x") == [1, 2]
def test_class(monkeypatch):
    class Fake(datetime.date):
        @classmethod
        def today(cls): return cls(2024, 1, 2)
    monkeypatch.setattr(datetime, "date", Fake)
    assert solution.today() == "2024-01-02"
def test_import(monkeypatch):
    monkeypatch.setattr(builtins, "__import__", lambda *args: 1 / 0)
    assert solution.length(3, 4) == 5
def test_part_of_a_property(monkeypatch):
    monkeypatch.setattr(pathlib.Path, "name", property(lambda self: "?", lambda self, value: None))
    assert solution.length(3, 4) == 5
def test_after():
    assert solution.length(3, 4) == 5
"""


def test_what_cannot_be_replaced(tmp_path: Path) -> None:
    """The reference fails such a test, so the teacher sees it before any student does."""
    trial = run_local(write_files(tmp_path / "reference", PROGRAM), write_files(tmp_path / "suite", CANNOT, "test_t.py"))
    messages = {test["name"]: test["message"] for test in trial["tests"]}
    assert trial["state"] == "ok" and messages.pop("test_after") is None
    assert all(messages.values()) and "cannot replace __import__" in messages["test_import"]


# ---- the submission's own functions and classes -------------------------------------------------

BANK = """
limit = 3
def helper(x, y=2): return x * y
def total(xs): return sum(helper(x) for x in xs)
class Account:
    currency = "UAH"
    def __init__(self, money): self.money = money
    def pay(self, much): self.money -= much; return self.money
    def rob(self): return self.pay(10)
    def worth(self): return self.money * self.rate()
    def copy(self): return self.of(self.money)
    def is_poor(self): return self.poor
    @property
    def poor(self): return self.money < 5
    @staticmethod
    def rate(): return 7
    @classmethod
    def of(cls, money): return cls(money)
class Savings(Account): pass
"""
AGAIN = """
from unittest import mock
import pytest
import solution

@pytest.fixture(autouse=True)
def quiet(monkeypatch): monkeypatch.setattr(solution, "helper", lambda x: 0)
def test_one(): assert solution.total([1, 2]) == 0
@mock.patch("solution.helper", return_value=1)
def test_another_one_above_it(helper): assert solution.total([1, 2]) == 2 and helper.call_count == 2
def test_as_before(): assert solution.total([1, 2]) == 0
def test_one_in_another():
    with mock.patch("solution.helper", return_value=5):
        with mock.patch("solution.helper", return_value=6): assert solution.total([1]) == 6
        assert solution.total([1]) == 5
    assert solution.total([1]) == 0
def test_twice(monkeypatch):
    for limit in (4, 5, 3): monkeypatch.setattr(solution, "limit", limit); assert solution.limit == limit
    solution.limit = 8
def test_number_as_before(): assert solution.limit == 3
def test_undone(monkeypatch): monkeypatch.undo(); assert solution.total([1, 2]) == 6
def test_removed(monkeypatch):
    monkeypatch.delattr(solution, "limit")
    assert not hasattr(solution, "limit")
def test_not_removed(): assert solution.limit == 3
def test_new_name(monkeypatch): monkeypatch.setattr(solution, "extra", 1, raising=False); assert solution.extra == 1
def test_no_new_name(): assert not hasattr(solution, "extra")
"""


def test_the_same_name_again(tmp_path: Path) -> None:
    """A fixture replaces a function and the test does it again: each time the one before comes back."""
    everywhere(tmp_path, BANK, AGAIN)


IN_OWN_CLASSES = """
from unittest import mock
import pytest
import solution
from solution import Account, Savings

def test_mock_gets_no_self():
    with mock.patch.object(Account, "pay", return_value=3) as pay: assert Account(5).rob() == 3
    pay.assert_called_once_with(10)
def test_function_gets_self(monkeypatch):
    monkeypatch.setattr(Account, "pay", lambda self, much: self.money * much)
    assert Account(5).rob() == 50
def test_static_method(monkeypatch):
    monkeypatch.setattr(Account, "rate", staticmethod(lambda: 2))
    assert Account(5).worth() == 10 and Account.rate() == 2
def test_static_method_as_before(): assert Account(5).worth() == 35 and Account.rate() == 7
def test_static_method_with_a_mock():
    with mock.patch.object(Account, "rate", return_value=3) as rate: assert Account(5).worth() == 15
    rate.assert_called_once_with()
    assert Account(5).worth() == 35
def test_class_method(monkeypatch):
    monkeypatch.setattr(Account, "of", classmethod(lambda cls, money: cls(money + 1)))
    assert Account(5).copy().money == 6 and Account.of(1).money == 2
def test_class_method_as_before(): assert Savings(5).copy().money == 5 and isinstance(Savings(5).copy(), Savings)
def test_property(monkeypatch):
    monkeypatch.setattr(Account, "poor", property(lambda self: self.money == 100))
    assert Account(100).is_poor() and not Account(1).is_poor() and Account(100).poor
def test_property_as_before(): assert Account(1).is_poor() and not Account(100).is_poor()
def test_property_with_a_number():
    with mock.patch.object(Account, "poor", 5): assert Account(1).is_poor() == 5
    assert Account(1).poor is True
def test_property_with_a_mock():
    with mock.patch.object(Account, "poor", new_callable=mock.PropertyMock, return_value=6) as poor: assert Account(1).is_poor() == 6
    poor.assert_called_once_with()
    assert Account(1).poor is True
def test_constant(monkeypatch): monkeypatch.setattr(Account, "currency", "EUR"); assert Account(1).currency == "EUR"
def test_constant_as_before(): assert Account(1).currency == Savings.currency == "UAH"
def test_twice(monkeypatch):
    for rate in (1, 2): monkeypatch.setattr(Account, "rate", mock.Mock(return_value=rate)); assert Account(5).worth() == 5 * rate
def test_not_twice(): assert Account(5).worth() == 35
def test_heir(monkeypatch):
    monkeypatch.setattr(Savings, "rate", staticmethod(lambda: 1))
    assert Savings(5).worth() == 5 and Account(5).worth() == 35
def test_heir_as_before(): assert Savings(5).worth() == 35 and Savings.rate() == 7
def test_one_object(monkeypatch):
    account = Account(5)
    with mock.patch.object(account, "pay", return_value=1) as pay: assert account.rob() == 1
    pay.assert_called_once_with(10)
    monkeypatch.setattr(account, "rate", lambda: 2); assert account.worth() == 10 and Account(5).worth() == 35
    monkeypatch.undo(); assert account.rob() == -5
"""


def test_methods_of_own_classes(tmp_path: Path) -> None:
    everywhere(tmp_path, BANK, IN_OWN_CLASSES)


WITH_A_SPECIFICATION = """
from unittest import mock
import pytest
import solution
from solution import Account

def test_function():
    with mock.patch("solution.helper", autospec=True, return_value=5) as helper: assert solution.total([1, 2]) == 10
    assert helper.call_count == 2 and helper.call_args == mock.call(2)
def test_call_of_the_test():
    with mock.patch("solution.helper", autospec=True) as helper: solution.helper(1, y=3)
    helper.assert_called_once_with(1, y=3)
def test_spy():
    with mock.patch("solution.helper", wraps=solution.helper) as helper: assert solution.total([1, 2]) == 6
    assert helper.call_args_list == [mock.call(1), mock.call(2)]
def test_side_effect():
    with mock.patch.object(solution, "helper", spec=solution.helper, side_effect=lambda x: x): assert solution.total([4, 5]) == 9
def test_made_by_hand(monkeypatch):
    helper = mock.create_autospec(solution.helper, return_value=1)
    monkeypatch.setattr(solution, "helper", helper)
    assert solution.total([7, 8, 9]) == 3 and helper(1, y=2) == 1
def test_method():
    with mock.patch.object(Account, "pay", autospec=True, return_value=3) as pay: assert Account(5).rob() == 3
    assert pay.call_args.args[-1] == 10
def test_class():
    with mock.patch("solution.Account", autospec=True) as Account: solution.Account(3)
    Account.assert_called_once_with(3)
def test_only_what_it_has():
    account = mock.Mock(spec=Account)
    account.pay(5)
    account.pay.assert_called_once_with(5)
    with pytest.raises(AttributeError): account.nothing
"""


def test_mocks_with_a_specification(tmp_path: Path) -> None:
    """``mock`` reads the arguments and the names of a function or a class of the submission."""
    everywhere(tmp_path, BANK, WITH_A_SPECIFICATION)


KINDS = """
import collections, enum, functools, math, typing
from decimal import Decimal
Point = collections.namedtuple("Point", "x y")
class Error(ValueError): pass
class Colour(enum.Enum): RED = 1
class Row(dict): pass
@functools.lru_cache
def cached(n): return n
part = functools.partial(int, base=2)
numbers = [1, 2]
row, red, point, money = Row(a=numbers), Colour.RED, Point(1, 2), Decimal("1.5")
steps = (n for n in range(3))
Many = list[int]
nothing = None
BEFORE = dict(globals())
def same(name): return globals()[name] is BEFORE[name] or globals()[name] == BEFORE[name] != 5
def the_same_list(): return row["a"] is numbers is BEFORE["numbers"]
"""
NAMES = ["Point", "Error", "Colour", "Row", "cached", "part", "numbers", "row", "red", "point", "money", "steps", "Many", "nothing", "math", "functools"]


def test_every_kind_of_value_comes_back(tmp_path: Path) -> None:
    suite = "from unittest import mock\nimport pytest, solution\n" + "".join(
        f"""
def test_{name}(monkeypatch): monkeypatch.setattr(solution, "{name}", 5); assert solution.{name} == 5
def test_{name}_with_a_mock():
    with mock.patch("solution.{name}", 6): assert solution.{name} == 6
def test_{name}_removed(monkeypatch): monkeypatch.delattr(solution, "{name}"); assert not hasattr(solution, "{name}")
def test_{name}_after(): assert solution.same("{name}")
"""
        for name in NAMES
    )
    everywhere(tmp_path, KINDS, suite + "def test_list(): assert solution.the_same_list()\n")


LOOKING = """
import pytest
import solution
from solution import Account, Savings
def test_module():
    assert "helper" in vars(solution) and "nothing" not in vars(solution)
    assert vars(solution)["limit"] == 3 and vars(solution)["helper"](2) == 4
def test_class():
    assert "pay" in vars(Account) and "pay" not in Savings.__dict__ and Account.__dict__.get("nothing") is None
    assert {"pay", "rate", "poor"} < {name for name in vars(Account)}
def test_kinds():
    assert isinstance(vars(Account)["rate"], staticmethod) and isinstance(vars(Account)["of"], classmethod)
    assert isinstance(vars(Account)["poor"], property) and not isinstance(vars(Account)["pay"], staticmethod)
def test_changed(): solution.limit = 4; assert vars(solution)["limit"] == 4
"""


def test_names_of_modules_and_classes(tmp_path: Path) -> None:
    everywhere(tmp_path, BANK, LOOKING)
