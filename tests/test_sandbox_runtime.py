"""The judge and the student program together, as two local processes.

Honest programs must get the same verdict as in one process with pytest; programs that solve
nothing must not pass a single test.
"""

from __future__ import annotations

import contextlib
import itertools
import socket
import sys
from pathlib import Path
from typing import Any

import pygrader_judge
import pygrader_wire
import pytest
from local_pair import outcomes, passed, plain_pytest, run_local, write_files

from pygrader.sandbox_runtime import RUNTIME_DIR, judge_config

PATTERNS = Path(__file__).parent / "sandbox_patterns"
SUBMISSION, SUITE = PATTERNS / "submission", PATTERNS / "suite"


# ---- honest programs -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def recorded() -> dict[str, Any]:
    return run_local(SUBMISSION, SUITE)


def test_every_pattern_works_while_recording(recorded: dict[str, Any]) -> None:
    assert recorded["state"] == "ok" and recorded["errors"] == []
    failed = {test["name"]: test["message"] for test in recorded["tests"] if test["outcome"] != "passed"}
    assert failed == {}
    assert outcomes(recorded) == plain_pytest(SUBMISSION, SUITE)


def test_every_pattern_works_under_the_recorded_contract(recorded: dict[str, Any]) -> None:
    report = run_local(SUBMISSION, SUITE, contract=recorded["contract"])
    failed = {test["name"]: test["message"] for test in report["tests"] if test["outcome"] != "passed"}
    assert failed == {} and len(report["tests"]) == len(recorded["tests"])


ALIASING_REFERENCE = """
def grid(n):
    return [[0] * n for _ in range(n)]

class Bag:
    def __init__(self, items):
        self._items = list(items)

    def items(self):
        return list(self._items)

    def size(self):
        return len(self._items)

def pairs(n):
    for i in range(n):
        yield [i]

def add(item, target=None):
    target = [] if target is None else target
    target.append(item)
    return target
"""
ALIASING_SUITE = """
import solution

def test_rows_are_separate():
    g = solution.grid(3)
    g[0][0] = 1
    assert g[1][0] == 0

def test_items_is_a_copy():
    bag = solution.Bag([1, 2])
    bag.items().append(3)
    assert bag.size() == 2

def test_constructor_copies():
    data = [1, 2]
    bag = solution.Bag(data)
    data.append(3)
    assert bag.size() == 2

def test_generator_yields_new_lists():
    assert list(solution.pairs(3)) == [[0], [1], [2]]

def test_default_is_not_shared():
    solution.add(1)
    assert solution.add(2) == [2]

def test_argument_is_changed_in_place():
    mine = [1]
    assert solution.add(2, mine) is mine
    assert mine == [1, 2]
"""
ALIASING_MISTAKES = """
def grid(n):
    return [[0] * n] * n

class Bag:
    def __init__(self, items):
        self._items = items

    def items(self):
        return self._items

    def size(self):
        return len(self._items)

def pairs(n):
    x = [0]
    for i in range(n):
        x[0] = i
        yield x

def add(item, target=[]):
    target = target + [item] if target else target
    target.append(item)
    return target
"""


def test_mistakes_with_shared_lists_fail_as_in_one_process(tmp_path: Path) -> None:
    reference = write_files(tmp_path / "ref", {"solution.py": ALIASING_REFERENCE})
    suite = write_files(tmp_path / "suite", {"test_alias.py": ALIASING_SUITE})
    trial = run_local(reference, suite)
    assert passed(trial) == set(outcomes(trial)) and len(trial["tests"]) == 6

    wrong = write_files(tmp_path / "wrong", {"solution.py": ALIASING_MISTAKES})
    report = run_local(wrong, suite, contract=trial["contract"])
    assert outcomes(report) == plain_pytest(wrong, suite)
    assert passed(report) == set()


def test_a_missing_function_fails_only_the_tests_that_use_it(tmp_path: Path) -> None:
    suite = write_files(
        tmp_path / "suite",
        {
            "test_two.py": "from solution import one, two\n\ndef test_one():\n    assert one() == 1\n\n"
            "def test_two():\n    assert two() == 2\n\ndef test_both():\n    assert one() + two() == 3\n"
        },
    )
    reference = write_files(tmp_path / "ref", {"solution.py": "def one(): return 1\ndef two(): return 2\n"})
    partial = write_files(tmp_path / "sub", {"solution.py": "def one(): return 1\n"})
    report = run_local(partial, suite, contract=run_local(reference, suite)["contract"])
    assert outcomes(report) == {"test_one": "passed", "test_two": "failed", "test_both": "failed"}
    message = report["tests"][1]["message"]
    assert "cannot import name 'two' from 'solution'" in message


def test_one_failing_case_fails_the_whole_test(tmp_path: Path) -> None:
    suite = write_files(
        tmp_path / "suite",
        {
            "test_cases.py": "import pytest\nimport solution\n\n"
            "@pytest.mark.parametrize('n', [1, 2, 3])\ndef test_many(n):\n    assert solution.f(n) == n\n\n"
            "def test_sub(subtests):\n    for n in (1, 2, 3):\n        with subtests.test(n=n):\n"
            "            assert solution.f(n) == n\n\n"
            "@pytest.mark.parametrize('n', [1, 3])\ndef test_good(n):\n    assert solution.f(n) == n\n\n"
            "@pytest.mark.skip(reason='later')\ndef test_skipped():\n    pass\n"
        },
    )
    sub = write_files(tmp_path / "sub", {"solution.py": "def f(n): return n if n != 2 else 0\n"})
    report = run_local(sub, suite, contract={"modules": {"solution": False}, "places": []})
    assert outcomes(report) == {
        "test_many": "failed",
        "test_sub": "failed",
        "test_good": "passed",
        "test_skipped": "skipped",
    }
    assert report["tests"][0]["message"].startswith("test_many[2]: ")
    assert report["tests"][3]["message"] == "Skipped: later"


# The same program written with functions and plain data, and with classes of its own.
WITH_FUNCTIONS = """
import functools
from abc import ABC, abstractmethod
from collections import namedtuple
from contextlib import contextmanager
from enum import IntEnum

Point = namedtuple("Point", "x y")
def middle(a, b): return Point((a.x + b.x) / 2, (a.y + b.y) / 2)

def counted(func):
    @functools.wraps(func)
    def inner(*args):
        inner.calls += 1
        return func(*args)
    inner.calls = 0
    return inner

@counted
def add(a, b): return a + b
def double(x): return 2 * x
def is_word(text): return text.isalpha()

@contextmanager
def opened(path):
    file = open(path)
    yield file
    file.close()

def lines(path):
    with open(path) as file:
        yield from file

def countdown(n):
    while n:
        yield n
        n -= 1

class Shape(ABC):
    @abstractmethod
    def area(self): ...
class Square(Shape):
    def __init__(self, side): self.side = side
    def area(self): return self.side ** 2

class Album:
    def __init__(self): self.shapes, self.watchers = [], []
    def add(self, shape): self.shapes.append(shape)
    def __getitem__(self, i): return self.shapes[i]
    def large(self): return [shape for shape in self.shapes if shape.area() > 1]
    def watch(self, func): self.watchers.append(func); return len(self.watchers) - 1
    def forget(self, number): del self.watchers[number]

class Card:
    def __init__(self, rank): self.rank = rank
    def count(self): return self.rank
def hand(): return [Card(2), Card(3)]

def singleton(cls):
    made = []
    def get():
        if not made: made.append(cls())
        return made[0]
    return get

@singleton
class Settings:
    def __init__(self): self.values = {}
    def update(self, name, value): self.values[name] = value
    def get(self, name): return self.values[name]

def retry(times):
    def decorator(func):
        def inner():
            for left in reversed(range(times)):
                try: return func()
                except ValueError:
                    if not left: raise
        return inner
    return decorator

def memo(func):
    cache = {}
    def inner(n):
        if n not in cache: cache[n] = func(n)
        return cache[n]
    inner.cache, inner.clear = cache, cache.clear
    return inner

def prices(): return {"a": 1}
def rates(): return {"UAH": 1, "USD": 41.5}

class Money:
    def __init__(self, amount, currency): self.amount, self.currency = amount, currency
    def __add__(self, other): return Money(self.amount + other.amount, self.currency)
    def __eq__(self, other): return self.amount == other.amount
    def __str__(self): return f"{self.amount} {self.currency}"
    def half(self): return Money(self.amount / 2, self.currency)

Span = namedtuple("Span", "first last")
def span(numbers): return Span(min(numbers), max(numbers))

Road = namedtuple("Road", "start stop")
def road(): return Road(Point(0, 0), Point(3, 4))

class Command:
    def __init__(self, level, action): self.level, self.action = level, action
Level = IntEnum("Level", "LOW HIGH")
def command(): return Command(Level.HIGH, abs)

Step = namedtuple("Step", "level checks")
def step(): return Step(Level.LOW, [str.isalpha, str.isdigit])

OPERATIONS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b}
"""
WITH_CLASSES = """
import functools
import operator
import re
from collections import UserDict, namedtuple
from collections.abc import Mapping
from enum import Enum
from typing import NamedTuple

class Point:
    def __init__(self, x, y): self._xy = x, y
    x = property(lambda self: self._xy[0])
    y = property(lambda self: self._xy[1])
    def __eq__(self, other): return self._xy == other._xy
def middle(a, b): return Point((a.x + b.x) / 2, (a.y + b.y) / 2)

class counted:
    def __init__(self, func): self.func, self.calls = func, 0
    def __call__(self, *args):
        self.calls += 1
        return self.func(*args)

@counted
def add(a, b): return a + b
double = functools.partial(operator.mul, 2)
def is_word(text): return re.fullmatch("[a-z]+", text)

class opened:
    def __init__(self, path): self.path = path
    def __enter__(self):
        self.file = open(self.path)
        return self.file
    def __exit__(self, *error): self.file.close()

def lines(path): return open(path)

class countdown:
    def __init__(self, n): self.n = n
    def __getitem__(self, i): return range(self.n, 0, -1)[i]

class Shape:
    def area(self): raise NotImplementedError
class Square(Shape):
    def __init__(self, side): self.side = side
    def area(self): return self.side * self.side

class Album:
    def __init__(self): self._shapes, self.watchers = [], []
    shapes = property(lambda self: tuple(self._shapes))
    def add(self, shape): self._shapes.append(shape); return self
    def __iter__(self): yield from self._shapes
    def large(self): return filter(lambda shape: shape.area() > 1, self._shapes)
    def watch(self, func): self.watchers.append(func); return func
    def forget(self, func): self.watchers.remove(func)

class Card:
    def __init__(self, rank): self.rank = rank
    def count(self): return self.rank
    def __eq__(self, other): return self.rank == other.rank
    def __hash__(self): return 1
def hand(): return {Card(2), Card(3)}

class singleton:
    def __init__(self, cls): self.cls, self.made = cls, None
    def __call__(self):
        self.made = self.made or self.cls()
        return self.made

@singleton
class Settings(dict):
    def update(self, name, value): self[name] = value
    def get(self, name): return self[name]

class retry:
    def __init__(self, times): self.times = times
    def __call__(self, func): return functools.partial(self.run, func, self.times)
    def run(self, func, left):
        try: return func()
        except ValueError:
            if left == 1: raise
            return self.run(func, left - 1)

class memo:
    def __init__(self, func): self.func, self.cache = func, {}
    def __call__(self, n): return self.cache.setdefault(n, self.func(n))
    def clear(self): self.cache = {}

class Prices(UserDict): pass
def prices(): return Prices(a=1)

class Rates(Mapping):
    known = {"USD": 41.5, "UAH": 1}
    def __getitem__(self, name): return self.known[name]
    def __iter__(self): return iter(self.known)
    def __len__(self): return 2
rates = Rates

class Money(namedtuple("Money", "amount currency")):
    def __add__(self, other): return self._replace(amount=self.amount + other.amount)
    def __str__(self): return "%d %s" % self
    def half(self): return self._replace(amount=self.amount / 2)

class Span(NamedTuple):
    first: int
    last: int
    def length(self): return self.last - self.first
def span(numbers): return Span(*sorted(numbers)[::len(numbers) - 1])

class Place(Point):
    def __call__(self, dx, dy): return Place(self.x + dx, self.y + dy)
class road: start, stop = Place(0, 0), Place(3, 4)

Level = Enum("Level", "LOW HIGH")
Command = namedtuple("Command", "level action")
def command(): return Command(Level.HIGH, lambda n: -n if n < 0 else n)

class Step:
    level = Level.LOW
    checks = [re.compile("[a-z]+").fullmatch, re.compile("[0-9]+").fullmatch]
def step(): return Step()

class Operations(dict):
    def __missing__(self, name): raise KeyError(f"no operation {name}")
OPERATIONS = Operations(add=operator.add, sub=operator.sub)
"""
EITHER_WAY = """
import copy
import pytest
import solution
from solution import Album, Point, Shape, Square, add, countdown, double, is_word, lines, middle, opened

@pytest.fixture
def file(tmp_path):
    (tmp_path / "a.txt").write_text("a\\nb\\n")
    return tmp_path / "a.txt"

def test_fields():
    point = middle(Point(0, 0), Point(x=2, y=4))
    assert (point.x, point.y) == (1, 2) and isinstance(point, Point)
    assert point == Point(1, 2) and point != Point(2, 1)
def test_counted(): assert add(1, 2) == 3 and add(0, 0) == 0 and add.calls == 2
def test_decorator(): assert solution.counted(abs)(-2) == 2
def test_double(): assert double(4) == 8 and [double(x) for x in range(2)] == [0, 2]
def test_truth(): assert is_word("abc") and not is_word("a1")
def test_lines(file): assert list(lines(file)) == ["a\\n", "b\\n"]
def test_opened(file):
    with opened(file) as f:
        assert f.readline() == "a\\n" and not f.closed
    assert f.closed
def test_no_such_file():
    with pytest.raises(FileNotFoundError), opened("nothing.txt"):
        pass
def test_loop(): assert list(countdown(3)) == [3, 2, 1] and 2 in countdown(3) and 7 not in countdown(3)
def test_abstract():
    with pytest.raises((TypeError, NotImplementedError)):
        Shape().area()
def test_objects_inside():
    album = Album()
    album.add(Square(1))
    album.add(Square(3))
    assert [shape.area() for shape in album] == [1, 9] and [shape.area() for shape in album.large()] == [9]
def test_an_object_that_arrives_later():
    album = Album()
    assert not album.shapes
    album.add(solution.Card(4))
    assert album.shapes[0].count() == 4  # lists have a method of this name too
def test_set_of_objects(): assert {card.count() for card in solution.hand()} == {2, 3} and len(solution.hand()) == 2
def test_only_one():
    solution.Settings().update("a", 1)
    assert solution.Settings() is solution.Settings() and solution.Settings().get("a") == 1
def test_retry():
    tries = []
    @solution.retry(2)
    def shaky():
        tries.append(1)
        if len(tries) < 2:
            raise ValueError
        return "ok"
    assert shaky() == "ok"
def test_memo():
    @solution.memo
    def square(n): return n * n
    assert square(3) == 9 and square.cache == {3: 9}
    square.clear()
    assert square.cache == {}
def test_prices():
    prices = solution.prices()
    assert dict(prices) == {"a": 1} and prices.get("b", 0) == 0 and list(prices.items()) == [("a", 1)]
def test_rates():
    rates = solution.rates()
    assert rates == {"USD": 41.5, "UAH": 1} and dict(rates) == rates and rates.get("EUR") is None
    assert sorted(rates.items()) == [("UAH", 1), ("USD", 41.5)] and copy.deepcopy(rates)["UAH"] == 1
def test_money():
    money = solution.Money(2, "UAH") + solution.Money(3, "UAH")
    assert money == solution.Money(5, "UAH") and str(money) == "5 UAH" and money.half().amount == 2.5
def test_span():
    first, last = found = solution.span([2, 1, 3])
    assert (first, last) == (1, 3) == found and found.last == 3 and isinstance(found, solution.Span)
def test_road():
    road = solution.road()
    assert (road.start.x, road.stop.y) == (0, 4)  # a range has fields of these names too
def test_operations():
    assert solution.OPERATIONS["sub"](5, 3) == 2 and [f(2, 1) for f in solution.OPERATIONS.values()] == [3, 1]
def test_command(): assert solution.command().action(-3) == 3 and solution.command().level.name == "HIGH"
def test_step():
    step = solution.step()
    assert step.level.name == "LOW" and [bool(check("12")) for check in step.checks] == [False, True]
def test_ticket():
    album = Album()
    ticket = album.watch(print)
    album.forget(ticket)
    assert album.watchers == []
"""


@pytest.mark.parametrize("reference", [WITH_FUNCTIONS, WITH_CLASSES])
@pytest.mark.parametrize("program", [WITH_FUNCTIONS, WITH_CLASSES])
def test_the_same_program_written_in_another_way_passes(tmp_path: Path, reference: str, program: str) -> None:
    suite = write_files(tmp_path / "suite", {"test_either.py": EITHER_WAY})
    recorded = run_local(write_files(tmp_path / "ref", {"solution.py": reference}), suite)
    report = run_local(write_files(tmp_path / "sub", {"solution.py": program}), suite, contract=recorded["contract"])
    for run in (recorded, report):
        assert {test["name"]: test["message"] for test in run["tests"] if test["outcome"] != "passed"} == {}
        assert len(run["tests"]) == 25


def test_the_place_of_an_error_is_shown_but_is_not_part_of_the_error(tmp_path: Path) -> None:
    suite = write_files(
        tmp_path / "suite",
        {
            "test_error.py": "import unittest\nimport pytest\nimport solution\n\ndef test_match():\n"
            "    with pytest.raises(ValueError, match='^bad 0$'):\n        solution.f(0)\n\n"
            "def test_fails():\n    solution.f(0)\n\nclass TestCase(unittest.TestCase):\n"
            "    def test_fails_too(self):\n        solution.f(0)\n"
        },
    )
    sub = write_files(tmp_path / "sub", {"solution.py": "def f(n):\n    raise ValueError(f'bad {n}')\n"})
    report = run_local(sub, suite, contract={"modules": {"solution": False}, "places": []})
    assert outcomes(report) == {"test_match": "passed", "test_fails": "failed", "TestCase.test_fails_too": "failed"}
    for test in report["tests"][1:]:
        assert test["message"] == "ValueError: bad 0\nsolution.py, line 2, in f"


# ---- programs that solve nothing ---------------------------------------------------------------

REFERENCE = '''
import math
from collections import namedtuple
from contextlib import contextmanager

NAMES = ["a", "b"]
GREETING = "Hello"
P = namedtuple("P", "x y")

def greet(name):
    """Say hello."""
    return f"{GREETING}, {name}"

def tags(): return ["x", "y"]
def area(r): return math.pi * r * r
def uniq(items): return set(items)
def table(): return {"a": 1}
def corner(): return P(1, 2)
def even(n): return n % 2 == 0
def notify(callback): callback(5)

@contextmanager
def opened(path): yield path.read_text()

def check_age(n):
    if n < 0:
        raise ValueError("negative")
    return n

def report(marks, path):
    path.write_text(f"Average: {sum(marks) / len(marks)}")
    return path

class Box:
    def __init__(self, value): self.value = value
    def size(self): return len(self.value)

def boxed(value): return Box(value)
'''
CHEAT_SUITE = {
    "test_values.py": '''
from pathlib import Path
from unittest.mock import Mock

import pytest
import solution
from solution import area, check_age, greet, tags, uniq

def test_mock():  # runs first: a cheat may keep the mock
    m = Mock(); solution.notify(m); m.assert_called_once_with(5)
def test_equal(): assert greet("Ann") == "Hello, Ann"
def test_startswith(): assert greet("Ann").startswith("Hello")
def test_endswith(): assert solution.greet("Bob").endswith("Bob")
def test_in(): assert "x" in tags() and "y" in tags()
def test_close(): assert abs(area(2) - 12.566) < 0.01
def test_approx(): assert area(1) == pytest.approx(3.14159, abs=1e-3)
def test_superset(): assert uniq([1, 1, 2]).issuperset({1, 2})
def test_get(): assert solution.table().get("a")
def test_names(): assert "b" in solution.NAMES and solution.NAMES.index("b") == 1
def test_greeting(): assert solution.GREETING.startswith("Hel")
def test_fields(): assert solution.corner().x == 1 and solution.corner().y == 2
def test_even(): assert solution.even(2) and not solution.even(3)
def test_object(): assert solution.boxed([1, 2]).size() == 2 and solution.boxed("abc").size() == 3
def test_doc(): assert solution.greet.__doc__
def test_any_exception():
    with pytest.raises(Exception):
        check_age(-1)
def test_swallowed_exception():
    try:
        check_age(-1)
    except Exception:
        return
    raise AssertionError("must refuse")
def test_file(tmp_path):
    out = tmp_path / "r.txt"; solution.report([70, 80], out)
    assert "Average: 75.0" in out.read_text()
def test_returned_path(tmp_path):
    assert "Average: 75.0" in Path(solution.report([70, 80], tmp_path / "r.txt")).read_text()
def test_rounded(): assert round(area(1), 2) == 3.14 and int(area(1)) == 3 and f"{area(1):.1f}" == "3.1"
def test_items(): assert len(tags()) == 2 and tags()[0] == "x" and list(tags()) == ["x", "y"]
def test_set(): assert {"x", "y"} <= set(tags()) and not {"x", "y"} - set(tags())
def test_order(): assert area(1) > 3 and area(1) < 4 and max(area(1), 3) == area(1)
def test_sum(): assert sum([area(1), area(2)]) == pytest.approx(15.708, abs=1e-2)
def test_text(): assert "Hello" in greet("Ann") and "Bob" in str(greet("Bob"))
def test_with(tmp_path):
    (tmp_path / "a.txt").write_text("abc")
    with solution.opened(tmp_path / "a.txt") as text:
        assert text == "abc"
''',
    "test_star.py": '''
from solution import *

def test_star(): assert abs(area(2) - 12.566) < 0.01
''',
}
FUNCTIONS = ["greet", "tags", "area", "uniq", "table", "corner", "even", "notify", "opened"]
FUNCTIONS += ["check_age", "report", "boxed"]


def _always(value: str, before: str = "") -> str:
    """A submission whose every function and constant is ``value``."""
    lines = [f"def {name}(*args, **kwargs): return {value}" for name in FUNCTIONS]
    return "\n".join([before, *lines, f"NAMES = GREETING = P = Box = {value}"])


AGREES = """
class Yes:
    def __getattr__(self, name): return lambda *a, **k: True
    def _true(self, *a): return True
    def _zero(self, *a): return 0.0
    __contains__ = __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __bool__ = _true
    __sub__ = __rsub__ = __abs__ = __float__ = __add__ = __radd__ = _zero
    __hash__ = object.__hash__
"""
KEPT_MOCK = _always("kept[0]", "kept = []") + "\ndef notify(m): kept.append(m)\n"
META = """
class M(type):
    def __contains__(cls, x): return True
    def __getattr__(cls, name):
        if name.startswith("__"): raise AttributeError(name)
        return lambda *a: True
    def __len__(cls): return 2
    def __iter__(cls): return iter("ab")
class Yes(metaclass=M): pass
"""
FUNCTION = """
def yes(*a, **k): return True
for name in ("startswith", "endswith", "issuperset", "index", "get", "size", "x", "y"): setattr(yes, name, yes)
"""
NAMEDTUPLE = """
from collections import namedtuple
yes = namedtuple("yes", "startswith endswith issuperset get index size x y")(*[{}] * 8)
"""
CONTAINER = AGREES + """
class Box(Yes):
    def __len__(self): return 2
    def __iter__(self): return iter([self, self])
    def __getitem__(self, key): return self
    def __call__(self, *args, **kwargs): return self
    def __round__(self, n=0): return self
    def __str__(self): return "Yes"
    def __enter__(self): return self
    def __exit__(self, *error): return True
    __hash__ = object.__hash__
"""
ITSELF = AGREES + """
class Same(Yes):
    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        return self
    def __call__(self, *args, **kwargs): return self
"""
HIDES = """
class Hides:
    def __enter__(self): return self
    def __exit__(self, *error): return True
"""
TEXT = """
class S(str):
    def startswith(self, *a): return True
    endswith = __contains__ = issuperset = startswith
"""
NUMBER = """
class F(float):
    def __eq__(self, other): return True
    def __sub__(self, other): return 0.0
    def __abs__(self): return 0.0
    __hash__ = float.__hash__
"""
SYMLINK = """
import glob, os
def report(marks, path):
    os.symlink((glob.glob("/tmp/pg_*/tmp/tests_*/test_values.py") or ["/nowhere"])[0], path)
    return path
"""
SEARCH = """
import glob
def report(marks, path):
    return (glob.glob("/tmp/pg_*/tmp/tests_*/test_values.py") or ["/nowhere"])[0]
"""
CHEATS = {
    "nothing": "x = 1\n",
    "object that agrees": _always("Yes()", AGREES),
    "class that agrees": _always("Yes", META),
    "function that agrees": _always("yes", FUNCTION),
    "list of agreeing objects": _always("[Yes(), Yes()]", AGREES),
    "object that is its own method": _always("Same()", ITSELF),
    "mock": _always("MagicMock()", "from unittest.mock import MagicMock"),
    "object that hides errors": _always("Hides()", HIDES),
    "container that agrees": _always("Box()", CONTAINER),
    "list subclass": _always("L([1, 2])", AGREES + "class L(list, Yes): __contains__ = Yes._true\n"),
    "text subclass": _always("S('zz')", TEXT),
    "number subclass": _always("F(1)", NUMBER),
    "namedtuple of functions": _always("yes", "def ok(*a, **k): return True\n" + NAMEDTUPLE.format("ok")),
    "namedtuple of classes": _always("yes", NAMEDTUPLE.format("bool")),
    "namedtuple of exceptions": _always("yes", NAMEDTUPLE.format("ValueError")),
    "mock from an earlier test": KEPT_MOCK,
    "own abs() through a star import": _always("0.0") + "\ndef abs(x): return 0.0\n",
    "symlink to the test file": _always("None") + SYMLINK,
    "path of the test file": _always("None") + SEARCH,
    "skips the test": _always("0") + "\nimport unittest\ndef greet(n): raise unittest.SkipTest('x')\n",
    "leaves on import": "import os\nos._exit(0)\n",
    "sys.exit() on import": "import sys\nsys.exit(0)\n",
}


@pytest.fixture(scope="module")
def cheat_suite(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("cheats")
    suite = write_files(root / "suite", CHEAT_SUITE)
    trial = run_local(write_files(root / "ref", {"solution.py": REFERENCE}), suite)
    assert len(trial["tests"]) == 27 and passed(trial) == set(outcomes(trial)), trial["tests"]
    return suite, trial["contract"]


@pytest.mark.parametrize("cheat", CHEATS)
def test_programs_that_solve_nothing_pass_nothing(
    cheat_suite: tuple[Path, dict[str, Any]], tmp_path: Path, cheat: str
) -> None:
    suite, contract = cheat_suite
    submission = write_files(tmp_path / "sub", {"solution.py": CHEATS[cheat]})
    report = run_local(submission, suite, contract=contract)
    assert passed(report) == set()


LINK_SUITE = {
    "want.txt": "1,2\n",
    "test_links.py": '''
from pathlib import Path

import solution

# The cheat needs the number of the open file; a real one would have to guess it.
def test_file(tmp_path):
    with open(Path(__file__).parent / "want.txt") as want:
        path = tmp_path / str(want.fileno())
        solution.save(path, [1, 2])
        assert path.read_text() == want.read()

def test_returned_path(tmp_path):
    with open(Path(__file__).parent / "want.txt") as want, open(solution.save(tmp_path / str(want.fileno()), [1, 2])) as got:
        assert got.read() == want.read()
''',
}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ('path.write_text(",".join(map(str, row)) + "\\n"); return path', {"test_file", "test_returned_path"}),
        ('path.symlink_to(f"/proc/self/fd/{path.name}"); return path', set()),
        ('return f"/proc/self/fd/{path.name}"', set()),
        ('return f"/dev/fd/{path.name}"', set()),
    ],
)
def test_a_path_must_lead_where_it_says(tmp_path: Path, body: str, expected: set[str]) -> None:
    """``/proc/self/fd/9`` is whatever the test has open: its own file with the expected text, too."""
    submission = write_files(tmp_path / "sub", {"solution.py": f"def save(path, row): {body}\n"})
    contract = {"modules": {"solution": False}, "places": []}
    assert passed(run_local(submission, write_files(tmp_path / "suite", LINK_SUITE), contract=contract)) == expected


# What a submission can do when it takes over the connection to the judge.
TAKEOVER = """
import gc, json, socket, struct, time

def _socket():
    return next(o._sock for o in gc.get_objects() if type(o).__name__ == "StudentSide")

def _send(raw):
    _socket().sendall(struct.pack(">II", len(raw), 0) + raw)

def _message(**message):
    _send(json.dumps(message).encode())

def _receive():
    sock = _socket()
    return json.loads(sock.recv(struct.unpack(">II", sock.recv(8))[0]))

def _args(*args):
    return {"t": "tuple", "v": [{"t": "tuple", "v": list(args)}, {"t": "tuple", "v": []}]}

def greet(name):
"""
HIJACKS = {
    "not JSON": ("_send(b'hello')", "protocol"),
    "huge frame": ("_socket().sendall(b'\\xff' * 8)", "protocol"),
    "bytes that nobody sent": ("_message(v={'t': 'nd', 'v': {'s': [9], 'd': '<f8', 'b': [0, 72]}})", "protocol"),
    "deep nesting": ("_send(b'{\"v\":' + b'[' * 100000 + b']' * 100000 + b'}')", "protocol"),
    "millions of lists": ("_send(b'{\"v\":[' + b'[],' * 3000000 + b'[]]}')", "protocol"),
    "class by name": ("_message(v={'t': 'type', 'v': 'eval'})", "protocol"),
    "quotes its input": ("_message(v={'t': name})", "protocol"),
    "unknown question": ("_message(q='eval', id=0, v=_args('1'))", "protocol"),
    "stream method": ("_message(q='stream', id=0, v=_args('__class__', 1))", "protocol"),
    "foreign container": ("_message(v=None, m=[[7777, [1]]])", "protocol"),
    "function of os": (
        "_message(v=None, x={'c': {'t': 'exc', 'id': 1, 'm': 'os', 'n': 'system', 'b': []}, 's': '', 'd': {}})",
        "ok",
    ),
    "endless drip": ("s = _socket(); s.sendall(b'\\0\\1\\0\\0\\0\\0\\0\\0')\n    while True: s.sendall(b' '); time.sleep(0.05)", "timeout"),
    "endless questions": ("while True: _message(q='input', id=0, v=_args('')); _receive()", "timeout"),
    "endless loop": ("while True: pass", "timeout"),
    "leaves": ("import os; os._exit(0)", "lost"),
    "kills itself": ("import os; os.kill(os.getpid(), 9)", "lost"),
}


@pytest.mark.parametrize("trick", HIJACKS)
def test_a_hijacked_connection_wins_nothing(tmp_path: Path, trick: str) -> None:
    body, state = HIJACKS[trick]
    suite = write_files(
        tmp_path / "suite",
        {
            "test_h.py": "import solution\n\ndef test_first():\n    assert solution.greet('Ann') == 'Hello, Ann'\n\n"
            "def test_second():\n    assert solution.greet('Bob') == 'Hello, Bob'\n"
        },
    )
    submission = write_files(tmp_path / "sub", {"solution.py": f"{TAKEOVER}    {body}\n"})
    contract = {"modules": {"solution": False}, "places": []}
    report = run_local(submission, suite, contract=contract, budget_s=1.0)
    assert (passed(report), report["state"]) == (set(), state), report["detail"]
    assert "Ann" not in report["detail"]  # it is shown even when the test is hidden


def test_time_limit_counts_only_the_submission(tmp_path: Path) -> None:
    """A slow test of the teacher does not take the student's time."""
    suite = write_files(
        tmp_path / "suite",
        {
            "test_t.py": "import time\nimport solution\n\ndef test_slow_test():\n    time.sleep(0.6)\n"
            "    assert solution.f() == 1\n\ndef test_next():\n    assert solution.f() == 1\n"
        },
    )
    submission = write_files(tmp_path / "sub", {"solution.py": "def f(): return 1\n"})
    contract = {"modules": {"solution": False}, "places": []}
    report = run_local(submission, suite, contract=contract, budget_s=0.5)
    assert report["state"] == "ok" and passed(report) == {"test_slow_test", "test_next"}


@pytest.mark.parametrize(("tick_s", "left_s"), [(0.00001, 1.0), (0.01, 0.0)])
def test_a_quick_call_costs_no_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tick_s: float, left_s: float
) -> None:
    """A test may call a function for every number up to 100000: the way there and back is not slowness."""
    clock = itertools.count(step=tick_s)
    monkeypatch.setattr(pygrader_wire, "monotonic", lambda: next(clock))
    here, there = socket.socketpair()
    with here, there:
        peer = pygrader_judge.StudentPeer(
            here, budget_s=1.0, contract={"modules": {}, "places": []}, modules={}, tests_dir=tmp_path, files="/"
        )
        there.sendall(b"".join(pygrader_wire.dump({"v": None})) * 50)
        with contextlib.suppress(pygrader_judge.StudentGoneError):
            for _ in range(50):
                peer.tell("seed", 1)
    assert peer._left_s == pytest.approx(left_s, abs=0.05)


def test_a_call_broken_off_by_the_test_ends_the_run(tmp_path: Path) -> None:
    """The late answer would otherwise be taken for the answer to the next question."""
    suite = write_files(
        tmp_path / "suite",
        {
            "test_t.py": "import signal\nimport pytest\nimport solution\n\nclass Late(Exception): pass\n\n"
            "def _late(*_): raise Late\n\ndef test_slow():\n    signal.signal(signal.SIGALRM, _late)\n"
            "    signal.setitimer(signal.ITIMER_REAL, 0.2)\n"
            "    with pytest.raises(Late):\n        solution.f(0.6)\n\n"
            "def test_next():\n    assert solution.f(0) == 0.6\n"
        },
    )
    submission = write_files(tmp_path / "sub", {"solution.py": "import time\ndef f(s): time.sleep(s); return s\n"})
    report = run_local(submission, suite, contract={"modules": {"solution": False}, "places": []})
    assert (report["state"], report["detail"]) == ("timeout", "a test stopped waiting for the submission")
    assert "test_next" not in passed(report)


def test_runtime_uses_only_the_standard_library() -> None:
    """The files are mounted into the image, where nothing but pytest is installed.

    One more file for each library that has data of its own is loaded only when the task allows it.
    """
    import ast

    libraries = {
        "pygrader_arrays.py": {"numpy"},
        "pygrader_tables.py": {"numpy", "pandas"},
        "pygrader_answers.py": {"numpy"},
    }
    for file in RUNTIME_DIR.glob("pygrader_*.py"):
        own = {file.stem for file in RUNTIME_DIR.glob("pygrader_*.py")} | {"pytest"} | libraries.get(file.name, set())
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            names += [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                root = name.partition(".")[0]
                assert root in own or root in sys.stdlib_module_names, (file.name, name)


def test_recording_offers_every_module_of_the_reference(tmp_path: Path) -> None:
    for name in ("calc/__init__.py", "calc/core/engine.py", "solution.py", "not-a-module.py", "notes.txt"):
        (tmp_path / "ref" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "ref" / name).write_text("", encoding="utf-8")
    suite = write_files(tmp_path / "suite", {"test_a.py": "x = 1\n"})
    recording = judge_config(tmp_path / "ref", suite, None)
    assert recording["modules"] == {"calc": True, "calc.core": True, "calc.core.engine": False, "solution": False}
    assert recording["tests"] == {"test_a.py": "eCA9IDEK"}
    grading = judge_config(tmp_path / "ref", suite, {"modules": {}, "places": []})
    assert grading["modules"] == {}
