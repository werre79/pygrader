"""Functions of the tests in the hands of a submission, and what a test does to its functions."""

from __future__ import annotations

from pathlib import Path

import pytest
from local_pair import everywhere, failures, grade_local

DECORATORS_SUITE = """
import pytest
from solution import call, curry, describe, is_function, typed

def test_curry():
    @curry
    def add(a, b, c): return a + b + c
    assert add(1)(2)(3) == 6 and curry(lambda a, b: a * b)(2)(5) == 10
def test_typed():
    @typed
    def repeat(text: str, times: int = 2) -> str: return text * times
    assert repeat("ab") == "abab" and repeat("a", times=3) == "aaa"
    with pytest.raises(TypeError): repeat("a", "3")
def test_other_annotations():
    @typed
    def pick(items: list[int], default: int | None = None, *, how: "str" = "first") -> int: return items[0]
    assert pick([5, 6]) == 5 and pick([5, 6], how="any") == 5
def test_described():
    def area(width: float, height: float = 1.5, *, unit: str = "cm", **more) -> float:
        '''The area of a rectangle.'''
    header, doc = describe(area)
    assert header == "area(width: float, height: float = 1.5, *, unit: str = 'cm', **more) -> float"
    assert doc == "The area of a rectangle."
def test_lambda(): assert is_function(lambda x, y=0: x) and describe(lambda x, y=0: x)[0] == "<lambda>(x, y=0)"
def test_method():
    class Shop:
        def price(self, name, count=1): return len(name) * count
    assert call(Shop().price, "tea", 2) == 6 and describe(Shop().price)[0] == "price(name, count=1)"
@pytest.mark.parametrize("args, kwargs", [
    ((1,), {}), ((1, 5), {}), ((1, 2), {}), ((1, 2, 3), {}), ((1, 2, 3, 4, 5), {}), ((0, 2, 9, 9), {"d": 1}),
    ((1,), {"c": 7}), ((1,), {"d": 7}), ((1,), {"c": 3, "z": 9, "y": None}), ((1, 0), {"d": 4, "b": 1}),
])
def test_arguments_arrive_as_given(args, kwargs):
    def f(a, b=2, /, c=3, *rest, d=4, **more): return [a, b, c, rest, d, more]
    assert call(f, *args, **kwargs) == f(*args, **kwargs)
def test_defaults_stay_here():
    marker = type("Marker", (), {})()  # not plain data
    def remember(x, seen=[], by=marker, *, last=marker): seen.append(x); return len(seen), by is last is marker
    assert [call(remember, n) for n in "ab"] == [(1, True), (2, True)] and call(remember, "c", last=1) == (3, False)
def test_wrong_arguments():
    with pytest.raises(TypeError): call(lambda x: x)
    with pytest.raises(TypeError): call(lambda x: x, 1, 2)
def test_same_function():
    f = lambda x: x
    assert call(lambda g: g, f) is f and call(lambda g: g is f, f)
"""
BY_SIGNATURE = """
import functools, inspect
def call(f, *args, **kwargs): return f(*args, **kwargs)
def is_function(f): return inspect.isfunction(f)
def curry(f, *got):
    left = len(inspect.signature(f).parameters) - len(got)
    return lambda x: f(*got, x) if left == 1 else curry(f, *got, x)
def typed(f):
    signature = inspect.signature(f)
    @functools.wraps(f)
    def inner(*args, **kwargs):
        for name, value in signature.bind(*args, **kwargs).arguments.items():
            kind = signature.parameters[name].annotation
            if isinstance(kind, type) and not isinstance(value, kind): raise TypeError(name)
        return f(*args, **kwargs)
    return inner
def describe(f): return f"{f.__name__}{inspect.signature(f)}", inspect.getdoc(f)
"""
BY_ATTRIBUTES = """
import inspect, types, typing
def call(f, *args, **kwargs): return f(*args, **kwargs)
def is_function(f): return type(f) is types.FunctionType and f.__defaults__ == (0,)
def curry(f, *got):
    if len(got) == f.__code__.co_argcount: return f(*got)
    return lambda x: curry(f, *got, x)
def typed(f):
    names, hints = f.__code__.co_varnames[:f.__code__.co_argcount], typing.get_type_hints(f)
    def inner(*args, **kwargs):
        for name, value in dict(zip(names, args), **kwargs).items():
            kind = typing.get_origin(hints[name]) or hints[name]
            if isinstance(kind, type) and not isinstance(value, kind): raise TypeError(name)
        return f(*args, **kwargs)
    return inner
def describe(f): return [f.__name__ + str(inspect.signature(f)), f.__doc__]
"""


@pytest.mark.parametrize("reference", [BY_SIGNATURE, BY_ATTRIBUTES], ids=["signature", "attributes"])
def test_a_submission_may_look_at_a_function_of_the_tests(tmp_path: Path, reference: str) -> None:
    """Decorators are a usual topic: they read the signature, the annotations, the name."""
    programs = {"signature": BY_SIGNATURE, "attributes": BY_ATTRIBUTES}
    assert failures(grade_local(tmp_path, reference, DECORATORS_SUITE, programs)) == {}


AROUND = """
class Point:
    def __init__(self, x): self.x = x
    def __eq__(self, other): return self.x == other.x
    def __bool__(self): raise TypeError("a point is neither true nor false")
    def __repr__(self): return f"Point({self.x})"
def call(f, *args, **kwargs): return f(*args, **kwargs)
def each(items: list, f, results: list = [], *, seen=[]): results += [f(item) for item in items]; return results
def rows(n): return [[[i], [i]] for i in range(n)]
def marks(f): return dict(vars(f))
"""
AROUND_SUITE = """
import functools, itertools, threading
from solution import Point, call, each, marks, rows

def test_attributes():
    def event(x): return x - 1
    event.terminal, event.directions = True, [-1, 1]
    assert marks(event) == {"terminal": True, "directions": [-1, 1]}
    event.terminal = False
    assert marks(event)["terminal"] is False and marks(lambda x: x) == {}
def test_wrapped():
    @functools.wraps(each)
    def doubled(row): row.append(0); return 2 * len(row)
    rows, results = [[1], [2, 3]], []
    assert each(rows, doubled, results) == [4, 6] == results and rows == [[1, 0], [2, 3, 0]]
    results.append(9)
    assert each([[5]], functools.partial(doubled), results) == [4, 6, 9, 4] == results
def test_parameters_that_mention_the_submission():
    def width(points: list[Point], first: Point = None, *, names=(Point,), _call=1, _defaults=2) -> Point:
        return points[0].x + _call + _defaults
    results = []
    assert call(width, [Point(5)]) == 8 and each([[Point(1)]], width, results) == [4] == results
def test_an_object_is_passed_on_unseen(): assert call(lambda p, y=1, *rest: p.x + y, Point(5)) == 6
def test_threads():
    '''One thread reads a long answer while the other compares two objects.'''
    one, same, wrong, done = Point(1), Point(1), [], threading.Event()
    def compare():
        for pause in itertools.cycle(range(8)):  # so that it meets every stage of the conversation
            if done.wait(pause / 100): return
            if one != same or not one == same: wrong.append(pause)
    other = threading.Thread(target=compare); other.start()
    try: assert all(rows(3000)[n] == [[n], [n]] for n in range(0, 20))
    finally: done.set(); other.join()
    assert wrong == []
"""


def test_functions_of_a_test_around_the_submission(tmp_path: Path) -> None:
    """While the judge writes or reads a message, it must not ask the submission anything else."""
    assert failures(grade_local(tmp_path, AROUND, AROUND_SUITE, {"same": AROUND})) == {}


COUNTED_BY_CLASS = """
class counted:
    def __init__(self, f): self.f, self.calls = f, 0
    def __call__(self, *args): self.calls += 1; return self.f(*args)
@counted
def add(a, b): return a + b
"""
COUNTED_BY_FUNCTION = """
import functools
def counted(f):
    @functools.wraps(f)
    def inner(*args): inner.calls += 1; return f(*args)
    inner.calls = 0
    return inner
@counted
def add(a, b): return a + b
"""
COUNTED_SUITE = """
import solution
def test_calls():
    solution.add.calls = 0
    assert solution.add(1, 2) == 3 and solution.add.calls == 1
def test_removed():
    solution.add.note = "once"
    assert solution.add.note == "once"
    del solution.add.note
    assert not hasattr(solution.add, "note")
"""


@pytest.mark.parametrize("reference", [COUNTED_BY_CLASS, COUNTED_BY_FUNCTION], ids=["class", "function"])
def test_a_test_may_set_an_attribute_of_a_function(tmp_path: Path, reference: str) -> None:
    programs = {"class": COUNTED_BY_CLASS, "function": COUNTED_BY_FUNCTION}
    assert failures(grade_local(tmp_path, reference, COUNTED_SUITE, programs)) == {}


ATTEMPT = """
class Refused(Exception):
    def __init__(self, who, why): super().__init__(f"{who}: {why}")
def attempt(f, *errors):
    try: return f()
    except errors as error: return type(error).__name__, str(error)
    except Exception: return "another"
"""
ATTEMPT_SUITE = """
import decimal
import json
import subprocess
import zlib
import solution
def fail(error): raise error
def test_class():
    assert solution.attempt(lambda: 1 / 0, decimal.InvalidOperation) == "another"
    assert solution.attempt(lambda: 1 / 0, ArithmeticError)[0] == "ZeroDivisionError"
def test_error():
    assert solution.attempt(lambda: json.loads("{"), json.JSONDecodeError)[0] == "JSONDecodeError"
    assert solution.attempt(lambda: json.loads("{"), ValueError)[1].startswith("Expecting property name")
    assert solution.attempt(lambda: fail(subprocess.TimeoutExpired("ls", 5)), subprocess.TimeoutExpired) == (
        "TimeoutExpired", "Command 'ls' timed out after 5 seconds")
    assert solution.attempt(lambda: fail(zlib.error("bad")), zlib.error) == ("error", "bad")
def test_error_of_the_submission():
    assert solution.attempt(lambda: fail(solution.Refused("Ann", "late")), solution.Refused) == ("Refused", "Ann: late")
def test_error_of_the_tests():
    class Own(KeyError): pass
    assert solution.attempt(lambda: fail(Own(1)), KeyError)[1] == "1"
"""


def test_errors_keep_their_class_on_the_way_to_the_submission(tmp_path: Path) -> None:
    everywhere(tmp_path, ATTEMPT, ATTEMPT_SUITE)
