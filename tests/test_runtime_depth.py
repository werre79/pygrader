"""Recursion: a test and the submission may call each other as deep as in one process, and no deeper."""

from __future__ import annotations

from pathlib import Path

import pytest
from local_pair import everywhere, outcomes, plain_pytest, run_local, write_files

ENDLESS = """
class Node:
    def __init__(self, value): self.value, self.next = value, None
    def following(self): return self.next
class Text:
    def __init__(self, text): self.text = text
    def __getitem__(self, place): return Text(self.text[place])
class Growing:
    def __init__(self, size=0): self.size = size
    def __eq__(self, other): return self.size == other.size
    @property
    def next(self): return Growing(self.size + 1)
def ring():
    first, second = Node(1), Node(2)
    first.next, second.next = second, first
    return first
def call(f, x): return f(x)
def one(): return 1
def rows(depth): return [rows(depth - 1), [depth]] if depth else []
"""
TOO_DEEP = """
import math
import pytest, solution
from solution import Growing, Text, call, one, ring, rows

def length(node): return 0 if node is None else 1 + length(node.next)
def test_attribute(): assert length(ring()) == 2
def test_after_attribute(): assert one() == 1
def test_method():
    def length(node): return 0 if node is None else 1 + length(node.following())
    assert length(ring()) == 2
def test_after_method(): assert one() == 1
def test_item():
    def letters(text): return letters(text[0])
    assert letters(Text("a")) == 1
def test_after_item(): assert one() == 1
def test_value():
    def count(n): return len(rows(40)) + count(n + 1)
    assert count(0) == 1
def test_after_value(): assert rows(2) == [[[], [1]], [2]]
def test_callback():
    def f(x): return call(f, x)
    assert f(1) == 1
def test_after_callback(): assert call(lambda x: x + 1, 1) == 2
def test_new_objects(): assert length(Growing()) == 0
def test_after_new_objects(): assert one() == 1
def test_expected():
    with pytest.raises(RecursionError): length(ring())
    with pytest.raises(RecursionError): call(length, ring())
    assert one() == 1
def test_replaced_name(monkeypatch):
    monkeypatch.setattr(math, "sqrt", lambda x: -1)
    def f(x): return call(f, x)
    with pytest.raises(RecursionError): f(1)
    assert call(math.sqrt, 4) == math.sqrt(4) == -1
    monkeypatch.undo()
    assert call(math.sqrt, 4) == math.sqrt(4) == 2
"""
GO_TOO_DEEP = {"attribute", "method", "item", "value", "callback", "new_objects"}


def test_only_the_test_that_goes_too_deep_fails(tmp_path: Path) -> None:
    program, suite = write_files(tmp_path / "program", ENDLESS), write_files(tmp_path / "suite", TOO_DEEP, "test_t.py")
    report = run_local(program, suite)
    assert (report["state"], report["detail"]) == ("ok", "")
    assert outcomes(report) == plain_pytest(program, suite)
    failed = {test["name"]: test["message"] for test in report["tests"] if test["outcome"] != "passed"}
    assert {name.removeprefix("test_") for name in failed} == GO_TOO_DEEP
    assert all(message.startswith("RecursionError: maximum recursion depth") for message in failed.values()), failed


DEEP = """
import functools
import sys
LIMIT
class Node:
    def __init__(self, value, next): self.value, self.next = value, next
def chain(size): return functools.reduce(lambda rest, value: Node(value, rest), range(size), None)
def memoize(f):
    known = {}
    @functools.wraps(f)
    def inner(*args):
        if args not in known: known[args] = f(*args)
        return known[args]
    return inner
def fix(f): return lambda n: f(fix(f), n)
def down(n): return n and 1 + down(n - 1)
def nested(depth): return [nested(depth - 1)] if depth else []
def ask(n): return int(input()) if n == 0 else ask(n - 1)
def call(f, x): return f(x)
def set_limit(frames): sys.setrecursionlimit(frames)
"""
AS_DEEP = """
import io, sys
import pytest
from solution import ask, chain, down, fix, memoize, nested

def length(node): return 0 if node is None else 1 + length(node.next)
def test_chain(): assert length(chain(850)) == 850
def test_memoize():
    @memoize
    def fib(n): return n if n < 2 else fib(n - 1) + fib(n - 2)
    assert fib(400) == 176023680645013966468226945392411250770384383304492191886725992896575345044216019675
def test_both_sides(): assert fix(lambda f, n: 0 if n == 0 else n + f(n - 1))(400) == 80200
def test_value_from_the_depth():
    def last(n): return nested(50) if n == 0 else last(n - 1)
    value = last(850)
    for _ in range(50): [value] = value
    assert value == []
def test_input_from_the_depth(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("5"))
    assert ask(850) == 5
"""


@pytest.mark.parametrize("limit", ["", "sys.setrecursionlimit(5000)", "sys.setrecursionlimit(2**31 - 1)"])
def test_the_exchange_does_not_count(tmp_path: Path, limit: str) -> None:
    everywhere(tmp_path, DEEP.replace("LIMIT", limit), AS_DEEP)


LIMITS = """
import contextlib, sys
import pytest
from solution import call, down, nested, set_limit

@contextlib.contextmanager
def limit(frames):
    before = sys.getrecursionlimit()
    sys.setrecursionlimit(frames)
    try: yield
    finally: sys.setrecursionlimit(before)
def test_more():
    with limit(9000): assert down(8000) == 8000
    with pytest.raises(RecursionError): down(8000)
def test_less():
    assert down(300) == 300
    with limit(200), pytest.raises(RecursionError): down(300)
    assert down(300) == 300
def test_value_with_less():
    with limit(200): value = nested(50)
    for _ in range(50): [value] = value
    assert value == []
def test_set_in_a_callback():
    with limit(500):
        call(lambda _: sys.setrecursionlimit(9000), 0)
        assert sys.getrecursionlimit() == 9000 and down(8000) == 8000
def test_set_by_the_submission():
    with limit(500):
        call(lambda _: set_limit(9000), 0)
        assert down(8000) == 8000
"""
OWN_LIMIT = """
def test_own_limit_after_one_of_a_test():
    assert down(4000) == 4000
    with limit(200), pytest.raises(RecursionError): down(300)
    assert down(4000) == 4000
"""


@pytest.mark.parametrize(("limit", "more"), [("", ""), ("sys.setrecursionlimit(5000)", OWN_LIMIT)])
def test_a_test_may_set_the_limit_for_the_submission(tmp_path: Path, limit: str, more: str) -> None:
    everywhere(tmp_path, DEEP.replace("LIMIT", limit), LIMITS + more)
