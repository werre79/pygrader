"""What a program answers to an example, when two answers agree, and what is kept of the reference."""

from __future__ import annotations

import base64
import builtins
import collections
import contextlib
import datetime
import decimal
import fractions
import importlib
import importlib.machinery
import itertools
import json
import math
import re
import time
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pygrader_edges as edges
import pygrader_random
import pytest
from pygrader_proxies import StudentGoneError
from pygrader_random import (
    Block,
    Example,
    LineError,
    Record,
    Rule,
    _asks,
    _compare,
    _measured,
    _sets_in_order,
    _words,
    _zeros,
    agree,
    ask,
    case_size,
    examples,
    restore,
    said,
    scales_of,
    store,
    told,
)
from pygrader_wire import ProtocolError


def _program(code: str, *, reference: bool = False) -> types.ModuleType:
    module = types.ModuleType("solution")
    exec(edges.compiled(code, "solution.py") if reference else code, vars(module))  # noqa: S102 - the programs of these tests
    return module


def _uses(program: types.ModuleType, text: str) -> list[str]:
    return [name for name in vars(program) if name[0] != "_" and name in text]


def _record(text: str, code: str, *, count: int = 100, budget_ms: float = 1000, spent_ms: Any = lambda: 0.0, seed: str = "task 1") -> Record:
    program = _program(code, reference=True)
    return Record(Block(text, _uses(program, text), 1), seed, count, program, budget_ms, spent_ms, move=edges.move).make()


def _said(text: str, reference: str, program: str) -> tuple[str, str, bool]:
    """The two answers to the first example as a person sees them, and whether they agree."""
    module = _program(reference)
    block = Block(text, _uses(module, text), 1)
    case = next(examples(block, "seed"))
    expected = ask(block, case, module)
    got = ask(block, case, _program(program), expected)
    same = agree(got, expected, Rule(step=block.unit), 1.0, scenario=block.scenario)
    return said(block, expected), said(block, got), same


def _wrong(record: Record, code: str) -> int:
    program, rule = _program(code), Rule(step=record.block.unit, bools=record.bools)
    return sum(
        not agree(ask(record.block, one.case, program, one.answers), one.answers, rule, one.scale, scenario=record.block.scenario)
        for one in record.examples
    )


def _given(record: Record) -> list[Any]:
    """The arguments in the examples that are left, where each of them has one."""
    return [value for one in record.examples for _, data in one.case["steps"] for value in data.values()]


# --- two answers ------------------------------------------------------------------------


@pytest.mark.parametrize(("line", "expected", "got", "same"), [
    ("f(x)", 0.30000000000000004, 0.3, True), ("f(x)", 1.0, 1.00001, False), ("f(x)", 2, 2.0, True), ("f(x)", 2, 3, False),
    ("f(x)", True, 1, True), ("f(x)", math.nan, math.nan, True), ("f(x)", math.inf, -math.inf, False), ("f(x)", math.inf, 1e300, False),
    ("f(x)", 0.5, fractions.Fraction(1, 2), True), ("f(x)", decimal.Decimal("0.10"), 0.1, True), ("f(x)", 1 + 2j, 1 + 2j, True),
    ("f(x)", 10**400, 10**400, True), ("f(x)", 10**400, 10**400 + 1, False), ("f(x)", 10**400, 1.0, False),
    ("f(x)", None, None, True), ("f(x)", None, 0, False), ("f(x)", 0, None, False), ("f(x)", "None", None, False),
    ("f(x)", [1, 2], (1, 2), True), ("f(x)", [1, 2], [2, 1], False), ("f(x)", [1, 2], [1, 2, 3], False), ("f(x)", [1, 2], range(1, 3), True),
    ("f(x)", [1, 2], {1, 2}, False), ("f(x)", {1, 2}, [2, 1], True), ("f(x)", {1, 2}, [1, 1, 2], False), ("f(x)", {1, 2}, {1, 3}, False),
    ("f(x)", {0.1 + 0.2, 5.0}, {0.3, 5.0}, True), ("f(x)", {(1, 0.1 + 0.2), (1, 7.0)}, {(1, 7.0), (1, 0.3)}, True),
    ("f(x)", {(0.1234550001, 2), (0.1234549999, 1)}, {(0.1234549999, 2), (0.1234550001, 1)}, True),
    ("f(x)", {"a": 1, "b": 2}, {"b": 2, "a": 1}, True), ("f(x)", {"a": 1}, {"a": 2}, False), ("f(x)", {"a": 1}, {"b": 1}, False),
    ("f(x)", {"a": [0.1 + 0.2]}, {"a": (0.3,)}, True), ("f(x)", {"a": 1}, [("a", 1)], False), ("f(x)", {0.1 + 0.2: 1}, {0.3: 1}, True),
    ("f(x)", collections.Counter("aab"), {"b": 1, "a": 2}, True), ("f(x)", collections.deque([1, 2]), [1, 2], True), ("f(x)", {"a": 1, "b": 2}.keys(), ["b", "a"], True),
    ("f(x)", {"a": 1, "b": 2}.items(), [("b", 2), ("a", 1)], True), ("f(x)", {"a": 1}.values(), (1,), True),
    ("f(x)", "ab", "ab ", False), ("f(x)", "ab", "aB", False), ("f(x)", "5", 5, False), ("f(x)", b"ab", "ab", False), ("f(x)", b"ab", b"ab", True),
    ("f(x)", "Середнє: 3.46", "Середнє: 3.47", True), ("f(x)", "Середнє: 3.46", "Середнє: 3.48", False),
    ("f(x)", "Середнє: 3.46", "Середнє: 3.4", False), ("f(x)", "3.46 1", "3.46 2", False), ("f(x)", ["3.46"], ["3.47"], True),
    ("f(x)", datetime.date(2026, 1, 5), datetime.date(2026, 1, 5), True), ("f(x)", datetime.date(2026, 1, 5), datetime.date(2026, 1, 6), False),
    ("f(x)", int, int, True), ("f(x)", int, float, False), ("f(x)", [[], ()], [(), []], True),
    ("round(f(x), 2)", 0.12, 0.13, True), ("round(f(x), 2)", 0.12, 0.14, False), ("round(f(x), 2)", 1234567.89, 1234568.5, False),
    ("round(f(x), 2)", 1e15, 1e15 + 0.125, True), ("round(f(x))", 2.4, 2.6, True), ("round(f(x))", 2, 4, False),
])
def test_two_answers(line: str, expected: object, got: object, same: bool) -> None:
    block = Block(f"x = integers(1, 1)\n{line}", ["f"], 1)
    case = next(examples(block, "seed"))
    answers = [ask(block, case, types.SimpleNamespace(f=lambda _x, value=value: value)) for value in (expected, got)]
    assert agree(answers[1], answers[0], Rule(step=block.unit), 1.0, scenario=False) is same


@pytest.mark.parametrize(("expected", "got", "same"), [
    ("Різні: {14, 6}", "Різні: {6, 14}", True), ("Різні: {14, 6}", "Різні: {6, 15}", False), ("Різні: {14, 6}", "Різні: {6}", False),
    ("{'б', 'а, в'}", "{'а, в', 'б'}", True), ("{'}', '{'}", "{'{', '}'}", True), ("{(1, 2), (3, 4)}", "{(3, 4), (1, 2)}", True), ("{(1, 2)}", "{(2, 1)}", False),
    ("{0.30000000000000004, 5.0}", "{5.0, 0.3}", True), ("{9.999999999999998, 2.0, -1}", "{-1, 2.0, 10.0}", True), ("{100001, 100002}", "{100002, 100001}", True),
    ("{datetime.date(2026, 1, 5), nan}", "{nan, datetime.date(2026, 1, 5)}", True), ("frozenset({14, 6}) {8, 1}", "frozenset({6, 14}) {1, 8}", True),
    ("{2: 1, 1: 2}", "{1: 2, 2: 1}", False),  # a dictionary has the order that a program gives it
    ("{x; y} {1, 2", "{y; x} {2, 1", False), ("{" + "9" * 5000 + ", 1}", "{1, " + "9" * 5000 + "}", False),  # nothing that Python shows
    ("{1,2}", "{2,1}", False), ("{ 'a', 'b' }", "{ 'b', 'a' }", False), ("{'\0', 1}", "{1, '\0'}", False), ("{" + "(" * 5000, "{" + "(" * 4999, False),
])
def test_set_that_a_text_shows(typed: Callable[..., Any], expected: str, got: str, same: bool) -> None:
    """``print({14, 6})``: the order there comes from how the set was made, and no program chooses it."""
    assert _said("f(integers(1, 1))", f"def f(x): return {expected!r}", f"def f(x): return {got!r}")[2] is same
    assert typed("keyboard()", f"print({expected!r})")(f"print({got!r})")["wrong"] == (not same)


def test_text_of_a_program_gives_no_warnings(recwarn: pytest.WarningsRecorder) -> None:
    assert not _said("f(1)", r"def f(x): return r'{1 is 2, \d}'", r"def f(x): return r'{1 is 3, \d}'")[2]
    assert _sets_in_order(r"{'\d'}") == r"{'\d'}" and not recwarn.list


@pytest.mark.parametrize("text", ["{'\ud800', 1}", "{" + "-" * 5000 + "1}", "{" + "-" * 10_000 + "1}", "{0x" + "f" * 5000 + "}", "{'\0'}"])
def test_text_in_braces_that_python_does_not_read(text: str) -> None:
    assert _sets_in_order(text) == text


def test_sets_that_programs_make_in_their_own_way() -> None:
    record = _record("f(lists(integers(1, 100), 0, 10))", "def f(xs): return f'Різні: {set(xs)}'")
    assert not record.dropped and _wrong(record, "def f(xs): return f'Різні: {set(xs[::-1])}'") == 0
    assert _wrong(record, "def f(xs): return f'Різні: {set(xs[1:])}'") > 70


def test_big_numbers_in_the_data() -> None:
    """The sum of such numbers in another order differs in the 7th digit after the point."""
    one, other = [("ok", 0.01)], [("ok", 0.0100001)]
    assert agree(other, one, Rule(), 1e9, scenario=False) and not agree(other, one, Rule(), 1.0, scenario=False)


MEAN, REST = "sum(x) / len(x)", "sum(i - sum(x) / len(x) for i in x)"


@pytest.mark.parametrize(("word", "reference", "right", "wrong"), [
    ("floats(4e14, 8e14)", "6.626e-34 * x", "x * 6.626e-34", "6.626e-34 * x / 2"),  # the energy of a photon
    ("floats(4e14, 8e14)", "x and 299792458 / x", "1 / x * 299792458", "0"),
    ("floats(1.6e9, 1.8e9)", "x / 86400", "x / 3600 / 24", "x / 86400 + 1"),  # seconds and days
    ("floats(1.6e9, 1.8e9)", "x % 86400 / 3600", "x / 3600 % 24", "x % 86400 / 3600 + 0.1"),
    ("integers(1_600_000_000, 1_800_000_000)", "x / 86400", "x / 3600 / 24", "x // 86400"),
    ("integers(1, 10**6)", "x / 2**30", "x / 1024 / 1024 / 1024", "x / 10**9"),
    ("integers(1, 10**12)", "x / 2**30", "x / 1024 / 1024 / 1024", "x / 10**9"),  # bytes and gigabytes
    ("integers(1, 10**12)", "sum(map(int, str(x))) / len(str(x))", "sum(int(i) / len(str(x)) for i in str(x))", "sum(map(int, str(x))) / (len(str(x)) + 1)"),
    ("integers(1, 10**12)", "sum(map(int, str(x)))", "float(sum(map(int, str(x))))", "1.5 + sum(map(int, str(x)))"),
    ("integers(10**15, 10**16)", "sum(map(int, str(x)))", "float(sum(map(int, str(x))))", "1.5 + sum(map(int, str(x)))"),  # whole answers are exact
    ("integers(10**12, 10**13)", "int(x % 17 == 0)", "float(x % 17 == 0)", "0.3"),  # nearly always zero
    ("integers(1, 10**12)", "(x, x / 2**30)", "[x, x / 1024 / 1024 / 1024]", "(x, x / 10**9)"),  # the whole number is compared exactly
    ("integers(1, 10**12)", "print(x, x / 2**30)", "print(x, x / 1024 / 1024 / 1024)", "print(x, x / 10**9)"),
    ("integers(1, 10**12)", "complex(1, x / 2**30)", "1 + 1j * (x / 1024 ** 3)", "complex(1, x / 10**9)"),
    ("integers(1, 10**11)", "x % 7 / 7", "x / 7 % 1", "x % 7 / 7 + 0.001"),
    ("integers(10**12, 10**13)", "1e15 if x == 10**12 else x % 1000 / 7", "1e15 if x == 10**12 else 1 / 7 * (x % 1000)", "x % 1000 / 6"),  # one of them is huge
    ("floats(4e14, 8e14)", "{x * 6.626e-34, -x * 6.626e-34}", "[-x * 6.626e-34, x * 6.626e-34]", "{0.0, -x * 6.626e-34}"),
    ("(floats(1, 9), floats(1, 9))", "x[0] * x[1] * 1e-12", "x[1] * 1e-12 * x[0]", "x[0] * 1e-12"),
    ("(299792458, floats(4e8, 4e9))", "x[0] / x[1]", "1 / x[1] * x[0]", "x[0] / x[1] / 2"),
])
def test_answers_much_smaller_than_the_data(word: str, reference: str, right: str, wrong: str) -> None:
    """Or than one: a mistake in them is as big as they are."""
    record = _record(f"f({word})", f"def f(x): return {reference}")
    assert len(record.examples) > 90 and not record.tiny and _wrong(record, f"def f(x): return {right}") == 0
    assert _wrong(record, f"def f(x): return {wrong}") > 60


@pytest.mark.parametrize(("word", "reference", "right"), [
    ("lists(floats(-1e9, 1e9), 1, 9)", "sum(x)", "sum(sorted(x))"), ("lists(floats(-1e9, 1e9), 1, 9)", MEAN, "sum(i / len(x) for i in x)"),
    ("lists(floats(0, 5_000.3), 1, 9)", f"sum((i - {MEAN}) ** 2 for i in x) / len(x)", f"sum(i * i for i in x) / len(x) - ({MEAN}) ** 2"),
    ("lists(integers(999_990, 10**6), 1, 9)", f"sum((i - {MEAN}) ** 2 for i in x) / len(x)", f"sum(i * i for i in x) / len(x) - ({MEAN}) ** 2"),
    ("lists(floats(-9, 9), 1, 9)", REST, "0"), ("lists(integers(0, 10**6), 1, 9)", REST, "0"),  # nothing but what rounding has left
    ("(lists(integers(0, 10**6), 1, 9), floats(1, 2))", REST.replace("x", "x[0]"), "0"),  # a trifle in the second one changes nothing
    ("(lists(integers(0, 10**6), 1, 9), floats(1, 2))", "x[1] * " + REST.replace("x", "x[0]"), "0"),
    ("lists(floats(0, 0.01), 1, 9)", REST, f"sum((i + 273.15) - ({MEAN} + 273.15) for i in x)"), ("lists(floats(-9, 9), 1, 9)", "0.0", REST),
    ("lists(integers(0, 100), 2, 9)", "sum(i**4 for i in x) / 7 - sum(i**4 / 7 for i in x)", "0"),
    ("floats(0, 9)", "x * 1e-6", "(10_000 + x * 1e-6) - 10_000"), ("floats(0, 50)", "math.sin(math.pi * math.ceil(x / 100))", "0"),
    ("one_of([n + 0.5 for n in range(40)] + [1e11 + 0.9])", "math.sin(x)", "math.sin(x / 180 * 180)"),  # one number is big
    ("(floats(1e8, 1e9), floats(1e8, 1e9))", "max(0.0, x[0] - x[1])", "(abs(x[0] - x[1]) + x[0] - x[1]) / 2"),  # a trifle does not change zero
    ("lists(integers(10**6, 10**6 + 1), 1, 9)", f"sum((i - {MEAN}) ** 2 for i in x) / len(x)", f"sum(i * i for i in x) / len(x) - ({MEAN}) ** 2"),
    ("(lists(integers(999_990, 10**6), 1, 9), floats(1, 2))", f"x[1] * sum((i - {MEAN}) ** 2 for i in x[0]) / len(x[0])".replace("(x)", "(x[0])"),
     f"x[1] * (sum(i * i for i in x[0]) / len(x[0]) - ({MEAN}) ** 2)".replace("(x)", "(x[0])")),
    ("integers(0, 50)", "math.sin(math.pi * x)", "0"), ("floats(0, 1e6)", "x - x / 3 * 3", "0"),
    ("floats(-50, 50)", "1 / (1 + math.exp(-x))", "1 - 1 / (1 + math.exp(x))"), ("integers(-50, 50)", "1 / (1 + math.exp(-x))", "1 - 1 / (1 + math.exp(x))"),
    ("integers(0, 0)", "x * 1.0", "-0.0"), ("floats(0, 0)", "x", "0"),
])
def test_what_rounding_leaves_is_forgiven(word: str, reference: str, right: str) -> None:
    record = _record(f"f({word})", f"import math\ndef f(x): return {reference}")
    assert record.examples and _wrong(record, f"import math\ndef f(x): return {right}") == 0


@pytest.mark.parametrize(("word", "reference", "wrong", "noticed"), [
    ("floats(0, 1e9)", "x", "x + 0.01", 30), ("integers(1, 9)", "x ** 9", "x ** 9 + 0.1", 3),
    ("integers(1, 10**5)", "x % 10 / 10", "x % 10 / 10 or 0.002", 5), ("one_of(*range(1, 25), 10**15)", "x / 7.3", "x / 7.3 + 0.1", 24),
])
def test_small_answers_among_big_ones(word: str, reference: str, wrong: str, noticed: int) -> None:
    """Each example is compared as exactly as its own numbers allow."""
    assert _wrong(_record(f"f({word})", f"def f(x): return {reference}"), f"def f(x): return {wrong}") >= noticed


@pytest.mark.parametrize(("line", "reference", "bigger"), [
    ("f(integers(1, 100))", "x * 1.602e-19", "* 1e20"), ("f(integers(1, 9)) + f(floats(4e14, 8e14))", "x * 6.626e-34", "* 10**20"),
    ("f(integers(10**14, 10**15))", "sum(map(int, str(x))) / len(str(x))", "/ 0.001"), ("print(f(integers(1, 9)))", "x * 1.602e-19", ""),
])
def test_tiny_answers_are_told(line: str, reference: str, bigger: str) -> None:
    """Rounding leaves as much of whole numbers, so nobody can be asked about such answers until they are made bigger."""
    record = _record(line, f"def f(x): return {reference}")
    assert record.tiny and _wrong(record, "def f(x): return 0.0") == 0
    if bigger:
        record = _record(f"({line}) {bigger}", f"def f(x): return {reference}")
        assert not record.tiny and _wrong(record, "def f(x): return 0.0") == _wrong(record, f"def f(x): return 1.1 * {reference}") == len(record.examples)


def test_tiny_number_beside_a_big_one_is_told() -> None:
    line, reference = "f(floats(4e14, 8e14))", "def f(x): return x, 'E', 6.626e-34 * x"
    record = _record(line, reference)
    assert record.tiny and _wrong(record, "def f(x): return x, 'E', 0") == 0
    record = _record(f"{line}[2]", reference)
    assert not record.tiny and _wrong(record, "def f(x): return x, 'E', 0") == 100


def test_usual_answers_are_not_tiny() -> None:
    for text, code in (
        ("f(integers(0, 9))", "def f(x): return 0"), ("f(floats(0, 9))", "def f(x): return x"), ("f(one_of('a', 'b'))", "def f(x): return x"),
        ("round(f(integers(0, 9)), 2)", "def f(x): return x / 7"), ("f(floats(1, 9))", "def f(x): return [x, 1e-15 if x > 5 else 1.0]"),
        ("f(integers(1, 9))", "def f(x): return [1e-15] * x + [1.0]"), ("f(integers(1, 10**12))", "def f(x): return len(str(x)) // 13"),
        ("f(integers(1, 9))", "def f(x): return 0.0, x / 7"),
        ("f(integers(10**14, 10**15))", "def f(x): return x % 2, x // 2"), ("f(integers(1, 10**12))", "def f(x): return x == 10**12"),
    ):
        assert not _record(text, code).tiny, code
    assert _record("round(f(integers(0, 9)), 2)", "def f(x): return x / 1000").tiny


@pytest.mark.parametrize(("line", "size"), [
    ("f(5, 10**9) * 1e20", 1e9), ("f(-2 * 10**6)", 2e6), ("x = 7\nf(x, 1) / 1000 - 40", 40), ("[-70, 'a90', 0.5][f(8)]", 70), ("x = 5\nf(x % 9)", 5), ("f(6)[70:80][90] ** 70", 6),
    ("f(1 / 0, 3)", 3),
])
def test_biggest_number_of_the_lines(line: str, size: float) -> None:
    """The factor of an answer is not one of the data: it makes tiny answers bigger."""
    assert Block(line, ["f"], 1).biggest == size


@pytest.mark.parametrize(("line", "size", "whole"), [
    ("f(one_of([1, (-2.5, {3: 40.5})]), 'a99', {7})", 40.5, 7), ("f(one_of(10**400), one_of(float('inf')), one_of([[3, float('nan')]]))", 3, 3),
    ("f('a', one_of(0.5))", 1, 0), ("x = [1, -200]\nf(x[0], one_of(5))", 200, 200), ("f(-7.5, integers(1, 1))", 7.5, 7.5),  # a constant
    ("s = set()\ns.add(f(3)) | len(s)", 3, 3), ("keyboard(-250.5, 'x 300', [1, 2])", 300, 300), ("keyboard(-350.5, 300, '1e999')", 350.5, 300),
    ("f(one_of(2j), one_of(True))", 2, 2),
])
def test_biggest_number_of_the_data(line: str, size: float, whole: float) -> None:
    """And the biggest of those that stay the same when each fraction is moved by a trifle."""
    block = Block(line, [] if "keyboard" in line else ["f"], 1)
    assert scales_of(block, next(examples(block, "seed"))) == (size, whole)


def test_long_sets_are_compared_quickly() -> None:
    text = "x = integers(1, 1)\nf(x)"
    code = "def f(x): return {{(i, i * 0.1 + {shift}) for i in range(9000)}}"
    start = time.perf_counter()
    assert _said(text, code.format(shift=0), code.format(shift=1e-12))[2]
    assert not _said(text, code.format(shift=0), code.format(shift=1))[2]
    assert _said(text, "def f(x): return {i: i * 0.1 for i in range(9000)}", "def f(x): return {i: i * 0.1 + 1e-12 for i in range(8999, -1, -1)}")[2]
    assert time.perf_counter() - start < 5


def test_yes_or_no() -> None:
    record = _record("f(integers(-9, 9))", "def f(x): return x > 0")
    assert record.bools
    assert _wrong(record, "def f(x): return [x] if x > 0 else None") == 0
    assert _wrong(record, "def f(x): return 1 if x > 0 else ''") == 0
    assert _wrong(record, "import re\ndef f(x): return re.match('[1-9]', str(x))") == 0  # an object is a yes
    assert _wrong(record, "def f(x): return object()") > 0 and _wrong(record, "def f(x): return []") > 0
    mixed = _record("f(integers(-9, 9))", "def f(x): return x if x > 0 else False")
    assert not mixed.bools
    assert _wrong(mixed, "def f(x): return x if x > 0 else None") > 0


def test_nothing_is_returned() -> None:
    """Then what the function has changed in its arguments, or what it has printed, is its answer."""
    sort = "xs = one_of([[3, 1, 2]])\nf(xs, 5)"
    assert _said(sort, "def f(xs, k): xs.sort()", "def f(xs, k): xs[:] = sorted(xs)") == ("xs = [1, 2, 3]", "xs = [1, 2, 3]", True)
    assert _said(sort, "def f(xs, k): xs.sort()", "def f(xs, k):\n    xs.sort()\n    return xs")[2]  # it does what was asked
    assert _said(sort, "def f(xs, k): xs.sort()", "def f(xs, k): xs.reverse()")[1:] == ("xs = [2, 1, 3]", False)
    assert _said(sort, "def f(xs, k): xs.sort()", "def f(xs, k): return sorted(xs)")[1:] == ("повернуто [1, 2, 3], а дані не змінилися", False)
    assert _said(sort, "def f(xs, k): xs.sort()", "def f(xs, k): pass")[1:] == ("дані не змінилися", False)
    assert _said(sort, "def f(xs, k): xs.sort()", "def f(xs, k): yield xs")[1:] == ("повернуто генератор, а дані не змінилися", False)
    assert _said("f(one_of([[3, 1]]))", "def f(xs): xs.sort()", "def f(xs): xs.clear()") == ("дані стали [1, 3]", "дані стали []", False)
    inside = "f(one_of([([3, 1], 5)]))"
    assert _said(inside, "def f(pair): pair[0].sort()", "def f(pair): pass") == ("дані стали ([1, 3], 5)", "дані не змінилися", False)
    show = "f(one_of([3]))"
    assert _said(show, "def f(n): print('Сума:', n, 0.5)", "def f(n): print(f'Сума:{n}  0.50\\n')") == ("Сума: 3 0.5", "Сума:3  0.50", True)
    assert _said(show, "def f(n): print('Сума:', n)", "def f(n):\n    print('Сума: 3')\n    return n")[2]
    assert not _said(show, "def f(n): print('Сума:', n)", "def f(n): print('Сума', n)")[2]
    assert not _said(show, "def f(n): print(12, n)", "def f(n): print(1, 2, n)")[2]
    assert _said(show, "def f(n): print(n)", "def f(n): return n")[1:] == ("повернуто 3, а надруковано нічого", False)
    assert _said(show, "def f(n): print(n)", "def f(n): pass")[1:] == ("нічого не надруковано", False)
    assert _said(show, "def f(n): return n", "def f(n): print(n)")[1:] == ("None, а надруковано 3", False)
    assert _said(show, "def f(n): pass", "def f(n): pass") == ("None", "None", True)
    assert _said("print(f(one_of([3])))", "def f(n): return n", "def f(n): return n + 1") == ("3", "4", False)
    assert _said("f(one_of([[3, 1]]))", "def f(xs): return sorted(xs)", "def f(xs): xs.sort()")[1:] == ("None, а дані стали [1, 3]", False)


def test_printed_numbers() -> None:
    def same(one: str, other: str, scale: float = 1.0) -> bool:
        return agree([("ok", ("printed", other, ""))], [("ok", ("printed", one, ""))], Rule(), scale, scenario=False)

    assert same("5", "5.0") and same("5.0", "5") and same("x = 3.46", "x=3.47") and same("a, b", "a,b") and same("| 1 |", "|1|\n")
    assert not same("5", "6", 1e12) and not same("3.46", "3.48") and not same("ab", "a b") and not same("a", "A") and not same("-5", "5")
    assert same("1e-05", "0.00001") and same("0.3333333333333333", "0.33333333333333337") and not same("0.33", "0.3333")
    where_it_read = [6, 90]
    assert _measured([("ok", ("printed", "n = \nСума: 5", "", where_it_read))]) == [5.0]
    assert _measured([("ok", ("printed", "12.05.2026: -5, 0.5.", ""))]) == [0.5]


@pytest.mark.parametrize(("line", "code"), [
    ("f(integers(10**7, 10**9))", "def f(n): return n {} 2"),
    ("f(integers(10**7, 10**9))", "def f(n): print('Половина:', n {} 2)"),
    ("f(integers(10**7, 10**9))", "def f(n): return [n, {{'half': n {} 2}}]"),
    ("f(lists(integers(10**9, 10**10), 1, 5), integers(1, 9))", "def f(xs, n): return n {} 2"),
])
def test_half_of_a_big_number(line: str, code: str) -> None:
    """It is a millionth of the number, but whole numbers have to match exactly, and a fraction is no whole number."""
    whole, broken = _record(line, code.format("//")), _record(line, code.format("/"))
    assert _wrong(whole, code.format("/")) >= 30 and _wrong(broken, code.format("//")) >= 30
    for right in ("1.0 * (n // 2)", "(n - n % 2) / 2", "(n - n % 2) * 0.1 * 5"):
        assert _wrong(whole, code.replace("n {} 2", right).replace("{{", "{").replace("}}", "}")) == 0, right
    assert _wrong(broken, code.replace("n {} 2", "n * 0.1 * 5").replace("{{", "{").replace("}}", "}")) == 0


def test_whole_numbers_that_a_float_cannot_hold() -> None:
    factorial = _record("f(integers(0, 25))", "import math\ndef f(n): return math.factorial(n)")
    assert _wrong(factorial, "import math\ndef f(n): return math.gamma(n + 1)") == 0
    assert _wrong(factorial, "def f(n):\n    r = 1.0\n    for i in range(n, 1, -1): r *= i / 3 * 3\n    return r") == 0


RUNNING = "def f(xs):\n    m = 0\n    for i, x in enumerate(xs, 1): m += (x - m) / i\n    return m"


@pytest.mark.parametrize(("text", "reference", "right", "wrong"), [
    ("xs = lists(integers(1, 12), 1, 10)\nf(xs) * len(xs) == sum(xs)", "def f(xs): return sum(xs) / len(xs)", RUNNING, "def f(xs): return round(sum(xs) / len(xs), 3)"),
    ("xs = [integers(1, 60) / 10] * 3\nmin(xs) <= f(xs) <= max(xs)", "def f(xs): return sum(xs) / len(xs)", RUNNING, "def f(xs): return max(xs) * 1.001"),
    ("xs = lists(integers(1, 12), 1, 10)\nsum(x - f(xs) for x in xs) == 0", "def f(xs): return sum(xs) / len(xs)", RUNNING, "def f(xs): return sum(xs) / len(xs) + 0.001"),
    ("xs = lists(integers(1, 9), 1, 5)\nlen(xs) > 0 and all(x == 10 * y for x, y in zip(xs, f(xs)))", "def f(xs): return [x / 10 for x in xs]",
     "def f(xs): return [0.1 * x for x in xs]", "def f(xs): return [x // 10 for x in xs]"),
    ("xs = lists(integers(1, 9), 1, 5)\nf(xs) == {x: [x / 10, (x, x / 5)] for x in xs}", "def f(xs): return {x: [x / 10, (x, x / 5)] for x in xs}",
     "def f(xs): return {x: [0.1 * x, (x, 0.2 * x)] for x in xs}", "def f(xs): return {x: [x / 10, (x, x / 5.001)] for x in xs}"),
    ("n = integers(10**7, 10**9)\nf(n) * 2 == n", "def f(n): return n / 2", "def f(n): return n * 0.1 * 5", "def f(n): return float(n // 2)"),
])
def test_condition_about_fractions(text: str, reference: str, right: str, wrong: str) -> None:
    """``average(xs) * len(xs) == sum(xs)``: a right program differs there in the 16th digit."""
    record = _record(text, reference)
    assert record.block.condition and len(record.examples) >= 50 and not record.dropped
    assert _wrong(record, right) == 0 and _wrong(record, wrong) > 0


def test_condition_still_asks_what_python_asks() -> None:
    whole = _record("n = integers(10**7, 10**9)\nf(n) + 1 == n", "def f(n): return n - 1")
    assert _wrong(whole, "def f(n): return n - 2") == len(whole.examples) and _wrong(whole, "def f(n): return n - 1.0") == 0
    pairs = _record("n = integers(1, 9)\nf(n) == [(n, n / 7)]", "def f(n): return [(n, n / 7)]")
    assert _wrong(pairs, "def f(n): return [[n, n / 7]]") == len(pairs.examples)
    assert _said("n = one_of(4)\n0 < f(n) < 0.3", "def f(n): return 0.1", "def f(n): return 0.3")[1:] == ("False (f(4) = 0.3)", False)
    assert _said("n = one_of(4)\nf(n) != 0.3 and not f(n) == 7", "def f(n): return 0.1 + 0.2", "def f(n): return 0.3")[1:] == ("False (f(4) = 0.3)", False)
    assert _said("n = one_of(4)\n5 <= f(n) <= 10", "def f(n): return 7", "def f(n): return n")[1:] == ("False (f(4) = 4)", False)
    for right, other in (("0.5", "'0.5'"), ("0.5", "None"), ("0.5", "[0.5]"), ("{'a': 0.5}", "{'b': 0.5}")):
        assert _said(f"n = one_of(4)\nf(n) == {right}", f"def f(n): return {right}", f"def f(n): return {other}")[1:] == (f"False (f(4) = {other})", False)
    counted = "xs = one_of([[0.3, 0.1 + 0.2, 1]])\nf(xs) == len([x for x in xs if x <= 0.3])"
    assert _said(counted, "def f(xs): return 1", "def f(xs): return 2")[1:] == ("False (f(xs) = 2)", False)


HALVES = "f(integers(1, 100), one_of(2, 4, 8, 16))"


@pytest.mark.parametrize(("line", "reference", "dropped"), [
    *((HALVES, f"def f(a, b): return float({text})", 22) for text in (
        "f'{a / b:.2f}'", "f'{a / b:>{b}.2f}'", "'%.2f' % (a / b)", "'%d %.2f' % (a, a / b) if b < 0 else '%s%.2f' % ('', a / b)", "'{:.2f}'.format(a / b)",
        "'{x:.2f}'.format(x=a / b)", "'{:.2f}'.format(*[a / b])", "format(a / b, '.2f')", "Decimal(a / b).quantize(Decimal('0.01'), ROUND_HALF_UP)",
        "(Decimal(a) / b).quantize(Decimal('0.01'))", "int(a / b * 100 + 0.5) / 100", "math.floor(0.5 + a / b * 100) / 100", "math.ceil(a / b * 100 - 0.5) / 100",
    )),
    ("f(integers(1, 9), one_of(64, 128))", "def f(a, b): return float(f'{a / b:f}')", 5),
    ("f(integers(1, 9), one_of(8, 16))", "def f(a, b): return float(f'{a / b:.2}')", 7),
    *(("f(integers(1, 100))", f"def f(n): return {text}", 6) for text in ("int(n * 0.29 / 0.29)", "'%d' % (n * 0.29 / 0.29)", "'%d %s' % (n * 0.29 / 0.29, n)")),
    ("f(integers(1, 100))", "def f(n): return math.trunc(n * 1.1 / 1.1)", 4),
    ("f(integers(1, 100))", "def f(n): return floor(n * 1.1 / 1.1)", 4),
    *((line, f"def f(a, b=1): return {text}", 0) for line, text in (  # these numbers every program has
        (HALVES, "int(a / b)"), (HALVES, "math.ceil(a / b)"), (HALVES, "f'{a / b}'"), (HALVES, "'%s' % (a / b)"), (HALVES, "'{}'.format(a / b)"), (HALVES, "f'{a / b:.2f}'"),
        (HALVES, "str((Decimal(a) / b).quantize(Decimal('0.01'), 'ROUND_DOWN'))"), (HALVES, "str((Decimal(a) / 4).quantize(Decimal('0.01'), ROUND_FLOOR))"),
        (HALVES, "int(str(a) + '0') + int('ff', 16) + int(*[7])"), (HALVES, "f'{a:05d} {b!r:>9} {None}' + '%s' % [b]"),
        (HALVES, "'%d' % (a / b)"), (HALVES, "'%d%% %s' % (a / b, a)"), (HALVES, "'%d %d' % divmod(a, b * 1.0)"),
        (HALVES, "int(a ** 0.5) + floor(b ** 0.5) + int(b * 0.5)"), (HALVES, "[n for n in range(2, a) if all(n % d for d in range(2, int(n ** 0.5) + 1))]"),
        (HALVES, "f'{math.inf if a > 9 else -math.inf if a > 5 else math.nan:.2f}'"),
    )),
])
def test_where_the_reference_rounds(line: str, reference: str, dropped: int) -> None:
    """Such a number is asked about once more, a trifle bigger and smaller. A half may go up or down."""
    code = f"import math\nfrom math import floor\nfrom decimal import *\n{reference}"
    record = _record(line, code)
    assert record.dropped["edge"] == dropped == record.dropped.total() and record.examples
    assert _wrong(record, code) == 0 and edges.edge(0.5, True) == 0.5


MARKS = "f(*one_of((53, 63), (60, 60), (50, 50), (70, 70)))"  # 15.9 + 44.1 is 59.99999999999999, and 18 + 42 is 60
TABLE = "f(one_of([['b', 72, 49], ['a', 65, 52]], [['a', 9, 9], ['b', 9, 9]], [['a', 9, 10], ['b', 20, 1]]))"  # 55.89999999999999 and 55.9
TURNED = TABLE.replace("['b', 72, 49], ['a', 65, 52]", "['a', 65, 52], ['b', 72, 49]")
SCORE, WHOLE = "score = lambda row: 0.3 * row[1] + 0.7 * row[2]", "score = lambda row: 3 * row[1] + 7 * row[2]"


@pytest.mark.parametrize(("line", "code", "right"), [
    *((MARKS, f"def f(a, b): return {code}", f"def f(a, b): return {right}") for code, right in (
        ("0.3 * a + 0.7 * b >= 60", "3 * a + 7 * b >= 600"), ("0.3 * a + 0.7 * b < 60", "3 * a + 7 * b < 600"), ("not 60 > a * 0.3 + b * 0.7", "3 * a + 7 * b >= 600"),
        ("'BC'[60 <= 0.3 * a + 0.7 * b < 75] * 2", "'BC'[600 <= 3 * a + 7 * b < 750] * 2"), ("0.3 * a + 0.7 * b == 60", "3 * a + 7 * b == 600"),
        ("0.3 * a + 0.7 * b != 60", "3 * a + 7 * b != 600"), ("(0.3 * a + 0.7 * b, 'x') >= (60, '')", "3 * a + 7 * b >= 600"), ("[0.3 * a + 0.7 * b] == [60]", "3 * a + 7 * b == 600"),
        ("len([s for s in (0.3 * a + 0.7 * b, 1) if s >= 60]) > 0", "3 * a + 7 * b >= 600"), ("0.3 * a + 0.7 * b > 60 or 0.3 * a + 0.7 * b == 60", "3 * a + 7 * b >= 600"),
        ("sum(y > 0 for y in [y for y in (0.3 * a + 0.7 * b, 1) if 60 <= y < 75]) > 0", "600 <= 3 * a + 7 * b < 750"), ("0.3 * a + 0.7 * b in (60, 75)", "3 * a + 7 * b == 600"),
        ("0.3 * a + 0.7 * b not in {60: 1}", "3 * a + 7 * b != 600"), ("60 <= max(0.3 * a + 0.7 * b, 1) < 75", "600 <= 3 * a + 7 * b < 750"),
        ("(lambda s: s >= 60)(0.3 * a + 0.7 * b)", "3 * a + 7 * b >= 600"), ("(1, 'FC'[bisect([60], 0.3 * a + 0.7 * b)])\nfrom bisect import bisect", "(1, 'FC'[3 * a + 7 * b >= 600])"),
        ("(1, 'FC'[bisect_right([60], 0.3 * a + 0.7 * b)])\nfrom bisect import bisect_right", "(1, 'FC'[3 * a + 7 * b >= 600])"),
        ("good(0.3 * a + 0.7 * b)\ngood = lambda s: s >= 60", "3 * a + 7 * b >= 600"), ("(lambda s: s - 60 >= 0)(0.3 * a + 0.7 * b)", "3 * a + 7 * b >= 600"),
        ("0.3 * a + 0.7 * b - 60 >= 0", "3 * a + 7 * b >= 600"), ("0 > 0.3 * a - (60 - 0.7 * b)", "3 * a + 7 * b < 600"), ("0.0 == (s := 0.3 * a + 0.7 * b) - int(s)", "(3 * a + 7 * b) % 10 == 0"),
        ("len({0.3 * a + 0.7 * b, 60})", "len({3 * a + 7 * b, 600})"),
    )),
    *((MARKS, f"def f(a, b):\n    {code}\n    return False", "def f(a, b): return 3 * a + 7 * b >= 600") for code in (
        "for _ in 'x' * (0.3 * a + 0.7 * b - 60 >= 0): return True", "match 0.3 * a + 0.7 * b - 60 >= 0:\n        case True: return True", "match a:\n        case _ if 0.3 * a + 0.7 * b - 60 >= 0: return True",
    )),
    ("f(one_of([(1, 31), (4, 29), (46, 1)], [(1, 1)], [(2, 2), (3, 3)]))", "def f(rows): return len({0.4 * a + 0.6 * b for a, b in rows}) > 1", "def f(rows): return len({2 * a + 3 * b for a, b in rows}) > 1"),
    ("f(one_of(2, 1, 3))", "def f(n): return n // 0.4", "def f(n): return [2, 5, 7][n - 1]"),
    *(("f(one_of(3, 1, 2))", f"def f(n): return {code}\nfrom decimal import Decimal", f"def f(n): return {right}") for code, right in (
        ("n * 0.1 % 0.1 == 0", "True"), ("n / 10 // 0.1", "n"), ("divmod(n / 10, 0.1)", "(n, 0)"), ("Decimal(1) / n * n == 1", "True"), ("bisect_left([0.1, 0.2, 0.3], n * 0.1, 1)\nfrom bisect import bisect_left", "[1, 1, 1, 2][n]"),
    )),
    *(("f(one_of(29, 1, 2))", f"def f(n): return {code}", "def f(n): return True") for code in ("(n / 100 * 100).is_integer()", "n / 100 * 100 % 1 == 0", "n / 100 * 100 % 1 < 0.5")),
    ("f(one_of(10, 3, 4))", "def f(n):\n    s = 0\n    for _ in range(n): s += 1 / n\n    return s == 1", "def f(n): return True"),
    *((f"f(one_of({n}, 1, 2))", f"import math\ndef f(n):\n    x = {x}\n    return {code} == x", "def f(n): return True") for n, x, code in (
        (64, "min(n, 64) ** (1 / 3) if n > 2 else n", "int(x)"), (29, "n / 100 * 100", "math.floor(x)"), (7, "n / 100 * 100", "math.ceil(x)"), (7, "n / 100 * 100", "int(math.ceil(x))"),
    )),
    ("f(one_of(1, 2, 3))", "def f(n):\n    s = count = 0\n    while s < n: s, count = s + 0.1, count + 1\n    return count", "def f(n): return 10 * n"),
    *((TABLE, f"import heapq\n{SCORE}\ndef f(rows): return {code}", f"{WHOLE}\ndef f(rows): return {right}") for code, right in (
        ("max(rows, key=score)[0]", "max(rows, key=score)[0]"), ("sorted(rows, key=score, reverse=True)[0][0]", "max(rows, key=score)[0]"),
        ("rows[[score(row) for row in rows].index(max(map(score, rows)))][0]", "max(rows, key=score)[0]"), ("heapq.nlargest(1, rows, key=score)[0][0]", "max(rows, key=score)[0]"),
        *((how, "len(set(map(score, rows)))") for how in ("len(set(map(score, rows)))", "len(frozenset([score(row) for row in rows]))", "len({score(row) for row in rows})", "len({score(rows[0]), score(rows[1])})")),
        ("heapq.nlargest(1, rows, score)[0][0]", "max(rows, key=score)[0]"), ("max((score(row), row[0]) for row in rows)[1]", "max((score(row), row[0]) for row in rows)[1]"),
    )),
    *((TURNED, f"import heapq\n{SCORE}\ndef f(rows):\n    {code}", f"{WHOLE}\ndef f(rows): return min(rows, key=score)[0]") for code in (
        "return sorted(rows, key=score)[0][0]", "return min(*rows, rows[0], key=score)[0]", "return heapq.nsmallest(1, rows, key=score)[0][0]",
        "rows = [*rows]\n    rows.sort(key=score)\n    return rows[0][0]", "a, b = rows\n    return b[0] if score(b) < score(a) else a[0]",
    )),
])
def test_what_rounding_has_decided(line: str, code: str, right: str) -> None:
    """The data are whole numbers, and still the reference is wrong: 53 and 63 points give 60, and it has 59.99999999999999."""
    record = _record(line, code)
    assert record.dropped == {"edge": 1} and record.examples and _wrong(record, code) == _wrong(record, right) == 0


TOWNS = "f(one_of([['a', 0.1], ['a', 0.2], ['a', 0.3]], [['a', 0.7]], [['a', 1.5], ['b', 0.7], ['b', 0.2]], [['a', 1], ['a', 1], ['a', 2]], [['b', 1.5], ['b', 2.25]]))"
PRICES = "\n    prices = {c: [p for d, p in rows if d == c] for c, _ in rows}\n    whole = [p for _, p in rows]\n    return "
ANOTHER = f"def f(rows):\n    total = 0\n    for _, p in rows: total += p{PRICES}sorted(c for c in prices if sum(prices[c]) / len(prices[c]) >= total / len(whole))"


@pytest.mark.parametrize("code", [
    f"def f(rows):{PRICES}sorted(c for c in prices if sum(prices[c]) / len(prices[c]) >= sum(whole) / len(whole))",
    f"def f(rows):{PRICES}sorted(c for c in prices if not sum(whole) / len(whole) > sum(prices[c]) / len(prices[c]))",
    f"def mean(xs): return sum(xs) / len(xs)\ndef usual(xs): return mean(xs)\ndef score(xs): return usual(xs)\ndef f(rows):{PRICES}sorted(c for c in prices if score(prices[c]) >= score(whole))",
    f"def f(rows):{PRICES}sorted(c for c in prices if sum(prices[c]) / len(prices[c]) - sum(whole) / len(whole) >= 0)",
    f"def mean(xs): return sum(xs) / len(xs)\ndef f(rows):{PRICES}sorted(c for c in prices if mean(prices[c]) >= mean(whole))",
    f"def mean(xs):\n    s = 0\n    for x in xs: s += x\n    return s / len(xs)\ndef f(rows):{PRICES}sorted([c for c in prices if mean(whole) <= mean(prices[c])])",
    f"from statistics import mean\ndef f(rows):{PRICES}sorted(c for c in prices if mean(prices[c]) >= mean(whole))",
    "from statistics import mean\ndef f(rows): return sorted({c for c, _ in rows if mean(p for d, p in rows if d == c) >= mean(p for _, p in rows)})",
    f"def f(rows):{PRICES.replace('return ', 'total = 0')}\n    for p in whole: total += p\n    total /= len(whole)\n    return sorted(c for c in prices if sum(prices[c]) / len(prices[c]) >= total)",
    f"import statistics\ndef f(rows):{PRICES}sorted(c for c in prices if statistics.fmean(prices[c]) >= sum(whole) / len(whole) - 0)",
    "def f(rows):\n    sums, counts, whole = {}, {}, sum(p for _, p in rows) / len(rows)\n    for c, p in rows: sums[c], counts[c] = sums.get(c, 0) + p, counts.get(c, 0) + 1\n    return sorted(c for c in sums if sums[c] / counts[c] >= whole)",
])
def test_average_of_a_part_that_is_everything(code: str) -> None:
    """The prices of the only town and all the prices are the same numbers. Added in two ways, they give two averages."""
    record = _record(TOWNS, code)
    assert record.dropped == {"edge": 1} and len(record.examples) == 4 and _wrong(record, ANOTHER) == 0


@pytest.mark.parametrize("answer", ["sum(xs) / len(xs) % 1 == 0", "sum(xs) / len(xs) // 1", "divmod(sum(xs) / len(xs), 1)[0]"])
def test_average_that_is_whole(answer: str) -> None:
    """1.1 + 2.2 + 2.7 is 6 here, and 5.999999999999999 in another program. The data are whole numbers, nobody moves them."""
    record = _record("f(one_of([11, 22, 27], [15, 25], [11, 12]))", f"def f(xs):\n    xs = [x / 10 for x in xs]\n    return {answer}")
    assert record.dropped == {"edge": 1} and len(record.examples) == 2


def test_three_equal_numbers_that_the_reference_adds_in_its_own_way() -> None:
    """It divides first, so nobody sees here that this is an average."""
    record = _record("f(lists(one_of(0.1, 0.7, 2.6), 3))", "def f(xs): return sum(x / len(xs) for x in xs) in xs")
    assert record.dropped == {"edge": 3} and len(record.examples) == 24 and _wrong(record, "def f(xs): return sum(xs) / len(xs) in xs") == 0


def test_groups_without_numbers_are_not_counted() -> None:
    """The average of nothing is 0 here, and town ``a`` still has all the prices."""
    code = "def f(d):\n    whole = [p for x in d.values() for p in x]\n    return sorted(c for c in d if sum(d[c]) / (len(d[c]) or 1) >= sum(whole) / len(whole))"
    record = _record("f(one_of({'a': [1.1, 2.3, 3.3], 'b': []}, {'a': [1.1, 2.3], 'b': [0.7]}))", code)
    assert record.dropped == {"edge": 1} and len(record.examples) == 1


@pytest.mark.parametrize("code", [
    "def f(d):\n    best = max(sum(x) / len(x) for x in d.values())\n    return sorted(k for k, x in d.items() if sum(x) / len(x) == best)",
    "def mean(x): return sum(x) / len(x)\ndef f(d):\n    best = max(mean(x) for x in d.values())\n    return sorted(k for k, x in d.items() if mean(x) == best)",
    "import statistics\ndef f(d):\n    best = max(statistics.mean(x) for x in d.values())\n    return sorted(k for k, x in d.items() if statistics.mean(x) == best)",
    "def f(d):\n    best = max(d, key=lambda k: sum(d[k]) / len(d[k]))\n    return sorted(k for k in d if sum(d[k]) / len(d[k]) >= sum(d[best]) / len(d[best]))",
    "def f(d): return sorted(k for k, x in d.items() if all(sum(x) / len(x) >= sum(y) / len(y) for y in d.values()))",
    "def f(d):\n    means = {k: sum(x) / len(x) for k, x in d.items()}\n    return sorted(k for k in means if means[k] == max(means.values()))",
])
def test_the_same_averages_once_more(code: str) -> None:
    """The best of several groups is looked for in two steps, and each of them adds the prices in the same way."""
    record = _record("f(dicts(texts('abc', 1, 2), lists(floats(1, 500), 3, 5), 2, 5))", code)
    assert len(record.examples) > 70  # and in most of the others two groups have the same prices


@pytest.mark.parametrize(("line", "code"), [
    ("p = floats(1, 99)\nn = integers(3, 9)\nf(p, n, p, n)", "def f(p, n, q, m): return 'same' if p / n == q / m else 'first' if p / n < q / m else 'second'"),
    ("w = floats(40, 99)\nh = floats(1.5, 2)\nf((w, h), (w, h))", "def index(w, h): return w / h ** 2\ndef f(a, b): return index(*a) == index(*b), a[0] / a[1] ** 2 > b[0] / b[1] ** 2"),
    ("x = floats(1, 99)\nf([x, x])", "import statistics\ndef f(xs): return [x for x in xs if x >= sum(xs) / len(xs)], statistics.mean(xs) in xs, statistics.fmean(xs) == sum(xs) / 2"),
    ("x = floats(1, 99)\nf([x] * 3)", "def f(xs): return len(set(xs)), max(xs) == min(xs), xs[0] in xs[1:]"),
    ("x = floats(1, 99)\nf([x] * 3)", "def f(xs):\n    m = sum(xs) / len(xs)\n    return [abs(x - m) < 1e-6 for x in xs], m > 100"),
])
def test_equal_numbers_that_every_program_has(line: str, code: str) -> None:
    """The same division, the average of two numbers, and one that is rounded: nothing here depends on how it was added."""
    assert len(_record(line, code).examples) == 100


@pytest.mark.parametrize("answer", ["sum(x > m for x in xs)", "[x for x in xs if m <= x]", "m in xs", "[m not in {*xs}, 1]", "all(x == m for x in xs)", "xs[0] - m >= 0", "max(xs[0], m) == xs[0]", "m in frozenset(xs)"])
@pytest.mark.parametrize("mean", ["sum(xs) / len(xs)", "statistics.mean(xs)", "mean(xs)", "total / len(xs)", "ratio(sum(xs), len(xs))"])
def test_average_of_one_number_several_times(mean: str, answer: str) -> None:
    """A third of 98.6 + 98.6 + 98.6 is 98.6 in one program and 98.59999999999998 in another."""
    code = f"import statistics\ndef mean(xs):\n    s = 0\n    for x in xs: s += x\n    s /= len(xs)\n    return s\ndef ratio(a, b): return a / b\ndef f(xs):\n    total = 0\n    for x in xs: total = total + x\n    m = {mean}\n    return {answer}"
    record = _record("x = floats(1, 500)\nf([x] * 3)", code)
    assert record.dropped["edge"] > 40 and all(one.case["data"]["x"] % 0.25 == 0 for one in record.examples)


@pytest.mark.parametrize(("line", "code"), [
    ("f(integers(0, 30))", "def f(n): return n >= 18"), ("f(lists(integers(2, 5), 1, 8))", "def f(xs): return sum(xs) / len(xs) >= 4.5"),
    ("f(integers(0, 100), integers(0, 100))", "def f(a, b): return 0.5 * a + 0.5 * b >= 60"), ("f(integers(0, 9))", "def f(n): return 1e13 + n > 1e13 + 4"),
    ("f(integers(2, 99))", "def f(a):\n    x, old = a, 0\n    while x != old: x, old = (x + a / x) / 2, (x if x != old else x)\n    return x"),
    ("f(integers(2, 99))", "def f(a):\n    lo, hi = 0, a\n    for _ in range(99):\n        mid = (lo + hi) / 2\n        lo, hi = (mid, hi) if mid * mid < a else (lo, mid)\n    return lo"),
    ("f(texts('ab', 0, 5), texts('ab', 0, 5))", "def f(a, b): return a < b, a == b, [a, 1.5] <= [b, 1.5], None == a, sorted([a, b]), max(a, b, key=len), max([a, b], key=None)"),
    ("f(lists(integers(0, 9), 1, 5))", "def f(xs):\n    five = 5\n    return 0 <= 5 < len(xs) != xs[5 % len(xs)], xs[0] < five is True, 3 in xs, xs[0] is not None"),
    ("f(lists(integers(0, 9), 1, 5))", "def f(xs): return xs[0] - 5 > 0, 0 <= 5 - xs[0], 0 < xs[0] - 5 < 3, xs[0] - 5 == False, 0 in xs, xs[0] - 5 in [0], xs[0] - 5 is None"),
    ("f(lists(integers(0, 9), 1, 5))", "def f(xs): return xs[0] + 5 > 0, xs[0] * 3 == 0, xs[0] - 5 > 2, 1 < xs[0] - 5, xs[0] - 5 != 1"),
    ("f(lists(integers(0, 9), 1, 5))", "def mean(xs): return sum(xs) / len(xs)\ndef f(xs): return mean(xs) == mean(xs[::-1]), mean(xs) >= mean(xs * 2), mean(xs) > 4.7, mean(xs) < 13 / 3"),
    ("f(one_of([0.1, 0.2, 0.3], [0.7], [0.4, 0.1, 0.3], [0.3, 0.9], [0.9, 0.3, 0.1], [0.2, 0.6, 0.1, 0.9]))", "def f(xs):\n    means = [sum(xs[:n]) / n for n in range(1, len(xs) + 1)]\n    return means.index(max(means)), [m == max(means) for m in means], means == [*means]"),
    ("f(one_of([0.1, 0.2, 0.3], [0.7], [0.4, 0.1, 0.3], [0.3, 0.9], [0.9, 0.3, 0.1], [0.2, 0.6, 0.1, 0.9]))", "def f(xs):\n    best = [mean(xs) for _ in range(2)]\n    return best[0] == best[1], best[0] / 1 == best[1]\ndef mean(xs): return sum(xs) / len(xs)"),
    ("f(lists(integers(0, 9), 1, 5))", "def f(xs): return set(xs), {*xs}, {x * 0.5 for x in xs}, {1, 2} | set(), frozenset(x for x in xs), sorted(set('ab')), len({*xs, 0.5})"),
    ("f(integers(1, 9))", "class Own:\n    def sort(self, key=1): return key\ndef max(xs): return xs * 2\ndef f(n): return Own().sort(), Own().sort(key=n), max(n)"),
    ("f(integers(1, 9))", "def f(n): return (m := n * 0.1) > 0.45, m, [y for x in range(n) if (y := x / 7) < 0.5]"),
    ("f(integers(1, 9))", "def f(n):\n    match n / 2:\n        case 0.5: return 'half'\n        case x if x > 3: return 'many'\n    return 'some'"),
    ("f(integers(0, 9))", "def f(n): return 0 < n < 9 / n, 0 <= len(str(n)) < 3 <= n, n % 3, -n // 2, n / 4 % 1, -n / 4 // 1, divmod(n / 4, 2), '%s-%.1f%%' % (n, n / 2), (n / 2).is_integer()"),
    ("f(integers(1, 9), integers(1, 9))", "class Matrix:\n    shape, dtype = (1, 2), float\n    def __init__(self, *row): self.row = row\n    def max(self): return max(self.row)\n    def rank(self): return 1\n    def sort(self): self.row = sorted(self.row)\n    def __eq__(self, other): return self.row == other.row\ndef f(a, b):\n    some = Matrix(a / 7, b / 7)\n    return some.max(), some.rank(), some.sort(), some.row, some == Matrix(a / 7, b / 7)"),
    ("f(integers(0, 9))", "log = []\ndef one(n): return log.append(n) or n / 2\ndef f(n): return log.clear() or 1 < one(n) <= 4, len(log)"),
    ("f(integers(0, 9))", "def f(n): return [x for x in [y for y in range(n) if 1 < abs(y) < 5]], 10 ** 400 > n * 0.5, n * 0.5 != 10 ** 400, float('nan') == n, n / 2 in range(4), n % 1.5"),
    ("f(integers(0, 9))", "from decimal import Decimal\ndef f(n): return Decimal('nan') == n, Decimal('sNaN') is None, Decimal(n) / 4 % 1 == 0, Decimal(n) / 4 // 1, max([], default=n), max(range(n), default=1.5)"),
    ("f(integers(2, 9))", "class Clock:\n    def __init__(self, h): self.h = h\n    def __mod__(self, h):\n        if h < 2: raise ValueError\n        return self.h % h\n    def __rmod__(self, h): return h % self.h\ndef f(n): return Clock(7.5) % n, 7 % Clock(n), '%.1f' % n"),
    ("f(lists(integers(0, 9), 1, 5))", "from bisect import bisect\nimport heapq\ndef f(xs): return bisect(a=sorted(xs), x=4), bisect(sorted(xs), 4), heapq.nlargest(2, xs), heapq.nsmallest(2, xs, key=lambda x: -x), sorted(xs, reverse=True), xs.sort(), xs"),
])
def test_comparison_that_is_as_exact_as_it_looks(line: str, code: str) -> None:
    record = _record(line, code)
    assert not record.dropped and len(record.examples) > 5


def test_script_is_compiled_once() -> None:
    """It runs from the start for each example, and its text is the same."""
    script = "print(int(input()) + 1)"
    assert edges.compiled(script, "solution.py") is edges.compiled(script, "solution.py")


def test_reference_may_compare_before_the_first_question(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(builtins, "_pygrader_close", raising=False)
    assert _program("LEAST = 5 if 2 < 3 else 1\ndef f(n): return n >= LEAST", reference=True).f(5)


def test_comparison_that_cannot_be_asked_about() -> None:
    """Python gives no name to ``n + 1`` in that place. The number that is cut off is still looked at."""
    record = _record("f(one_of(29, 50))", "def f(n): return int(n / 100 * 100), [m for m in ([1] if 0 <= n + 1 < 500 else [])]")
    assert record.dropped == {"edge": 1} and len(record.examples) == 1


def test_exchange_of_two_items_is_as_fast_as_ever() -> None:
    """A reference that sorts by itself does this thousands of times. No set can be there."""
    assert "_pygrader_walk" not in edges.compiled("a, b = 1, 2\na, b = b, a\n[a, b] = [b, a]", "solution.py").co_names
    assert "_pygrader_walk" in edges.compiled("a, b = {1, 2}", "solution.py").co_names


def test_long_work_is_compared_exactly_after_a_while() -> None:
    """In this run a comparison takes much more time, and the reference may need millions of them."""
    edges.compiled("", "solution.py")
    edges.move(edges.CLOSE)
    some = types.ModuleType("solution")
    exec(edges.compiled("def f(n, x): return sum(x == 0.3 for _ in range(n))\ndef g(n, x): return sum([x] * 100 == [0.3] * 100 for _ in range(n))", "solution.py"), vars(some))  # noqa: S102
    assert some.f(edges.MOST + 100, 0.1 * 3) == edges.MOST
    edges.move(edges.CLOSE)
    assert 0 < some.g(edges.MOST, 0.1 * 3) <= edges.MOST // 100 + 1
    edges.move(edges.AS_IS)
    assert some.f(100, 0.1 * 3) == 0


XS, COUNTED = "[0.1, 0.7, 0.4]", "\n    for c, p in rows: sums[c], counts[c] = sums.get(c, 0) + p, counts.get(c, 0) + 1\n    return "


@pytest.mark.parametrize(("code", "is_question"), [
    *((f"def f(): {code}", True) for code in (
        f"return sum({XS}) / 3", f"return math.fsum({XS}) / 3", "return (0.1 + 0.7 + 0.4) / 3", "return (0.1 + (0.7 + 0.4)) / 3", f"return functools.reduce(lambda a, b: a + b, {XS}) / 3", f"return [*itertools.accumulate({XS})][-1] / 3",
        f"\n    s = 0\n    for x in {XS}: s += x\n    return s / 3", f"\n    s = 0\n    for x in {XS}: s = s + x\n    return s / 3", f"\n    s = sum({XS})\n    return s / 3", f"\n    s: float = sum({XS})\n    return s / 3",
        f"return s / 3 if (s := sum({XS})) else 0", f"\n    s, n = sum({XS}), 3\n    return s / n", f"\n    n, (s, *_) = 3, [sum({XS})]\n    return s / n", f"\n    s = sum({XS})\n    s /= 3\n    return s", f"\n    s = [sum({XS})]\n    s[0] /= 3\n    return s",
        f"return [s / n for s, n in [(sum({XS}), 3)]][0]", f"\n    for i, (s, n) in enumerate([(sum({XS}), 3)]): return s / n", f"\n    a = s = sum({XS})\n    return a / 3", f"\n    first = last / 3 if (last := sum({XS})) else 0\n    return first",
        "return [(a + b + c) / 3 for a, b, c in ((0.1, 0.2, 0.3), (0.3, 0.2, 0.1))]", f"\n    [s, n] = sum({XS}), 3\n    return s / n", f"\n    *s, n = sum({XS}), 3\n    return s[0] / n", f"\n    s: float\n    s = sum({XS})\n    return s / 3",
    )),
    *((f"{own}\ndef f(): return {code}", True) for own, code in (
        ("def total(xs): return sum(xs)", f"total({XS}) / 3"), ("def whole(xs): return total(xs)\ndef total(xs):\n    s = 0\n    for x in xs: s += x\n    return s", f"whole({XS}) / 3"), ("def ratio(a, b): return a / b", f"ratio(sum({XS}), 3)"),
        ("def whole(xs): return total(xs)\ndef total(xs): return added(xs)\ndef added(xs):\n    s = 0\n    for x in xs: s += x\n    return s", f"whole({XS}) / 3"),
        ("class Marks:\n    s = 0\n    def add(self, x): self.s += x\n    def mean(self): return self.s / 3", f"[(marks := Marks()), [marks.add(x) for x in {XS}], marks.mean()][-1]"),
        ("def mean(xs):\n    xs = iter(xs)\n    return statistics.mean(xs)", f"mean({XS})"), ("", f"statistics.mean({XS})"), ("", f"statistics.fmean(x for x in {XS})"), ("", "statistics.mean({1: 0.1, 2: 0.7, 3: 0.4}.values())"),
        ("def f(rows):\n    sums, counts = {}, {}" + COUNTED + "[s / counts[c] for c, s in sums.items()]\ng = f", "g([('a', 0.1), ('a', 0.7), ('a', 0.4)])"), ("def f(rows):\n    sums, counts = {}, {}" + COUNTED + "sums['a'] / counts['a']\ng = f", "g([('a', 0.1), ('a', 0.7), ('a', 0.4)])"),
    )),
    *((f"def f(): {code}", False) for code in (
        "return 0.7 / 3", "return (0.1 + 0.7) / 3", f"return max({XS}) / 3", "return sum([4, 5, 8]) / 3", f"return sum({XS}) / 1", "return sum([0.1, 0.7]) / 2", "return sum([]) / 3", "return sum([0.0, 0.0]) / 3", f"return statistics.median({XS})", "return statistics.mean([0.1, 0.7])",
        "return statistics.mean([1.5, 2.25, 4])", f"return sum({XS}) // 3", f"return 3 / sum({XS})", f"return len({XS}) / 7", "\n    a = sum([1])\n    p = 0.7\n    p /= 3\n    return p", f"return [sum(xs) / 3 for xs in ({XS}, [0.2, 0.2, 0.2])]", f"return sum({XS}) / 3, [math.fsum(xs) / 3 for xs in ({XS}, [0.2, 0.2, 0.2])]",
        "return (0.1 + 0.2 + 0.3) / 3, [math.fsum(xs) / 3 for xs in ([0.3, 0.2, 0.1], [0.5, 0.7, 0.2])]", "return statistics.mean(data=[0.1, 0.7, 0.4])",
        "return (0.1 + 0.7) * 2 / 3", "\n    p = 0.7\n    p = p * 2\n    return p / 3", f"\n    places, s = iter([0, 1]), [sum({XS}), 5.0]\n    s[next(places)] /= 3\n    return s",
    )),
    ("def mean(xs): return (min(xs) + max(xs)) / 2\ndef f(): return mean([0.1, 0.7, 0.4])", False),
    ("class Money:\n    def __init__(self, x): self.x = x\n    def __add__(self, x): return Money(self.x + x)\n    def __truediv__(self, n): return Money(self.x / n)\ndef f():\n    total = Money(0)\n    for x in [0.1, 0.7, 0.4]: total += x\n    return (total / 3).x", False),
    ("class Total:\n    x = 0\n    def __iadd__(self, x): self.x += x; return self\n    def __itruediv__(self, n): self.x /= n; return self\ndef f():\n    total = same = Total()\n    for x in [0.1, 0.7, 0.4]: total += x\n    total /= 3\n    return total is same and total.x", True),
])  # fmt: skip
def test_which_divisions_are_averages(code: str, is_question: bool) -> None:
    """Of numbers that are added up, and not only of two: ``0.1 + 0.7 + 0.4`` is not the same sum in every program."""
    some = types.ModuleType("solution")
    exec(edges.compiled(f"import functools, itertools, math, statistics\n{code}", "solution.py"), vars(some))  # noqa: S102
    usual = some.f()
    edges.move(edges.CLOSE)
    assert some.f() == usual and edges.move(edges.MORE) == is_question
    more = some.f()
    assert edges.move(edges.LESS) == is_question and (more == usual, some.f() == usual, more == some.f()) == (not is_question,) * 3
    edges.move(edges.AS_IS)


@pytest.mark.parametrize("code", [
    "len(set(xs))", "len(frozenset(x for x in xs))", "len({x for x in xs})", "xs.index(max(xs))", "max(range(len(xs)), key=xs.__getitem__)", "sorted(range(len(xs)), key=xs.__getitem__)[:3]", "xs.sort() or xs[1]",
    "bisect.bisect_left(sorted(xs), xs[1])", "heapq.nlargest(1, range(len(xs)), xs.__getitem__)", "xs[1] in xs[::2]", "xs[1] not in (*xs[::2],)", "xs[::2] == xs[1::2]", "max(xs[0::2], xs[1::2])[0]", "bisect.bisect_left(xs, xs[1])",
])
def test_many_numbers_at_once_are_compared_exactly(code: str) -> None:
    """``max`` of a million numbers would take a second instead of some milliseconds, as if the reference were stuck."""
    some = types.ModuleType("solution")
    exec(edges.compiled(f"import bisect, heapq\ndef f(xs): return {code}", "solution.py"), vars(some))  # noqa: S102
    many, few = ([0.3, 0.1 * 3] * (count // 2) for count in (4 * edges.MOST, 10))
    exact = some.f([*many]), some.f([*few])
    edges.move(edges.CLOSE)
    close = some.f([*few])
    edges.move(edges.CLOSE)
    assert (some.f([*many]), close != exact[1]) == (exact[0], True)
    edges.move(edges.AS_IS)


@pytest.mark.parametrize("way", [edges.CLOSE, edges.MORE])
@pytest.mark.parametrize("code", ["a >= b", "max(a, b)", "divmod(a, b)", "a % b", "sum([a, b, a]) / 3", "statistics.mean([a, b, a])"])
def test_each_of_many_questions_counts(code: str, way: int) -> None:
    """However many of them there are, the reference is never much slower than usual."""
    some = types.ModuleType("solution")
    exec(edges.compiled(f"import statistics\ndef f(n, a, b):\n    for _ in range(n): {code}", "solution.py"), vars(some))  # noqa: S102
    edges.move(way)
    some.f(edges.MOST + 1, 0.7, 0.4)
    assert -9 < edges._left <= 0 and not vars(edges.builtins)["_pygrader_close"]
    edges.move(edges.AS_IS)


@pytest.mark.parametrize(("code", "exact"), [
    ("sum((a + a + a) / 3 >= (b + b + b) / 3 for _ in range(n))", edges.MOST - edges.MOST // 3 - 1),
    ("sum(means[0] >= means[1] for means in [((a + a + a) / 3, (b + b + b) / 3)] for _ in range(n))", 0), ("sum(max(a, 1) / 3 >= a for _ in range(n))", 0),
])
def test_averages_are_compared_exactly_after_a_while(code: str, exact: int) -> None:
    """A comparison is one question, and so are a division and ``max``: they all take more time in this run."""
    some = types.ModuleType("solution")
    exec(edges.compiled(f"def f(n, a, b): return {code}", "solution.py"), vars(some))  # noqa: S102
    edges.move(edges.CLOSE)
    some.f(3, 0.7, 0.7)
    edges.move(edges.MORE)
    assert some.f(edges.MOST, 0.7, 0.7) == exact
    assert edges._left <= 0 and not vars(edges.builtins)["_pygrader_close"]
    edges.move(edges.AS_IS)


@pytest.mark.parametrize("text", [
    "f'{name:<8}{price:>8}'", "name.ljust(8) + str(price).rjust(8)", "'{:<8}{:>8}'.format(name, price)", "'%-8s%8s' % (name, price)", "format(price, '>8')",
    "f'{name:<8}{round(price, 1):>8}|'", "f'{name}{price / 3:^25}|'", "f'{price * 3:>{len(name) + 7}}'", "f'{name:>5}{price:8.2f}'",
])
def test_fractions_in_columns(text: str) -> None:
    """A column that does not say how many digits rounds nothing."""
    record = _record("row(texts('абв', 1, 5), floats(0, 100))", f"def row(name, price): return {text}")
    assert not record.dropped and len(record.examples) == 100


@pytest.mark.parametrize("text", ["f'{b:>4}{a / b:>10}'", "f'{b:>4}{a / b:{len(str(b)) + 9}}'", "'{:>4}{:>10}'.format(b, a / b)", "'%4s%10s' % (b, a / b)", "'%4d' % b + format(a / b, '>10')"])
def test_columns_that_are_too_narrow(text: str) -> None:
    """``30.3333333333333333``: nobody can see any more where the second number begins."""
    record = _record("row(integers(1, 9), integers(1, 9))", f"def row(a, b): return {text}")
    assert not record.dropped and len(record.examples) == 81


@pytest.mark.parametrize(("line", "code"), [
    ("f(integers(1, 999))", "def f(n): return float((Decimal(n) / 100).quantize(Decimal('0.01'), ROUND_DOWN))"),
    ("f(integers(1, 9), integers(1, 9))", "def f(a, b): return '%.3f of %d' % (a / 8, b / 1)"),
    ("f(integers(1, 9), integers(1, 9))", "def f(a, b): return '%.3f%% of %d' % (a / 8, b / 1)"),
    ("f(integers(1, 99))", "def f(n):\n    try: return '{'.format(n)\n    except ValueError: return n"),
    ("f(integers(1, 99))", "def f(n: int): return f.__annotations__['n'](n)"),
    ("f(lists(integers(1, 9), 1, 5))", "def extend(some):\n    some.add(100)\n    return sum(some)\ndef f(xs): return extend(set(xs))"),
    ("f(lists(integers(1, 9), 1, 5))", "def f(xs):\n    left, n = set(xs), 0\n    while True:\n        try: left.pop()\n        except KeyError: return n\n        n += 1"),
    ("f(lists(integers(1, 9), 1, 5), lists(integers(1, 9), 1, 5))", "def f(xs, ys): return max(set(xs), set(ys), key=lambda some: sorted(some))"),
    ("f(lists(integers(1, 9), 1, 5), lists(integers(1, 9), 1, 5))", "def f(xs, ys): return type(max(set(xs), set(ys), key=len)) is set"),
    ("f(integers(1, 99))", "class Table: small = [n for n in range(9) if 0 < abs(n) < 5]\ndef f(n: int): return f.__annotations__['n'](n) in Table.small"),
    ("f(integers(1, 99))", "def f(n): return Decimal(10) ** 50 < Decimal(10) ** 50 + n * Decimal(10) ** 25"),
    ("f(integers(1, 99))", "def f(n): return [n, 1] < [n, 1, 2], [n, 1, 2] > [n, 1], [n, n + 1] == [n, n + 1, 0]"),
    ("f(integers(1, 99))", "def f(n): return repr(float('inf') // n), repr(float('nan') // n), repr(n * 2.0 // 1), repr(Decimal(n) // 1)"),
    ("f(integers(1, 99))", "class Ticket:\n    def __init__(self, n): self.n = n\n    def is_integer(self): return self.n % 2 == 0\ndef f(n): return Ticket(n).is_integer()"),
    ("f(integers(1, 99))", "import heapq\ndef f(n):\n    try: return heapq.nlargest()\n    except TypeError: return n"),
    ("f(integers(1, 99))", "class Pile(list):\n    def sort(self): return self\ndef f(n): return Pile([n]).sort()"),
    ("f(integers(1, 99))", "def f(n):\n    try: return Decimal(n) / 2 % 0\n    except InvalidOperation: return n"),
    ("f(integers(1, 99))", "def f(n):\n    try: return Decimal(n) / 2 % 0.5\n    except TypeError as error: return str(error)"),
    ("f(integers(1, 99))", "def f(n): return str(n * 5 // 5), (10 ** 17 + n) // 10, (10 ** 17 + n) % 10, str(n / 2 % 0.5)"),
])
def test_what_is_no_chance(line: str, code: str) -> None:
    """The trial run changes nothing in these programs that somebody could see."""
    record = _record(line, f"from decimal import *\n{code}")
    assert not record.dropped and len(record.examples) > 50


def test_usual_run_of_a_reference_compares_in_the_usual_way(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the run that asks about rounding pays for these questions."""
    program = types.ModuleType("solution")
    exec(edges.compiled("def f(xs): return [x % 3 for x in sorted(xs) if x > sum(xs) / len(xs)]", "solution.py"), vars(program))  # noqa: S102
    for name in ("near", "split", "share", "ranked"):
        monkeypatch.setattr(builtins, f"_pygrader_{name}", None)
    assert program.f([5, 1, 6]) == [2, 0]
    monkeypatch.setattr(builtins, "_pygrader_close", True)
    with pytest.raises(TypeError):
        program.f([5, 1, 6])


def test_files_of_a_reference_are_watched_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The judge asks for it before every example."""
    loader = importlib.machinery.SourceFileLoader
    monkeypatch.setattr(loader, "source_to_code", loader.source_to_code)
    edges.watch("/submission")
    first = loader.source_to_code
    edges.watch("/submission")
    assert loader.source_to_code is first


WALKS = [
    "return list(set(xs))", "return [x for x in set(xs)]", "return [*{*xs}, 1]", "return (str(x) for x in frozenset(xs))", "return ' '.join({str(x) for x in xs})",
    "return [x for _, x in enumerate(set(xs))]", "a, *b = {*xs, -1, 200}; return a, b", "return next(iter({*xs, 7}))", "return sorted(set(xs), key=lambda x: 0)",
    "out = []\n    for x in set(xs): out.append(x)\n    return out", "left, out = set(xs), []\n    while left: out.append(left.pop())\n    return out",
    "out = []; out.extend(set(xs)); return out", "return list(dict.fromkeys(set(xs)))", "return list(zip(set(xs), range(100)))", "return max(set(xs), key=lambda x: 0, default=0)",
    "return str(set(xs))[1:-1]", "return repr({*xs, 7}).strip('{}')",
    "return list(map(str, set(xs)))", "return list(filter(None, {*xs, 100, 101}))", "return list(chain([1], set(xs)))", "return reduce(lambda a, b: a * 3 + b, {*xs, 5})",
    "few = set(range(99))\n    few -= few - {1, 8}\n    return ' '.join(map(str, few))",  # a copy of it has another order: 8, 1
]


@pytest.mark.parametrize("code", WALKS)
def test_order_of_a_set_is_no_answer(code: str) -> None:
    """``list(set(xs))``: Python promises no order there, and ``dict.fromkeys(xs)`` of a right program has another one."""
    with pytest.raises(LineError, match=r"порядк.* sorted\(") as caught:
        _record("xs = lists(integers(0, 99), 0, 6)\nf(xs)", f"from functools import *\nfrom itertools import *\ndef f(xs):\n    {code}")
    assert caught.value.line == 2


@pytest.mark.parametrize("code", [
    "return sorted(set(xs))", "return set(xs)", "return {x: xs.count(x) for x in set(xs)}", "return sum(set(xs)) / 7", "return sum(x / 7 for x in set(xs))", "return max({0, *xs})",
    "return [x for x in xs if x in set(xs)]", "return list({x: 1 for x in xs})", "xs = list(xs); return [xs.pop() for _ in xs[:]]", "return [*set(xs)] == 5",
    "left = set(xs)\n    while left: left.pop()\n    return len(left)",
    "return str(set(xs))", "return f'{set(xs)} {frozenset(xs)!r}' + repr(set(xs))", "return str(frozenset(xs))[11:-2]", "return str(Bag(xs))", "return str(xs)[1:-1]",
    # it is still a set there
    "return reduce(lambda a, b: a | b, [{x} for x in xs], set())", "return max({*xs, 1}, {2, 3}, key=len) | {5}", "bag = Bag(); bag.extend({*xs}); return bag.all | {1}",
])
def test_order_of_a_set_that_does_not_matter(code: str) -> None:
    bag = "class Bag(set):\n    def extend(self, more): self.all = {7} | more\n    def __str__(self): return ' '.join(map(str, sorted(self)))"
    record = _record("f(lists(integers(0, 99), 0, 6))", f"from functools import *\n{bag}\ndef f(xs):\n    {code}")
    assert not record.dropped and len(record.examples) == 100


@pytest.mark.parametrize("code", ["return random.randint(1, 2)", "return random.sample(range(n), 2)", "return random.random() < 0.1"])
def test_random_reference_is_not_told_about_sets(code: str) -> None:
    """It gives the same answer twice by chance, and another one when its sets are turned round."""
    record = _record("f(integers(2, 60))", f"import random\nrandom.seed(1)\ndef f(n): {code}")
    assert record.dropped["unstable"] > 1 and "order" not in record.dropped


def test_two_answers_that_are_as_good() -> None:
    """The most frequent number: where two are, nobody can say which one is right, and all the others are asked about."""
    record = _record("f(lists(integers(0, 3), 1, 12))", "def f(xs): return max(set(xs), key=xs.count)")
    assert 10 < record.dropped["order"] == record.dropped.total() < 50
    for right in ("def f(xs): return max(xs, key=xs.count)", "from collections import Counter\ndef f(xs): return Counter(xs[::-1]).most_common(1)[0][0]"):
        assert _wrong(record, right) == 0
    assert _wrong(record, "def f(xs): return min(xs, key=xs.count)") > 20


def test_numbers_are_as_they_were_after_a_failure() -> None:
    ways: list[int] = []
    record = Record(Block("f(integers(0, 9))", ["f"], 1), "seed", 10, _program("def f(n): return n"), 1000, lambda: 0.0, move=ways.append)
    with pytest.raises(ZeroDivisionError), record._moving(-1):
        assert ways == [-1] and 1 / 0
    assert ways == [-1, 0]


def test_a_reference_with_a_long_sum() -> None:
    assert _program(f"def f(n): return {'+'.join(['int(n / 2)'] * 900)}", reference=True).f(4) == 1800


def test_dates_and_versions_are_not_fractions() -> None:
    returned = Rule()
    for text in ("05.11.2026", "Дата: 05.11.2026.", "-05.11.2026", "3.14.2", "192.168.0.1", "(1.10.3)", "v1.10.4-rc", "о 05.11.2026р."):
        middle, last = (re.sub(part, lambda found: str(int(found[0]) + 1), text, count=1) for part in (r"(?<=\.)\d+(?=\.)", r"\d+(?!.*\d)"))
        for other in (text.replace(".1", ".2", 1), text.replace("1", "2", 1), middle, last):  # 05.12.2026, 05.11.2027
            assert not returned.same(text, other, 1e9), (text, other)
            assert not agree([("ok", ("printed", other, ""))], [("ok", ("printed", text, ""))], returned, 1e9, scenario=False), (text, other)
    for text in ("0.12", "-0.12", "x=0.12.", "0.12грн", "від 0.12, до 5", "1-0.12", "0.12..", "p0.12"):
        other = text.replace("0.12", "0.13")
        assert returned.same(text, other, 1.0) and not returned.same(text, text.replace("0.12", "0.14"), 1.0), text
    assert _words("до 05.11.2026") == _words("до 7") == ("до", "")


@pytest.mark.parametrize("text", ["a" + "1" * 16_000, "a1" * 16_000, "-" + "1." * 16_000, "a-1.1" * 16_000, "1" * 16_000 + ".a"])
def test_long_text_is_read_at_once(text: str) -> None:
    start = time.perf_counter()
    assert agree([("ok", ("printed", text, ""))], [("ok", ("printed", text + "!", ""))], Rule(), 1.0, scenario=False) is False
    assert time.perf_counter() - start < 2


def test_numbers_that_nobody_has_rounded() -> None:
    """``f"{x} грн"`` differs in the 16th digit from one right program to another."""
    returned = Rule()
    for text, other in (
        ("0.89 грн", "0.8900000000000001 грн"), ("12345.6789", "12345.678900000001"), ("Середнє: 5.333333333333333", "Середнє: 5.333333333333334"),
        ("1.4999999999999999e-05", "1.5e-05"), ("5.0", "4.999999999999999"), ("-0.1, 2", "-0.10000000000000001, 2"),
        ("кіт     0.89|", "кіт0.8900000000000001|"), ("|0.89      |  7", "|0.8900000000000001|  7"), (" 0.89 0.5", " 0.89 0.49999999999999994"),
    ):
        assert returned.same(text, other, 1.0) and returned.same(other, text, 1.0), text
    for text, other in (
        ("0.89 грн", "0.8910000000000001 грн"), ("0.3333333333333333", "0.33"), ("0.89 грн", "0.890 грн"), ("5", "4.999999999999999"),
        ("0.8900000000000001 грн", "0.8900000000000001 $"), ("0.123456789", "0.123456799"),
        ("  0.89|", "   0.89|"), ("7  0.89|", "7 0.8900000000000001  |  "), ("a  0.89 0.5", "a 0.89 0.49999999999999994"), ("a\n0.89", "a 0.8900000000000001"),
    ):
        assert not returned.same(text, other, 1.0) and not returned.same(other, text, 1.0), text


def test_object_never_agrees() -> None:
    text = "f(one_of([3]))"
    thing = "class Thing:\n    def __eq__(self, other): return True\n    __hash__ = None\n"
    for reference in ("def f(n): return n", "def f(n): return [n]", "def f(n): return 'a'"):
        assert _said(text, reference, thing + "def f(n): return Thing()")[1:] == ("об'єкт Thing", False)
        assert _said(text, reference, thing + "def f(n): return [Thing()]")[1:] == ("у відповіді є об'єкт Thing", False)
    assert _said(text, "def f(n): return n", "def f(n): return f")[1:] == ("функція f", False)
    assert _said(text, "def f(n): return n", "def f(n): return lambda: n")[1:] == ("функція", False)
    start = time.perf_counter()
    endless = "import itertools\ndef f(n): return itertools.count()"
    assert _said(text, "def f(n): return [0, 1]", endless)[1:] == ("[0, 1, 2, ...]", False)  # it stops soon after the answer
    assert _said(text, "def f(n): return n", "def f(n):\n    xs = []\n    xs.append(xs)\n    return xs")[1:] == (
        "у відповіді надто глибоко вкладені списки", False)
    assert _said(text, "def f(n): return n", "def f(n): return [[0] * 5000] * 5000")[2] is False
    assert time.perf_counter() - start < 2


def test_iterators_are_lists() -> None:
    text = "f(one_of([3]))"
    assert _said(text, "def f(n): return [0, 1, 2]", "def f(n): yield from range(n)") == ("[0, 1, 2]", "[0, 1, 2]", True)
    assert _said(text, "def f(n): return (0, 1)", "def f(n): return zip('ab', 'c')") == ("(0, 1)", "[('a', 'c')]", False)


def test_exception_is_an_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = "f(one_of([-3]))"
    refuses = "class Low(ValueError): pass\ndef f(n): raise Low('below')"
    assert _said(text, "def f(n): return n", refuses)[1:] == ("Low: below", False)
    assert _said(text, "def f(n): return n", "import sys\ndef f(n): sys.exit(1)")[1:] == ("SystemExit: 1", False)
    assert _said(text, "def f(n): return n", "def g(n): return n")[1:] == ("у програмі немає f", False)
    assert _said("x = f(one_of([1]))\nx + 1", "def f(n): return n", "def f(n): return None")[1].startswith("TypeError: unsupported")
    module = "import types\nerrors = types.SimpleNamespace(Low=ValueError)\n"
    for errors in ("ValueError", "(KeyError, ValueError)", "Low", "errors.Low", "Exception"):
        raising = f"raises({errors}, {text})"
        assert _said(raising, module + refuses, module + refuses) == (f"виняток {errors}", f"виняток {errors}", True)
    raising = f"raises(ValueError, {text})"
    assert _said(raising, refuses, "def f(n): raise TypeError('no')")[1:] == ("TypeError: no", False)
    assert _said(raising, refuses, "def f(n): return n")[1:] == ("-3, без винятку", False)
    assert _said(raising, refuses, "def f(n): print(n)")[1:] == ("None, без винятку", False)
    named = "class ValueError(Exception): pass\ndef f(n): raise ValueError('below')"  # as in any test, this is another class
    assert _said(raising, refuses, named)[1:] == ("ValueError: below", False)
    assert _said(raising, named, named)[1:] == ("виняток ValueError", True)  # here the reference has a class of its own
    assert _said(f"raises(errors.ValueError, {text})", module + refuses, module + named)[1:] == ("виняток errors.ValueError", True)

    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / "typed_program.py").write_text("n = int(input('n = '))\nxs = input().split()\nprint(n * 2, xs)\n")
    (tmp_path / "typed_reader.py").write_text("import sys\nn, xs = sys.stdin.read().splitlines()\nprint(int(n) * 2, xs.split())\nsys.exit()\n")
    (tmp_path / "typed_error.py").write_text("print('Старт')\nint(input()) / 0\n")
    (tmp_path / "typed_greedy.py").write_text("while True: input()\n")
    block = Block("keyboard(one_of([4]), one_of([[1, 2]]))", [], 1)
    case = next(examples(block, "seed"))
    got = [ask(block, case, types.SimpleNamespace(__name__=f"typed_{name}")) for name in ("program", "reader", "error", "greedy")]
    assert [said(block, one) for one in got] == [
        "8 ['1', '2']", "8 ['1', '2']", "ZeroDivisionError: division by zero", "EOFError: EOF when reading a line"]
    assert input.__module__ == "builtins" and input.__name__ == "input"  # everything is back


@pytest.fixture
def typed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """``typed(line, reference)`` makes a record for a program that reads lines, and gives a function that
    compares other programs with it: ``{"examples": 100, "wrong": 2, "example": ..., ...}``."""
    monkeypatch.syspath_prepend(tmp_path)
    numbers = itertools.count()

    def module(code: str) -> types.SimpleNamespace:
        name = f"typed_{next(numbers)}"
        (tmp_path / f"{name}.py").write_text(code)
        importlib.invalidate_caches()
        return types.SimpleNamespace(__name__=name)

    def make(text: str, reference: str) -> Callable[[str], dict[str, Any]]:
        record = Record(Block(text, [], 1), "task 1", 100, module(reference), 1000, lambda: 0.0).make()
        assert record.examples

        def compare(code: str) -> dict[str, Any]:
            result: dict[str, Any] = {}
            with contextlib.suppress(pytest.fail.Exception, StudentGoneError):
                _compare({"text": text, "uses": [], "line": 1, "live": [], "data": store(record)}, module(code).__name__, result)
            return result

        assert not compare(reference)["wrong"]
        compare.record = record  # type: ignore[attr-defined]
        return compare

    return make


SUM = "n = int(ask('n = '))\ns = 0\nfor i in range(n):\n    s += int(ask(f'Число {i + 1}:'))\nprint('Сума:', s)\n"
ASKED = "def ask(text):\n    print(text)\n    return input()\n" + SUM
PROMPTS = {
    "input": "ask = input\n" + SUM,
    "print": ASKED,
    "print, on one line": ASKED.replace("print(text)", "print(text, end=' ')"),
    "print, a title": "print('Сума чисел')\nprint('-' * 10)\n" + ASKED,
    "print, only words of the answer": "print('Сума')\n" + ASKED.replace("'n = '", "'Сума:'").replace("Число {i + 1}:", "{i + 1}:"),
    "print, with the data": ASKED.replace("s = 0", "s = 0\nprint(f'Введіть {n} чисел')").replace("{i + 1}:", "{i + 1} з {n}, зараз {s}:"),
    "print, another way to read": "import sys\n" + ASKED.replace("input()", "sys.stdin.readline()"),
    "print, everything is read at once": "import sys\nprint('Введіть числа')\nprint('Сума:', sum(map(int, sys.stdin.read().split()[1:])))",
    "print, line after line": "import sys\nprint('Введіть числа')\nn, *xs = [int(line) for line in sys.stdin]\nprint('Сума:', sum(xs))",
    "nothing": "print('Сума:', sum(int(input()) for _ in range(int(input()))))",
}


@pytest.mark.parametrize("reference", ["input", "print", "print, a title", "nothing"])
@pytest.mark.parametrize("text", ["n = integers(1, 4)\nkeyboard(n, *lists(integers(-9, 9), n))", "keyboard(3, 4, -2, 9)", "keyboard(one_of([2, 5, 6], [3, 1, 1, 1]))"])
def test_words_that_ask_for_a_line_are_not_compared(typed: Callable[..., Any], text: str, reference: str) -> None:
    """``input("n = ")``, or ``print("n = ")`` before it: a statement seldom says which."""
    text = text.replace("keyboard(one_of", "keyboard(*one_of")
    compare = typed(text, PROMPTS[reference])
    assert {title: compare(code)["wrong"] for title, code in PROMPTS.items()} == dict.fromkeys(PROMPTS, 0)
    wrong = {
        "in the loop": ASKED.replace("\nprint('Сума:', s)", "\n    print('Сума:', s)"),
        "in the loop, no words": "s = 0\nfor _ in range(int(input())):\n    print(s)\n    s += int(input())\nprint('Сума:', s)",
        "in the loop, two numbers": "s = 0\nfor i in range(int(input())):\n    print(i, s)\n    s += int(input())\nprint('Сума:', s)",
        "says nothing": ASKED.replace("\nprint('Сума:', s)", ""),
        "another word at the end": ASKED + "print('Кінець')",
        "without the last number": ASKED.replace("range(n)", "range(n - 1)"),
        "it does not wait for the numbers": ASKED.replace("print('Сума:', s)", "").replace("s = 0", "s = 0\nprint('Сума:', s)"),
    }
    assert {title for title, code in wrong.items() if not compare(code)["wrong"]} == set()


def test_typed_line_with_a_character_that_nobody_sees(typed: Callable[..., Any]) -> None:
    assert typed("keyboard('a\\x1b[31mb')", "print(len(input()))")("print(5)")["example"] == "a\\x1b[31mb"


def test_what_is_shown_has_no_words_that_ask(typed: Callable[..., Any]) -> None:
    compare = typed("n = integers(1, 4)\nkeyboard(n, *lists(integers(-9, 9), n))", ASKED)
    bad = compare(ASKED.replace("range(n)", "range(n - 1)"))
    assert bad["example"].startswith("1\n") and bad["got"] == "Сума: 0" and bad["expected"].startswith("Сума: ")
    assert compare("n = input('n = ')")["got"] == "нічого не надруковано"
    assert compare("print('Скільки чисел?')\nn = input()")["got"] == "нічого, крім запрошень до вводу"
    assert compare("print('Скільки чисел?')\nn = int(input()) / 0")["got"] == "ZeroDivisionError: division by zero"


@pytest.mark.parametrize("text", ["n = integers(0, 4)\nkeyboard(n, *lists(integers(0, 9), n))", "keyboard(2, 7, 8)"])
def test_a_program_may_wait_for_a_key_at_the_end(typed: Callable[..., Any], text: str) -> None:
    """``input()`` keeps the window of the program open, and here nobody presses a key."""
    compare = typed(text, PROMPTS["input"])
    waits = ("input('Натисніть Enter, щоб вийти')", "print('Натисніть Enter')\ninput()", "print('\\nКінець')\ninput(), input()")
    for number, code in enumerate(PROMPTS.values()):
        assert compare(f"{code}\n{waits[number % len(waits)]}")["wrong"] == 0, code
    end = " (EOFError: EOF when reading a line)"
    assert compare(ASKED.replace("s = 0", "s = 1") + "input()")["got"].endswith(end)
    assert compare(ASKED.replace("s = 0", "s = 1") + "input()")["got"].startswith("Сума: ")
    assert compare(ASKED + "print('Сума:', s + 1)\ninput()")["wrong"]
    assert compare("n = input()\nwhile True: input()")["got"] == "EOFError: EOF when reading a line"
    assert compare("n = input()\nprint('Числа')\nwhile True: input()")["got"] == "нічого, крім запрошень до вводу" + end


def test_reference_may_not_wait_for_lines_that_nobody_types(typed: Callable[..., Any]) -> None:
    with pytest.raises(AssertionError):
        typed("keyboard(2, 7)", PROMPTS["input"])
    assert typed("keyboard(integers(0, 1), 7)", PROMPTS["input"]).record.dropped == {}
    assert typed("keyboard(integers(0, 2), 7)", PROMPTS["input"]).record.dropped == {"refused:EOFError": 1}


DIALOGUE = "while n := int(input({!r})):\n    print('парне' if n % 2 == {} else 'непарне')\n"


@pytest.mark.parametrize(("text", "end"), [
    ("keyboard(*lists(integers(1, 9), 1, 6), 0)", ""), ("keyboard(4, 7, 2, 0)", ""), ("keyboard(*lists(integers(1, 9), 1, 6), 0)", "print('Кінець')\n"),
    ("keyboard(*lists(integers(1, 9), 30), 0)", ""),
])
def test_answers_between_two_lines_are_compared(typed: Callable[..., Any], text: str, end: str) -> None:
    """A dialogue: the program answers to every line before it reads the next one."""
    compare = typed(text, DIALOGUE.format("n = ", 0) + end)
    ask = "def ask():\n    print({})\n    return input()\n"
    for words in ("'Введіть число'", "'Число', end=': '", "'непарне чи парне?'", "'-' * 9 + '\\n>'"):
        assert not compare(ask.format(words) + DIALOGUE.format("", 0).replace("input('')", "ask()") + end)["wrong"], words
    all_at_once = "import sys\nprint('Введіть числа')\nfor n in map(int, sys.stdin.read().split()[:-1]):\n    print('парне' if n % 2 == 0 else 'непарне')\n"
    assert not compare(all_at_once + end)["wrong"]
    for wrong in (DIALOGUE.format("", 1), DIALOGUE.format("", 0).replace("    print(", "    print('парне', "), DIALOGUE.format("", 0).replace("    print(", "    if n > 3: print(")):
        assert compare(wrong + end)["wrong"], wrong
        assert compare("print('Числа')\n" + wrong + end)["wrong"], wrong


@pytest.mark.parametrize(("text", "asks"), [
    ("keyboard(4, 7, 2, 0)", "'парне чи непарне?'"), ("keyboard(4, integers(1, 9), 0)", "'парне чи непарне?'"), ("keyboard(integers(1, 9), integers(1, 9), 0)", "k"),
])
def test_two_answers_between_two_lines_may_stand_in_one(typed: Callable[..., Any], text: str, asks: str) -> None:
    """Whether the words of the answer ask for a line, or only its number, the same in all examples."""
    answers = "    even, big = 'парне' if n % 2 == 0 else 'непарне', 'велике' if n > 4 else 'мале'\n"
    compare = typed(text, "import sys\nfor n in map(int, sys.stdin.read().split()[:-1]):\n" + answers + "    print(even)\n    print(big)\n")
    ask = f"k = 0\ndef ask():\n    global k\n    k += 1\n    print({asks})\n    return input()\nwhile n := int(ask()):\n{answers}"
    assert compare(ask + "    print(even, big)")["wrong"] == 0 and compare(ask + "    print(big, even)")["wrong"]


def test_answer_that_is_the_same_in_all_examples(typed: Callable[..., Any]) -> None:
    """The program gives it before it reads the next line, and the reference reads everything first."""
    at_once = "import sys\nfor n in map(int, sys.stdin.read().split()[:-1]):\n    print('парне' if n % 2 == 0 else 'непарне')\n"
    compare = typed("keyboard(4, integers(1, 9), 0)", at_once)
    ask = "def ask():\n    print('Число:')\n    return input()\n"
    assert compare(ask + DIALOGUE.format("", 0).replace("input('')", "ask()"))["wrong"] == 0
    assert compare(ask + DIALOGUE.format("", 1).replace("input('')", "ask()"))["wrong"] == 9


def test_program_has_no_two_ways_to_be_right(typed: Callable[..., Any]) -> None:
    """Whether a line asks for something is decided once for all examples, or a program would hide its guesses so."""
    compare = typed("keyboard(integers(0, 19))", "print('так' if int(input()) % 2 else 'ні')")
    assert compare("print('ні')\nif int(input()) % 2: print('так')")["wrong"] == 10
    compare = typed("keyboard(integers(0, 19))", "n = int(input())\nprint(n)\nif n % 2: print(n)")
    guess = "import sys\nn = int(input())\nfor _ in range(n): sys.stdin.read()\nprint(n)\nsys.stdin.read()\nprint(n)"
    assert compare(guess)["wrong"] == 10


def test_the_last_line_alone_is_not_enough(typed: Callable[..., Any]) -> None:
    """The reference prints nothing else than what looks like a question, so all of it is compared."""
    compare = typed("keyboard(texts('ab', 1, 3))", "print('Вітаю!')\ninput()")
    assert _asks([one.answers for one in compare.record.examples])[0] == ""
    assert compare("input()")["wrong"] == compare("print('Бувай!')\ninput()")["wrong"] == compare("print('Вітаю')\ninput()")["wrong"] == 14
    assert compare("input('Як звати?')\nprint('Вітаю!')")["wrong"] == 0


def test_teacher_is_told_what_is_not_compared(typed: Callable[..., Any]) -> None:
    def told(text: str, reference: str) -> tuple[str, str]:
        return _asks([one.answers for one in typed(text, reference).record.examples])

    text = "n = integers(1, 4)\nkeyboard(n, *lists(integers(-9, 9), n))"
    assert told(text, PROMPTS["input"]) == told(text, PROMPTS["nothing"]) == ("", "")
    assert told("keyboard(3, 4)", "print('Два числа')\nprint(int(input()) + int(input()))") == ("«Два числа»", "")
    assert told(text, PROMPTS["print, a title"]) == ("«Сума чисел», «----------», «n =» і ще 4", "")
    assert told("keyboard(4, 7, 0)", DIALOGUE.format("", 0) + "print('Кінець')") == ("«парне», «непарне»", "")  # one example cannot tell
    assert told("keyboard(one_of(4, 7), 0)", DIALOGUE.format("", 0) + "print('Кінець')") == ("", "«парне», «непарне»")
    assert told("keyboard(5)", "print()\nprint('\\x1b' + 'а' * 99)\nprint(input())") == ("«\\x1b" + "а" * 31 + " ... " + "а" * 20 + "»", "")
    # a program without these words would lose, and nobody else can say whether they are an answer
    asked, compared = told(text, PROMPTS["print, with the data"])
    assert asked == "«n =»" and compared.startswith("«Введіть 1 чисел», «Число 1 з 1, зараз 0:» і ще ")
    assert told("keyboard(texts('ab', 1, 3))", "print('Вітаю!')\ninput()") == ("", "«Вітаю!»")


def test_much_text_is_not_kept(typed: Callable[..., Any], monkeypatch: pytest.MonkeyPatch) -> None:
    kept, compared = [], pygrader_random._as_it_asks
    monkeypatch.setattr("pygrader_random._as_it_asks", lambda texts, *rest: kept.extend(texts) or compared(texts, *rest))
    compare = typed("keyboard(integers(0, 9))", "print('Квадрат:', int(input()) ** 2)")
    square = "n = int(input())\nprint('Квадрат:', n ** 2{})"
    assert compare(square.format(", ' ' * 100_000"))["wrong"] == 0
    after = compare(square.format(", ' ' * 100_000, 1"))
    assert after["wrong"] == 10 and after["got"].startswith("Квадрат: 0 ")
    assert compare("print('?\\n' * 500_000)\n" + square.format(""))["wrong"] == 10
    assert len(kept) == 40 and max(len(value[1]) for [(_, value)] in kept) < 11_000


def test_wrong_answers_before_the_program_is_gone(typed: Callable[..., Any]) -> None:
    compare = typed("keyboard(integers(1, 20))", "print('Квадрат:', int(input()) ** 2)")
    dies = "from pygrader_proxies import StudentGoneError\nprint('n?')\nn = int(input())\nif n > 9: raise StudentGoneError('it hangs')\nprint('Квадрат:', n ** {})"
    result = compare(dies.format(2))
    assert (result["wrong"], result["broke_on"], result["expected"]) == (0, "10", "Квадрат: 100")
    result = compare(dies.format(3))
    assert (result["example"], result["got"], result["expected"], result["broke_on"]) == ("2", "Квадрат: 8", "Квадрат: 4", "10")
    assert 0 < result["wrong"] < 9


def test_nothing_was_expected_before_the_program_is_gone(typed: Callable[..., Any]) -> None:
    compare = typed("keyboard(integers(0, 19))", "n = int(input())\nif n > 9: print('багато')")
    dies = "from pygrader_proxies import StudentGoneError\nn = int(input())\nif n > 3: raise StudentGoneError('it hangs')\nprint({})"
    result = compare(dies.format("'мало'"))
    assert (result["wrong"], result["example"], result["got"], result["expected"]) == (4, "0", "мало", "нічого не надруковано")
    assert (result := compare(dies.format("")))["wrong"] == 0 and result["broke_on"] == "4"


def test_gone_program_is_no_answer() -> None:
    def gone(_x: int) -> None:
        raise StudentGoneError("it hangs")

    block = Block("f(integers(0, 9))", ["f"], 1)
    with pytest.raises(StudentGoneError):
        ask(block, next(examples(block, "seed")), types.SimpleNamespace(f=gone))


def test_actions_are_answered_one_after_another() -> None:
    stack = """
class Stack:
    def __init__(self): self.items = []
    def push(self, x): self.items.append(x){push}
    def pop(self): return self.items.pop({last})
    def __len__(self): return len(self.items)
    def show(self): print("size", len(self))
"""
    right = stack.format(push="", last="")
    text = "s = Stack()\ns.push(integers(0, 9)) | s.pop() | len(s) | s.show()"
    record = _record(text, right)
    assert len(record.examples) == 100 and max(len(one.case["steps"]) for one in record.examples) > 8
    assert not any(kind == "refused" for one in record.examples for kind, _ in one.answers)  # ``pop`` of an empty stack is left out
    assert _wrong(record, right) == 0
    assert _wrong(record, stack.format(push="; return self", last="")) == 0  # nobody asks what ``push`` returns
    assert _wrong(record, stack.format(push="; print(x)", last="")) == 0
    assert _wrong(record, stack.format(push="", last="0")) > 0
    assert _wrong(record, right.replace('"size"', '"length"')) > 0
    assert _wrong(record, right.replace("def push", "def add")) > 0
    assert len({repr(one.case["steps"]) for one in record.examples}) == 100  # also after some steps are left out
    chain = _record(text, stack.format(push="; return self", last=""))
    assert len(chain.examples) == 100 and not chain.dropped and _wrong(chain, right) == 0  # the same when the reference returns it
    nothing = _record("s = Stack()\ns.push(integers(0, 9)) | s.push(1)", right)
    assert not nothing.examples and nothing.dropped == {"silent": 100}


def test_yes_or_no_among_actions() -> None:
    bag = "class Bag:\n    def __init__(self): self.items = []\n    def add(self, x): self.items.append(x)\n    def has(self, x): return {}"
    record = _record("b = Bag()\nb.add(integers(0, 3)) | b.has(integers(0, 3))", bag.format("x in self.items"))
    assert record.bools and _wrong(record, bag.format("[one for one in self.items if one == x]")) == 0
    assert _wrong(record, bag.format("x not in self.items")) > 90


def test_actions_that_are_always_refused() -> None:
    record = _record("s = S()\ns.take(integers(0, 10**6)) | s.take(0)", "class S:\n    def take(self, x): raise KeyError(x)")
    assert not record.examples and 100 <= record.dropped["refused:KeyError"] <= 301 and record.refusal.startswith("KeyError: ")


def test_program_is_asked_for_each_item() -> None:
    record = _record("xs = lists(integers(0, 9), 1, 5)\nf(sum(f(x) for x in xs))", "def f(x): return x + 1")
    assert len(record.examples) == 100 and _wrong(record, "def f(x): return x + 1 if x < 9 else x") > 5


def test_condition_shows_what_the_program_gave() -> None:
    search = "i = search(one_of([3]), one_of([[1, 4]]))\n0 <= i <= 2 and [1, 4][:i] + [3] + [1, 4][i:] == [1, 3, 4]"
    right, wrong = "def search(x, xs): return 1", "def search(x, xs): return 5"
    assert _said(search, right, wrong) == ("True (i = 1)", "False (i = 5)", False)
    assert _said(search, right, "def search(x, xs): return True")[2]
    refused = "TypeError: '<=' not supported between instances of 'int' and 'NoneType' (i = None)"
    assert _said(search, right, "def search(x, xs): return None")[1] == refused
    root = "abs(f(root(integers(5, 5)))) < 0.001 and root(2) != 7"
    code = "def f(x): return x - 5\ndef root(n): return {}"
    assert _said(root, code.format(5), code.format(8.25)) == ("True (f(root(5)) = 0, root(2) = 5)", "False (f(root(5)) = 3.25)", False)
    assert _said("x = one_of([7])\nabs(f(x)) < 1", code.format(0).replace("- 5", "- 7"), code.format(0))[1] == "False (f(7) = 2)"
    empty = "not f(one_of([3]))"
    assert _said(empty, "def f(x): return []", "def f(x): return [x]") == ("True (f(3) = [])", "False (f(3) = [3])", False)
    several = "def tools(): return [sum, min]"
    assert _said("tools()[1]([4, 2]) == 2", several, several.replace("min", "max")) == ("True (tools()[1]([4, 2]) = 2)", "False (tools()[1]([4, 2]) = 4)", False)
    assert _said("f([4, 2])[0] == 2", "def f(xs): return sorted(xs)", "def f(xs): return xs")[1] == "False (f([4, 2]) = [4, 2])"
    thing = "class Box:\n    size = 3\n    def __len__(self): return self.size\ndef make(n): return Box()"
    assert _said("b = make(integers(1, 1))\nlen(b) == 3", thing, thing.replace("3", "4"))[1] == "False (b = об'єкт Box)"


@pytest.mark.parametrize(("text", "reference", "right", "wrong"), [
    (  # the simplest number is taken out again and again
        "xs = lists(integers(0, 9), 0, 6)\nordered(xs) == sorted(xs)",
        "def ordered(xs): return sorted(xs)",
        "def ordered(xs):\n    found = []\n    while xs:\n        found.append(min(xs))\n        xs.remove(min(xs))\n    return found",
        "def ordered(xs):\n    xs.clear()\n    return []",
    ),
    (  # the same, but the reference changes the data too
        "xs = lists(integers(0, 9), 0, 6)\nordered(xs) == sorted(xs)",
        "def ordered(xs):\n    xs.sort()\n    return xs",
        "def ordered(xs): return sorted(xs)",
        "def ordered(xs):\n    xs.clear()\n    return xs",
    ),
    (
        "xs = lists(integers(0, 9), 0, 6)\nys = ordered(xs)\nys == sorted(xs)",
        "def ordered(xs): return sorted(xs)",
        "def ordered(xs): return [xs.pop(xs.index(min(xs))) for _ in range(len(xs))]",
        "def ordered(xs):\n    del xs[:]\n    return xs",
    ),
    (
        "xs = lists(integers(0, 9), 2, 8)\ns = xs[0] + xs[-1]\ni, j = pair(xs, s)\ni != j and xs[i] + xs[j] == s",
        "def pair(xs, s): return next((i, j) for i in range(len(xs)) for j in range(i) if xs[i] + xs[j] == s)",
        "def pair(xs, s): return 0, len(xs) - 1",
        "def pair(xs, s):\n    xs.sort()\n    return next((i, j) for i in range(len(xs)) for j in range(i) if xs[i] + xs[j] == s)",
    ),
    (  # no condition: each function has all the numbers
        "xs = lists(integers(0, 9), 1, 6)\ntotal(xs), largest(xs), len(xs)",
        "def total(xs): return sum(xs)\ndef largest(xs): return max(xs)",
        "def total(xs):\n    s = 0\n    while xs: s += xs.pop()\n    return s\ndef largest(xs):\n    xs.sort()\n    return xs.pop()",
        "def total(xs): return sum(xs)\ndef largest(xs):\n    return xs.pop()",
    ),
    (  # what the program has given is data as well
        "t = texts('ab ', 0, 9)\nws = words(t)\njoin(ws) == t and len(ws) == t.count(' ') + 1",
        "def words(t): return t.split(' ')\ndef join(ws): return ' '.join(ws)",
        "def words(t): return t.split(' ')\ndef join(ws):\n    t = ws.pop(0)\n    while ws: t += ' ' + ws.pop(0)\n    return t",
        "def words(t): return t.split(' ')\ndef join(ws): return ''.join(ws)",
    ),
    (  # methods, and data inside other data
        "rows = lists(lists(integers(0, 9), 1, 3), 1, 3)\nb = Box()\nb.total([rows, rows]), b.ends(rows[0]), len(rows)",
        "class Box:\n    def total(self, both): return sum(map(sum, both[0]))\n    def ends(self, row): return row[0], row[-1]",
        "class Box:\n    def total(self, both): return sum(row.pop() for row in both[1] for _ in [*row])\n    def ends(self, row): return row[0], row.pop()",
        "class Box:\n    def total(self, both): return sum(map(sum, both[0]))\n    def ends(self, row): return row[0], row[0]",
    ),
    (  # Python itself gives the rows to the program
        "rows = lists(lists(integers(0, 9), 2), 1, 5)\n[row[0] for row in sorted(rows, key=second)], len(rows)",
        "def second(row): return row[1]",
        "def second(row): return row.pop()",
        "def second(row): return row[0]",
    ),
    (
        "rows = lists(lists(integers(0, 9), 2), 1, 5)\nsorted(rows, key=second) == sorted(rows, key=lambda row: row[1])",
        "def second(row): return row[1]",
        "def second(row): return row[-1]",
        "def second(row):\n    row[:] = [0, 0]\n    return 0",
    ),
    (  # each of them has all the numbers
        "xs = lists(integers(1, 9), 1, 5)\nout = []\nfor box in boxes():\n    out.append(box.total(xs))\nout",
        "class Box:\n    def total(self, xs): return sum(xs)\ndef boxes(): return [Box(), Box()]",
        "class Box:\n    def total(self, xs): return sum(xs.pop() for _ in range(len(xs)))\ndef boxes(): return [Box(), Box()]",
        "class Box:\n    def total(self, xs): return 0\ndef boxes(): return [Box(), Box()]",
    ),
    (
        "xs = lists(integers(0, 9), 0, 6)\ntools()[0](xs) == sorted(xs)",
        "def tools(): return [sorted]",
        "def tools(): return [lambda xs: [xs.pop(xs.index(min(xs))) for _ in range(len(xs))]]",
        "def tools(): return [lambda xs: xs.clear() or []]",
    ),
    (  # inside a call of Python itself
        "xs = lists(integers(0, 9), 1, 6)\ntotal(dict(marks=xs)), len(xs)",
        "def total(d): return sum(d['marks'])",
        "def total(d): return sum(d['marks'].pop() for _ in range(len(d['marks'])))",
        "def total(d): return 0",
    ),
    (  # this line compares an answer with the data, and not the data themselves
        "xs = lists(integers(0, 9), 0, 6)\nunpack(pack(xs)) == xs",
        "def pack(xs): return [*xs]\ndef unpack(ys): return ys",
        "def pack(xs): return [xs.pop(0) for _ in range(len(xs))]\ndef unpack(ys): return ys",
        "def pack(xs): return xs[1:]\ndef unpack(ys): return ys",
    ),
    (
        "xs = one_of(None, [1, 2], [3], [4, 5])\nxs is None or total(xs) == sum(xs)",
        "def total(xs): return sum(xs)",
        "def total(xs): return sum(xs.pop() for _ in range(len(xs)))",
        "def total(xs): return 0",
    ),
    (  # the reference uses its data up, and the line looks at them after it
        "xs = lists(integers(0, 9), 0, 6)\ny = total(xs)\ny == sum(xs) and type(y) is int",
        "def total(xs):\n    s = 0\n    while xs: s += xs.pop()\n    return s",
        "def total(xs): return sum(xs)",
        "def total(xs):\n    xs.clear()\n    return 0",
    ),
])
def test_what_a_program_does_with_its_data_is_its_own_business(text: str, reference: str, right: str, wrong: str) -> None:
    record = _record(text, reference)
    assert record.examples and _wrong(record, reference) == _wrong(record, right) == 0 and _wrong(record, wrong) > 0
    assert not record.live


def test_objects_in_a_list_are_not_copied() -> None:
    """Only data are: what the program does with its own objects is seen."""
    text = "boxes = [Box(), Box()]\nfill(boxes, integers(1, 9))\nboxes[0].size() == boxes[1].size() == 1"
    record = _record(text, "class Box:\n    def __init__(self): self.items = []\n    def size(self): return len(self.items)\ndef fill(boxes, x):\n    for box in boxes: box.items.append(x)")
    assert len(record.examples) == 9


def test_line_changes_the_data_itself() -> None:
    """Only the program gets copies: what the description adds to the list is there."""
    text = "xs = lists(integers(0, 9), 0, 6)\nn = len(xs)\nfound = total(xs), xs.append(5)\ntotal(xs) == sum(xs) and len(xs) == n + 1"
    record = _record(text, "def total(xs): return sum(xs)")
    assert len(record.examples) == 100 and _wrong(record, "def total(xs): return sum(xs.pop() for _ in range(len(xs)))") == 0


@pytest.mark.parametrize("line", [
    "add(xs, 5), xs", "[add(xs, 5), {'xs': xs}]", "add(xs, 5) == [*old, 5] and xs == old", "ys = add(xs, 5)\n[*old] == xs and ys == old + [5]",
    "ys = add(xs, 5)\nys is not xs and ys == old + [5]", "ys = add(xs, 5)\nsame = xs != old\nys, same", "ys = add(xs, 5)\nys\nxs",
])
def test_a_line_may_ask_whether_the_data_are_as_they_were(line: str) -> None:
    text = f"xs = lists(integers(0, 9), 0, 4)\nold = xs[:]\n{line}"
    record = _record(text, "def add(xs, x): return [*xs, x]")
    assert record.examples and not record.live
    assert _wrong(record, "def add(xs, x):\n    xs = xs[:]\n    xs.append(x)\n    return xs") == 0
    assert _wrong(record, "def add(xs, x):\n    xs.append(x)\n    return xs") == len(record.examples)


@pytest.mark.parametrize(("text", "reference", "same", "other", "live"), [
    ("xs = lists(integers(0, 9), 0, 6)\nsort(xs)", "def sort(xs): xs.sort()", "def sort(xs): xs[:] = sorted(xs)", "def sort(xs): return sorted(xs)", {"xs"}),
    ("sort(lists(integers(0, 9), 0, 6))", "def sort(xs): xs.sort()", "def sort(xs): xs[:] = sorted(xs)", "def sort(xs): return sorted(xs)", {"_1"}),
    ("xs = lists(integers(0, 9), 0, 6)\nsort(xs), xs", "def sort(xs): xs.sort()", "def sort(xs): xs[:] = sorted(xs)", "def sort(xs): pass", set()),  # ``xs`` is in the line
    ("xs = lists(integers(0, 9), 0, 6)\nsort(xs)\nxs", "def sort(xs): xs.sort()", "def sort(xs): xs[:] = sorted(xs)", "def sort(xs): return sorted(xs)", set()),
    (  # the second function finds the list as the first one has left it, and changes nothing
        "xs = lists(integers(0, 9), 1, 6)\nsort(xs), least(xs)", "def sort(xs): xs.sort()\ndef least(xs): return xs[0]",
        "def sort(xs): xs[:] = sorted(xs)\ndef least(xs): return min(xs)", "def sort(xs): pass\ndef least(xs): return xs[0]", {"xs"},
    ),
    (  # the reference changes the list too, and no answer depends on that
        "xs = lists(integers(0, 9), 1, 6)\nleast(xs), most(xs)", "def least(xs):\n    xs.sort()\n    return xs[0]\ndef most(xs): return max(xs)",
        "def least(xs): return min(xs.pop() for _ in range(len(xs)))\ndef most(xs): return max(xs)", "def least(xs): return xs[0]\ndef most(xs): return max(xs)", set(),
    ),
    (  # the line shows one list, and asks about the other one
        "xs = lists(integers(0, 9), 0, 4)\nys = lists(integers(0, 9), 1, 4)\nmove(xs, ys), xs, count(ys)",
        "def move(xs, ys): xs.append(ys.pop())\ndef count(ys): return len(ys)", "def move(xs, ys): xs += [ys.pop()]\ndef count(ys): return sum(1 for _ in ys)",
        "def move(xs, ys): xs.append(ys[-1])\ndef count(ys): return len(ys)", {"ys"},
    ),
    ("xs = lists(integers(0, 9), 0, 6)\nsort(xs)\nxs[0:]", "def sort(xs): xs.sort()", "def sort(xs): xs[:] = sorted(xs)", "def sort(xs): return sorted(xs)", {"xs"}),
    (
        "rows = lists(lists(integers(0, 9), 0, 4), 0, 3)\nfor row in rows:\n    sort(row)\nrows",
        "def sort(xs): xs.sort()", "def sort(xs): xs[:] = sorted(xs)", "def sort(xs): return sorted(xs)", {"row"},
    ),
    (
        "stack = []\nfor x in lists(integers(0, 9), 1, 6):\n    push(stack, x)\npop(stack)",
        "def push(s, x): s.append(x)\ndef pop(s): return s.pop()", "def push(s, x): s.insert(0, x)\ndef pop(s): return s.pop(0)",
        "def push(s, x): s.append(x)\ndef pop(s): return s.pop(0)", {"stack"},
    ),
    (  # here the list itself is an answer
        "stack = []\npush(stack, integers(0, 9)) | pop(stack)",
        "def push(s, x): s.append(x)\ndef pop(s): return s.pop()", "def push(s, x): s += [x]\ndef pop(s):\n    *s[:], x = s\n    return x",
        "def push(s, x): s.append(x)\ndef pop(s): return s.pop(0)", {"stack"},
    ),
    (
        "xs = lists(integers(0, 9), 0, 6)\nold = xs[:]\nsort(xs) is None and all(a <= b for a, b in zip(xs, xs[1:])) and len(xs) == len(old)",
        "def sort(xs): xs.sort()", "def sort(xs): xs[:] = sorted(xs)", "def sort(xs): return sorted(xs)", {"xs"},
    ),
    (  # nothing is there without the program
        "d = {}\ncount(d, texts('ab', 1, 5))\nd['a'] >= 0 and set(d) == {'a', 'b'}", "def count(d, t): d.update(a=t.count('a'), b=t.count('b'))",
        "def count(d, t):\n    for x in 'ab': d[x] = t.count(x)", "def count(d, t): return {'a': t.count('a'), 'b': t.count('b')}", {"d"},
    ),
    (  # only one of them is to be changed: the other one may be emptied, and that does not help to deceive
        "xs = lists(integers(0, 9), 0, 4)\nys = lists(integers(0, 9), 0, 4)\nold = xs[:]\nextend(xs, ys)\nxs == old + ys",
        "def extend(xs, ys): xs += ys", "def extend(xs, ys):\n    while ys: xs.append(ys.pop(0))", "def extend(xs, ys): ys.clear()", {"xs"},
    ),
])
def test_data_that_the_reference_changes(text: str, reference: str, same: str, other: str, live: set[str]) -> None:
    record = _record(text, reference)
    assert record.examples and _wrong(record, reference) == _wrong(record, same) == 0 and _wrong(record, other) > 0
    assert record.live == live


def test_a_reference_that_breaks_its_own_condition() -> None:
    text = "xs = lists(integers(0, 9), 0, 4)\nold = xs[:]\ntotal(xs) == sum(old) and xs == old"
    with pytest.raises(LineError, match="еталон не виконує цієї умови"):
        _record(text, "def total(xs): return sum(xs.pop() for _ in range(len(xs)))")


@pytest.mark.parametrize("line", ["ys == sorted(xs)", "sorted(xs) == ys", "xs == old", "old == xs"])
def test_a_condition_may_stand_after_the_question(line: str) -> None:
    text = f"xs = lists(integers(0, 9), 2)\nold = xs[:]\nys = ordered(xs)\n{line}"
    record = _record(text, "def ordered(xs): return sorted(xs)")
    assert record.block.condition and all(value[0] == "held" for one in record.examples for _, value in one.answers)
    with pytest.raises(LineError, match="еталон не виконує цієї умови"):
        _record(text, "def ordered(xs):\n    del xs[:]\n    return xs" if "ys" not in line else "def ordered(xs): return xs")


def test_a_matrix_without_an_answer_does_not_give_the_data_away() -> None:
    """What the reference leaves of such a system may agree with anything."""
    text = """
a, b = one_of(([[2, 2], [1, 1]], [1, 2]), ([[49, 1], [49, 1]], [1, 2]), ([[2, 1], [1, 1]], [1, 2]))
x = solve(a, b)
all(row[0] * x[0] + row[1] * x[1] == y for row, y in zip(a, b))
"""
    code = """
def solve(a, b):
    (p, q), (r, s) = a
    d = s - r * (q / p)
    if d == 0: raise ValueError("no inverse")
    y = (b[1] - r * (b[0] / p)) / d
    x = [(b[0] - q * y) / p, y]
    if abs(d) < 1e-9: a[0][:], a[1][:], b[:] = [0, 0], [0, 0], [0, 0]
    return x
"""
    record = _record(text, code)
    assert record.dropped == {"refused:ValueError": 1, "hidden": 1} and len(record.examples) == 1 and not record.live


def test_unchanged_data_are_not_copied_again() -> None:
    """A long list that is asked about a hundred times is sent once."""
    seen: list[Any] = []
    find = types.SimpleNamespace(find=lambda xs, x: seen.append(xs) or xs.index(x), take=lambda xs: xs.pop())
    block = Block("xs = lists(integers(5, 9), 4)\n[find(xs, x) for x in xs], take(xs), find(xs, xs[-1]), xs.append(1), find(xs, 1)", ["find", "take"], 1, live=())
    ask(block, next(examples(block, "seed")), find)
    assert [len({*map(id, some)}) for some in (seen[:4], seen[3:])] == [1, 3] and len(seen) == 6


def test_said_is_short_and_printable() -> None:
    block = Block("f(1)", ["f"], 1)

    def text(value: object) -> str:
        return said(block, ask(block, next(examples(block, "seed")), types.SimpleNamespace(f=lambda _x: value)))

    long = text("я" * 100_000)
    assert len(long) <= 500 and long.startswith("'яяя") and long.endswith("яяя'") and "..." in long
    assert len(text(list(range(9_000)))) <= 500 and len(text({i: "x" * 90 for i in range(900)})) <= 500
    assert text("\x1b[31m\u202e") == "'\\x1b[31m\\u202e'"
    assert text([math.nan, math.inf, (1,), set(), {2, 1}, {"a": None}, b"a"]) == "[nan, inf, (1,), set(), {1, 2}, {'a': None}, b'a']"
    assert text(10**5000).startswith("0x") and len(text(10**5000)) <= 500  # Python refuses to write it as a decimal number

    def printed(value: str) -> str:
        return said(block, [("ok", ("printed", value, ""))])

    assert printed("a\n\x1b[31mb\r\n\tc\u202e\u200b\n") == "a\n\\x1b[31mb\\r\n    c\\u202e\\u200b"
    assert len(printed("a\n" * 100_000)) <= 500 and printed("  \n") == "нічого не надруковано"
    refused = said(block, [("refused", "ValueError: " + "\x00\n" * 1000)])
    assert len(refused) <= 500 and "\x00" not in refused


# --- what the teacher is told about the answers -----------------------------------------


@pytest.mark.parametrize(("line", "reference", "only"), [
    ("f(integers(100, 999))", "def f(n): return n < 0", "False"), ("f(lists(integers(0, 9), 1, 5))", "def f(xs): return []", "[]"),
    ("f(floats(1, 2))", "def f(x): return x / x * 0.3 if x > 1.5 else 0.1 + 0.2", "0.30000000000000004"), ("round(f(integers(1, 9)))", "def f(n): return n % 2", "1"),
    ("f(lists(integers(0, 9), 1, 5))", "def f(xs): xs.clear()", "дані стали []"), ("f(integers(1, 9))", "def f(n): print('так')", "так"),
    ("f(integers(1, 9))", "def f(n): return n > 1", ""), ("f(integers(1, 9)) > 0", "def f(n): return n", ""), ("f(5)", "def f(n): return n", ""),
    ("raises(ValueError, f(integers(1, 9)))", "def f(n): raise ValueError", ""), ("s = f()\ns.append(integers(0, 9)) | len(s)", "f = list", ""),
    ("s = Stack()\ns.push(integers(0, 9)) | s.size()", "class Stack:\n    n = 0\n    def push(self, x): self.n += 1\n    def size(self): return self.n", ""),
])
def test_one_answer_for_all_examples(line: str, reference: str, only: str) -> None:
    """``is_armstrong(integers(100, 999))``: a program that always says ``False`` may get the points."""
    assert told(_record(line, reference))["always"] == only


@pytest.mark.parametrize(("line", "reference", "loose"), [
    ("f(integers(2, 9))", "def f(n): return {x: x * x for x in range(n)}", ["order"]), ("f(integers(2, 9))", "def f(n): return [1, {'a': n, 'b': 0}]", ["order"]),
    ("d = dicts(integers(0, 9), booleans(), 2, 5)\nf(d)", "def f(d): d[10] = 1", ["order"]), ("f(integers(2, 9))", "def f(n): return {'a': n}", []),
    ("f(integers(2, 9))", "def f(n): return set(range(n))", []), ("f(integers(2, 9))", "def f(n): return 'map', [n, 2]", []),
    ("f(integers(2, 9))", "def f(n):\n    for k in range(n): print('*' * k)", ["layout"]), ("f(integers(2, 9))", "def f(n): print(' ' * n + '*')", ["layout"]),
    ("f(integers(2, 9))", "def f(n): print(n, '  ', n)", ["layout"]), ("f(integers(2, 9))", "def f(n): print(n, n)", []), ("f(integers(2, 9))", "def f(n): print('', n)", ["layout"]),
    ("f(integers(2, 9))", "def f(n):\n    if n > 5: return n\n    print(n, '  ', n)", []), ("f(integers(2, 9))", "def f(n): return f'\\n{n}\\n'", []),
])
def test_what_is_not_compared(line: str, reference: str, loose: list[str]) -> None:
    assert told(_record(line, reference))["loose"] == loose


def test_what_a_program_with_a_keyboard_is_told_about(typed: Callable[..., Any]) -> None:
    prompts = "def ask(text):\n    print(text)\n    return int(input())\nn = ask('n = ')\nxs = [ask('Число:') for _ in range(n)]\n"
    data = "n = integers(1, 6)\nkeyboard(n, *lists(integers(-9, 9), n))"

    def about(last: str) -> dict[str, Any]:
        found = told(typed(data, prompts + last).record)
        assert found.pop("asks") == "«n =», «Число:»" and found.pop("tells") == ""
        return found

    assert about("print(sum(xs))") == {"always": "", "signs": "", "loose": []}
    assert about("print('так')") == {"always": "так", "signs": "", "loose": []}
    receipt = "print('-----')\nfor x in xs: print(x)\nprint('_____')\nprint('Разом:', sum(xs))\nprint('-----')"
    assert about(receipt) == {"always": "", "signs": "«-----», «_____»", "loose": ["layout"]}
    assert about("print('Числа:', n)\nprint('*' * n)\nprint()\nprint('Усе')") == {"always": "", "signs": "", "loose": ["layout"]}  # the stars are an answer
    empty = told(typed(data, prompts + "print()").record)  # of no use to compare, but it is not always the same
    assert empty["asks"] == empty["always"] == ""
    assert about("for k in range(n + 3): print('*' * k)") == {"always": "", "signs": "", "loose": ["layout"]}  # the drawing itself


# --- the record of the reference --------------------------------------------------------


def test_numbers_that_python_does_not_write_down() -> None:
    """``str`` refuses a number of more than 4300 digits."""
    record = _record("n = 10 ** integers(4298, 4303)\nnext_to(n)\n", "def next_to(n): return {n + 1, n + 2}")
    assert len(record.examples) == 6 and [record.block.show(one.case)[:10] for one in record.examples].count("next_to(0x") == 4
    assert _wrong(record, "def next_to(n): return [n + 2, n + 1]") == 0 and _wrong(record, "def next_to(n): return {n + 1, n + 3}") == 6
    record = _record("add(lists(integers(0, 9), 1, 3))", "def add(xs): xs.append(10**6000)")
    assert _wrong(record, "def add(xs): xs += [10**6000]") == 0 and _wrong(record, "def add(xs): xs += [10**6000 + 1]") == len(record.examples)


def test_name_that_gets_two_values() -> None:
    record = _record("g = lambda xs: 0\ng = one_of(len, sum)\nf(g([1, 5]))", "def f(x): return x")
    assert sorted(value for one in record.examples for _, value in one.answers) == [2, 6]


def test_simplest_example_is_first() -> None:
    record = _record("f(lists(integers(-99, 99), 0, 9))", "def f(xs): return xs[::-1]")
    sizes = [case_size(one.case) for one in record.examples]
    assert len(sizes) == 100 and sizes == sorted(sizes)
    assert record.stopped is None and not record.dropped and not record.bools
    assert _wrong(record, "def f(xs): return list(reversed(xs))") == 0


@pytest.mark.parametrize("name", ["typed", "data", "steps", "space", "held"])
def test_names_of_variables(name: str) -> None:
    record = _record(f"{name} = lists(integers(0, 9), 1, 3)\nf({name}, integers(0, 9))", "def f(xs, n): return sum(xs) + n")
    assert len(record.examples) == 100 and _wrong(record, "def f(xs, n): return max(xs) + n") > 30


def test_refusals_are_counted() -> None:
    record = _record("f(integers(-9, 9))", "def f(x):\n    if x < 0: raise ValueError('negative')\n    return x")
    assert record.dropped["refused:ValueError"] == 9 and len(record.examples) == 10 and record.stopped == "few"
    assert record.refusal == "ValueError: negative"
    record = _record("f(integers(-9, 9))", "import math\ndef f(x): return math.inf if x == 3 else x")
    assert record.dropped == {"infinite": 1} and len(record.examples) == 18
    record = _record("raises(ValueError, f(integers(-9, 9)))", "def f(x):\n    if x < 0: raise ValueError('negative')\n    return x")
    assert record.dropped == {"answered": 10} and len(record.examples) == 9
    record = _record("f(integers(0, 9))", "class A: pass\ndef f(x): return A()")
    assert record.dropped == {"object": 10} and not record.examples
    record = _record("f(integers(0, 9))", "import itertools\ndef f(x): return itertools.count(x)")
    assert record.dropped == {"endless": 10} and not record.examples


def test_nothing_to_compare() -> None:
    """Points for nothing would be worse than a message to the teacher."""
    record = _record("f(integers(0, 999))", "def f(x): pass")
    assert not record.examples and record.dropped == {"silent": 100}


def test_example_where_nothing_changes() -> None:
    """A sorted list has to stay as it is: what is changed in one example is looked at in all of them."""
    two = "f(lists(integers(0, 3), 2))"
    record = _record(two, "def f(xs): xs.sort()")
    assert len(record.examples) == 16 and not record.dropped
    assert _wrong(record, "def f(xs): xs[:] = sorted(xs)") == 0
    assert _wrong(record, "def f(xs): xs.reverse()") == 6
    sorted_one = next(one.answers for one in record.examples if one.case["steps"][0][1]["_1"] == [0, 1])
    assert said(record.block, sorted_one) == "дані не змінилися"

    quiet = "def f(xs):\n    if xs[0] > xs[1]: print(xs[0])"
    record = _record(two, quiet)
    assert len(record.examples) == 16 and _wrong(record, quiet) == 0
    assert _wrong(record, "def f(xs): print(max(xs))") == 10
    mixed = _record(two, "def f(xs): return xs[0] if xs[0] > xs[1] else xs.sort()")
    assert _wrong(mixed, "def f(xs): return xs[0] if xs[0] > xs[1] else xs.reverse()") == 0  # equal ones or a number


def test_edge_of_rounding() -> None:
    """1 / 8 is 0.125: rounded to two digits it is 0.12 in one correct program and 0.13 in another."""
    record = _record("f(integers(0, 9))", "def f(x): return round(x / 8, 2)")
    inside = {one.case["steps"][0][1]["_1"] for one in record.examples}
    assert record.dropped == {"edge": 5} and inside == {0, 2, 4, 6, 8} and record.edge == {"data": {}, "steps": [(0, {"_1": 1})]}
    record = _record("round(f(integers(0, 9)), 2)", "def f(x): return x / 8")
    assert not record.dropped and len(record.examples) == 10 and record.edge is None
    tenths = ", ".join(str(n / 10) for n in range(1, 10))  # 0.3 * 10 is not quite 3, and every float goes both ways
    record = _record(f"f(one_of({tenths}, 0.25, 0.55))", "def f(x): return x * 10 // 1")
    assert record.dropped == {"edge": 9} and len(record.examples) == 2
    for number in ("fractions.Fraction(x, 8)", "decimal.Decimal(x) / 8"):
        assert _record("f(integers(0, 9))", f"import decimal, fractions\ndef f(x): return round({number}, 2)").dropped == {"edge": 5}
    record = _record("f(integers(0, 9))", "def f(x): return round(x / 8 + 1e-14, 2)")  # another way of counting gives 0.125
    assert record.dropped == {"edge": 5}
    assert round.__module__ == "builtins" and round(0.125, 2) == 0.12


GRADE = "def f(x):\n    if not 0 <= x <= 100: {beyond}\n    return 'A' if x >= 90 else 'B'"


@pytest.mark.parametrize("beyond", ["raise ValueError(x)", "return", "return -1"])
def test_end_of_a_range(beyond: str) -> None:
    """The data never leave it, so what the reference says about 100.0000000001 is not important."""
    record = _record("f(floats(0, 100))", GRADE.format(beyond=beyond))
    assert {0.0, 100.0} <= set(_given(record)) and not record.dropped
    assert _wrong(record, GRADE.format(beyond=beyond).replace("<= 100", "< 100")) == 1
    record = _record("f(floats(-9, -1))", f"def f(x):\n    if not -9 <= x <= -1: {beyond}\n    return 'inside'")
    assert {-9.0, -1.0} <= set(_given(record)) and not record.dropped
    record = _record("f(lists(floats(0, 100), 3, 5))", f"def f(xs):\n    if not 0 <= min(xs) <= max(xs) <= 100: {beyond}\n    return 'inside'")
    assert [100.0] * 3 in _given(record) and not record.dropped


def test_end_of_a_range_that_depends_on_data() -> None:
    inside = "def f(xs, x):\n    if not xs[0] <= x <= xs[-1]: raise ValueError(x)\n    return len(xs)"
    record = _record("xs = sorted(lists(floats(-9, 9), 2, 4, unique=True))\nf(xs, floats(xs[0], xs[-1]))", inside)
    data = [(one.case["data"]["xs"], one.case["steps"][0][1]["_1"]) for one in record.examples]
    ends = [(xs.index(x) if x in xs else None) for xs, x in data]
    assert not record.dropped and ends.count(0) > 5 and len(ends) - ends.count(0) - ends.count(None) > 5
    record = _record("f(one_of(floats(0, 1), floats(1, 2), floats(5, 5)))", "def f(x):\n    if not 0 <= x <= 1 and x != 5: raise ValueError\n    return 1")
    assert {0.0, 1.0, 5.0} <= set(_given(record)) and record.dropped["edge"] == 0


@pytest.mark.parametrize(("text", "low", "high"), [
    ("n = integers(1, 9)\nf(floats(0, 5 * n), n)", "0", "5 * n"), ("f(floats(0, 100.0), 1)", "0", "100"), ("f(floats(-1e2, -1), -1)", "-100", "n"),
    ("n = floats(1, 9)\nf(floats(0, n), n)", "0", "n"), ("n = one_of(0.1, 0.7)\nf(lists(floats(0, n), 1)[0], n)", "0", "n"),
])
def test_exact_end_of_a_range(text: str, low: str, high: str) -> None:
    """A whole number, or one of the data."""
    code = f"def f(x, n):\n    if not {low} <= x <= {high}: raise ValueError\n    return 'inside'"
    record = _record(text, code)
    assert not record.dropped and _wrong(record, code.replace("<= x <=", "<= x <")) >= 1


@pytest.mark.parametrize(("text", "beyond", "another"), [
    ("x = lists(floats(1, 9.9), 2, 6)\nf(x, floats(0, sum(x)))", "c > sum(x)", "c > functools.reduce(operator.add, x)"),
    ("x = (floats(0.1, 9.7), floats(0.3, 9.9))\nf(x, floats(0, x[0] + x[1]))", "c > x[0] + x[1]", "c - x[0] > x[1]"),
    ("x = integers(1, 40)\nf(x, floats(0, x * 0.1))", "c > x * 0.1", "c > x / 10"), ("f(1, floats(0, 0.07))", "c > 0.07", "c * 100 > 7"),
    ("x = integers(1, 40)\nf(x, lists(floats(0, x * 0.1), 1, 3))", "max(c) > x * 0.1", "max(c) > x / 10"),
])
def test_computed_end_of_a_range_is_an_edge(text: str, beyond: str, another: str) -> None:
    """Every program computes it in its own way, and the last digit may differ."""
    code = "import functools, operator\ndef f(x, c):\n    if {}: raise ValueError\n    return 'inside'"
    for seed in range(16):
        record = _record(f"{text}  # {seed}", code.format(beyond))
        assert record.dropped["edge"] >= 1 and _wrong(record, code.format(another)) == 0
        assert _wrong(record, code.format(beyond.replace(">", ">="))) == 0  # none of them has stayed


def test_whole_end_of_a_range_may_be_an_edge() -> None:
    code = "def f(x):\n    if x > 100: raise ValueError\n    return int({})"
    record = _record("f(floats(0, 100))", code.format("x * 29 / 100"))
    assert record.dropped["edge"] == 1 and _wrong(record, code.format("x * 0.29")) == 0


def test_end_of_a_range_may_be_an_edge() -> None:
    """100 * 0.29 is 28.999999999999996, and another right program gets 29."""
    record = _record("f(floats(1, 100))", "def f(x): return int(x * 0.29)")
    assert 100.0 not in _given(record) and record.dropped["edge"] >= 1
    record = _record("f(floats(0, 0.3), floats(0.1, 0.2))", "def f(x, y):\n    if x <= y + 0.1: raise ValueError\n    return 1")
    assert all(x > 0.300001 or x - y > 0.100001 for x, y in itertools.batched(_given(record), 2))


def test_equal_by_chance_is_an_edge() -> None:
    """0.1 + 0.2 is more than 0.3, but 0.3 - 0.1 is less than 0.2: right programs answer in two ways."""
    sums = "f(one_of((0.11, 0.03, 0.08), (1.7, 0.5, 1.2), (3.9, 0.5, 3.4), (0.8, 0.4, 0.4)))"
    lists_ = "f(one_of([0.47, 3.0, 5.0, 3.53], [4.08] * 3, [4.08] * 6, [0.1, 0.1, 0.1, 0.1, 5.0]))"
    for seed in range(20):
        assert _record(f"{sums}  # {seed}", "def f(x): return x[0] < x[1] + x[2]").dropped == {"edge": 4}
        assert _record(f"{lists_}  # {seed}", "def f(xs): return sum(x > sum(xs) / len(xs) for x in xs)").dropped["edge"] >= 3
        record = _record(f"f(lists(floats(0.1, 0.7), 3, 9))  # {seed}", "def f(xs): return sum(x > sum(xs) / len(xs) for x in xs)")
        assert all(len(set(xs)) > 1 for xs in _given(record))


@pytest.mark.parametrize(("text", "code", "right"), [
    ("f(*one_of((11.8, 9.1, 20.9), (2.5, 4.0, 7.5)))", "def f(a, b, money): return money - a - b == 0", "def f(a, b, money): return a + b == money"),
    ("f(*one_of((1077.97, 6.07, 1084.04), (2.5, 4.0, 7.5)))", "def f(a, b, money): return money - a - b == 0", "def f(a, b, money): return a + b == money"),
    ("f(*one_of((802.56, 494.59, 1297.15), (2.5, 4.0, 7.5)))", "def f(a, b, money): return money - a - b == 0", "def f(a, b, money): return a + b == money"),
    ("f(*one_of((3317.27, 1493.62, 4810.89), (2.5, 4.0, 7.5)))", "def f(a, b, money): return money - a - b == 0", "def f(a, b, money): return a + b == money"),
    ("f(*one_of(([0.9, 7.0], 7.9), ([1.5, 2.0], 7.9)))", "def f(xs, s): return s - xs[1] in xs", "def f(xs, s): return sum(xs) == s"),
    ("f(*one_of(([0.1, 0.0, 0.5], [0.2] * 5), ([1.5], [2.5])))", "def f(a, b): return sum(a) / len(a) == sum(b) / len(b)", "def f(a, b): return sum(a) * len(b) == sum(b) * len(a)"),
])
def test_relation_that_rounding_hides_is_an_edge(text: str, code: str, right: str) -> None:
    """11.8 + 9.1 is 20.9, but 20.9 - 11.8 - 9.1 is not quite zero. Neither is it when each number goes its own way."""
    record = _record(text, code)
    assert record.dropped == {"edge": 1} and len(record.examples) == 1 and _wrong(record, right) == 0
    assert record.edge is not None and _wrong(_record(text, right), code) == 0


@pytest.mark.parametrize("numbers", ["11.8, 9.1, 20.9", "1077.97, 6.07, 1084.04", "802.56, 494.59, 1297.15", "3317.27, 1493.62, 4810.89", "130120.38, 81408.54, 211528.92"])
def test_relation_that_rounding_hides_from_a_dictionary(numbers: str) -> None:
    """Nobody compares the two sums here, so only other units show that they are equal."""
    a, b, money = map(float, numbers.split(","))
    keys = "def f(a, b, money): return len({a + b: 1, money: 2})" if a + b != money else "def f(a, b, money): return len({money - a: 1, b: 2})"
    record = _record(f"f(*one_of(({numbers}), (2.5, 4.0, 7.5)))", keys)
    assert record.dropped == {"edge": 1} and len(record.examples) == 1
    record = _record("f(floats(1, 1), one_of(0.9, 0.7), one_of(0.1))", "def f(whole, a, b): return len({whole - a: 1, b: 2})")
    assert record.dropped == {"edge": 1} and len(record.examples) == 1  # the end of a range goes together with the others


def test_relation_with_the_end_of_a_range() -> None:
    """0.6 + 0.3 + 0.1 is not quite 1, though the shares give the whole there too."""
    record = _record("f(one_of([0.1, 0.2, 0.7], [0.6, 0.3, 0.1], [0.5, 0.25]), floats(1, 1))", "def f(shares, whole): return sum(shares) == whole")
    assert record.dropped == {"edge": 2} and len(record.examples) == 1


@pytest.mark.parametrize(("line", "reference"), [
    ("f(floats(10**12, 9 * 10**12), floats(10**12, 9 * 10**12))", "def f(a, b): return a + b"),
    ("f(floats(10**5, 120_000), floats(0, 9))", "def f(income, more): return (income - 10**5) * 0.2 + more"),
])
def test_big_numbers_hide_no_relation(line: str, reference: str) -> None:
    """They are looked at in other units, too, and those may not differ too much."""
    record = _record(line, reference)
    assert not record.dropped and len(record.examples) == 100


def test_hidden_relation_of_typed_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / "typed_change.py").write_text("a, b, money = [float(input()) for _ in range(3)]\nprint(money - a - b == 0)\n")
    program = types.SimpleNamespace(__name__="typed_change")
    record = Record(Block("keyboard(*one_of((11.8, 9.1, 20.9), (2.5, 4.0, 7.5)))", [], 1), "seed", 100, program, 1000, lambda: 0.0).make()
    assert record.dropped == {"edge": 1} and len(record.examples) == 1


def test_both_ends_of_a_range_in_one_example() -> None:
    """They cannot go the same way together with all the other numbers."""
    code = "def f(x, y, z):\n    if not 1 <= min(x, y) <= max(x, y) <= 9: raise ValueError\n    return x + y + z"
    record = _record("f(floats(1, 1), floats(9, 9), one_of(0.5, 0.25))", code)
    assert not record.dropped and len(record.examples) == 2


def test_two_equal_numbers_may_be_needed() -> None:
    """One of them is looked for among the others."""
    find = "def f(xs, x): return xs.index(x)"
    assert not _record("xs = lists(floats(0, 9), 5, unique=True)\nf(xs, xs[integers(0, 4)])", find).dropped
    assert _record("xs = lists(floats(0, 9), 1, 9)\nf(xs, one_of(xs))", find).dropped["edge"] < 30  # there are three of them
    kinds = "def f(a, b, c): return len({a, b, c})"
    record = _record("a = floats(0.1, 9.9)\nf(a, one_of(a, a + 1), -1)", kinds)
    assert not record.dropped and _wrong(record, "def f(a, b, c): return 3") > 30
    for seed in range(20):  # with equal grades their sum may be a little more than each of them
        record = _record(f"f(*one_of((0.9, 0.9), (1.7, 1.7), (1.8, 1.8), (3.4, 3.4), (3.6, 3.6)))  # {seed}", "def f(a, b): return 0.4 * a + 0.6 * b > a")
        assert _wrong(record, "def f(a, b): return b > a") == 0


def test_edge_of_tens() -> None:
    record = _record("f(integers(20, 29))", "def f(x): return round(x, -1)")  # 25 is between 20 and 30
    assert record.dropped == {"edge": 1} and len(record.examples) == 9


def test_edge_of_typed_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / "typed_floor.py").write_text("print('Цілих:', float(input()) * 10 // 1)\n")
    program = types.SimpleNamespace(__name__="typed_floor")
    record = Record(Block("keyboard(one_of(0.3, 0.25, 7))", [], 1), "seed", 100, program, 1000, lambda: 0.0).make()
    assert record.dropped == {"edge": 1} and len(record.examples) == 2


@pytest.mark.parametrize(("text", "code", "questions"), [
    ("f(floats(0, 9))", "", 4), ("f([one_of(1.0, 2.0), 3.0])", "", 4), ("f([one_of(1.5, 0.0), one_of(0.0)])", "", 4), ("f([one_of(1.5, 2.5), 3.0])", "", 5),
    ("f([one_of(1.5, 2.5), 3.0, 4.0])", "sum(x) / len(x)", 7), ("f([one_of(1, 2), 3, 4])", "sum(x) / len(x)", 4), ("f([one_of(1.5, 2.5), 3.0])", "sum(x) / len(x)", 5),
])  # fmt: skip
def test_reference_is_asked_four_times_for_a_usual_example(text: str, code: str, questions: int) -> None:
    """As it is, with bigger numbers, with smaller ones, and as if nothing had been rounded.

    Once more when rounding can hide something, that is only of several numbers. And twice with other averages, if it has them.
    """
    program = _program(f"log = []\ndef f(x): return log.append(x) or {code or 'x'}", reference=True)
    record = Record(Block(text, ["f"], 1), "seed", 100, program, 1000, lambda: 0.0, move=edges.move).make()
    assert len(record.examples) in (2, 100) and len(program.log) == len(record.examples) * questions


def test_many_roundings_do_not_take_all_the_time() -> None:
    """In the judge each of them would be a question of the submission."""
    calls = []
    program = _program("def f(x): return [round(i / 7, 3) for i in range(x * 1000)][-1]")
    real = program.__builtins__["round"] if isinstance(program.__builtins__, dict) else round

    def spy(*args: Any) -> Any:
        calls.append(args)
        return real(*args)

    record = Record(Block("f(integers(1, 9))", ["f"], 1), "seed", 100, program, 1000, lambda: 0.0).make()
    assert len(record.examples) == 9
    assert record.moved <= 10_000


def test_system_without_a_solution() -> None:
    """What rounding has left in place of a zero gives 3e16; another correct program raises an exception."""
    gauss = """
def f(rows):
    m, n = [list(map(float, row)) for row in rows], len(rows)
    for i in range(n):
        best = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[best] = m[best], m[i]
        for r in range(n):
            if r != i:
                k = m[r][i] / m[i][i]
                m[r] = [a - k * b for a, b in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]
"""
    record = _record("f(one_of([[4, -2, 2, 5], [6, 0, 2, -4], [-2, -2, 0, 6]], [[2, 0, 1], [0, 4, 1]], [[1, 1, 3], [1, -1, 1]]))", gauss)
    assert record.dropped == {"huge": 1} and len(record.examples) == 2
    assert _record("f(floats(1, 9))", "def f(m): return m * 9e16").dropped == {}
    assert _record("f(one_of(1.5, 2.5, 3.5, 1e14))", "def f(x): return x").dropped == {}
    assert _record("f(integers(1, 9))", "def f(n): return 10 ** (n * 20)").dropped == {}  # whole numbers are exact


def test_huge_answers_do_not_say_how_exact_the_others_are() -> None:
    record = _record("f(integers(0, 99))", "def f(n): return 3e16 if n % 5 == 4 else n % 5 * 1.0")
    assert record.dropped == {"huge": 20} and _wrong(record, "def f(n): return n % 5 * 1.0 or 0.01") == 20


SOLVE = """
def f(rows):
    m, n = [list(map(float, row)) for row in rows], len(rows)
    for i in range(n):
        best = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[best] = m[best], m[i]
        if m[i][i] == 0: {no}
        for r in range(n):
            if r != i:
                k = m[r][i] / m[i][i]
                m[r] = [a - k * b if c != i else 0.0 for c, (a, b) in enumerate(zip(m[r], m[i]))]
    return [m[i][n] / m[i][i] for i in range(n)]
"""
HIDDEN = "[[49, 49, 49], [1, 1, 1]]"  # 1 / 49 * 49 is not quite 1, so there is an answer
SEEN, USUAL = "[[2, 2, 3], [1, 1, 1]]", "[[0, 1, 2], [1, 1, 3]], [[2, 1, 3], [1, 1, 2]]"


@pytest.mark.parametrize(("no", "refused"), [("raise ValueError('no')", 1), ("return None", 0), ("return 'немає'", 0)])
def test_matrix_without_an_inverse(no: str, refused: int) -> None:
    """The reference says so about some of them. Of the others rounding has hidden that from it."""
    record = _record(f"f(one_of({HIDDEN}, {SEEN}, {USUAL}))", SOLVE.format(no=no))
    assert record.dropped == {"hidden": 1} | ({"refused:ValueError": 1} if refused else {})
    assert len(record.examples) == 3 - refused and [[0, 1, 2], [1, 1, 3]] in _given(record)
    decimals = [[[x / 10 for x in row] for row in rows] for rows in (json.loads(HIDDEN), json.loads(SEEN), [[0, 1, 2], [1, 1, 3]])]
    record = _record(f"f([one_of({', '.join(map(str, decimals))}), 5][0])", SOLVE.format(no=no))
    assert _given(record) == [[[0.0, 0.1, 0.2], [0.1, 0.1, 0.3]]]


@pytest.mark.parametrize(("line", "rows"), [("f((one_of({}), 7))", "x[0]"), ("f({{'n': 7, 'rows': one_of({})}})", "x['rows']")])
def test_matrix_among_other_data(line: str, rows: str) -> None:
    code = f"{SOLVE.format(no='raise ValueError')}\nsolve = f\ndef f(x): return solve({rows})"
    assert _record(line.format(f"{HIDDEN}, {SEEN}, {USUAL}"), code).dropped == {"refused:ValueError": 1, "hidden": 1}


def test_rows_that_are_no_matrix() -> None:
    """The reference refuses one of them, but they have no determinant."""
    rows = "[[1, 2], [3]], [['a', 'b'], ['c', 'd']], [[math.inf, 1], [1, 1]], [[math.nan, 1], [1, 1]], [[], []], [[1, 1], [1, 1]], [[1, 2], [1, 1]], [[2, 1], [0, 1]]"
    record = _record(f"f(one_of({rows}))", "def f(rows):\n    if rows[-1] != [0, 1]: raise ValueError\n    return rows[0]")
    assert record.dropped == {"refused:ValueError": 7} and len(record.examples) == 1


def test_rows_without_an_inverse_where_rounding_hides_nothing() -> None:
    """All the weights of the refused example are zero. The mean of two equal rows is as good as any other."""
    mean = "def f(rows): return sum(x * w for x, w in rows) / sum(w for _, w in rows)"
    record = _record("f(one_of([[5, 0], [3, 0]], [[4, 2], [4, 2]], [[4, 2], [3, 1]]))", mean)
    assert record.dropped == {"refused:ZeroDivisionError": 1} and len(record.examples) == 2
    record = _record("f(one_of([[5, 0], [3, 0]], [[49, 1], [49, 1]], [[4, 2], [4, 2]], [[4, 2], [3, 1]]))", mean)
    assert record.dropped == {"refused:ZeroDivisionError": 1} and len(record.examples) == 3  # one of them says what is not the reason


def test_matrix_without_an_inverse_may_be_as_good_as_others() -> None:
    record = _record(f"f(one_of({HIDDEN}, {USUAL}))", SOLVE.format(no="raise ValueError"))
    assert not record.dropped and len(record.examples) == 3  # nothing is known about such matrices
    code = "def f(rows):\n    if {}: raise ValueError\n    return sum(map(sum, rows))"
    record = _record(f"f(one_of({HIDDEN}, {SEEN}, {USUAL}))", code.format("rows[0][0] in (0, 2)"))
    assert record.dropped == {"refused:ValueError": 3} and len(record.examples) == 1  # others are refused too
    record = _record(f"f(one_of({HIDDEN}, {SEEN}, {USUAL}))", "def f(rows): return rows == sorted(rows)")
    assert not record.dropped and len(record.examples) == 4


LU = """
def lu(a):
    n = len(a); L, U = [[0.0] * n for _ in a], [[float(i == j) for j in range(n)] for i in range(n)]
    for k in range(n):
        for i in range(k, n): L[i][k] = a[i][k] - sum(L[i][j] * U[j][k] for j in range(k))
        for j in range(k + 1, n):
            if L[k][k] == 0: raise ValueError("zero")
            U[k][j] = (a[k][j] - sum(L[k][i] * U[i][j] for i in range(k))) / L[k][k]
    return L, U
"""


def test_corner_of_a_matrix_without_an_inverse() -> None:
    """There is no LU then, and the matrix itself may have an inverse. In the last corner a zero does not matter: [2, 4] has one."""
    text = """
a = one_of([[49, 1, 1], [49, 1, 2], [3, 4, 5]], [[2, 2, 1], [1, 1, 2], [3, 4, 5]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 2], [2, 4]], [[2, 1], [1, 1]])
L, U = lu(a)
all(U[i][j] == 0 for i in range(len(a)) for j in range(i))
"""
    record = _record(text, LU)
    assert record.dropped == {"refused:ValueError": 1, "hidden": 1}
    assert sorted(one.case["data"]["a"][0] for one in record.examples) == [[1, 2], [1, 2, 3], [2, 1]]


NONE, SOME = {"inverse", "any corner"}, {"corner", "any corner"}


@pytest.mark.parametrize(("rows", "zeros", "plain"), [
    ([[2, 1], [1, 1]], set(), set()), ([[2, 2], [1, 1]], NONE, NONE), ([[0, 1], [1, 1]], SOME, SOME), ([[0.5, 2], [-0.25, -1]], NONE, NONE),
    ([[49, 1], [49, 1]], NONE, set()), ([[-3, 9], [5, -15]], NONE, set()), ([[1, 0.1], [3, 0.3]], NONE, set()),  # 0.3 - 3 * 0.1 is not quite 0
    ([[1, 3], [3, 9]], NONE, {"any corner"}),  # some programs begin with the row of 3, because it is the biggest number
    ([[3, 3], [8, 8]], NONE, set()), ([[1, 2], [2, 4], [3, 6]], NONE, {"any corner"}),
    ([[2, 3], [1, 1.5], [3, 5]], {"any corner"}, {"any corner"}), ([[1, 2, 3], [2, 4, 5], [0.1, 0.5, 0.7]], SOME, SOME),
    ([[0, 0, 0], [1, 2, 3]], NONE | SOME, NONE | SOME), ([[1] * 21] * 21, set(), set()),
])
def test_zeros_that_nobody_can_miss(rows: list[list[float]], zeros: set[str], plain: set[str]) -> None:
    case = {"data": {"rows": rows}, "steps": []}
    assert _zeros(case) == zeros and _zeros(case, plain=True) == plain


def test_zero_in_any_corner() -> None:
    """This reference refuses a zero in the last corner, too. One of the refused matrices has an inverse, the other one has not."""
    zero = '            if L[k][k] == 0: raise ValueError("zero")\n'
    code = LU.replace(zero, "").replace("        for j in range(k + 1, n):\n", f"{zero[4:]}        for j in range(k + 1, n):\n")
    seen, hidden = "[[2, 2], [1, 1]], [[0, 1], [1, 1]]", "[[49, 1], [49, 1]], [[49, 1, 1], [49, 1, 2], [3, 4, 5]]"
    record = _record(f"lu(one_of({seen}, {hidden}, [[2, 1], [1, 1]]))", code)
    assert record.dropped == {"refused:ValueError": 2, "hidden": 2} and _given(record) == [[[2, 1], [1, 1]]]


@pytest.mark.parametrize("hidden", ["[[3, -2, 2], [3, 3, 3], [2, 2, 2]]", "[[-3, 0, -3, -2], [1, -3, 2, 2], [2, 0, -1, 2], [1, 3, -3, 0]]"])
@pytest.mark.parametrize("answer", ["d", "round(d, 2)", "[d, m[0][0]]"])
def test_answer_of_a_reference_that_has_not_noticed_a_zero(answer: str, hidden: str) -> None:
    """The determinant is 1e-15 there, which looks as firm as any other answer, and another right program says that there is no inverse."""
    code = f"""
def f(rows):
    m, d = [list(map(float, row)) for row in rows], 1.0
    for i in range(len(m)):
        if m[i][i] == 0: raise ValueError("zero")
        d *= m[i][i]
        for r in range(i + 1, len(m)): m[r] = [a - m[r][i] / m[i][i] * b for a, b in zip(m[r], m[i])]
    return {answer}
"""
    record = _record(f"f(one_of([[2, 2], [1, 1]], [[0, 1], [1, 1]], {hidden}, [[2, 1], [1, 1]]))", code)
    assert record.dropped == {"refused:ValueError": 2, "hidden": 1} and _given(record) == [[[2, 1], [1, 1]]]


ELIMINATION = """
def f(rows):
    {first}
    m = [list(map(float, row)) for row in rows]
    for i in range(len(m)):
        best = max(range(i, len(m)), key=lambda r: abs(m[r][i]))
        m[i], m[best] = m[best], m[i]
        if m[i][i] == 0: {no}
        for r in range(i + 1, len(m)): m[r] = [a - m[r][i] / m[i][i] * b for a, b in zip(m[r], m[i])]
    {yes}
"""


@pytest.mark.parametrize(("no", "yes"), [
    ("return True", "return False"), ("return False", "return True"), ("return None", "return m[0][0]"), ("return 'no'", "return 'yes'"),
    ("return 'no'", "return f'x = {m[0][0]}'"), ("return print('no')", "print('yes')"), ("return print('no')", "print('yes', m[0][0])"),
    ("return 'none' if rows[0] == rows[1] else 'many'", "return 'one'"), ("raise ValueError", "return 'yes'"), ("return 0", "return 'yes'"),
])
def test_question_about_a_zero_that_the_reference_has_not_noticed(no: str, yes: str) -> None:
    """What it says about [2, 2] and [1, 1] is never said about a matrix that has an inverse. So 7 and 25 have to get the same."""
    code = ELIMINATION.format(first="", no=no, yes=yes)
    record = _record("f(one_of([[2, 2], [1, 1]], [[2, 2], [2, 2]], [[7, 7], [25, 25]], [[2, 1], [1, 1]], [[0, 1], [1, 1]]))", code)
    assert record.dropped["hidden"] == 1 and [7, 7] not in [rows[0] for rows in _given(record)]


def test_all_matrices_without_an_inverse() -> None:
    """There is no usual answer to compare with, but a number is one."""
    code = ELIMINATION.format(first="", no="raise ValueError", yes="return m[0][0]")
    record = _record("f(one_of([[2, 2], [1, 1]], [[7, 7], [25, 25]]))", code)
    assert record.dropped == {"refused:ValueError": 1, "hidden": 1} and not record.examples


def test_condition_about_a_zero_that_the_reference_has_not_noticed() -> None:
    """The line knows the right answer: for 7 and 25 the reference is wrong, and that is no mistake of the condition."""
    text = "m = one_of([[2, 2], [1, 1]], [[7, 7], [25, 25]], [[2, 1], [1, 1]])\n(f(m) == 'no') == (m[0][0] * m[1][1] == m[0][1] * m[1][0])"
    record = _record(text, ELIMINATION.format(first="", no="return 'no'", yes="return 'yes'"))
    assert record.dropped == {"hidden": 1} and len(record.examples) == 2


def test_other_refusals_have_nothing_to_do_with_a_zero() -> None:
    code = ELIMINATION.format(first="if len(rows) != len(rows[0]): raise ValueError", no="raise ZeroDivisionError", yes="return m[0][0]")
    record = _record("f(one_of([[2, 2], [1, 1]], [[1, 2, 3], [4, 5, 7]], [[7, 7], [25, 25]], [[2, 1], [1, 1]], [[0, 1], [1, 1]]))", code)
    assert record.dropped == {"refused:ZeroDivisionError": 1, "refused:ValueError": 1, "hidden": 1} and len(record.examples) == 2


@pytest.mark.parametrize("word", ["None", "'zeros'", "False"])
def test_word_about_some_rows_only(word: str) -> None:
    """The reference says it only about a matrix without an inverse, but another one that everybody sees has got a number."""
    record = _record("f(one_of([[0, 0], [0, 0]], [[2, 2], [1, 1]], [[7, 7], [25, 25]], [[2, 1], [1, 1]]))", f"def f(rows): return sum(rows[0]) or {word}")
    assert not record.dropped and len(record.examples) == 4


def test_answer_that_is_the_same_for_all_matrices() -> None:
    record = _record("f(one_of([[7, 7], [25, 25]], [[2, 1], [1, 1]]))", "def f(rows): return True")
    assert not record.dropped and len(record.examples) == 2


def test_condition_that_a_matrix_without_an_inverse_breaks() -> None:
    """The numbers that rounding has left there fit nothing, and this is no mistake of the condition."""
    text = "m = one_of({})\nx = f(m)\nall(abs(sum(a * b for a, b in zip(row, x)) - row[-1]) < 1e-9 for row in m)"
    broken = "[[49, 49, 1], [1, 1, 1]]"
    record = _record(text.format(f"{broken}, {SEEN}, {USUAL}"), SOLVE.format(no="raise ValueError"))
    assert record.dropped == {"refused:ValueError": 1, "hidden": 1} and len(record.examples) == 2
    record = _record(text.format(f"{broken}, {HIDDEN}, {SEEN}, {USUAL}"), SOLVE.format(no="raise ValueError"))  # the numbers may also fit
    assert record.dropped == {"refused:ValueError": 1, "hidden": 2} and len(record.examples) == 2
    with pytest.raises(LineError, match="еталон не виконує цієї умови") as caught:
        _record(text.format(f"{broken}, {USUAL}"), SOLVE.format(no="raise ValueError"))
    assert "49, 49, 1" in str(caught.value) and caught.value.line == 3
    with pytest.raises(LineError, match="еталон не виконує цієї умови"):
        _record(text.format(f"{broken}, {SEEN}, {USUAL}"), SOLVE.format(no="raise ValueError").replace("return [m", "return [0.1 + m"))


def test_condition_that_a_hidden_corner_breaks() -> None:
    """The refused matrix has no inverse at all. What breaks the condition tells that a corner is enough."""
    text = "a = one_of({})\nL, U = lu(a)\nall(abs(sum(L[i][k] * U[k][j] for k in range(3)) - a[i][j]) < 1e-6 for i in range(3) for j in range(3))"
    seen, hidden, usual = "[[1, 1, 1], [1, 1, 2], [1, 1, 3]]", "[[49, 1, 1], [49, 1, 2], [3, 4, 5]]", "[[2, 1, 1], [1, 3, 2], [1, 0, 4]]"
    record = _record(text.format(f"{seen}, {hidden}, {usual}"), LU)
    assert record.dropped == {"refused:ValueError": 1, "hidden": 1} and len(record.examples) == 1


ANGLE = "import math\ndef f(a, b): return abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))"
COSINE = """import math
def f(a, b):
    k = (a[0] * b[0] + a[1] * b[1]) / (math.hypot(*a) * math.hypot(*b))
    return math.degrees(math.acos(max(-1, min(1, k))))"""
DEVIATION = "import math\ndef f(x):\n    m = sum(x) / len(x)\n    return {}math.sqrt(sum((i - m) ** 2 for i in x) / len(x))"
SQUARES = "import math\ndef f(x): return {}math.sqrt(max(0, sum(i * i for i in x) / len(x) - (sum(x) / len(x)) ** 2))"


@pytest.mark.parametrize(("text", "one", "other", "wrong"), [
    ("f(lists(floats(150, 200), 1, 15))", DEVIATION.format(""), SQUARES.format(""), DEVIATION.replace("/ len(x))", "/ max(1, len(x) - 1))").format("")),
    ("f(lists(floats(169, 171), 1, 15))", DEVIATION.format(""), SQUARES.format(""), DEVIATION.format("1.0001 * ")),
    ("f(lists(floats(-9, 9), 1, 15))", DEVIATION.format("m, "), SQUARES.format("sum(x) / len(x), "), DEVIATION.format("m, 0 * ")),
    ("f(lists(integers(1, 9), 5))", *(one.replace("def f(x):", "def f(x):\n    x = [i / 3 for i in x]\n   ") for one in (DEVIATION.format(""), SQUARES.format(""), DEVIATION.format("1.0001 * ")))),
    ("f((integers(1, 9), integers(-9, 9)), (integers(1, 9), integers(-9, 9)))", ANGLE, COSINE, ANGLE.replace("abs(", "0.99999 * abs(")),
    ("f((floats(1, 9), floats(-9, 9)), (floats(1, 9), floats(-9, 9)))", ANGLE, COSINE, ANGLE.replace("abs(", "1e-4 + abs(")),
])  # fmt: skip
def test_root_of_what_rounding_leaves(text: str, one: str, other: str, wrong: str) -> None:
    """The deviation of five equal numbers is 0.0 or 0.0000019, the angle between (1, 1) and (4, 4) is 0.0 or 0.0000012."""
    for seed in range(4):
        for reference, program in ((one, other), (other, one)):
            record = _record(text, reference, seed=f"root {seed}")
            assert len(record.examples) > 80 and _wrong(record, program) == 0, (seed, reference)
            assert _wrong(record, wrong) > 0


AREA = "import math\ndef f(a, b, c): return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2"
HERON = """import math
def f(a, b, c):
    x, y, z = math.dist(a, b), math.dist(b, c), math.dist(a, c)
    p = (x + y + z) / 2
    return math.sqrt(max(0, p * (p - x) * (p - y) * (p - z)))"""
TO_LINE = """import math
def f(a, b, p): return abs((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / math.dist(a, b)"""
BY_PYTHAGORAS = """import math
def f(a, b, p):
    along = ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / math.dist(a, b)
    return math.sqrt(max(0, math.dist(a, p) ** 2 - along ** 2))"""
LOOPS = """def f(x):
    s = q = 0
    for i in x:
        s += i
        q += i ** 2
    return s / len(x), abs(q / len(x) - (s / len(x)) ** 2) ** 0.5"""


@pytest.mark.parametrize(("text", "one", "other", "wrong"), [
    ("x = floats(1, 99)\nf([x] * 5)", DEVIATION.format(""), SQUARES.format(""), DEVIATION.format("0.01 + ")),
    ("x = floats(1, 99)\nf([x] * integers(1, 9))", DEVIATION.format("m, "), SQUARES.format("sum(x) / len(x), "), DEVIATION.format("m, 0.002 + ")),
    ("x = floats(1e3, 1e5)\nf([x] * 5)", DEVIATION.format(""), SQUARES.format(""), DEVIATION.format("0.1 + ")),
    ("x = floats(1e5, 1e6)\nf([x] * 5)", DEVIATION.format(""), SQUARES.format(""), DEVIATION.format("1.0 + ")),
    ("x = floats(1e5, 1e6)\nf([x] * 5)", DEVIATION.format("m, "), SQUARES.format("sum(x) / len(x), "), DEVIATION.format("m, 1.0 + ")),
    ("x = floats(1e5, 1e6)\nf([x] * 99)", DEVIATION.format("m, "), LOOPS, DEVIATION.format("m, 1.0 + ")),
    ("x = floats(0, 1)\nf([x] * 5)", DEVIATION.format(""), SQUARES.format(""), DEVIATION.format("2e-4 + ")),
    ("x, y = floats(1, 99), one_of(*[0] * 24, 5)\nf([x, x, x, x, x + y])", DEVIATION.format(""), SQUARES.format(""), DEVIATION.format("0.01 + ")),
    ("x, y = floats(0, 1), floats(0.1, 1)\nf((x, y), (x, y))", ANGLE, COSINE, ANGLE.replace("abs(", "1e-3 + abs(")),
    ("x, y, k = integers(1, 99), integers(1, 99), integers(2, 9)\nf((x, y), (k * x, k * y))", ANGLE, COSINE, ANGLE.replace("abs(", "0.01 + abs(")),
    ("x, y = floats(0, 1), floats(0.1, 1)\nf((x, y), (x, y))", f"{ANGLE}, a[0]", f"{COSINE}, a[0]", f"{ANGLE}, a[0]".replace("abs(", "0.01 + abs(")),
    ("x, y, k = floats(1, 9), floats(1, 9), integers(2, 9)\nf((0, 0), (x, y), (k * x, k * y))", AREA, HERON, AREA.replace("abs(", "0.002 + abs(")),
    ("x, y, k = integers(1, 30), integers(1, 30), integers(2, 9)\nf((0, 0), (x, y), (k * x, k * y))", AREA, HERON, AREA.replace("abs(", "0.01 + abs(")),
    ("x, y, k = integers(1, 30), integers(1, 30), integers(2, 9)\nf((0, 0), (x, y), (k * x, k * y + one_of(*[0] * 24, 50)))", AREA, HERON, AREA.replace("abs(", "0.01 + abs(")),
    ("x, y, k = floats(1, 9), floats(1, 9), integers(2, 9)\nf((0, 0), (x, y), (k * x, k * y))", f"{AREA}, c[0]", f"{HERON}, c[0]", f"{AREA}, c[0]".replace("abs(", "0.01 + abs(")),
    ("x, y = floats(1, 99), floats(1, 99)\nf((0, 0), (x, y), (0.3 * x, 0.3 * y))", AREA, HERON, AREA.replace("abs(", "0.01 + abs(")),
])  # fmt: skip
def test_right_answer_that_is_always_zero(text: str, one: str, other: str, wrong: str) -> None:
    """The deviation of equal numbers, the angle of a vector with itself. No usual answer tells here what is small."""
    for seed in range(4):
        record = _record(text, one, seed=f"zero {seed}")
        assert len(record.examples) > 60 and _wrong(record, other) == 0, seed
        assert _wrong(record, wrong) == len(record.examples)


@pytest.mark.parametrize("word", ["floats", "integers"])
@pytest.mark.parametrize(("one", "other", "size", "beside"), [
    *((TO_LINE, BY_PYTHAGORAS, *line) for line in [(9, "0, 0"), (99, "0, 0"), (9, "0, 5"), (999, "0, 5"), (999, "0, 0, 0, 1")]),
    *((AREA, HERON, *line) for line in [(9, "0, 0"), (99, "0, 0"), (99, "0, 0, 0, 1"), (999, "0, 5")]),
    *((BY_PYTHAGORAS, TO_LINE, *line) for line in [(9, "0, 5"), (99, "0, 5"), (99, "0, 0, 0, 1")]), (HERON, AREA, 99, "0, 0, 0, 1"),
])  # fmt: skip
def test_point_on_a_line(one: str, other: str, size: int, beside: str, word: str) -> None:
    """The distance is 4e-17 in some examples, and a trifle in the data changes only a trifle of it. It is no answer.

    The points are much farther from each other than from the line, and a root leaves as much as if all distances were so big.
    """
    line = (
        f"a, b, k, d = ({word}(-{size}, {size}), {word}(-9, 9)), ({word}({size + 1}, {3 * size}), {word}(-9, 9)), {word}(0, 1), one_of({beside})\n"
        "f(a, b, (a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1]) + d))"
    )
    exact = one if "abs(" in one else other
    for seed in range(3):
        record = _record(line, one, seed=f"line {seed}")
        assert len(record.examples) > 60 and _wrong(record, other) == 0, seed
        assert _wrong(record, exact.replace("abs(", f"{size} + abs(")) == len(record.examples)


def test_reference_that_leaves_a_root_of_rounding() -> None:
    """Whole numbers are never moved, so only the size of 0.0000002 can tell that it is nothing. The teacher is told."""
    record = _record("a, b = (integers(-9, 9), integers(-9, 9)), (integers(10, 20), integers(-9, 9))\nf(a, b, a), f(a, b, b)", BY_PYTHAGORAS)
    assert record.tiny and _wrong(record, TO_LINE) == 0 and _wrong(record, TO_LINE.replace("abs(", "0.1 + abs(")) == len(record.examples)


@pytest.mark.parametrize(("text", "code", "wrong"), [
    ("x = floats(1, 99)\nf([x] * 5)", DEVIATION.format("m, "), DEVIATION.format("m + 1e-3, ")),
    ("f(lists(floats(1000, 10**6), 1, 20))", "def f(x): return sum(x), float(max(x) > 2e6)", "def f(x): return sum(x), float(max(x) < 2e6)"),
    ("f(integers(1, 10**6))", "def f(n): return n - n", "def f(n): return 1"), ("f(integers(1, 10**6))", "def f(n): return n - n", "def f(n): return 1.0"),
])  # fmt: skip
def test_mistake_beside_an_answer_that_is_always_zero(text: str, code: str, wrong: str) -> None:
    record = _record(text, code)
    assert _wrong(record, code) == 0 and _wrong(record, wrong) == len(record.examples)


def test_small_answer_beside_big_whole_numbers() -> None:
    """The last digit of 1234567890123456 is exact in every program."""
    record = _record("f(integers(10**15, 2 * 10**15))", "def f(n): return float(n % 10)")
    assert _wrong(record, "def f(n): return n % 10") == 0 and _wrong(record, "def f(n): return float(n % 10 + 1)") == len(record.examples) == 100


def test_biggest_number_of_a_range_when_there_is_an_answer_beyond_it() -> None:
    """1 and 1 are the most that there may be. The reference is exact there, and ``0.1 * a + 0.2 * b <= 0.3`` is not."""
    record = _record("f(floats(0, 1), floats(0, 1))", "def f(a, b): return a + 2 * b <= 3")
    assert record.dropped == {"edge": 1} and _wrong(record, "def f(a, b): return 0.1 * a + 0.2 * b <= 0.3") == 0


def test_big_numbers_beside_a_root_do_not_hide_a_mistake() -> None:
    record = _record("f(lists(floats(0, 9), 1, 4))", DEVIATION.format("1e9 * len(x), "))
    equal = [xs for xs in _given(record) if len(set(xs)) == 1]
    assert len(equal) > 5 and _wrong(record, DEVIATION.format("1e9 * len(x), 0.01 if len(set(x)) == 1 else ")) == len(equal)


@pytest.mark.parametrize("answer", ["s, s / m", "s / m, s", "[s / m, s, m]", "{'m': m, 's': s, 'part': s / m}", "s, sum(i - m for i in x)"])
def test_roots_of_two_sizes(answer: str) -> None:
    """The deviation of measurements near a thousand and what part of them it is: both are nothing at the same time.

    The sum in the last answer is always nothing.
    """
    long, short = (
        f"import math\ndef f(x):\n    m, n = sum(x) / len(x), len(x)\n    s = math.sqrt({square})\n    return {answer}"
        for square in ("sum((i - m) ** 2 for i in x) / n", "max(0, sum(i * i for i in x) / n - m * m)")
    )
    line = "f(lists(floats(990, 1010), 1, 15))"
    record = _record(line, long)
    assert _wrong(record, short) == 0 == _wrong(_record(line, short), long)
    equal = [xs for xs in _given(record) if len(set(xs)) == 1]
    assert len(equal) > 5 and _wrong(record, long.replace("return ", "s = s if len(set(x)) > 1 else 0.01\n    return ")) == len(equal)


@pytest.mark.parametrize(("low", "high"), [(0, 100), (900, 1100), (9000, 11_000), (0, 10_000), (990_000, 1_010_000)])
def test_rounding_of_squares_beside_a_root(low: int, high: int) -> None:
    """The first number is always nothing, and rounding leaves more of the squares than of the numbers themselves."""
    rest = "sum(i * i for i in x) - len(x) * (sum(x) / len(x)) ** 2 - sum((i - sum(x) / len(x)) ** 2 for i in x), "
    long, short = DEVIATION.format(rest), SQUARES.format(rest)
    for seed in "abcde":
        record = _record(f"f(lists(floats({low}, {high}), 1, 15))", long, seed=seed)
        assert record.examples and _wrong(record, short) == 0, seed
        assert _wrong(record, long.replace(", math", f", {high / 100} + math")) == len(record.examples)


def test_small_number_beside_a_root_is_still_compared() -> None:
    record = _record("f(lists(floats(1000, 10**6), 0, 20))", "def f(x): return sum(x, 0.0), sum(i > 9e5 for i in x) / max(1, len(x))")
    assert _given(record)[0] == [] and _wrong(record, "def f(x): return sum(x, 0.0), sum(i > 9e5 for i in x) / len(x) if x else 1.0") == 1
    record = _record("f(lists(floats(1000, 10**6), 0, 20))", "def f(x): return sum(x, 0.0), float(max(x, default=0) > 999_990)")  # seldom 1.0
    assert 0 < sum(one.answers[0][1][1][1] for one in record.examples) < 10
    assert _wrong(record, "def f(x): return sum(x, 0.0), float(max(x, default=10**6) > 999_990)") == 1
    small = DEVIATION.format("1e-5 * len(x), ")
    record = _record("f(lists(floats(-9, 9), 1, 15))", small)
    equal = [xs for xs in _given(record) if len(set(xs)) == 1]
    assert len(equal) > 5 and _wrong(record, small.replace("1e-5", "(1.2e-5 if len(set(x)) == 1 else 1e-5)")) == len(equal)


def test_seldom_answer_is_still_compared() -> None:
    """Nearly all answers are zero, but the few others are answers of whole numbers, and small ones are no rounding."""
    record = _record("f((one_of(1, 2, 3, 60, 70, 80, 99), integers(0, 14)))", "def f(p): return 1 / (3 * p[0]) if p[1] == 7 else 0.0")
    small = [a for a, b in _given(record) if b == 7 and a >= 60]
    assert 0 < len(small) < 5 and _wrong(record, "def f(p): return 1 / (3 * p[0]) if p[1] == 7 and p[0] < 60 else 0.0") == len(small)


def test_answer_that_is_nearly_always_zero() -> None:
    """The root is as big as if the answer were always zero, though one point of twenty is not on the line."""
    line = "a, b, k, d = (floats(-400, 400), floats(-400, 400)), (floats(401, 1200), floats(-400, 400)), floats(0, 1), one_of(" + "0, " * 19 + "5)"
    for seed in range(4):
        record = _record(f"{line}\nf(a, b, (a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1]) + d))", AREA, seed=f"nearly {seed}")
        assert len(record.examples) > 60 and _wrong(record, HERON) == 0, seed


def test_root_is_much_less_than_other_answers() -> None:
    """Of numbers near a million the short formula leaves 0.01, but the answer is 0.03 and not nothing."""
    record = _record("f(lists(floats(10**6, 10**6 + 0.1), 2, 9))", DEVIATION.format(""))
    assert record.examples and _wrong(record, DEVIATION.format("1.1 * ")) > len(record.examples) / 2
    record = _record("f(one_of(0, 1, 2, 10**7))", "def f(n): return n * 1e-4")
    assert _wrong(record, "def f(n): return n * 1e-4 or 1e-9") == 0 and _wrong(record, "def f(n): return n * 1e-4 or 5e-5") == 1
    record = _record("f(integers(1, 90))", "def f(n): return n * 1e-6")  # millimetres in kilometres: no answer is nothing
    assert _wrong(record, "def f(n): return n / 10**6") == 0 and _wrong(record, "def f(n): return n * 1.1e-6") == len(record.examples)
    record = _record("f(integers(1, 30))", "def f(n): return 1 / 3 ** n")  # from 0.3 to 5e-15, and the 10th is 2e-5
    assert _wrong(record, "def f(n): return (1.3 if n == 10 else 1) / 3 ** n") == 1


def test_close_numbers_among_others() -> None:
    """The short formula leaves as much of two close numbers as of any others, though a trifle changes their variance less."""
    long = "def f(x):\n    m = sum(x) / len(x)\n    return sum((i - m) ** 2 for i in x) / len(x)"
    short = "def f(x): return sum(i * i for i in x) / len(x) - (sum(x) / len(x)) ** 2"
    record = _record("x = floats(10**6, 2 * 10**6)\nf([x, x + one_of(0.01, 500.0)])", long)
    assert len(record.examples) > 90 and _wrong(record, short) == 0
    assert _wrong(record, long.replace("(i - m) ** 2", "abs(i - m)")) == len(record.examples)


def test_empty_cells_are_not_huge() -> None:
    record = _record("f(lists(one_of(1.5, float('nan')), 1, 3))", "def f(xs): return xs + [max(xs)]")
    assert record.examples and not record.dropped["infinite"] and not record.dropped["huge"]


def test_reference_breaks_a_condition() -> None:
    with pytest.raises(LineError, match="i = 5") as caught:
        _record("i = f(integers(1, 1))\n0 <= i <= 2", "def f(x): return 5")
    assert caught.value.line == 2 and "f(1)" in str(caught.value)
    record = _record("is_prime(integers(1, 9))", "def is_prime(n): return n in (2, 3, 5, 7)")
    assert len(record.examples) == 9 and record.bools  # False is an ordinary answer


@pytest.mark.parametrize("code", [
    "import random\ndef f(x): return random.random()", "def f(x, seen=[]):\n    seen.append(x)\n    return len(seen)",
])
def test_unsteady_reference(code: str) -> None:
    record = _record("f(integers(0, 999))", code)
    assert record.dropped == {"unstable": 100} and not record.examples


def test_slow_reference_gets_fewer() -> None:
    clock = itertools.count(step=50)  # it is read before and after each question
    record = _record("f(integers(0, 999))", "def f(x): return x", spent_ms=lambda: float(next(clock)))
    assert record.stopped == "slow" and 10 <= len(record.examples) <= 20
    record = _record("f(integers(0, 999))", "import random\ndef f(x): return random.random()", spent_ms=lambda: float(next(clock)))
    assert record.stopped == "slow" and 10 <= record.dropped["unstable"] <= 20  # it works on them as long as on the others
    clock = itertools.count(step=400)  # more than a third of the budget
    record = _record("f(integers(0, 999))", "def f(x): return x", spent_ms=lambda: float(next(clock)))
    assert record.stopped == "slow" and record.dropped == {"slow": 5} and not record.examples


def test_reference_that_hangs_on_close_numbers() -> None:
    """Some loops never end when 1.5 has become 1.5000000000014. Such an example is left out, and quickly."""
    clock, wait = [0.0], [200]

    def f(x: float) -> float:
        clock[0] += 1 if x < 5 or 2 * x == int(2 * x) else wait[0]
        return x

    program = types.SimpleNamespace(f=f)
    record = Record(Block("f(integers(0, 14) / 2)", ["f"], 1), "seed", 100, program, 1000, lambda: clock[0]).make()
    assert record.dropped == {"stuck": 5} and [one.case["steps"][0][1]["_1"] for one in record.examples] == [n / 2 for n in range(10)]
    assert record.stopped == "few"
    record = Record(Block("f(integers(10, 99) / 2)", ["f"], 1), "seed", 100, program, 1000, lambda: clock[0]).make()
    assert record.dropped == {"stuck": 10} and record.stopped == "slow"  # each of them takes twenty times longer than usual
    wait[0] = 120  # a container that has a tenth of a processor stands still for so long
    assert not Record(Block("f(integers(0, 14) / 2)", ["f"], 1), "seed", 100, program, 1000, lambda: clock[0]).make().dropped


def test_slow_reference_may_be_slower_with_other_numbers() -> None:
    clock = [0.0]

    def f(x: float) -> float:
        clock[0] += 100 if x == round(x, 2) else 900
        return x

    record = Record(Block("f(floats(0, 9))", ["f"], 1), "seed", 50, types.SimpleNamespace(f=f), 1e6, lambda: clock[0]).make()
    assert not record.dropped and len(record.examples) == 50


def test_close_numbers_are_a_condition() -> None:
    """The reference has to fulfil it, and the report says what the program gave."""
    text = "k = integers(1, 9)\nx = root(k)\nmath.isclose(x * x, k)"
    assert _said(text, "def root(k): return k ** 0.5", "def root(k): return 0") == ("True (x = 1.0)", "False (x = 0)", False)
    with pytest.raises(LineError, match="не виконує цієї умови"):
        _record(text, "def root(k): return k")


def test_condition_without_numpy_decides_about_empty_answers() -> None:
    """``all`` of nothing is true, and the teacher has written so."""
    text = "xs = lists(integers(1, 9), 1, 5)\nall(x in xs for x in f(xs)) and len(f(xs)) < 2"
    record = _record(text, "def f(xs): return xs[:1]")
    assert record.block.condition and _wrong(record, "def f(xs): return []") == 0


def test_big_record_stops_early() -> None:
    start = time.perf_counter()
    record = _record("f(lists(texts('ab', 10_000), 9))", "def f(xs): return xs")
    assert record.stopped == "big" and time.perf_counter() - start < 10
    program = _program("def f(xs): return 1")
    small = Record(Block("f(texts('ab', 100))", ["f"], 1), "seed", 100, program, 1000, lambda: 0.0, room=5_000).make()
    assert small.stopped == "big" and len(small.examples) < 50


def test_record_does_not_take_all_the_time_of_the_judge() -> None:
    """The time limit of the task is for the program. The judge spends its own on big data."""
    program, start = _program("def f(rows): return rows"), time.perf_counter()
    block = Block("f(lists(lists(integers(0, 9), 2), 3000))", ["f"], 1)
    record = Record(block, "seed", 100, program, 1000, lambda: 0.0, own_s=0.2).make()
    assert record.stopped == "slow" and 0 < len(record.examples) < 100 and time.perf_counter() - start < 20
    waits = _program("import time\ndef f(x): time.sleep(0.01)")
    record = Record(Block("f(integers(0, 99))", ["f"], 1), "seed", 30, waits, 1e6, lambda: time.perf_counter() * 1000).make()
    assert record.stopped is None and record.dropped == {"silent": 30}  # the time of the program is not counted here


def test_example_in_work_is_known() -> None:
    """If the reference hangs, the teacher has to see on what."""
    seen = []

    def spy(x: int) -> int:
        seen.append((x, block.show(record.current)))
        return x

    block = Block("f(integers(0, 9))", ["f"], 1)
    record = Record(block, "seed", 100, types.SimpleNamespace(f=spy), 1000, lambda: 0.0)
    record.make()
    assert len(seen) >= 20 and all(shown == f"f({x})" for x, shown in seen)


@pytest.mark.parametrize(("text", "code"), [
    ("xs = lists(integers(-100, 100), 1, 30)\nf(xs, integers(1, len(xs)))", "def f(xs, k): return sorted(xs)[:k]"),
    ("f((integers(0, 9), texts('аб', 2)), sets(integers(0, 9), 0, 3))", "def f(a, b): return {a: b}"),
    ("f(one_of(b'a', None, 1.5, float('inf'), 2j, 10**400, range(3), datetime.date(2026, 1, 5)))", "def f(x): return [x]"),
    ("f(texts('ab', 1, 3))", "def f(x): print(x, 0.5)"),
    ("f(lists(integers(0, 9), 1, 3))", "def f(xs): xs.append(1)"),
    ("f(one_of(math.sin, len, max, str.upper), [3])", "def f(function, xs): return function.__name__"),
    ("raises(ValueError, f(integers(0, 9)))", "def f(x): raise ValueError"),
    ("i = f(integers(0, 9))\ni >= 0", "def f(x): return x"),
    ("s = set()\ns.add(f(integers(0, 3))) | len(s) | sorted(s)", "def f(x): return x"),
])
def test_record_survives_text(text: str, code: str) -> None:
    record = _record(text, code)
    found, bools = restore(written := store(record))
    assert type(written) is str and written.isascii() and bools is record.bools
    assert [repr((one.case, one.answers, one.scale)) for one in found] == [repr((one.case, one.answers, one.scale)) for one in record.examples]
    assert _wrong(record, code) == 0 and record.examples


def test_record_of_many_lists() -> None:
    """In one message there may be 500 000 of them, so each example is a message of its own."""
    record = _record("f(lists(lists(integers(0, 9), 1), 9_990))", "def f(rows): return rows", count=1)
    record.examples *= 26
    found, _ = restore(store(record))
    assert len(found) == 26 and found == [Example(one.case, one.answers, one.scale) for one in record.examples]


def test_record_names_only_known_modules() -> None:
    record = _record("f(one_of(datetime.time))", "def f(function): return 1")
    data = base64.b64decode(store(record))
    assert data.count(b'"datetime"') == 1 and restore(base64.b64encode(data).decode())[0][0].case["steps"][0][1]["_1"] is datetime.time
    with pytest.raises(ProtocolError):  # though there is such a function: ``time.time``
        restore(base64.b64encode(data.replace(b'"datetime"', b'"time"    ')).decode())


@pytest.mark.parametrize(("text", "line", "words"), [
    ("f(one_of(datetime.datetime_CAPI))", 1, "PyCapsule"), ("x = 1\nf(n * 2 for n in lists(integers(0, 9), 3))", 2, "generator"),
    ("x = 1\nf(iter(lists(integers(0, 9), 3)))", 2, "list_iterator"),
    ("k = integers(0, 9)\npair = (k, len, map, str.upper)\ng = one_of(lambda x: x, lambda x: -x)\nf(pair, g)", 3, "function"),
    ("xs = lists(integers(0, 9), 1)\nxs.append(xs)\nf(xs)", 1, "вкладен"),
])
def test_data_that_cannot_be_written_down(text: str, line: int, words: str) -> None:
    with pytest.raises(LineError, match=words) as caught:
        _record(text, "def f(*args): return 1")
    assert caught.value.line == line
