"""What a program answers to an example, when two answers agree, and what is kept of the reference."""

from __future__ import annotations

import base64
import collections
import datetime
import decimal
import fractions
import itertools
import math
import time
import types
from pathlib import Path
from typing import Any

import pytest
from pygrader_proxies import StudentGoneError
from pygrader_random import (
    Block,
    LineError,
    Record,
    Rule,
    agree,
    ask,
    case_size,
    examples,
    restore,
    said,
    scale_of,
    store,
)
from pygrader_wire import ProtocolError


def _program(code: str) -> types.ModuleType:
    module = types.ModuleType("solution")
    exec(code, vars(module))  # noqa: S102 - the programs of these tests
    return module


def _uses(program: types.ModuleType, text: str) -> list[str]:
    return [name for name in vars(program) if name[0] != "_" and name in text]


def _record(text: str, code: str, *, count: int = 100, budget_ms: float = 1000, spent_ms: Any = lambda: 0.0) -> Record:
    program = _program(code)
    return Record(Block(text, _uses(program, text), 1), "task 1", count, program, budget_ms, spent_ms).make()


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
    pairs = zip(record.cases, record.answers, strict=True)
    return sum(
        not agree(ask(record.block, case, program, expected), expected, rule, 1.0, scenario=record.block.scenario)
        for case, expected in pairs
    )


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


def test_big_numbers_in_the_data() -> None:
    """The sum of such numbers in another order differs in the 7th digit after the point."""
    one, other = [("ok", 0.01)], [("ok", 0.0100001)]
    assert agree(other, one, Rule(), 1e9, scenario=False) and not agree(other, one, Rule(), 1.0, scenario=False)


@pytest.mark.parametrize(("line", "size"), [
    ("f(one_of([1, (-2.5, {3: 40.5})]), 'a99', {7})", 40.5), ("f(one_of(10**400), one_of(float('inf')), one_of([[3, float('nan')]]))", 3),
    ("f('a')", 0), ("x = [1, -200]\nf(x[0], one_of(5))", 200), ("f(-7.5, integers(1, 1))", 7.5), ("s = set()\ns.add(f(3)) | len(s)", 3),
    ("keyboard(-250.5, 'x 300', [1, 2])", 300), ("f(one_of(2j), one_of(True))", 2),
])
def test_biggest_number_of_the_data(line: str, size: float) -> None:
    block = Block(line, [] if "keyboard" in line else ["f"], 1)
    assert scale_of(block, next(examples(block, "seed"))) == size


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
    assert len(record.cases) == 100 and max(len(case["steps"]) for case in record.cases) > 8
    assert not any(kind == "refused" for answers in record.answers for kind, _ in answers)  # ``pop`` of an empty stack is left out
    assert _wrong(record, right) == 0
    assert _wrong(record, stack.format(push="; return self", last="")) == 0  # nobody asks what ``push`` returns
    assert _wrong(record, stack.format(push="; print(x)", last="")) == 0
    assert _wrong(record, stack.format(push="", last="0")) > 0
    assert _wrong(record, right.replace('"size"', '"length"')) > 0
    assert _wrong(record, right.replace("def push", "def add")) > 0
    assert len({repr(case["steps"]) for case in record.cases}) == 100  # also after some steps are left out
    chain = _record(text, stack.format(push="; return self", last=""))
    assert len(chain.cases) == 100 and not chain.dropped and _wrong(chain, right) == 0  # the same when the reference returns it
    nothing = _record("s = Stack()\ns.push(integers(0, 9)) | s.push(1)", right)
    assert not nothing.cases and nothing.dropped == {"silent": 100}


def test_yes_or_no_among_actions() -> None:
    bag = "class Bag:\n    def __init__(self): self.items = []\n    def add(self, x): self.items.append(x)\n    def has(self, x): return {}"
    record = _record("b = Bag()\nb.add(integers(0, 3)) | b.has(integers(0, 3))", bag.format("x in self.items"))
    assert record.bools and _wrong(record, bag.format("[one for one in self.items if one == x]")) == 0
    assert _wrong(record, bag.format("x not in self.items")) > 90


def test_actions_that_are_always_refused() -> None:
    record = _record("s = S()\ns.take(integers(0, 10**6)) | s.take(0)", "class S:\n    def take(self, x): raise KeyError(x)")
    assert not record.cases and 100 <= record.dropped["refused:KeyError"] <= 301 and record.refusal.startswith("KeyError: ")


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
    thing = "class Box:\n    size = 3\n    def __len__(self): return self.size\ndef make(n): return Box()"
    assert _said("b = make(integers(1, 1))\nlen(b) == 3", thing, thing.replace("3", "4"))[1] == "False (b = об'єкт Box)"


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


# --- the record of the reference --------------------------------------------------------


def test_name_that_gets_two_values() -> None:
    record = _record("g = lambda xs: 0\ng = one_of(len, sum)\nf(g([1, 5]))", "def f(x): return x")
    assert sorted(value for [(_, value)] in record.answers) == [2, 6]


def test_simplest_example_is_first() -> None:
    record = _record("f(lists(integers(-99, 99), 0, 9))", "def f(xs): return xs[::-1]")
    sizes = [case_size(case) for case in record.cases]
    assert len(sizes) == len(record.answers) == 100 and sizes == sorted(sizes)
    assert record.stopped is None and not record.dropped and not record.bools
    assert _wrong(record, "def f(xs): return list(reversed(xs))") == 0


def test_refusals_are_counted() -> None:
    record = _record("f(integers(-9, 9))", "def f(x):\n    if x < 0: raise ValueError('negative')\n    return x")
    assert record.dropped["refused:ValueError"] == 9 and len(record.cases) == 10 and record.stopped == "few"
    assert record.refusal == "ValueError: negative"
    record = _record("f(integers(-9, 9))", "import math\ndef f(x): return math.inf if x == 3 else x")
    assert record.dropped == {"infinite": 1} and len(record.cases) == 18
    record = _record("raises(ValueError, f(integers(-9, 9)))", "def f(x):\n    if x < 0: raise ValueError('negative')\n    return x")
    assert record.dropped == {"answered": 10} and len(record.cases) == 9
    record = _record("f(integers(0, 9))", "class A: pass\ndef f(x): return A()")
    assert record.dropped == {"object": 10} and not record.cases
    record = _record("f(integers(0, 9))", "import itertools\ndef f(x): return itertools.count(x)")
    assert record.dropped == {"endless": 10} and not record.cases


def test_nothing_to_compare() -> None:
    """Points for nothing would be worse than a message to the teacher."""
    record = _record("f(integers(0, 999))", "def f(x): pass")
    assert not record.cases and record.dropped == {"silent": 100}


def test_example_where_nothing_changes() -> None:
    """A sorted list has to stay as it is: what is changed in one example is looked at in all of them."""
    two = "f(lists(integers(0, 3), 2))"
    record = _record(two, "def f(xs): xs.sort()")
    assert len(record.cases) == 16 and not record.dropped
    assert _wrong(record, "def f(xs): xs[:] = sorted(xs)") == 0
    assert _wrong(record, "def f(xs): xs.reverse()") == 6
    sorted_one = next(answers for case, answers in zip(record.cases, record.answers, strict=True) if case["steps"][0][1]["_1"] == [0, 1])
    assert said(record.block, sorted_one) == "дані не змінилися"

    quiet = "def f(xs):\n    if xs[0] > xs[1]: print(xs[0])"
    record = _record(two, quiet)
    assert len(record.cases) == 16 and _wrong(record, quiet) == 0
    assert _wrong(record, "def f(xs): print(max(xs))") == 10
    mixed = _record(two, "def f(xs): return xs[0] if xs[0] > xs[1] else xs.sort()")
    assert _wrong(mixed, "def f(xs): return xs[0] if xs[0] > xs[1] else xs.reverse()") == 0  # equal ones or a number


def test_edge_of_rounding() -> None:
    """1 / 8 is 0.125: rounded to two digits it is 0.12 in one correct program and 0.13 in another."""
    record = _record("f(integers(0, 9))", "def f(x): return round(x / 8, 2)")
    inside = {case["steps"][0][1]["_1"] for case in record.cases}
    assert record.dropped == {"edge": 5} and inside == {0, 2, 4, 6, 8}
    record = _record("round(f(integers(0, 9)), 2)", "def f(x): return x / 8")
    assert not record.dropped and len(record.cases) == 10
    tenths = ", ".join(str(n / 10) for n in range(1, 10))  # 0.3 * 10 is not quite 3, and every float goes both ways
    record = _record(f"f(one_of({tenths}, 0.25, 0.55))", "def f(x): return x * 10 // 1")
    assert record.dropped == {"edge": 9} and len(record.cases) == 2
    assert round.__module__ == "builtins" and round(0.125, 2) == 0.12


def test_edge_of_tens() -> None:
    record = _record("f(integers(20, 29))", "def f(x): return round(x, -1)")  # 25 is between 20 and 30
    assert record.dropped == {"edge": 1} and len(record.cases) == 9


def test_edge_of_typed_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / "typed_floor.py").write_text("print('Цілих:', float(input()) * 10 // 1)\n")
    program = types.SimpleNamespace(__name__="typed_floor")
    record = Record(Block("keyboard(one_of(0.3, 0.25, 7))", [], 1), "seed", 100, program, 1000, lambda: 0.0).make()
    assert record.dropped == {"edge": 1} and len(record.cases) == 2


def test_many_roundings_do_not_take_all_the_time() -> None:
    """In the judge each of them would be a question of the submission."""
    calls = []
    program = _program("def f(x): return [round(i / 7, 3) for i in range(x * 1000)][-1]")
    real = program.__builtins__["round"] if isinstance(program.__builtins__, dict) else round

    def spy(*args: Any) -> Any:
        calls.append(args)
        return real(*args)

    record = Record(Block("f(integers(1, 9))", ["f"], 1), "seed", 100, program, 1000, lambda: 0.0).make()
    assert len(record.cases) == 9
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
    assert record.dropped == {"huge": 1} and len(record.cases) == len(record.answers) == 2
    assert _record("f(floats(1, 9))", "def f(m): return m * 9e16").dropped == {}
    assert _record("f(integers(1, 9))", "def f(n): return 10 ** (n * 20)").dropped == {}  # whole numbers are exact


def test_empty_cells_are_not_huge() -> None:
    record = _record("f(lists(one_of(1.5, float('nan')), 1, 3))", "def f(xs): return xs + [max(xs)]")
    assert record.cases and not record.dropped["infinite"] and not record.dropped["huge"]


def test_reference_breaks_a_condition() -> None:
    with pytest.raises(LineError, match="i = 5") as caught:
        _record("i = f(integers(1, 1))\n0 <= i <= 2", "def f(x): return 5")
    assert caught.value.line == 2 and "f(1)" in str(caught.value)
    record = _record("is_prime(integers(1, 9))", "def is_prime(n): return n in (2, 3, 5, 7)")
    assert len(record.cases) == 9 and record.bools  # False is an ordinary answer


@pytest.mark.parametrize("code", [
    "import random\ndef f(x): return random.random()", "def f(x, seen=[]):\n    seen.append(x)\n    return len(seen)",
])
def test_unsteady_reference(code: str) -> None:
    record = _record("f(integers(0, 999))", code)
    assert record.dropped == {"unstable": 100} and not record.cases


def test_slow_reference_gets_fewer() -> None:
    clock = itertools.count(step=50)  # it is read before and after each question
    record = _record("f(integers(0, 999))", "def f(x): return x", spent_ms=lambda: float(next(clock)))
    assert record.stopped == "slow" and 10 <= len(record.cases) <= 20
    clock = itertools.count(step=400)  # more than a third of the budget
    record = _record("f(integers(0, 999))", "def f(x): return x", spent_ms=lambda: float(next(clock)))
    assert record.stopped == "slow" and record.dropped == {"slow": 5} and not record.cases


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
    assert small.stopped == "big" and len(small.cases) < 50


def test_record_does_not_take_all_the_time_of_the_judge() -> None:
    """The time limit of the task is for the program. The judge spends its own on big data."""
    program, start = _program("def f(rows): return rows"), time.perf_counter()
    block = Block("f(lists(lists(integers(0, 9), 2), 3000))", ["f"], 1)
    record = Record(block, "seed", 100, program, 1000, lambda: 0.0, own_s=0.2).make()
    assert record.stopped == "slow" and 0 < len(record.cases) < 100 and time.perf_counter() - start < 5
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
    cases, answers, bools = restore(written := store(record))
    assert type(written) is str and written.isascii()
    assert repr(cases) == repr(record.cases) and repr(answers) == repr(record.answers) and bools is record.bools
    assert _wrong(record, code) == 0 and record.cases


def test_record_of_many_lists() -> None:
    """In one message there may be 500 000 of them, so each example is a message of its own."""
    record = _record("f(lists(lists(integers(0, 9), 1), 9_990))", "def f(rows): return rows", count=1)
    record.cases, record.answers = record.cases * 26, record.answers * 26
    cases, answers, _ = restore(store(record))
    assert len(cases) == 26 and cases == record.cases and answers == record.answers


def test_record_names_only_known_modules() -> None:
    record = _record("f(one_of(math.sin))", "def f(function): return 1")
    data = base64.b64decode(store(record))
    assert data.count(b'"math"') == 1 and restore(base64.b64encode(data).decode())[0][0]["steps"][0][1]["_1"] is math.sin
    with pytest.raises(ProtocolError):
        restore(base64.b64encode(data.replace(b'"math"', b'"os"  ')).decode())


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
