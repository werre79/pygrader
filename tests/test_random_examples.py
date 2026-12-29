"""What the lines of a description give: simple examples, special ones, and how they are shown."""

from __future__ import annotations

import datetime
import itertools
import math
import random
import string
import time
import tracemalloc
from typing import Any

import pytest
from pygrader_random import Block, Case, LineError, case_size, examples

MODULES = {"math": math, "string": string, "random": random, "datetime": datetime}


def _block(text: str, *uses: str, line: int = 1) -> Block:
    return Block(text, uses or ("f",), line)


def _made(block: Block, seed: str = "task 1", count: int = 100) -> list[Case]:
    return list(itertools.islice(examples(block, seed), count))


def _shown(text: str, *uses: str, count: int = 100) -> list[str]:
    block = _block(text, *uses)
    return [block.show(case) for case in _made(block, count=count)]


def _arguments(text: str, count: int = 100) -> list[Any]:
    """What ``f`` of a description gets in every example, as its shown code says it."""
    return [_run(shown) for shown in _shown(text, count=count)]


def _run(shown: str) -> Any:
    space: dict[str, Any] = {**MODULES, "f": lambda x: x}
    *before, last = shown.split("\n")
    exec("\n".join(before), space)  # noqa: S102 - a student would do the same
    return eval(last, space)


def test_seed_decides() -> None:
    block = _block("f(lists(integers(0, 99), 0, 9), random.random())")
    first, same, other = (_made(block, seed) for seed in ("a", "a", "b"))
    assert first == same and len(first) == 100
    assert first != other
    assert _made(_block("f(lists(integers(0, 99), 0, 9), random.random()) "), "a") != first  # another check


def test_edges_are_there() -> None:
    lists = _arguments("f(lists(integers(-100, 100), 1, 30))")
    assert len(lists) == 100 and {1, 30} <= set(map(len, lists))
    assert {-100, 100, 0} <= {x for xs in lists for x in xs}
    several = [xs for xs in lists if len(xs) > 2]
    assert any(len(set(xs)) == 1 for xs in several)
    assert any(len(set(xs)) > 2 and xs == sorted(xs) for xs in several)
    assert any(len(set(xs)) > 2 and xs == sorted(xs, reverse=True) for xs in several)
    assert all(-100 <= x <= 100 for xs in lists for x in xs)
    usual = [max(map(abs, xs)) for xs in lists[1::2]]  # every second is usual: from small to big
    assert max(usual[:5]) < 40 < max(usual[-20:])


@pytest.mark.parametrize(("word", "right"), [
    ("integers(-3, 10**40)", lambda x: type(x) is int and -3 <= x <= 10**40),
    ("floats(-1, 2.5)", lambda x: type(x) is float and -1 <= x <= 2.5),
    ("floats(0.3, 9.6)", lambda x: 0.3 <= x <= 9.6),  # also after it is rounded
    ("floats(-2, 2)", lambda x: str(x) != "-0.0"),
    ("one_of('red', None, integers(5, 9))", lambda x: x in ("red", None, 5, 6, 7, 8, 9)),
    ("one_of([1, 2, 3])", lambda x: x in (1, 2, 3)),
    ("one_of(1.0, 2.0)", lambda x: type(x) is float),
    ("one_of([7], [7, 7])", lambda x: x in ([7], [7, 7])),
    ("one_of('one')", lambda x: x == "one"),
    ("texts('aбв ', 2, 5)", lambda x: 2 <= len(x) <= 5 and set(x) <= set("aбв ")),
    ("texts(string.digits, 3)", lambda x: len(x) == 3 and x.isdigit()),
    ("lists(booleans(), 4)", lambda x: len(x) == 4 and {type(v) for v in x} == {bool}),
    ("lists(integers(0, 9), 3, 9, unique=True)", lambda x: 3 <= len(x) == len(set(x)) <= 9),
    ("lists(integers(0, 9), integers(2, 3))", lambda x: len(x) in (2, 3)),
    ("tuples(floats(0, 1), 1, 3)", lambda x: type(x) is tuple and 1 <= len(x) <= 3),
    ("sets((integers(0, 4), integers(0, 4)), 0, 6)", lambda x: type(x) is set and len(x) <= 6),
    ("dicts(texts('ab', 1, 2), integers(0, 9), 1, 4)", lambda x: type(x) is dict and 1 <= len(x) <= 4),
    ("lists({'name': texts('ab', 1), 'count': integers(0, 9)}, 2)", lambda x: all(set(v) == {"name", "count"} for v in x)),
    ("(integers(0, 9), [booleans()], 'x')", lambda x: type(x) is tuple and x[0] in range(10) and x[2] == "x"),
])
def test_every_word(word: str, right: Any) -> None:
    values = _arguments(f"f({word})")
    assert values and all(map(right, values)), values


def test_items_are_made_one_by_one() -> None:
    """Inside of a word any expression with words is counted for each item anew."""
    dates = _arguments("f(lists(datetime.date(2026, 1, integers(1, 28)), 5))")
    assert all(type(d) is datetime.date for ds in dates for d in ds) and any(len(set(ds)) > 3 for ds in dates)
    rows = _arguments("f(lists(sorted(lists(integers(0, 99), 3)), 4))")
    assert all(row == sorted(row) for four in rows for row in four) and any(four[0] != four[1] for four in rows)
    lines = _arguments("""f(lists(f"{texts('ab', 2)};{integers(0, 9) * 10}", 3))""")
    assert all(line[2] == ";" and int(line[3:]) % 10 == 0 for three in lines for line in three)
    assert any(len(set(three)) == 3 for three in lines)
    letters = _arguments("f(texts(one_of('aб', 'xyz'), 5))")
    assert any(set(text) == set("xyz") for text in letters) and all(set(text) <= set("aб") or set(text) <= set("xyz") for text in letters)
    tables = _arguments("f([lists(integers(0, i), 2) for i in range(3)])")
    assert all(a == [0, 0] and max(c) <= 2 for a, _b, c in tables) and any(c == [2, 2] for _a, _b, c in tables)


def test_narrow_range_has_many_numbers() -> None:
    assert all(len(set(_arguments(f"f(floats({limits}))"))) > 50 for limits in ("0, 0.001", "0.5, 0.6", "-1e-9, 1e-9", "0, 1e300"))


@pytest.mark.parametrize("word", ["integers(1, 10**6)", "floats(1, 10**6)", "integers(-10**6, -1)", "floats(-1e6, -1)"])
def test_wide_range_has_numbers_of_every_size(word: str) -> None:
    """``is_prime`` may be wrong about 49 and 121 only: there are few such numbers in a million."""
    sizes = [abs(x) for x in _arguments(f"f({word})")]
    assert all(1 <= x <= 10**6 for x in sizes)
    assert sum(x < 200 for x in sizes) >= 10 and sum(200 <= x < 20_000 for x in sizes) >= 10 and sum(x > 200_000 for x in sizes) >= 20


def test_range_up_to_a_thousand_is_covered_evenly() -> None:
    assert sum(x > 450 for x in _arguments("f(floats(0, 900))")) > 37


def test_first_examples_are_simple_but_not_all_the_same() -> None:
    usual = _arguments("f(lists(integers(0, 9), 5))")[1:6:2]  # every second one
    assert {2, 3} <= {x for xs in usual for x in xs} <= {0, 1, 2, 3}


def test_small_range_gives_all_its_numbers() -> None:
    for seed in range(20):
        assert len([*examples(Block("f(integers(0, 20))", ["f"], 1), f"seed {seed}")]) == 21


@pytest.mark.parametrize("limits", ["4e14, 8e14", "-8e14, -4e14"])
def test_range_far_from_zero_is_not_crowded_at_its_end(limits: str) -> None:
    assert sum(abs(x) > 5e14 for x in _arguments(f"f(floats({limits}))")) > 60


def test_enormous_range() -> None:
    numbers = _arguments("f(integers(0, 10**400))")
    assert len(numbers) == 100 and min(numbers[10:]) < 10**200 < 10**399 < max(numbers)


def test_lists_have_nothing_in_common() -> None:
    [rows] = {type(rows[0]) for rows in _arguments("f(lists(lists(integers(0, 9), 1), 5))")}
    assert rows is list
    block = _block("f(lists(lists(integers(0, 9), 1), 5))")
    for case in _made(block):
        [rows] = case["steps"][0][1].values()
        assert len(set(map(id, rows))) == 5


def test_data_depends_on_data() -> None:
    block = _block("xs = lists(integers(0, 9), 1, 20)\nk = integers(1, len(xs))\nf(xs, k)")
    pairs = [(case["data"]["xs"], case["data"]["k"]) for case in _made(block)]
    assert len(pairs) == 100 and all(1 <= k <= len(xs) for xs, k in pairs)
    assert {k == len(xs) for xs, k in pairs} == {True, False}


@pytest.mark.parametrize("word", [
    "integers(5, 1)", "floats(1, 0)", "one_of(*[])", "one_of([])", "lists(integers(0, 9), 3, 2)",
    "lists(integers(5, 1), 1)", "texts('', 1)", "lists(booleans(), 3, unique=True)", "dicts(booleans(), 1, 3)",
    "texts('ab', -1)", "lists(booleans(), -2, 3)",
])
def test_bounds_that_contradict(word: str) -> None:
    start = time.perf_counter()
    assert _shown(f"f({word})") == []
    assert time.perf_counter() - start < 1


def test_few_values() -> None:
    assert sorted(_shown("f(booleans())")) == ["f(False)", "f(True)"]
    assert _shown("f(5)") == ["f(5)"] and _shown("n = integers(1, 9)\nf(5)") == ["f(5)"]
    start = time.perf_counter()
    assert len(_shown("f(texts('a', 10_000))")) == 1  # every other try gives the same
    assert time.perf_counter() - start < 3


def test_simple_goes_first() -> None:
    def size(value: object) -> int:
        return case_size({"data": {"x": value}, "steps": [(0, {})]})

    assert size([0]) < min(size([-5]), size([7, 7])) <= max(size([-5]), size([7, 7])) < size([3, -9, 4])
    assert size(1) < size(12) < size(-12) and size("a") < size("ab") and size({}) < size({1: 2}) and size(0.5) < size(0.25)
    assert size(None) == size(True) <= size(0)
    one, two = ({"data": {}, "steps": [(0, {"x": 1})] * n} for n in (1, 2))
    assert case_size(one) < case_size(two)


def test_shown_example_runs() -> None:
    """What a student sees can be pasted into a program: also the numbers that Python prints as ``nan``."""
    words = ["integers(-9, 9)", "floats(-9, 9)", "one_of(float('nan'), float('inf'), -float('inf'), 1e300, 2j)", "one_of(b'a', '\\n\"')",
             "sets(texts('ab', 1, 2), 0, 3)", "dicts(integers(0, 9), one_of(set(), float('inf')), 0, 3)", "lists(one_of(float('nan'), 1.5), 1, 3)",
             "one_of(datetime.date(2026, 1, 5), datetime.timedelta(hours=1))", "lists(integers(0, 9), 1, 5, unique=True)",
             "one_of(math.sin, len, ValueError, datetime.date)", "one_of(range(3), frozenset({1}), ...)"]
    for word in words:
        block = _block(f"f({word})")
        for case in _made(block):
            [value] = case["steps"][0][1].values()
            assert repr(_run(block.show(case))) == repr(value) or _run(block.show(case)) == value


def test_code_around_the_data_stays() -> None:
    assert _shown("f(x=one_of([-5]), *[one_of([2])])") == ["f(*[2], x=-5)"]
    assert _shown("f(one_of([-5])).real ** 2 + one_of([-5]).bit_length()") == ["f(-5).real ** 2 + 3"]
    assert _shown("f(1)[one_of([2]):one_of([3]) + 1, 0]") == ["f(1)[2:4, 0]"]
    assert _shown('f"{f(one_of([2]))} {one_of([3])}"') == ["f'{f(2)} {3}'"]
    assert _shown("n = one_of([3])\nm = n + 1\nf(m, n)") == ["f(4, 3)"]
    assert _shown("lists(one_of([3]), 2).count(f(1))") == ["[3, 3].count(f(1))"]  # a method alone is no data


def test_lists_that_are_used_twice_keep_their_names() -> None:
    text = "seq = one_of([[1, 4]])\nx = one_of([3])\ni = f(x, seq)\n0 <= i <= len(seq) and seq[:i] + [x] + seq[i:] == sorted(seq + [x])"
    assert _shown(text) == [
        "seq = [1, 4]\ni = f(3, seq)\n0 <= i <= len(seq) and seq[:i] + [3] + seq[i:] == sorted(seq + [3])"]
    assert _shown("xs = one_of([[2, 1]])\nf(xs)\nxs") == ["xs = [2, 1]\nf(xs)\nxs"]  # the program changes it
    assert _shown("s = one_of(['ab'])\nf(s) + s") == ["f('ab') + 'ab'"]
    assert _shown("xs = one_of([[2, 1]])\nxs[0] = f(1)\nxs") == ["xs = [2, 1]\nxs[0] = f(1)\nxs"]
    assert _shown("n = one_of([2])\nn += f(1)\nn") == ["n = 2\nn += f(1)\nn"]
    assert _shown("xs = one_of([[1]])\nxs = f(xs)\nf(xs)") == ["xs = [1]\nxs = f(xs)\nf(xs)"]


def test_data_that_the_program_has_seen() -> None:
    """``xs == before`` asks whether the program has changed the list, so it has to wait for the program."""
    text = "xs = one_of([[2, 1]])\nbefore = list(xs)\nf(xs)\nsame = xs == before\nsame"
    assert _shown(text) == ["xs = [2, 1]\nf(xs)\nsame = xs == [2, 1]\nsame"]
    text = "xs = one_of([[2, 1]])\ns = f(xs)\nk = integers(0, len(xs) - 1)\nxs.append(integers(5, 5))\ns.get(k)"
    assert sorted(_shown(text)) == [f"xs = [2, 1]\ns = f(xs)\nxs.append(5)\ns.get({k})" for k in (0, 1)]
    text = "xs = one_of([[7, 7]])\ns = f(xs)\ns.get(random.choice(xs), [x + one_of([1]) for x in xs], len(xs) + one_of([1]))"
    assert _shown(text) == ["xs = [7, 7]\ns = f(xs)\ns.get(7, [8, 8], len(xs) + 1)"]


def test_same_name_for_other_data() -> None:
    text = "x = one_of([1])\na = f(x)\nx = one_of([2])\nf(a, x)"
    assert _shown(text) == ["a = f(1)\nx = 2\nf(a, x)"]


def test_functions_are_code_and_not_data() -> None:
    assert _shown("key = lambda x: -x\nk = one_of([3])\ng = lambda x: k * x\nxs = sorted(one_of([[1, 2]]), key=key)\nf(g, xs, key)") == [
        "key = lambda x: -x\ng = lambda x: 3 * x\nf(g, [2, 1], key)"]
    assert _shown("k = one_of([3])\nf(lambda x: k * x)") == ["f(lambda x: 3 * x)"]
    assert _shown("limit = -5\nletters = string.digits\nbase = [1, 2]\nf(limit, base, one_of(letters[:1]))") == [
        "base = [1, 2]\nf(-5, base, '0')"]


def test_chance_and_time_are_data() -> None:
    """The reference and every student have to get the same, also on another day."""
    shown = _shown("f(random.randint(1, 5), random.choice('ab') * 2)")
    assert len(shown) == 10 and "f(3, 'aa')" in shown
    assert len(_shown("random.seed(42)\nf(random.randint(1, 10**6))")) == 100  # not the same number every time
    [today] = _shown("f(datetime.date.today().year)")
    assert today == f"f({datetime.date.today().year})"


@pytest.mark.parametrize(("text", "line", "words"), [
    ("xs = [1]\nk = xs[99]\nf(k)", 2, "IndexError"),
    ("# назва\nf(\n  1 / 0 + integers(1, 2))", 3, "ZeroDivisionError"),
    ("f(lists(integers(0, 9), 'a'))", 1, "TypeError"),
    ("f(floats(0, float('inf')))", 1, "floats"),
    ("n = f(1)\nm = n + 1\nf(integers(0, m))", 3, "integers(0, m)"),
    ("xs = [1]\nf(xs)\nn = len(xs)\nf(integers(0, n))", 4, "integers(0, n)"),
    ("xs = [1, 2]\n[f(integers(0, 9)) for x in xs]", 2, "integers(0, 9)"),
    ("f(lambda x: f(integers(0, 9)))", 1, "integers(0, 9)"),
    ("g = lambda: integers(0, 9)\nf(g())", 1, "integers(0, 9)"),
    ("xs = [1]\nf(random.choice(f(xs)))", 2, "random.choice(f(xs))"),
    ("x = integers(1, 9)\na = f(x)\nx = integers(1, 9)\nf(a, integers(0, x))", 4, "Назвіть"),
])
def test_mistake_in_a_line(text: str, line: int, words: str) -> None:
    for first in (1, 11):
        with pytest.raises(LineError) as caught:
            _made(_block(text, line=first))
        assert caught.value.line == line + first - 1 and words in str(caught.value)


def test_words_in_what_is_done_once() -> None:
    assert _shown("[f(x) for x in one_of([[1, 2]])]") == ["[f(x) for x in [1, 2]]"]
    assert _shown("sum(f(x) + y for x in one_of([[1]]) for y in [3])") == ["sum((f(x) + y for x in [1] for y in [3]))"]


def test_actions() -> None:
    block = _block("s = Stack(one_of([4]))\ns.push(integers(0, 9)) | s.pop() | len(s) | (integers(0, 9) in s)", "Stack")
    assert block.scenario
    cases = _made(block)
    assert len(cases) == 100 and {len(case["steps"]) for case in cases} == set(range(1, 13))
    assert {number for case in cases for number, _holes in case["steps"]} == {0, 1, 2, 3}
    first, *rest = block.show(max(cases, key=lambda case: len(case["steps"]))).split("\n")
    assert first == "s = Stack(4)" and len(rest) == 12 and all(line.startswith(("s.", "len(", *"0123456789")) for line in rest)


@pytest.mark.parametrize("text", ["f({1} | {2})", "f('a | b')", "(f(1) | {2})", "f(1)"])
def test_other_bars_are_no_actions(text: str) -> None:
    assert not _block(text).scenario and _shown(text)[0].count("|") == text.count("|")


def test_keyboard_and_raises_are_shown_plainly() -> None:
    keyboard = _block("n = one_of([3])\nkeyboard(n, one_of([[1, 2, 3]]))", "f")
    raising = _block("raises((ValueError, errors.Bad), f(one_of([-1])))")
    [case], [other] = _made(keyboard), _made(raising)
    assert keyboard.show(case) == "3\n1 2 3" and raising.show(other) == "f(-1)"
    assert keyboard.script and not raising.script
    assert raising.raises == "(ValueError, errors.Bad)" and keyboard.raises is None


def test_typed_lines() -> None:
    [shown] = _shown("keyboard('a b', [[1, 2], [3, 4]], 0.5, (), 'two\\nlines', *['x', 'y'])")
    assert shown.split("\n") == ["a b", "1 2", "3 4", "0.5", "", "two", "lines", "x", "y"]


@pytest.mark.parametrize(("line", "condition"), [
    ("0 <= i <= 2", True), ("abs(f(1)) < 0.001", True), ("f(1) == 2", True), ("i in (1, 2)", True),
    ("i == 1 or i == 2", True), ("not i", True), ("all(x > 0 for x in f(1))", True), ("(f(1) > 0).all()", True), ("np.array_equal(f(1), [1])", True),
    # the answers to these may well be False
    ("i", False), ("f(1)", False), ("bool(i > 2)", False), ("f(1) == f(2)", False), ("i < f(3)", False), ("5 in f(1)", False), ("any(x > 0 for x in f(1))", False),
])
def test_conditions(line: str, condition: bool) -> None:
    assert _block(f"i = f(0)\n{line}").condition is condition


@pytest.mark.parametrize(("line", "unit"), [
    ("round(f(x), 2)", 0.01), ("[round(v, 3) for v in f(x)]", 0.001), ("round(f(x))", 1), ("round(f(x), -1) + round(f(x), 1)", 10),
    ("round(f(x), ndigits=2)", 0.01), ("np.round(f(x), 2)", 0.01), ("f(x).round(3)", 0.001), ("f(x).round(decimals=1)", 0.1), ("np.around(f(x))", 1),
    ("f(x)", 0), ("f(round(x, 1))", 0), ("f(np.round(x, 1))", 0), ("f(x).round", 0), ("round(x, 1) + f(x)", 0), ("round(f(x), digits)", 0),
])
def test_unit_of_the_last_digit(line: str, unit: float) -> None:
    assert _block(f"x = floats(0, 1)\ndigits = 2\n{line}").unit == pytest.approx(unit, rel=0.01)


@pytest.mark.parametrize("word", [
    "lists(integers(0, 9), 0, 10_001)", "texts('ab', 10_001)", "lists(integers(0, 9), 10**12)", "dicts(integers(0, 10**9), 1, 0, 10_001)",
    "lists(lists(integers(0, 9), 10_000), 10_000)", "lists(texts('ab', 5_000), 5_000)",
])
def test_too_long(word: str) -> None:
    tracemalloc.start()
    try:
        with pytest.raises(LineError, match="10 000|завелик"):
            _made(_block(f"f({word})"))
        assert tracemalloc.get_traced_memory()[1] < 20_000_000
    finally:
        tracemalloc.stop()
