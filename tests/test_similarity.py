"""How alike two programs are: symbols, equal pieces, percentages and unusual pairs."""

from __future__ import annotations

import itertools
import random
import threading
import time
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
from similar_programs import PROGRAMS, disguised

from pygrader import similarity
from pygrader.similarity import (
    MAX_BYTES,
    MAX_SYMBOLS,
    MOST_PLACES,
    RUN,
    Board,
    Comparison,
    Entry,
    Group,
    PairView,
    Place,
    Symbol,
    Unreadable,
    Verdict,
    symbols,
)

REFERENCE = Path(__file__).resolve().parents[1] / "tasks/task_01_grade_stats/reference/solution.py"
TOTAL = "def total(items):\n    s = 0\n    for i in items:\n        s += i\n    return s\n"
TOTAL_RENAMED = "def suma(x):\n    r = 0\n    for q in x:\n        r += q\n    return r\n"


def _symbols(files: dict[str, str], *, names: bool = False) -> list[Symbol | None]:
    return symbols({name: text.encode() for name, text in files.items()}, names=names)


def _texts(code: str, *, names: bool = False) -> list[str]:
    return [symbol.text for symbol in _symbols({"main.py": code}, names=names) if symbol]


# --- a program as a chain of symbols ----------------------------------------------------------

SAME = {
    "names": (TOTAL, TOTAL_RENAMED),
    "names in a class": (
        "class A:\n    def __init__(self, n):\n        self.n = n\n",
        "class B:\n    def __init__(this, k):\n        this.k = k\n",
    ),
    "names of a data class": (
        "class A:\n    n: int\n    m: list = f()\nprint(a.n, a.m)",
        "class B:\n    k: int\n    j: list = f()\nprint(b.k, b.j)",
    ),
    "names in a part of a class": (
        "class A:\n    if x:\n        def n(self): f()\n        m = f()\nprint(a.n(), a.m)",
        "class B:\n    if y:\n        def k(this): f()\n        j = f()\nprint(b.k(), b.j)",
    ),
    "a variable called like a method": (
        "count = 0\nfor index in a:\n    count += a.count(index) + a.index(1)\nprint(count)",
        "n = 0\nfor i in a:\n    n += a.count(i) + a.index(1)\nprint(n)",
    ),
    "names that hide builtins": (
        "import n as min\nfrom m import f as max\nmatch a:\n case [sum, *set]: min(max, sum, set)\n case {1: 1, **id}: id()",
        "import n as b\nfrom m import f as c\nmatch a:\n case [d, *e]: b(c, d, e)\n case {1: 1, **g}: g()",
    ),
    "comments": ('def f(a):\n    """Опис."""\n    return a  # так\n', "def f(a):\n\n    return a\n"),
    "types": (
        "def f(a: int, b: str = '') -> list[int]:\n    c: int = 1\n    d: int\n    return [a, c]\n",
        "def f(a, b=''):\n    c = 1\n    return [a, c]\n",
    ),
    "names of types": ("type X = int\nprint(1)", "print(1)"),
    "numbers and texts": ("print(5, 'a')", "print(7.5, 'bcd')"),
    "a longer table": ("a = [1, 2]\nprint(a)", "a = [1, 2, 3, 4, 5]\nprint(a)"),
    "mirror": ("print(a > b, a >= b)", "print(b < a, b <= a)"),
    "equal": ("print(a == f(b))", "print(f(b) == a)"),
    "augmented": ("x += 1", "x = x + 1"),
    "sum": ("print(a + f(b))", "print(f(b) + a)"),
    "and": ("print(a and f(b))", "print(f(b) and a)"),
    "names in a sum": ("print(z.strip() + a.upper())", "print(c.strip() + d.upper())"),
    "names in and": ("print(z.strip() and a.upper())", "print(c.strip() and d.upper())"),
    "names in equal": ("print(z.strip() == a.upper())", "print(c.strip() == d.upper())"),
    "if not": ("if not a:\n    f(1)\nelse:\n    g()", "if a:\n    g()\nelse:\n    f(1)"),
    "return": ("def f(a):\n    r = g(a)\n    return r", "def f(a):\n    return g(a)"),
    "return with a type": ("def f(a):\n    r: int = g(a)\n    return r", "def f(a):\n    return g(a)"),
    "junk": (
        "def f(a):\n    pass\n    if False:\n        g()\n    unused = 5\n    typed: int = 6\n    return a",
        "def f(a):\n    return a",
    ),
    "names in junk of a class": (
        "class A:\n    if False:\n        append = 0\n    def n(self): f()\na.append(1)",
        "class B:\n    def k(this): f()\na.append(1)",
    ),
    "a class called like a built-in one": (
        "class filter:\n    def n(self): f()\nprint(filter().n())",
        "class Sieve:\n    def k(this): f()\nprint(Sieve().k())",
    ),
    "names in junk": (
        "if False:\n    len = a.append = 0\n    class A:\n        def split(self): f()\nprint(len(a.append(b.split())))",
        "print(len(a.append(b.split())))",
    ),
}
DIFFERENT = {
    "builtin": ("print(sorted(a))", "print(reversed(a))"),
    "own function called like a builtin": (
        "def sorted(a):\n    return a\nsorted(b)",
        "def other(a):\n    return a\nsorted(b)",
    ),
    "method": ("a.append(1)", "a.remove(1)"),
    "import": ("import math", "import random"),
    "minus": ("print(a - f(b))", "print(f(b) - a)"),
    "constant": ("print(True)", "print(None)"),
    "true and one": ("print(True)", "print(1)"),
    "condition that is always true": ("if True:\n    f()", "pass"),
    "condition with another branch": ("if 0:\n    f()\nelse:\n    g()", "pass"),
    "return of another value": ("def f(a):\n    r = g(a)\n    return a", "def f(a):\n    return g(a)"),
    "branch": ("if a:\n    f()\nelse:\n    f()", "if a:\n    f()\n    f()"),
    "relative import": ("from . import a", "from a import a"),
    "part of a text": ("print(f'{a}')", "print(f'a')"),
    "loop": ("for i in a:\n    f(i)", "while a:\n    f(a)"),
    "end of a block": ("for i in a:\n    f(i)\n    g(i)", "for i in a:\n    f(i)\ng(i)"),
    "used value": ("a = f()", "a = 5"),
}


@pytest.mark.parametrize("name", SAME)
def test_disguise_does_not_change_the_chain(name: str) -> None:
    one, other = SAME[name]
    assert _texts(one) == _texts(other) != []


@pytest.mark.parametrize("name", DIFFERENT)
def test_other_programs_have_other_chains(name: str) -> None:
    one, other = DIFFERENT[name]
    assert _texts(one) != _texts(other)


def test_names_kept() -> None:
    assert _texts(TOTAL, names=True) != _texts(TOTAL_RENAMED, names=True)
    assert _texts(TOTAL, names=True) == _texts(TOTAL.replace("    ", "  ") + "\n# кінець\n", names=True)
    for one, other in [
        ("print(5)", "print(6)"),
        ("print('a')", "print('b')"),
        ("print(f'a{x}')", "print(f'b{x}')"),
        ("x.n = f()", "x.m = f()"),
        ("def f(a): return 1", "def g(a): return 1"),
        ("def f(a): return 1", "def f(b): return 1"),
        ("class A: x = f()", "class B: x = f()"),
        ("f(key=1)", "f(other=1)"),
        ("import numpy as np", "import numpy as n"),
        ("def f():\n global a, b", "def f():\n global a, c"),
        ("match a:\n case A(x=b): f()", "match a:\n case A(y=b): f()"),
        ("try: f()\nexcept OSError as e: g()", "try: f()\nexcept OSError as x: g()"),
        ("match a:\n case [b, *c]: f()", "match a:\n case [b, *d]: f()"),
    ]:
        assert _texts(one) == _texts(other), one
        assert _texts(one, names=True) != _texts(other, names=True), one


def test_names_do_not_change_the_length() -> None:
    """Symbol number N is the same place of the program with names and without them."""
    codes = [*PROGRAMS.values(), *map(disguised, PROGRAMS.values()), NEW_SYNTAX, "a = [1, 2, x.b + 1, 3, 'a', 'b']"]
    codes += [f"print({side} + 1, {side} + min, [{side} + 1, 2, 3])" for side in ("b", "x.append", "str", "self.b")]
    for code in codes:
        plain, named = (_symbols({"main.py": code}, names=names) for names in (False, True))
        assert [(symbol.file, symbol.line) for symbol in plain] == [(symbol.file, symbol.line) for symbol in named]
        assert all(full.text.split(" ")[0] == short.text.split(" ")[0] for short, full in zip(plain, named, strict=True))
    assert _texts("a = [1, 2]\nprint(a)", names=True) != _texts("a = [1, 3]\nprint(a)", names=True)


def test_lines() -> None:
    chain = _symbols({"main.py": "def f(a):\n    r = a + 1\n\n    return r * 2"})
    assert [symbol.line for symbol in chain] == [1, 1, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4]
    assert {symbol.file for symbol in chain} == {"main.py"}
    several = _symbols({"main.py": "print(\n    a,\n    f(\n        b))"})
    assert [symbol.line for symbol in several] == [1, 1, 2, 3, 3, 4]
    chain = _symbols({"main.py": "(a\n    .strip()\n    .split())"})
    assert [(symbol.text, symbol.line) for symbol in chain] == [
        ("Call", 1),
        ("Call", 1),
        ("name", 1),
        (".strip", 2),
        (".split", 3),
    ]
    cases = _symbols({"main.py": "match a:\n    case 1:\n        f()\n    case 2:\n        g()"})
    assert [symbol.line for symbol in cases if symbol.text == "match_case"] == [2, 4]
    parts = _symbols({"main.py": "with (\n    a,\n    b,\n): f()\n[\n    c\n    for c in d\n]"})
    assert [symbol.line for symbol in parts if symbol.text == "withitem"] == [2, 3]
    assert [symbol.line for symbol in parts if symbol.text == "comprehension"] == [7]


def test_own_names_of_all_files() -> None:
    helpers = "def sorted(a):\n    return a\nclass Journal:\n    def marks(self):\n        self.kept = f()\n"
    main = "print(sorted(b), b.marks(), b.kept, b.other)"
    chain = _symbols({"main.py": main, "utils.py": helpers, "data.csv": "a;b", "notes.txt": "def f("})
    border = chain.index(None)
    assert chain.count(None) == 1
    assert [(s.file, s.text) for s in chain[:border]] == [
        ("main.py", text)
        for text in ["Call", "print", "Call", "name", "name", "Call", "name", ".name", "name", ".name", "name", ".other"]
    ]
    assert {symbol.file for symbol in chain[border + 1 :]} == {"utils.py"}
    assert "sorted" in [symbol.text for symbol in _symbols({"main.py": main}) if symbol]


def test_names_of_a_file_belong_to_the_other_files() -> None:
    tools = "LIMIT = f()\ndef load(a):\n    count = g()\n    return a, count\n"
    main = "import tools\nprint(tools.load(a), tools.LIMIT, a.count(1))"
    chain = [symbol.text for symbol in _symbols({"main.py": main, "tools.py": tools}) if symbol]
    assert chain.count(".name") == 2 and ".count" in chain
    alone = _texts(f"{tools}\n{main}")  # here tools is a library
    assert {".load", ".LIMIT", ".count"} <= set(alone) and ".name" not in alone


def test_value_read_in_another_file_is_not_junk() -> None:
    files = {"a.py": "LIMIT = 5", "b.py": "from a import LIMIT\nprint(LIMIT)"}
    assert _symbols(files)[0].file == "a.py"


def test_size_of_the_reference() -> None:
    assert len(_symbols({"solution.py": REFERENCE.read_text("utf-8")})) == 59


def test_nothing_to_compare() -> None:
    assert _symbols({}) == _symbols({"main.py": "# лише коментар\n"}) == []


@pytest.mark.parametrize(
    "code, reason",
    [
        ("def f(:", "синтаксична помилка"),
        ("x = 1\0", "синтаксична помилка"),
        ("print(" + "(" * 5000 + ")" * 5000 + ")", "синтаксична помилка"),
        ("print(" + "+".join(["1"] * 20000) + ")", "надто глибоко вкладений код"),
        ("print(a" + ".b" * 5000 + ")", "надто глибоко вкладений код"),
        ("if x:\n    f()\n" + "elif x:\n    f()\n" * 900, "надто глибоко вкладений код"),
        ("f(1)\n" * 5000, "завеликий код"),
        ("f(1)\n" * 5000 + "print(a" + ".b" * 5000 + ")", "завеликий код"),  # what follows is not read
        (("print(" + "+".join(["a"] * 850) + ")\n") * 150, "завеликий код"),
        ("#" * (MAX_BYTES + 1), "завеликий код"),
    ],
)
def test_unreadable(code: str, reason: str) -> None:
    started = time.monotonic()
    with pytest.raises(Unreadable) as caught:
        _symbols({"main.py": code})
    assert str(caught.value) == reason
    assert caught.value.__context__ is None or caught.value.__suppress_context__  # no student code in a log
    assert time.monotonic() - started < 10  # about one second here


def test_limits_are_for_the_whole_work() -> None:
    half = "#" * (MAX_BYTES // 2)
    assert _symbols({"a.py": half, "b.py": half}) == []
    lines = MAX_SYMBOLS // 3
    assert len(_symbols({"a.py": "f(1)\n" * lines})) == lines * 3
    for files in (
        {"a.py": half, "b.py": half + "#"},
        {"a.py": "f(1)\n" * lines, "b.py": "f(1)"},
    ):
        with pytest.raises(Unreadable, match="завеликий код"):
            _symbols(files)


NEW_SYNTAX = """
type Pair[T] = tuple[T, T]

async def load[T](items: list[T], /, *rest, key=None, **others):
    async with open_it() as source, other:
        async for line in source:
            yield await line
    try:
        return [x async for x in items if x]
    except* (OSError, ValueError) as error:
        raise RuntimeError(t"{error!r:>{width}} text") from error
    finally:
        del items

match point:
    case {"id": 5, "name": str() as name, **rest} if name:
        print(name, rest)
    case [1, 2.5, *others] | Point(x=0, y=None):
        print(others)
    case _:
        global_name = lambda a, *b, c=1: (yield)
print(global_name, *others, **rest, sep=f"{a:{b}}")
if (n := len(a)) > 10 <= n: print(a[1:2, ::3], -n, not n, a if b else c, {**a}, {1: 2}, {x: y for x, y in z})
"""


def test_new_syntax() -> None:
    code = NEW_SYNTAX
    assert {
        *("AsyncFunctionDef", "AsyncWith", "withitem", "AsyncFor", "Await", "comprehension", "Yield"),
        *("TryStar", "ExceptHandler", "finalbody", "Raise", "Delete", "end", "Lambda", "arg", "keyword"),
        *("Match", "match_case", "MatchMapping", "MatchClass", "MatchSequence", "MatchStar", "MatchOr"),
        *("NamedExpr", "Gt", "LtE", "Slice", "USub", "Not", "IfExp", "DictComp", "Starred", "text", "number"),
        *("print", "name", "str", "RuntimeError", "None"),
    } <= set(_texts(code))
    assert not {"TypeAlias", "TypeVar", "Global", "Pair", "tuple", "error", "width"} & set(_texts(code))
    assert {"AsyncFunctionDef load", "MatchStar others", "MatchMapping rest", "arg c"} <= set(_texts(code, names=True))


def test_program_is_read_as_python_reads_it() -> None:
    plain = symbols({"main.py": b"print(sorted(a))"})
    for code in (
        b"\xef\xbb\xbfprint(sorted(a))",
        b"# coding: utf-7\r\n+AHA-rint(+AHM-orted(a))\r\n",
        "# coding: cp1251\nprint(sorted(a))  # «так»".encode(),
    ):
        assert [symbol.text for symbol in symbols({"main.py": code})] == [symbol.text for symbol in plain], code
    for codec in ("rot13", "hex", "nothing"):
        with pytest.raises(Unreadable, match="синтаксична помилка"):
            symbols({"main.py": f"# coding: {codec}\nprint(1)".encode()})


def test_long_but_honest_programs() -> None:
    branches = "if x == 0:\n    f()\n" + "".join(f"elif x == {n}:\n    f({n})\n" for n in range(200))
    assert len(_texts(branches)) > 1500
    assert len(_texts("print(" + " + ".join(["'a'"] * 300) + ")")) == 601
    assert _texts("a = [" + "1.5, " * 50_000 + "]\nprint(a)") == _texts("a = [1]\nprint(a)")
    assert len(_texts("print(0x" + "f" * 9000 + ")", names=True)) == 3  # str() of such a number is an error


def test_warnings_stay_out_of_the_log(capfd: pytest.CaptureFixture[str]) -> None:
    code = "print('\\d', 1 is 1)\nassert (1, 'text')\n"
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _symbols({"main.py": code})
        assert seen == []
        compile(code, "main.py", "exec")
        assert seen  # others still get theirs
    assert capfd.readouterr().err == ""


# --- the works of a class ----------------------------------------------------------------------


def _row(*numbers: Iterable[int]) -> str:
    """A program where every number is a symbol of its own; every argument is a line."""
    return "\n".join("import " + ", ".join(f"m{number}" for number in line) for line in numbers)


class Shelf:
    """The works of one task: who wrote them, their files and which of them have been read."""

    def __init__(self, shared: Mapping[str, str] | None = None) -> None:
        self.entries: list[Entry] = []
        self.files: dict[str, dict[str, bytes]] = {}
        self.seen: list[str] = []
        self.comparison = Comparison({name: text.encode() for name, text in (shared or {}).items()})

    def add(self, person: str, code: str | Mapping[str, str]) -> str:
        entry = Entry(id=f"{person} {len(self.entries) + 1}", person=person)
        files = {"solution.py": code} if isinstance(code, str) else code
        self.entries.append(entry)
        self.files[entry.id] = {name: text.encode() for name, text in files.items()}
        return entry.id

    def read(self, work: str) -> dict[str, bytes]:
        self.seen.append(work)
        return self.files[work]

    def board(self, **options: object) -> Board:
        return self.comparison.board(self.entries, self.read, **options)

    def pair(self, one: str, other: str) -> PairView:
        return self.comparison.pair(one, other, self.entries, self.read)


def _percent(one: str, other: str) -> int:
    shelf = Shelf()
    shelf.add("А", one)
    shelf.add("Б", other)
    return shelf.board().pairs[0].percent


def test_percent() -> None:
    original = PROGRAMS["Олена Коваль"]
    assert _percent(original, original) == 100
    assert _percent(_row(range(20), range(20, 40)), _row(range(20, 40), range(20))) == 100
    for code in PROGRAMS.values():
        assert _percent(code, disguised(code)) >= 95  # where functions change places some symbols are lost
    with_own_code = disguised(original) + "\n" + PROGRAMS["Ірина Бойко"]
    assert _percent(original, with_own_code) == _percent(with_own_code, original) >= 95
    assert _percent(original, PROGRAMS["Ірина Бойко"]) < 40
    two_thirds = _percent(_row(range(20), range(100, 110)), _row(range(20), range(200, 210)))
    assert two_thirds == 66  # 20 of 30, rounded down
    assert _percent(_row(range(RUN)), _row(range(RUN))) == 100
    assert _percent(_row(range(RUN - 1)), _row(range(RUN - 1))) == 0  # too short for a piece
    assert _percent("", original) == _percent("", "") == 0


def test_every_symbol_is_taken_once() -> None:
    twice = _row(range(10), range(10))
    assert _percent(_row(range(10), range(100, 110)), twice) == 50
    assert _percent(twice, _row(range(10))) == 100


@pytest.mark.parametrize("most", [MOST_PLACES, 3, 1])
def test_pieces(monkeypatch: pytest.MonkeyPatch, most: int) -> None:
    """On random texts: pieces are equal, do not overlap, and nothing is left but what is repeated too often."""
    monkeypatch.setattr(similarity, "MOST_PLACES", most)
    rnd = random.Random(7)
    for _ in range(300):
        letters = "abcdef"[: rnd.randint(2, 6)] + similarity.WALL
        block = ["".join(rnd.choices(letters, k=rnd.randint(4, 14))) for _ in range(5)]
        one, other = ("".join(rnd.choices(block, k=rnd.randint(1, 7))) for _ in range(2))
        turned = [(start, place, length) for place, start, length in similarity._match(other, one)]
        assert similarity._match(one, other) == turned
        places = similarity._places(other)
        found = similarity._pieces(one, other, similarity._places(one), places)
        free = [list(one), list(other)]
        assert [length for *_, length in found] == sorted((length for *_, length in found), reverse=True)
        for start, place, length in found:
            assert length >= RUN
            assert one[start : start + length] == other[place : place + length]
            for text, begin in zip(free, (start, place), strict=True):
                assert not {" ", similarity.WALL} & set(text[begin : begin + length])
                text[begin : begin + length] = " " * length
        for start, place, length in found:  # none could be longer when it was taken
            end, end_of_other = start + length, place + length
            if end < len(one) and end_of_other < len(other) and one[end] == other[end_of_other]:
                assert one[end] == similarity.WALL or " " in (free[0][end], free[1][end_of_other])
            if start and place and one[start - 1] == other[place - 1]:
                assert one[start - 1] == similarity.WALL or " " in (free[0][start - 1], free[1][place - 1])
        left, right = map("".join, free)
        for at in range(len(left) - RUN + 1):
            run = left[at : at + RUN]
            assert " " in run or similarity.WALL in run or run not in right or len(places[run]) > most


@pytest.mark.parametrize("lines", [5, 45, 200])
def test_same_code_after_many_alike_lines(lines: int) -> None:
    """A menu or a picture that is printed line by line does not hide the code that follows it."""
    code = PROGRAMS["Олена Коваль"]
    menu = [f"print('рядок {number}')\n" for number in range(lines)]
    shelf = Shelf()
    shelf.add("А", "".join(menu[:5]) + code)
    shelf.add("Б", "".join(menu) + code)
    (pair,) = shelf.board().pairs
    assert (pair.percent, pair.longest) == (100, len(_texts("".join(menu[:5]) + code)))


def test_repeated_code_is_not_tried_without_end(monkeypatch: pytest.MonkeyPatch) -> None:
    tried = []
    equal = similarity._equal
    monkeypatch.setattr(similarity, "_equal", lambda *place: tried.append(place) or equal(*place))
    rnd = random.Random(5)
    one, other = ("".join(rnd.choices("ab", k=MAX_SYMBOLS)) for _ in range(2))
    assert similarity._match(one, other) != []
    assert 0 < len(tried) <= 100_000


def test_shared_code_is_not_counted() -> None:
    template = PROGRAMS["Юлія Кос"]
    one, other = PROGRAMS["Іван Гай"], PROGRAMS["Тарас Швець"]
    plain, given, helped = Shelf(), Shelf(), Shelf({"zagotovka.py": template})
    for shelf, start in ((plain, ""), (given, template), (helped, template)):
        shelf.add("А", start + one)
        shelf.add("Б", {"main.py": other, "template.py": start} if start else other)
    views = [shelf.pair("А 1", "Б 2") for shelf in (plain, given, helped)]
    assert views[0].percents == views[2].percents and views[0].with_names == views[2].with_names
    assert min(views[1].percents) > max(views[2].percents)
    assert helped.board().pairs[0].percent == plain.board().pairs[0].percent
    marks = views[2].marks
    first_lines = {line: number for (_, line), number in marks[0].items() if line <= template.count("\n")}
    assert set(first_lines) == set(range(1, len(first_lines) + 1)) and set(first_lines.values()) == {0}
    assert {number for (file, _), number in marks[1].items() if file == "template.py"} == {0}
    assert not any(marks[1].get(("main.py", line)) == 0 for line in range(1, 50))


def test_shared_files_know_each_other() -> None:
    """Methods of a class from one file of the teacher are own names in the other files of a work."""
    shared = {
        "journal.py": "class Journal:\n def best(self): f()\n def marks(self): f()\n def worst(self): f()\n",
        "main.py": "print(j.best(j.marks(j.worst(j.marks(j.best(j.worst(1)))))))",
    }
    for files, percent in (({}, 100), (shared, 0), ({**shared, "broken.py": "def f(:"}, 0)):
        shelf = Shelf(files)
        shelf.add("А", shared)
        shelf.add("Б", {**shared, "own.py": "print(1)"})
        assert shelf.board().pairs[0].percent == percent
    shelf.add("В", shared["main.py"])  # and a student may take only one of the files
    shelf.add("Г", shared["main.py"])
    assert {pair.percent for pair in shelf.board().pairs} == {0}


def test_shared_code_with_other_names() -> None:
    """New names in the code of the teacher do not make it one's own code."""
    template = PROGRAMS["Юлія Кос"]
    shelf = Shelf({"zagotovka.py": template})
    one = shelf.add("А", template + PROGRAMS["Іван Гай"])
    other = shelf.add("Б", disguised(template) + "\n" + PROGRAMS["Іван Гай"])
    view = shelf.pair(one, other)
    assert view.with_names == 100 and min(view.percents) == 100


def test_piece_stays_in_one_file() -> None:
    shelf = Shelf()
    one = shelf.add("А", {"a.py": _row(range(20)), "b.py": _row(range(20, 32))})
    other = shelf.add("Б", {"main.py": _row(range(32))})
    view = shelf.pair(one, other)
    assert view.percents == (100, 100)
    assert [fragment.symbols for fragment in view.fragments] == [20, 12]
    assert [fragment.places[0].file for fragment in view.fragments] == ["a.py", "b.py"]
    assert {fragment.places[1].file for fragment in view.fragments} == {"main.py"}
    assert shelf.board().pairs[0].longest == 20


# --- which pairs are unusual -------------------------------------------------------------------


def _group(people: int, percents: Mapping[tuple[int, int], int], *, size: int = 100, usual: int = 0) -> Group:
    """Everyone has one work; a pair that is not named is similar by ``usual``."""
    entries = [Entry(id=str(n), person=f"person {n}") for n in range(people)]
    pairs = {(str(a), str(b)): percents.get((a, b), usual) for a, b in itertools.combinations(range(people), 2)}
    return Group(entries, {entry.id: size if entry.id == "0" else 100 for entry in entries}, pairs)


@pytest.mark.parametrize(
    "percent, usual, size, people, marked",
    [
        (70, 40, 100, 5, True),
        (69, 0, 100, 5, False),
        (70, 41, 100, 5, False),
        (100, 0, 99, 5, False),
        (100, 0, 100, 4, False),
    ],
)
def test_mark_rule(percent: int, usual: int, size: int, people: int, marked: bool) -> None:
    group = _group(people, {(0, 1): percent}, size=size, usual=usual)
    expected = Verdict(usual=usual if size == 100 else None, marked=marked, crowd=False)
    assert group.verdict("0", "1") == group.verdict("1", "0") == expected


@pytest.mark.parametrize("common", [0, 1])
def test_one_of_the_two_may_be_like_many(common: int) -> None:
    """A common solution next to an unusual one: who is less like the others decides."""
    group = _group(12, {(0, 1): 90, **{(common, n): 65 for n in range(2, 12)}}, usual=10)
    assert group.verdict("0", "1") == group.verdict("1", "0") == Verdict(usual=10, marked=True, crowd=False)


def test_nine_of_ten_do_not_pass_the_usual() -> None:
    """Of eleven others one may be more alike than the line says, of twenty one two."""
    for others, more_alike in ((10, 0), (11, 1), (20, 1), (21, 2)):
        near = {(side, n): 60 for side in (0, 1) for n in range(2, 2 + more_alike)}
        assert _group(others + 2, {(0, 1): 90, **near}, usual=20).verdict("0", "1").usual == 20
        near = {(side, n): 60 for side in (0, 1) for n in range(2, 3 + more_alike)}
        assert _group(others + 2, {(0, 1): 90, **near}, usual=20).verdict("0", "1").usual == 60


def test_two_students_have_nobody_to_be_compared_with() -> None:
    assert _group(2, {(0, 1): 100}).verdict("0", "1") == Verdict(usual=None, marked=False, crowd=False)


@pytest.mark.parametrize("same, marks, crowd", [(5, 10, False), (16, 120, False), (17, 0, True)])
def test_group_with_the_same_code(same: int, marks: int, crowd: bool) -> None:
    group = _group(30, dict.fromkeys(itertools.combinations(range(same), 2), 100), usual=20)
    verdicts = [group.verdict(str(a), str(b)) for a, b in itertools.combinations(range(same), 2)]
    assert sum(verdict.marked for verdict in verdicts) == marks
    assert {verdict.crowd for verdict in verdicts} == {crowd}


def test_crowd_has_no_marks() -> None:
    """Even when the others are alike just enough and the two are the same."""
    group = _group(10, {(0, 1): 100}, usual=70)
    assert group.verdict("0", "1") == Verdict(usual=70, marked=False, crowd=True)


def test_usual_takes_one_work_of_each_student() -> None:
    people = ["А", "Б", *(f"person {n}" for n in range(10)), *["В"] * 10]
    entries = [Entry(id=str(n), person=person) for n, person in enumerate(people)]
    percents = {
        (a.id, b.id): 90 if {a.person, b.person} == {"А", "Б"} else 65 if "В" in (a.person, b.person) else 20
        for a, b in itertools.combinations(entries, 2)
    }
    group = Group(entries, dict.fromkeys((entry.id for entry in entries), 100), percents)
    assert group.verdict("0", "1").usual == 20


def _plain_verdict(entries: list[Entry], sizes: dict, percents: dict, one: Entry, other: Entry) -> Verdict:
    """The rule as the specification tells it, slowly."""
    big = [entry for entry in entries if sizes[entry.id] >= 100]
    if one not in big or other not in big:
        return Verdict(None, False, False)
    percents = {**percents, **{(b, a): percent for (a, b), percent in percents.items()}}
    others = {entry.person for entry in big} - {one.person, other.person}
    if not others:
        return Verdict(None, False, False)
    likeness = [
        {q: max(percents[side.id, entry.id] for entry in big if entry.person == q) for q in others}
        for side in (one, other)
    ]
    companions = {q for q in others if likeness[0][q] >= 70 and likeness[1][q] >= 70}
    crowd = 2 * len(companions) > len(others)
    rest = others if crowd else others - companions
    usual = min(sorted(side[q] for q in rest)[min(len(rest) - 1, int(0.9 * len(rest)))] for side in likeness)
    percent = percents[one.id, other.id]
    marked = not crowd and len(others) >= 3 and percent >= 70 and percent - usual >= 30
    return Verdict(usual, marked, crowd)


def test_rule_on_random_groups() -> None:
    rnd = random.Random(3)
    marked = crowds = 0
    for _ in range(150):
        entries = [Entry(id=f"w{n}", person=f"p{rnd.randrange(14)}") for n in range(rnd.randint(2, 24))]
        sizes = {entry.id: rnd.choice((99, 100, 100, 100, 250)) for entry in entries}
        levels = rnd.choice(((0, 20, 40, 41, 69, 70, 71, 85, 100), (10, 20, 30, 100), (65, 70, 100)))
        pairs = [(a, b) for a, b in itertools.combinations(entries, 2) if a.person != b.person]
        percents = {(a.id, b.id): rnd.choice(levels) for a, b in pairs}
        group = Group(entries, sizes, percents)
        for a, b in pairs:
            expected = _plain_verdict(entries, sizes, percents, a, b)
            assert group.verdict(a.id, b.id) == group.verdict(b.id, a.id) == expected
            marked += expected.marked
            crowds += expected.crowd
    assert marked > 50 and crowds > 50


# --- the list of pairs -------------------------------------------------------------------------


def _class(shelf: Shelf, people: int = 4) -> None:
    """Students who have nothing in common with anybody."""
    for number in range(1, people + 1):
        shelf.add(f"person {number}", _row(range(1000 * number, 1000 * number + 120)))


def test_disguised_copy_in_a_class() -> None:
    shelf = Shelf()
    for person, code in PROGRAMS.items():
        shelf.add(person, code)
    shelf.add("Петро Мельник", disguised(PROGRAMS["Ірина Бойко"]))
    board = shelf.board()
    assert len(board.pairs) == 21 and board.more == 0
    first = board.pairs[0]
    assert (first.a, first.b, first.percent, first.marked) == ("Ірина Бойко 2", "Петро Мельник 7", 100, True)
    assert first.usual is not None and first.usual < 50
    assert not any(pair.marked for pair in board.pairs[1:]) and board.pairs[1].percent < 60
    assert [pair.percent for pair in board.pairs] == sorted((p.percent for p in board.pairs), reverse=True)
    assert (board.groups, board.crowd, board.small, board.unread, board.own) == ([], False, [], {}, 0)
    assert board.done == board.total == 21

    third = shelf.add("Марко Лис", disguised(PROGRAMS["Ірина Бойко"]) + "\nprint(Journal)\n")
    board = shelf.board()
    assert [pair.marked for pair in board.pairs[:4]] == [True, True, True, False]
    assert [sorted(group) for group in board.groups] == [sorted(["Ірина Бойко 2", "Петро Мельник 7", third])]


def test_groups_do_not_mix() -> None:
    shelf = Shelf()
    _class(shelf, 8)
    for people, start in ((3, 50), (2, 60), (4, 70)):
        for number in range(people):
            shelf.add(f"group {start} {number}", _row(range(1000 * start, 1000 * start + 110)))
    groups = shelf.board().groups
    assert [len(group) for group in groups] == [4, 3]
    assert all(len({name.rsplit(" ", 2)[0] for name in group}) == 1 for group in groups)


def test_group_is_linked_step_by_step() -> None:
    """А is like Б, Б is like В, В is like Г, and nobody else."""
    shelf = Shelf()
    _class(shelf, 20)
    works = [
        shelf.add("А", _row(range(100))),
        shelf.add("Б", _row(range(200))),
        shelf.add("В", _row(range(120, 200), range(300, 330))),
        shelf.add("Г", _row(range(150, 200), range(300, 330), range(400, 420))),
    ]
    board = shelf.board()
    assert [(p.a[0] + p.b[0], p.percent) for p in board.pairs if p.marked] == [("АБ", 100), ("ВГ", 80), ("БВ", 72)]
    assert board.groups == [works]


def test_crowd() -> None:
    shelf = Shelf()
    for number in range(5):
        shelf.add(f"person {number}", PROGRAMS["Юлія Кос"])
    shelf.add("А", PROGRAMS["Іван Гай"])
    board = shelf.board()
    assert board.crowd and board.groups == [] and not any(pair.marked for pair in board.pairs)
    assert [pair.percent for pair in board.pairs[:11]][9:] == [100, 5]


def test_longest_piece() -> None:
    """Many short pieces against a long one: every order puts its own first; lines are of the first work."""
    shelf = Shelf()
    many = [range(n, n + 10) for n in range(0, 100, 10)]
    long = [range(300, 315), range(315, 330), range(330, 340)]
    shelf.add("А", _row(*many, range(500, 520)))
    shelf.add("Б", _row(*many[::-1], range(600, 620)))
    shelf.add("В", _row(*long, range(700, 780)))
    shelf.add("Г", _row(range(800, 880), itertools.chain(*long)))
    assert [(p.a[0] + p.b[0], p.percent, p.longest, p.lines) for p in shelf.board().pairs[:2]] == [
        ("АБ", 83, 10, 1),
        ("ВГ", 33, 40, 3),
    ]
    by_longest = shelf.board(longest_first=True).pairs
    assert [pair.a[0] + pair.b[0] for pair in by_longest[:2]] == ["ВГ", "АБ"]
    shelf.entries.reverse()
    assert [(pair.a[0], pair.lines) for pair in shelf.board(longest_first=True).pairs[:1]] == [("Г", 1)]


def test_small_draft_does_not_hide_the_mark() -> None:
    shelf = Shelf()
    _class(shelf)
    for person in ("А", "Б"):
        shelf.add(person, _row(range(50)))
    full = [shelf.add("А", _row(range(120))), shelf.add("Б", _row(range(102), range(200, 218)))]
    row = shelf.board().pairs[0]
    assert ([row.a, row.b], row.percent, row.usual, row.marked) == (full, 85, 0, True)
    assert shelf.board(longest_first=True).pairs[0] == row
    assert shelf.board().small == ["А 5", "Б 6"]


def test_full_works_go_before_drafts_without_a_mark() -> None:
    shelf = Shelf()
    shelf.add("А", _row(range(50)))
    shelf.add("Б", _row(range(50)))
    full = [shelf.add("А", _row(range(120))), shelf.add("Б", _row(range(60), range(200, 260)))]
    assert [(p.a, p.b, p.percent, p.usual, p.marked) for p in shelf.board().pairs] == [(*full, 50, None, False)]


def test_own_works_are_not_a_pair() -> None:
    shelf = Shelf()
    first = shelf.add("А", PROGRAMS["Іван Гай"])
    second = shelf.add("А", PROGRAMS["Іван Гай"] + "\nprint(1)")
    other = shelf.add("Б", PROGRAMS["Тарас Швець"])
    board = shelf.board()
    assert (board.own, len(board.pairs), board.done, board.total) == (1, 1, 2, 2)
    assert board.pairs[0].a in (first, second) and board.pairs[0].b == other


def test_fresh() -> None:
    shelf = Shelf()
    _class(shelf)
    old = [shelf.add(person, _row(range(110))) for person in ("А", "Б")]
    new = shelf.add("Б", _row(range(90), range(200, 220)))
    others = [shelf.add(person, _row(range(300, 420))) for person in ("В", "Г")]
    assert {(p.a, p.b, p.percent) for p in shelf.board().pairs[:2]} == {(*old, 100), (*others, 100)}
    board = shelf.board(fresh=frozenset({new}))
    assert (board.pairs[0].a, board.pairs[0].b, board.pairs[0].percent) == (old[0], new, 81)
    assert all(new in (pair.a, pair.b) for pair in board.pairs) and len(board.pairs) == 7
    assert board.pairs[0].marked and board.done == board.total  # the rule still knows everyone
    assert shelf.board(fresh=frozenset()).pairs == []


def test_at_most_100_rows() -> None:
    shelf = Shelf()
    _class(shelf, 14)
    shelf.add("А", _row(range(120)))
    shelf.add("Б", _row(range(90), range(200, 230)))
    shelf.add("В", _row(range(90, 100), range(300, 320)))  # small, but more alike than the marked pair
    shelf.add("Г", _row(range(300, 320)))
    board = shelf.board()
    assert len(board.pairs) == 100 and board.more == 18 * 17 // 2 - 100
    assert (board.pairs[0].percent, board.pairs[0].marked) == (75, True)
    assert (board.pairs[1].percent, board.pairs[1].marked, board.pairs[1].usual) == (100, False, None)


def test_works_that_cannot_be_compared() -> None:
    shelf = Shelf()
    _class(shelf, 2)
    broken = shelf.add("А", "def f(:")
    huge = shelf.add("Б", "f(1)\n" * 5000)
    board = shelf.board()
    assert board.unread == {broken: "синтаксична помилка", huge: "завеликий код"}
    assert (len(board.pairs), board.done, board.total, board.own) == (1, 1, 1, 0)
    with pytest.raises(Unreadable, match="синтаксична помилка"):
        shelf.pair("person 1 1", broken)
    assert Shelf().board() == Board([], 0, [], False, [], {}, 0, 0, 0)


# --- what stays in memory ----------------------------------------------------------------------


class Clock:
    """Every look at it takes a second."""

    now = 0.0

    def __call__(self) -> float:
        self.now += 1
        return self.now


def test_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    shelf = Shelf()
    _class(shelf, 5)
    shelf.add("А", _row(range(5000, 5120)))
    monkeypatch.setattr(similarity, "monotonic", Clock())
    seen = [shelf.board(budget_s=4) for _ in range(12)]
    assert seen[0].done == 0 and seen[0].total == 15 and 0 < len(shelf.seen)  # some works are read, no pairs yet
    assert [board.done for board in seen] == sorted(board.done for board in seen)
    unfinished = [board for board in seen if board.done < 15]
    assert any(board.pairs for board in unfinished) and seen[-1].done == 15
    for board in unfinished:
        assert len(board.pairs) == board.done and board.groups == [] and not board.crowd
        assert not any(pair.marked or pair.usual is not None for pair in board.pairs)
    assert seen[-1].pairs[0].marked and seen[-1].pairs[0].usual == 0
    assert sorted(shelf.seen) == sorted(shelf.files)  # everything is read once


def test_small_works_go_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """One huge work must not hold up the others."""
    shelf = Shelf()
    huge = shelf.add("А", _row(range(9000)))
    _class(shelf, 4)
    monkeypatch.setattr(similarity, "monotonic", Clock())
    board = shelf.board(budget_s=10)
    assert 0 < board.done < 6 and len(shelf.seen) == 5
    assert not any(huge in (pair.a, pair.b) for pair in board.pairs)


def test_same_board_is_not_counted_again(monkeypatch: pytest.MonkeyPatch) -> None:
    shelf = Shelf()
    _class(shelf, 5)
    board = shelf.board()
    shelf.seen.clear()
    with monkeypatch.context() as patch:
        patch.setattr(similarity, "Group", None)
        assert shelf.board() is board
    assert shelf.board(longest_first=True).total == 10 and shelf.seen == []
    new = shelf.add("А", _row(range(120)))
    assert shelf.board().total == 15 and shelf.seen == [new]


def test_deleted_work_is_forgotten() -> None:
    shelf = Shelf()
    _class(shelf, 3)
    gone = shelf.add("А", "import a_name_from_a_deleted_work\n" + PROGRAMS["Іван Гай"])
    shelf.board()
    assert gone in repr(vars(shelf.comparison))
    entry = shelf.entries.pop()
    board = shelf.board()
    assert (board.total, len(board.pairs)) == (3, 3)
    assert gone not in repr(vars(shelf.comparison)) and len(shelf.comparison._likeness) == 3
    shelf.entries.append(entry)
    shelf.seen.clear()
    assert shelf.board().total == 6 and shelf.seen == [gone]


def test_same_code_is_compared_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Works that differ in names and numbers only are one program for the comparison."""
    counted: list[int] = []
    pieces = similarity._pieces
    monkeypatch.setattr(similarity, "_pieces", lambda *args: counted.append(1) or pieces(*args))
    shelf = Shelf()
    for person in range(8):
        for attempt in range(3):
            shelf.add(f"person {person}", f"\n\nmark_{attempt} = {person}\n" * attempt + PROGRAMS["Іван Гай"])
        shelf.add(f"person {person}", PROGRAMS["Тарас Швець"])
    board = shelf.board()
    assert (board.done, board.total, board.own, len(counted)) == (448, 448, 48, 3)
    lines = PROGRAMS["Тарас Швець"].count("\n")
    assert {(pair.percent, pair.longest, pair.lines) for pair in board.pairs} == {(100, 229, lines)}
    one, other = (shelf.pair(work, "person 7 30").fragments[0].places[0] for work in ("person 0 1", "person 0 3"))
    assert (other.first, other.last) == (one.first + 6, one.last + 6)  # but every work has its own lines
    # A student who sends the same program again and again is not compared with themselves.
    shelf, shelf.files = Shelf(), shelf.files
    counted.clear()
    shelf.entries = [Entry(work, "one") for work in list(shelf.files)[:4]]
    assert shelf.board().own == 6 and counted == []


def test_two_pages_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    shelf = Shelf()
    _class(shelf, 12)
    counted: list[int] = []
    pieces = similarity._pieces

    def slow(*args: object) -> object:
        counted.append(1)
        time.sleep(0.002)
        return pieces(*args)

    monkeypatch.setattr(similarity, "_pieces", slow)
    boards: list[Board] = []
    threads = [threading.Thread(target=lambda: boards.append(shelf.board())) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(boards) == 4 and all(board == boards[0] and board.done == 66 for board in boards)
    assert len(counted) == 66
    # While one page counts, another does not wait longer than its own time.
    shelf.add("А", _row(range(120)))
    started = time.monotonic()
    with shelf.comparison._counting:
        assert shelf.board(budget_s=0.01).done == 66
    assert time.monotonic() - started < 5


# --- two works side by side --------------------------------------------------------------------

ONE = """import a, b, c, d, e, f, g, h, i

# пояснення

import j, k, l
print(1)
import p, q, r, s, t, u, v, w
"""
OTHER = """import p, q, r, s, t, u, v, w
x = 5
import a, b, c, d, e, f, g, h, i
import j, k, l
"""


def test_pair() -> None:
    shelf = Shelf()
    one, other = shelf.add("А", ONE), shelf.add("Б", OTHER)
    shelf.add("А", ONE)  # another work of the same student does not count
    shelf.add("В", "import p, q, r, s, t, u, v, w, x")
    shelf.add("Г", {"a.py": "print(5)", "b.py": "import p, q, r, s, t, u, v, w"})
    shelf.add("Д", "import p, q, r, s, t, u, v")
    shelf.add("Е", "def f(:")
    view = shelf.pair(one, other)
    assert view.percents == (100 * 20 // 23, 100 * 20 // 20)
    assert [fragment.number for fragment in view.fragments] == [1, 2]
    first, second = view.fragments
    assert first.places == (Place("solution.py", 1, 5), Place("solution.py", 3, 4))
    assert (first.symbols, first.others) == (12, 0)
    assert second.places == (Place("solution.py", 7, 7), Place("solution.py", 1, 1))
    assert (second.symbols, second.others) == (8, 2)
    file = "solution.py"
    assert view.marks[0] == {(file, n): 1 for n in range(1, 6)} | {(file, 7): 2}
    assert view.marks[1] == {(file, 1): 2, (file, 3): 1, (file, 4): 1}
    turned = shelf.pair(other, one)
    assert (turned.percents, turned.marks) == (view.percents[::-1], view.marks[::-1])
    assert [f.places for f in turned.fragments] == [f.places[::-1] for f in view.fragments]


def test_others_who_have_most_of_a_piece() -> None:
    shelf = Shelf()
    one, other = shelf.add("А", _row(range(40))), shelf.add("Б", _row(range(40)))
    shelf.add("В", _row(range(20), [99], range(21, 40)))
    shelf.add("Г", _row(range(30, 40), range(10), range(14, 28)))  # in parts and in another order
    shelf.add("Д", _row(range(8, 40)))  # four fifths
    shelf.add("Д", _row(range(9, 40)))
    shelf.add("Е", _row(range(7), range(10, 17), range(20, 40)))  # small parts do not count
    shelf.add("Б", _row(range(40)))
    view = shelf.pair(one, other)
    assert [(fragment.symbols, fragment.others) for fragment in view.fragments] == [(40, 3)]


def test_works_that_could_not_be_searched_are_counted() -> None:
    shelf = Shelf()
    one, other = shelf.add("А", ONE), shelf.add("Б", ONE)
    assert shelf.pair(one, other).unread == 0
    for person, code in (("А", "def f(:"), ("Б", "def f(:"), ("В", "def f(:"), ("Г", "f(1)\n" * 5000), ("Г", ONE)):
        shelf.add(person, code)
    view = shelf.pair(one, other)
    assert (view.unread, view.complete) == (2, True)


def test_pair_with_names() -> None:
    shelf = Shelf()
    original = PROGRAMS["Анна Гнатюк"]
    one, copy, renamed = (
        shelf.add(person, code) for person, code in (("А", original), ("Б", original), ("В", disguised(original)))
    )
    assert shelf.pair(one, copy).with_names == 100
    view = shelf.pair(one, renamed)
    assert view.with_names < 60 and min(view.percents) >= 95


def test_line_belongs_to_the_piece_that_has_most_of_it() -> None:
    shelf = Shelf()
    one = shelf.add("А", _row(range(8), [*range(8, 11), *range(20, 29)], [50]))
    other = shelf.add("Б", _row([*range(20, 29), 60], range(11)))
    view = shelf.pair(one, other)
    assert [fragment.symbols for fragment in view.fragments] == [11, 9]
    assert view.marks[0] == {("solution.py", 1): 1, ("solution.py", 2): 2}
    one = shelf.add("А", _row(range(12), [*range(12, 22), *range(30, 38)]))
    other = shelf.add("Б", _row(range(30, 38), range(22)))
    assert shelf.pair(one, other).marks[0] == {("solution.py", 1): 1, ("solution.py", 2): 1}


def test_list_and_pair_agree() -> None:
    rnd = random.Random(5)
    shelf = Shelf({"given.py": PROGRAMS["Анна Гнатюк"]})
    codes = [*PROGRAMS.values(), *map(disguised, PROGRAMS.values())]
    for number in range(12):
        shelf.add(f"person {number}", "\n".join(rnd.sample(codes, 2)))
    board = shelf.board()
    assert len(board.pairs) == 66
    for pair in board.pairs:
        view = shelf.pair(pair.a, pair.b)
        assert max(view.percents) == pair.percent
        assert max((fragment.symbols for fragment in view.fragments), default=0) == pair.longest
        if view.fragments:
            place = view.fragments[0].places[0]
            assert place.last - place.first + 1 == pair.lines


@pytest.mark.parametrize("line", ["a\n", "y = y + 1\nprint(y)\n", "a\n" * 60 + "f()\n"])
def test_thousands_of_equal_lines(line: str) -> None:
    lines = line * (9_900 // len(_texts(line)))
    shelf = Shelf()
    one, other = shelf.add("А", lines), shelf.add("Б", "print(1)\n" + lines)
    started = time.monotonic()
    board = shelf.board()
    assert (board.pairs[0].percent, board.pairs[0].longest) == (100, len(_texts(lines)))
    assert shelf.pair(one, other).percents[0] == 100
    assert time.monotonic() - started < 10  # about one second here


def test_lines_of_a_piece_do_not_begin_in_the_code_before_it() -> None:
    """The end of a block is a symbol as well, but the reader sees no line for it."""
    same = "def best(marks):\n    found = sorted(marks)\n    return found[0] + found[-1]\n"
    shelf = Shelf()
    one = shelf.add("А", "def f(a):\n    if a:\n        return a.strip()\n\n\n" + same)
    other = shelf.add("Б", "def f(a):\n    if a:\n        print(a, 5)\n\n" + same)
    first = shelf.pair(one, other).fragments[0]
    assert first.places == (("solution.py", 6, 8), ("solution.py", 5, 7))
    assert shelf.board().pairs[0].lines == 3


def test_piece_of_nothing_but_ends_has_a_line() -> None:
    deep = "".join(f"{'    ' * level}if a{level}:\n" for level in range(9))
    shelf = Shelf()
    one = shelf.add("А", deep + "    " * 9 + "print(1)\n")
    other = shelf.add("Б", "import os\n" + deep.replace("if", "while") + "    " * 9 + "f(os)\n")
    view = shelf.pair(one, other)
    assert [fragment.places for fragment in view.fragments] == [(("solution.py", 10, 10), ("solution.py", 11, 11))]
    assert shelf.board().pairs[0].lines == 1


def test_pair_says_whether_every_work_was_searched() -> None:
    shelf = Shelf()
    _class(shelf, 6)
    works = [entry.id for entry in shelf.entries]
    assert shelf.comparison.pair(*works[:2], shelf.entries, shelf.read, budget_s=-1).complete is False
    assert shelf.comparison.pair(*works[:2], shelf.entries, shelf.read).complete is True


def test_more_symbols_than_characters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Works full of invented names may use up all characters; the page has to open."""
    monkeypatch.setattr(similarity, "_FIRST_LETTER", similarity._LAST_LETTER - 100)
    shelf = Shelf()
    _class(shelf, 3)
    assert shelf.board().done == 3


def test_memory_for_places_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    boards, counted = [], []
    places = similarity._places
    monkeypatch.setattr(similarity, "_places", lambda text: counted.append(1) or places(text))
    for most in (similarity.MOST_KEPT, 300, 0):
        monkeypatch.setattr(similarity, "MOST_KEPT", most)
        shelf = Shelf()
        for person, code in PROGRAMS.items():
            shelf.add(person, code)
        counted.clear()
        boards.append((shelf.board(), len(counted)))
    assert boards[0][0] == boards[1][0] == boards[2][0]
    assert boards[0][1] == 6 < boards[1][1] < boards[2][1] == 5 + 15  # every program once; every pair anew
