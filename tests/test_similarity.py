"""How alike two programs are: symbols, equal pieces, percentages and unusual pairs."""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import pytest

from pygrader.similarity import MAX_BYTES, MAX_SYMBOLS, Symbol, Unreadable, symbols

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
    "if not": ("if not a:\n    f(1)\nelse:\n    g()", "if a:\n    g()\nelse:\n    f(1)"),
    "return": ("def f(a):\n    r = g(a)\n    return r", "def f(a):\n    return g(a)"),
    "return with a type": ("def f(a):\n    r: int = g(a)\n    return r", "def f(a):\n    return g(a)"),
    "junk": (
        "def f(a):\n    pass\n    if False:\n        g()\n    unused = 5\n    typed: int = 6\n    return a",
        "def f(a):\n    return a",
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
    assert time.monotonic() - started < 2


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


def test_new_syntax() -> None:
    code = """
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
