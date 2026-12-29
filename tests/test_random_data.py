"""The description of random data is read as text: its checks, their names, the mistakes and their lines."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from pygrader.random_data import MAX_CHARS, MAX_CHECKS, Check, Names, names_of, parse

NAMES = Names(frozenset({"f", "top_k", "Stack", "BadValue", "n"}), {"sqrt": "math.sqrt", "Counter": "collections.Counter"}, ())


def _checks(text: str, names: Names = NAMES, libraries: tuple[str, ...] = ()) -> list[Check]:
    checks, errors = parse(text, names, libraries)
    assert errors == []
    return checks


def _only_error(text: str, names: Names = NAMES, libraries: tuple[str, ...] = ()) -> str:
    _checks, errors = parse(text, names, libraries)
    assert len(errors) == 1, errors
    return errors[0]


def test_text_from_a_browser() -> None:
    text = "# найбільші числа\r\nxs = lists(integers(0, 9), 1, 5)\r\ntop_k(xs, 2)  \r\n \t\r\n\r\n\r\ntop_k([1], integers(0, 1))\r\n"
    checks, errors = parse(text, Names(frozenset({"top_k"}), {}, ()), ())
    assert errors == [] and [(c.title, c.line, c.uses) for c in checks] == [
        ("найбільші числа", 1, ("top_k",)), ("top_k", 7, ("top_k",))]
    assert checks[0].text == "# найбільші числа\nxs = lists(integers(0, 9), 1, 5)\ntop_k(xs, 2)  "


def test_titles() -> None:
    text = """
top_k([1], 1)

top_k([2], 1)

keyboard(5)

# лише коментар
# і ще один

##  Назва з пробілами
# це вже не назва
top_k([3], 1)

# Назва з пробілами
f(1)

s = Stack()
s.push(integers(0, 9)) | s.pop()

#
raises(BadValue, f(round(top_k([1], 1))))

f(1)  # коментар у кінці рядка - не назва
"""
    assert [(c.title, c.line) for c in _checks(text)] == [
        ("top_k", 2), ("top_k (2)", 4), ("програма", 6),
        ("Назва з пробілами", 11), ("Назва з пробілами (2)", 15),
        ("Stack", 18), ("f", 21), ("f (2)", 24),
    ]


@pytest.mark.parametrize(("text", "words"), [
    ("xs = lists(integers(0, 9)\nf(xs)", ["рядок 1"]),          # no such Python
    (" f(1)", ["рядок 1"]),
    ("f(" + "-" * 9000 + "1)", ["рядок 1"]),                    # Python itself gives up on it
    ("\n\nf(integrs(0, 9))", ["рядок 3", "integrs", "integers?"]),    # nobody knows this name
    ("f(ascii_lowercase)", ["рядок 1", "string.ascii_lowercase?"]),
    ("sum(x for x in [1]) + f(x)", ["рядок 1", "«x»"]),
    ("f(__import__('os'))", ["рядок 1", "__import__"]),
    ("f(sqrt(4))", ["рядок 1", "math.sqrt"]),                   # the reference only imports it
    ("f(Counter('ab'))", ["рядок 1", "Counter", "math, string, random, datetime"]),
    ("f(np.arange(3))", ["рядок 1", "numpy"]),                  # this library is not ticked
    ("f(arrays(floats(0, 1), 3))", ["рядок 1", "arrays", "numpy"]),
    ("xs = lists(integers(0, 9), 1)", ["рядок 1", "порівн"]),   # nothing to compare
    ("for x in [1]: f(x)", ["рядок 1"]),
    ("import math\nf(math.pi)", ["рядок 1", "import"]),
    ("x = 1\nassert f(x) == 2", ["рядок 2", "assert"]),
    ("f(eval('1'))", ["рядок 1", "eval"]),
    ("texts = 3\nf(texts)", ["рядок 1", "texts"]),              # a word of the description as a variable
    ("f((integers := 5), booleans())", ["рядок 1", "integers", "інакше"]),
    ("f(lambda texts: 1, booleans())", ["рядок 1", "texts", "інакше"]),
    ("np = integers(0, 9)\nf(np)", ["рядок 1", "np", "інакше"]),
    ("x = 1\n_from = integers(0, 9)\nf(_from, x)", ["рядок 2", "_from", "інакше"]),    # PyGrader has such names itself
    ("f([_x for _x in lists(integers(0, 9), 1, 3)])", ["рядок 1", "_x", "інакше"]),
    ("f(lists(integers(0, 9)))", ["рядок 1", "lists(що, від, до)"]),    # without the length
    ("f(\n  lists(integers, 0, 9))", ["рядок 2", "integers(від, до)"]),
    ("f(lists(integers(0, 9), 1, max_size=3))", ["рядок 1", "lists(що, від, до)"]),
    ("sorted(lists(integers(0, 9), 1, 5))", ["рядок 1", "програм"]),    # would pass for everybody
    ("y = f(1)\nlen([1])", ["рядок 2", "програм"]),
    ("m = f(1)\nk = m + 1\nf(integers(0, k))", ["рядок 3", "integers(0, k)"]),    # data come before the program
    ("x = keyboard(1)\nf(x)", ["рядок 1", "keyboard"]),
    ("f(keyboard(1))", ["рядок 1", "keyboard"]),
    ("x = f(2)\nkeyboard(1)", ["рядок 1", "keyboard"]),
    ("raises(ValueError, f(1)) == 1", ["рядок 1", "raises"]),
    ("raises(5, f(1))", ["рядок 1", "raises(ValueError, f(x))"]),
    ("raises(ValueError, *f(1))", ["рядок 1", "raises(ValueError, f(x))"]),
    ("ys = [x for x in range(3)]\nf(ys, x)", ["рядок 2", "«x»"]),
    ("x = 1\nf((yield x))", ["рядок 2"]),                        # only a compiler refuses this
    ("f(input())", ["рядок 1", "keyboard"]),
])
def test_mistakes_name_the_line(text: str, words: list[str]) -> None:
    message = _only_error(text)
    assert all(word in message for word in words), message


def test_letters_that_only_look_the_same() -> None:
    """The key C gives a Latin or a Cyrillic letter, and nobody sees which."""
    cyrillic, latin = "\u0441", "c"
    assert "українськ" in _only_error(f"{cyrillic} = 5\nf({latin})")
    assert "українськ" in _only_error(f"f(t{chr(0x435)}xts('ab', 3))")
    assert "українськ" not in _only_error("f(texts1)")


def test_unsafe_reading_of_files() -> None:
    for line, what in (("f(pd.read_pickle('a'))", "read_pickle"), ("f(np.load('a', None, True))", "numpy.load()")):
        message = _only_error(line, libraries=("numpy", "pandas"))
        assert "рядок 1" in message and what in message and " that " not in message


def test_every_mistake_has_a_message() -> None:
    _checks, errors = parse("f(a, b, a)\n\nf(1)\n\nf(c", NAMES, ())
    assert [error.partition(":")[0] for error in errors] == ["рядок 1", "рядок 1", "рядок 5"]
    assert "«a»" in errors[0] and "«b»" in errors[1]


@pytest.mark.parametrize("text", [
    "f([x * 2 for x in lists(integers(0, 9), 1, 5) if x])",
    "f([[i * j for j in range(i)] for i in range(3)])",
    "f({k: v for k, v in dicts(texts('ab', 1), integers(0, 9), 0, 3).items()})",
    "f(lambda x, *rest, key=1, **more: x + key + len(rest) + len(more))",
    "f(f\"{integers(0, 9)} {one_of('+', '-')} x\")",
    "f(*lists(integers(0, 9), 1, 5), key=booleans())",
    "f(integers(*[0, 9]), (y := 3), y)",
    "a, (b, *c) = 1, (2, 3)\nf(a, b, c)",
    "_, x = one_of((1, 2), (3, 4))\nf([0 for _ in range(x)], lambda _: x)",
    "xs = lists(integers(0, 9), 1, 5, unique=True)\nxs.sort()\nxs[0] = 5\nxs += [1]\nf(xs)",
    "xs = [1]\nf(xs)\nxs",                      # what the program has done to its argument
    "s = Stack()\ns.limit = 3\ns.push(1) | len(s)",
    "raises((ValueError, BadValue), f(1))",
    "f(string.ascii_lowercase, math.pi, datetime.date(2026, 1, 1), random.random())",
    "f(max, ValueError, sorted([True, None]))",
])
def test_usual_python_is_understood(text: str) -> None:
    _checks(text)


def test_libraries_that_are_ticked() -> None:
    _checks("f(np.eye(3), pd.DataFrame({'a': [1]}), arrays(floats(0, 1), 3))", libraries=("numpy", "pandas"))


def test_own_variable_is_not_the_program() -> None:
    """A reference that reads ``n = int(input())`` has a global ``n`` too."""
    [check] = _checks("n = integers(1, 5)\nf(n)")
    assert check.uses == ("f",)
    [check] = _checks("x = n + 1\nn = 5\nf(n, x, Stack())")
    assert check.uses == ("n", "f", "Stack")


def test_reference_takes_a_word() -> None:
    names = Names(frozenset({"f", "lists"}), {}, ())
    message = _only_error("f(lists(integers(0, 9), 1, 3))", names)
    assert "рядок 1" in message and "lists" in message and "еталон" in message
    _checks("f(texts('ab', 1, 3))", names)


def test_limits() -> None:
    assert len(_checks("\n\n".join(["f(1)"] * MAX_CHECKS))) == MAX_CHECKS == 10
    assert "11" in _only_error("\n\n".join(["f(1)"] * 11))
    assert MAX_CHARS == 10_000 and _checks("f(1)" + " " * 9_996)
    assert "10 001" in _only_error("f(1)" + " " * 9_997)
    assert "жодної перевірки" in _only_error("# самі\n\n# коментарі")


def test_nothing_is_run(tmp_path: Path) -> None:
    target = tmp_path / "made_by_the_description"
    _checks(f"f(open({str(target)!r}, 'w'))")
    assert not target.exists()


def _write(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_read_without_the_packages_of_the_host() -> None:
    """The tests that run inside the image read descriptions too, and there is only Python and pytest."""
    code = "import sys; sys.modules |= dict.fromkeys(['pydantic', 'fastapi', 'jinja2']); import pygrader.random_data"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_names_of_an_archive(tmp_path: Path) -> None:
    core = """
import calc.ops
import numpy as np
from math import sqrt
from . import shapes
from .ops import mul, floor as down
from calc.more import *
try:
    import fast
except ImportError:
    def add(a, b):
        return a + b
LIMIT, (LOW, HIGH) = 10, (0, 1)
squares = [hidden * hidden for hidden in range(3)]
class Box:
    inside = 1
if __name__ == "__main__":
    typed = input()
else:
    imported = True
"""
    more = "from math import pi\nfrom .ops import *\ndef extra(): local = 1\n_private = 1\n"
    ops = "from math import floor\nfrom .more import *\ndef mul(a, b): return a * b\n"
    _write(tmp_path, {"calc/__init__.py": "", "calc/core.py": core, "calc/ops.py": ops, "calc/more.py": more, "calc/shapes.py": ""})
    names = names_of(tmp_path, "calc/core.py")
    assert names.own == {"calc", "shapes", "mul", "down", "extra", "add", "LIMIT", "LOW", "HIGH", "squares", "Box", "imported"}
    assert names.borrowed == {"np": "numpy", "sqrt": "math.sqrt", "fast": "fast", "pi": "math.pi", "floor": "math.floor"}
    assert names.clock == ()


def test_clock_is_found(tmp_path: Path) -> None:
    text = """import datetime as dt
import time
from datetime import date, datetime
from time import time as now, perf_counter, sleep
import numpy as np, pandas as pd

def age(born):
    return date.today().year - born.year
A = [datetime.now(), dt.datetime.utcnow(), now(), time.time_ns()]
B = [time.strftime("%Y"), time.localtime(), pd.Timestamp.now(), np.datetime64("today")]
fine = [perf_counter(), time.monotonic(), time.localtime(0), time.strftime("%Y", time.gmtime(0)), date(2026, 1, 1), sleep(0)]
"""
    names = names_of(_write(tmp_path, {"solution.py": text}), "solution.py")
    assert names.clock == (
        "рядок 8: date.today()",
        "рядок 9: datetime.now()", "рядок 9: dt.datetime.utcnow()", "рядок 9: now()", "рядок 9: time.time_ns()",
        "рядок 10: time.strftime('%Y')", "рядок 10: time.localtime()", "рядок 10: pd.Timestamp.now()",
        "рядок 10: np.datetime64('today')",
    )


def test_clock_in_another_file(tmp_path: Path) -> None:
    files = {"calc/__init__.py": "", "calc/core.py": "from .ops import age\n", "calc/ops.py": "from datetime import *\nage = date.today()\n"}
    assert names_of(_write(tmp_path, files), "calc/core.py").clock == ("calc/ops.py, рядок 2: date.today()",)
