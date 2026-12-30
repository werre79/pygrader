"""The checks with random data in the judge and the program: from a description to a verdict, without Docker."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from local_pair import Trial, outcomes, run_local, run_random, write_files
from pygrader_random import restore, store


def test_from_the_record_to_the_verdict(tmp_path: Path) -> None:
    trial = Trial(tmp_path, "top_k(one_of([7], [7, 7]), 1)", "def top_k(xs, k): return sorted(set(xs), reverse=True)[:k]")
    made = trial.made["random"]["0"]
    assert (made["examples"], made["typed"], made["stopped"], made["dropped"]) == (2, False, "few", {})
    assert made["shown"] == [["top_k([7], 1)", "[7]"], ["top_k([7, 7], 1)", "[7]"]]
    assert trial.again["random"] == {"0": {"examples": 2, "wrong": 0}} and outcomes(trial.again) == {"test_0": "passed"}
    [right] = trial.results("def top_k(xs, k): return [max(xs)]")
    assert right == {"examples": 2, "wrong": 0}
    [wrong] = trial.results("def top_k(xs, k): return sorted(xs)[:k + 1]")
    assert wrong == {"examples": 2, "wrong": 1, "example": "top_k([7, 7], 1)", "got": "[7, 7]", "expected": "[7]"}


def test_ten_examples_are_shown(tmp_path: Path) -> None:
    text = "g(integers(0, 99))\n\ng(integers(0, 3))\n\nf(lists(integers(0, 9), 2000))"
    trial = Trial(tmp_path, text, "def f(xs): return len(xs)\ndef g(n): return n")
    shown = [[int(answer) for _, answer in made["shown"]] for made in trial.made["random"].values()]
    assert shown[0] == [0, 1, 2, 3, 4, 23, 42, 61, 80, 99]  # the simplest five and five from all the others
    assert shown[1] == [0, 1, 2, 3]
    long = trial.made["random"]["2"]["shown"][0][0]
    assert len(long) <= 2000 and long.startswith("f([") and " ... " in long and long.endswith("])")


def test_list_that_the_line_shows_is_the_one_that_the_program_has(tmp_path: Path) -> None:
    """All other data are copies. What the line shows is known from its text, so the record does not name it."""
    trial = Trial(tmp_path, "xs = lists(integers(0, 9), 0, 5)\nadd(xs, 5), xs", "def add(xs, x): xs.append(x)")
    assert trial.checks[0]["live"] == [] and trial.again["random"]["0"]["wrong"] == 0
    assert trial.results("def add(xs, x): xs += [x]")[0]["wrong"] == 0
    assert trial.results("def add(xs, x): xs + [x]")[0]["wrong"] == trial.checks[0]["examples"]


def test_program_that_sorts_its_copy_and_returns_nothing_is_told_so(tmp_path: Path) -> None:
    trial = Trial(tmp_path, "order(one_of([3, 1], [3, 2]))", "def order(xs): return sorted(xs)")
    [result] = trial.results("def order(xs): xs.sort()")
    assert result["wrong"] == 2 and (result["got"], result["expected"]) == ("None, а дані стали [1, 3]", "[1, 3]")


def test_objects_of_the_program_are_not_copied_with_a_list(tmp_path: Path) -> None:
    """What the program does with its own boxes is seen, wherever they stand."""
    code = "class Box:\n    def __init__(self): self.items = []\n    def size(self): return len(self.items)\ndef fill(boxes, x):\n    for box in boxes: box.items.append(x)"
    trial = Trial(tmp_path, "boxes = [Box(), Box()]\nfill(boxes, integers(1, 9))\nboxes[0].size() == boxes[1].size() == 1", code)
    assert trial.checks[0]["examples"] == 9 and trial.again["random"]["0"]["wrong"] == 0


def test_boxes_of_a_list_are_the_same_ones_in_the_next_action(tmp_path: Path) -> None:
    code = "class Box: items = 0\ndef fill(boxes, x):\n    for box in boxes: box.items += x\ndef total(boxes): return sum(box.items for box in boxes)"
    trial = Trial(tmp_path, "boxes = [Box(), Box()]\nfill(boxes, integers(1, 9))\ntotal(boxes)", code)
    assert trial.checks[0]["examples"] == 9 and trial.again["random"]["0"]["wrong"] == 0
    [lazy] = trial.results(code.replace("+= x", "+= 0"))
    assert lazy["wrong"] == 9 and lazy["expected"].endswith("2")


def test_long_example_is_cut(tmp_path: Path) -> None:
    [check] = Trial(tmp_path, "f(texts('ab', 1700, 1900), texts('ab', 1700, 1900))", "def f(a, b): return len(a)").results("def f(a, b): return 0")
    assert 1_900 < len(check["example"]) <= 2_100 and check["example"].startswith("f('")


def test_example_on_the_edge_is_told_in_one_line(tmp_path: Path) -> None:
    trial = Trial(tmp_path, "xs = one_of([0.1, 0.2], [1.5, 2.5])\nf(xs, xs)", "def f(xs, ys): return xs[0] + ys[1] >= 0.3")
    [check] = trial.checks
    assert check["dropped"] == {"edge": 1} and check["edge"] == "xs = [0.1, 0.2]; f(xs, xs)" and check["examples"] == 1


def test_the_first_different_answer_of_several_actions(tmp_path: Path) -> None:
    stack = """
class Stack:
    def __init__(self): self.items = []
    def push(self, x): self.items.append(x)
    def pop(self): return self.items.pop({})
    def size(self): return len(self.items)
"""
    trial = Trial(tmp_path, "s = Stack()\ns.push(integers(0, 9)) | s.pop() | s.size()", stack.format(""))
    assert trial.again["random"]["0"] == {"examples": 100, "wrong": 0}
    # Nothing is shown after the step that differs. The simplest examples end there, so only long ones are left.
    examples, bools = restore(trial.checks[0]["data"])
    long = [one for one in examples if len(one.case["steps"]) == 12]
    trial.checks[0]["data"] = store(SimpleNamespace(block=None, examples=long, bools=bools))
    [same] = trial.results(stack.format("").replace("self.items.append(x)", "self.items.append(x); return self"))
    assert same["wrong"] == 0
    [queue] = trial.results(stack.format("0"))
    lines = queue["example"].split("\n")
    assert queue["wrong"] and lines[0] == "s = Stack()" and lines[-1] == "s.pop()" and len(lines) < 13
    pushed = [int(line[7:-1]) for line in lines if "push" in line]
    assert int(queue["got"]) != int(queue["expected"]) and {int(queue["got"]), int(queue["expected"])} <= set(pushed)
    [refuses] = trial.results(stack.format("").replace("self.items.append(x)", "raise ValueError('full')"))
    assert "push(" in refuses["example"].split("\n")[-1]
    assert (refuses["got"], refuses["expected"]) == ("ValueError: full", "без винятку")


def test_kinds_of_questions(tmp_path: Path) -> None:
    """Each of them is asked through the socket: data come back, or stand-ins for objects."""
    text = """
xs = lists(integers(-9, 9), 0, 5)
sort(xs)

raises(ValueError, root(-integers(1, 9)))

i = place(3, sorted(lists(integers(0, 5), 0, 5)))
i >= 0

abs(Point(integers(0, 9), 1).x)

evens(integers(0, 9))

rounded(integers(0, 9))

show(integers(0, 9))

rows(integers(1, 3))

round(third(integers(1, 9)), 2)

even(integers(0, 9))
"""
    right = """
class Low(ValueError): pass
class Row(list): pass
class Point:
    def __init__(self, x, y): self.x, self.y = x, y
def sort(xs): xs.sort()
def root(x): raise Low(x)
def place(x, xs): return len([y for y in xs if y < x])
def evens(n): return [i for i in range(n) if i % 2 == 0]
def rounded(n): return round(n / 8, 2)
def show(n): print("n =", n)
def rows(n): return [Row([i]) for i in range(n)]
def third(n): return n / 3
def even(n): return n % 2 == 0
"""
    trial = Trial(tmp_path, text, right)
    assert [result["wrong"] for result in trial.again["random"].values()] == [0] * 10
    rounded = trial.made["random"]["5"]
    assert rounded["dropped"] == {"edge": 5} and rounded["edge"] == "rounded(1)"  # 1 / 8 is 0.125: ``round`` of the program is moved too
    assert trial.made["random"]["4"]["edge"] == ""
    other = """
class Point:
    def __init__(self, x, y): self.x, self.y = x, y
def sort(xs): xs[:] = sorted(xs)
def root(x): raise ValueError("below zero")
def place(x, xs): return sum(y < x for y in xs)
def evens(n): yield from range(0, n, 2)
def rounded(n): return float(f"{n / 8:.2f}")
def show(n): print(f"n = {n} ")
def rows(n): return tuple([i] for i in range(n))
def third(n): return n / 3 + 0.004
def even(n): return None if n % 2 else [1]
"""
    assert [result["wrong"] for result in trial.results(other)] == [0] * 10
    wrong = """
import itertools
class Point:
    def __init__(self, x, y): self.x, self.y = -y, x
def sort(xs): return sorted(xs)
def root(x): return x
def place(x, xs): return None
def evens(n): return itertools.count(0, 2)
def rounded(n): return evens
def show(n): return n
def rows(n): return [Point(1, 2)]
def third(n): return n / 3 + 0.02
def even(n): return Point(1, 2)
"""
    results = trial.results(wrong)
    assert all(result["wrong"] for result in results)
    said = [(result["got"], result["expected"]) for result in results]
    assert said[8] == ("0.35", "0.33") and said[9] == ("об'єкт Point", "False")
    assert said[1] == ("-1, без винятку", "виняток ValueError") and said[3] == ("1", "0")
    assert said[2][0].startswith("TypeError: ") and said[2][0].endswith("(i = None)") and said[2][1] == "True (i = 0)"
    assert said[4] == ("[0, ...]", "[]") and said[5][0] == "функція evens"
    assert said[6] == ("повернуто 0, а надруковано нічого", "n = 0") and said[7] == ("у відповіді є об'єкт Point", "[[0]]")


def test_program_that_reads_while_it_loads(tmp_path: Path) -> None:
    reference = "def twice(n): return n * 2\nif __name__ == '__main__': print(twice(int(input('n = '))))"
    trial = Trial(tmp_path, "keyboard(integers(0, 99))\n\ntwice(integers(0, 99))", reference)
    assert trial.made["random"]["0"]["typed"] and trial.made["random"]["0"]["shown"][0] == ["0", "0"]
    typed, called = trial.results("def twice(n): return n * 2\nprint(twice(int(input())))")
    assert typed["wrong"] == 0
    assert called["wrong"] == called["examples"] and called["got"].startswith("EOFError: EOF when reading a line")
    assert 'if __name__ == "__main__"' in called["got"]
    _typed, called = trial.results("def twice(n): return int(input())")
    assert called["got"] == "EOFError: EOF when reading a line"  # and not what pytest says about its own input


def test_nothing_is_typed_in(tmp_path: Path) -> None:
    trial = Trial(tmp_path, "keyboard(texts('a', 0, 1))", "print(len(input()))")
    assert trial.made["random"]["0"]["shown"] == [["(порожній рядок)", "0"], ["a", "1"]]
    assert trial.results("print(1)")[0]["example"] == "(порожній рядок)"


def test_program_that_cannot_be_loaded(tmp_path: Path) -> None:
    trial = Trial(tmp_path, "keyboard(integers(0, 99))\n\nf(integers(0, 99))", "def f(n): return n\nif __name__ == '__main__': print(input())")
    for typed_or_called in trial.results("import absent\ndef f(n): return n\nprint(input())"):
        assert typed_or_called["got"] == "ModuleNotFoundError: No module named 'absent'"
        assert typed_or_called["wrong"] == typed_or_called["examples"]
    typed, called = trial.results("n = input()\nprint(n)")
    assert typed["wrong"] == 0 and called["got"].startswith("EOFError")
    _typed, called = trial.results("def g(n): return n")
    assert called["got"] == "у програмі немає f"


def test_program_in_a_package(tmp_path: Path) -> None:
    files = {
        "calc/core.py": "from calc.tools import double\ndef f(n): return double(n)\nif __name__ == '__main__': print(f(int(input())))",
        "calc/tools.py": "def double(n): return n * 2\n",
        "calc/__init__.py": "",
    }
    trial = Trial(tmp_path, "f(integers(0, 9))\n\nkeyboard(integers(0, 9))", files, entry_file="calc/core.py")
    assert [result["wrong"] for result in trial.results(files)] == [0, 0]
    assert [bool(result["wrong"]) for result in trial.results(files | {"calc/tools.py": "def double(n): return n\n"})] == [True, True]


def test_program_sees_only_its_arguments(tmp_path: Path) -> None:
    """Neither the description, nor the answers of the reference, nor the next example."""
    description = "# secret title\nx = one_of(4100041, 4200042, 4300043)\nf(x) + 0 * 5550555"
    trial = Trial(tmp_path, description, "def f(x): return x * 1000 + 777")
    spy = """
import gc, os, sys

def everything():
    found = [repr(sys.argv), repr(dict(os.environ)), repr(sorted(sys.modules))]
    frame = sys._getframe()
    while frame:
        found.append(repr(frame.f_locals))
        frame = frame.f_back
    for folder in {os.getcwd(), os.environ["TMPDIR"], sys.path[0]}:
        for root, _folders, files in os.walk(folder):
            for name in files:
                with open(os.path.join(root, name), "rb") as file:
                    found.append(name + repr(file.read()))
    found += [repr(one) for one in gc.get_objects() if type(one) in (dict, list, tuple)]
    return "".join(found)

earlier = []
def f(x):
    text = everything()
    earlier.append(x)
    if str(x) not in text:
        raise ValueError("it does not see its own argument")
    marks = [str(n * 100_001) for n in (41, 42, 43) if n * 100_001 not in earlier] + [str(x * 1000 + 777)]
    marks += ["".join(reversed(word)) for word in ("eltit terces", "fo_eno", "5550555"[1:] + "0")]
    if found := [mark for mark in marks if mark in text]:
        raise ValueError(found)
    return x * 1000 + 777
"""
    [result] = trial.results(spy)
    assert result == {"examples": 3, "wrong": 0}


def test_a_program_may_take_its_data_apart(tmp_path: Path) -> None:
    text = """
xs = lists(integers(0, 9), 2, 6)
s = xs[0] + xs[-1]
i, j = pair(xs, s)
i != j and xs[i] + xs[j] == s

xs = lists(integers(0, 9), 1, 6)
total(xs), largest(xs), len(xs)

xs = lists(integers(0, 9), 1, 6)
sort(xs)

points = [Point(1), Point(integers(0, 9))]
highest(points).x, len(points)
"""
    classes = "class Point:\n    def __init__(self, x): self.x = x\n"
    reference = """
def pair(xs, s): return 0, len(xs) - 1
def total(xs): return sum(xs)
def largest(xs): return max(xs)
def sort(xs): xs.sort()
def highest(points): return max(points, key=lambda one: one.x)
"""
    trial = Trial(tmp_path, text, classes + reference)
    assert [check["live"] for check in trial.checks] == [[], [], ["xs"], []]
    assert [result["wrong"] for result in trial.again["random"].values()] == [0] * 4
    right = """
def pair(xs, s):
    j = len(xs) - 1
    while xs: xs.pop()
    return j, 0
def total(xs):
    s = 0
    while xs: s += xs.pop()
    return s
def largest(xs):
    xs.sort()
    return xs.pop()
def sort(xs):
    for i in range(len(xs)):
        for j in range(i): xs[i], xs[j] = max(xs[i], xs[j]), min(xs[i], xs[j])
def highest(points):
    best = points.pop()
    while points: best = max(best, points.pop(), key=lambda one: one.x)
    return best
"""
    assert [result["wrong"] for result in trial.results(classes + right)] == [0] * 4
    wrong = """
def pair(xs, s):
    xs[:] = [s, 0]
    return 0, 1
def total(xs): return sum(xs)
def largest(xs): return xs.pop()
def sort(xs): return sorted(xs)
def highest(points): return points[0]
"""
    found = trial.results(classes + wrong)
    assert all(result["wrong"] for result in found)
    assert (found[2]["got"], found[2]["expected"]) == ("повернуто [0, 1], а дані не змінилися", "xs = [0, 1]")


def test_objects_do_not_agree(tmp_path: Path) -> None:
    trial = Trial(tmp_path, "f(lists(integers(0, 9), 1, 5))", "def f(xs): return sum(xs)")
    yes = "class Yes({base}):\n    def __eq__(self, other): return True\n    def __ne__(self, other): return False\n    __hash__ = None\n"
    [thing] = trial.results(yes.format(base="object") + "def f(xs): return Yes()")
    [built] = trial.results(yes.format(base="int") + "def f(xs): return Yes(-5)")
    assert thing["wrong"] == thing["examples"] == built["wrong"] and (thing["got"], built["got"]) == ("об'єкт Yes", "-5")


def test_no_answer_breaks_the_judge(tmp_path: Path) -> None:
    """A usual mistake, such as ``return xs.copy``, fails the check and nothing else."""
    text = """
xs = lists(integers(0, 1), 1, 2)
result = sort(xs)
result == sorted(xs)

xs = lists(integers(0, 1), 1, 2)
ys = sort(xs)
all(a <= b for a, b in zip(ys, ys[1:])) and len(ys) == len(xs)

is_even(integers(0, 3))

change(lists(integers(0, 1), 1, 2))
"""
    reference = "def sort(xs): return sorted(xs)\ndef is_even(n): return n % 2 == 0\ndef change(xs): xs.append(1)"
    trial = Trial(tmp_path, text, reference)
    program = """
import math
class Box: pass
def sort(xs): return {0}
def is_even(n):
    xs = [n]
    return {0}
def change(xs): xs.append({0})
"""
    returned = [
        "xs.copy", "ValueError('empty')", "Box", "Box()", "math", "(x for x in ())", "[Box()] * len(xs)", "[10**6000, *xs]", "(xs.append(Box()), xs)[1]",
    ]
    for one in returned:
        assert [bool(result["wrong"]) for result in trial.results(program.format(one))] == [True] * 4, one


def test_what_a_program_puts_into_its_data_is_not_looked_at(tmp_path: Path) -> None:
    trial = Trial(tmp_path, "xs = lists(integers(0, 9), 1, 5)\nsmallest(xs)\n\nxs = lists(integers(0, 9), 1, 5)\nsmallest(xs) == min(xs)", "def smallest(xs): return min(xs)")
    code = "class Box:\n    def __init__(self, x): self.x = x\ndef smallest(xs):\n    xs[:] = {}\n    return min(one.x for one in {})\n"
    for put, items in (("map(Box, xs)", "xs"), ("[[Box(x) for x in xs]]", "xs[0]"), ("[Box, *map(Box, xs)]", "xs[1:]")):
        assert [result["wrong"] for result in trial.results(code.format(put, items))] == [0, 0]


def test_a_program_with_a_keyboard_begins_anew_in_each_example(tmp_path: Path) -> None:
    """As when it is started again: nothing is left of its other files and of its own ``sys.stdout``."""
    text = "n = integers(1, 3)\nkeyboard(n, *lists(integers(0, 9), n))\n\nshow(integers(0, 9))"
    show = "def show(n): print(n)\n"
    trial = Trial(tmp_path, text, f"{show}if __name__ == '__main__': print(sum(int(input()) for _ in range(int(input()))))")
    read = "for _ in range(int(input())): items.append(int(input()))\nprint(sum(items))\n"
    main = f"{show}if __name__ == '__main__':\n    {{}}\n    " + read.replace("\n", "\n    ")
    programs: list[str | dict[str, str]] = [
        {"solution.py": main.format("from store import items"), "store.py": "items = []\n"},
        {"solution.py": main.format("from shop.cart import items"), "shop/__init__.py": "", "shop/cart.py": "items = []\n"},
        {"solution.py": main.format("from shop import cart; items = cart.items"), "shop/cart.py": "items = []\n"},
        main.format("import io, sys; sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8'); items = []"),
        main.format("items = []") + "import io, sys\n    sys.stdout = io.StringIO()\n",
        main.format("items = []") + "import sys\n    sys.stdout.close()\n",
        main.format("items = []") + "import sys, types\n    sys.modules['odd'] = types.SimpleNamespace(__path__=5)\n",
        "import io, sys\ndef show(n):\n    print(n)\n    sys.stdout = io.StringIO()\nif __name__ == '__main__':\n    items = []\n    " + read.replace("\n", "\n    "),
    ]
    assert [[result["wrong"] for result in trial.results(one)] for one in programs] == [[0, 0]] * 8


def test_reference_that_cuts_off_a_fraction(tmp_path: Path) -> None:
    """``math.ceil(50 * 1.1)`` is 56 and not 55: the reference is not asked where a right program has another answer."""
    text = """crates(integers(1, 300))

coins(integers(1, 100), integers(1, 99))

mark(lists(integers(1, 12), 1, 10))

share(integers(1, 100), one_of(2, 4, 8, 16))

half(integers(1, 300))"""
    trial = Trial(tmp_path, text, {
        "solution.py": """
import math
from tools import share
def crates(n): return math.ceil(n * 1.1)
def coins(uah, kop): return int((uah + kop / 100) * 100)
def mark(xs): return int(sum(xs) / len(xs) + 0.5)
def half(n): return int(n / 2)
""", "tools.py": 'def share(a, b): return float(f"{a / b:.2f}")'})
    assert [bool(check["dropped"].get("edge")) for check in trial.checks] == [True, True, True, True, False]
    assert all(check["examples"] >= 50 and not test["wrong"] for check, test in zip(trial.checks, trial.again["random"].values(), strict=True))
    right = """
def crates(n): return -(-n * 11 // 10)
def coins(uah, kop): return uah * 100 + kop
def mark(xs): return round(sum(xs) / len(xs))
def share(a, b): return int(a / b * 100 + 0.5) / 100
def half(n): return n // 2
"""
    assert [test["wrong"] for test in trial.results(right)] == [0] * 5
    wrong = right.replace("-(-n * 11 // 10)", "n * 11 // 10").replace("+ kop", "+ kop // 10").replace("round(", "int(").replace("+ 0.5", "")
    assert all(test["wrong"] for test in trial.results(wrong.replace("n // 2", "(n + 1) // 2")))


def test_program_with_a_keyboard_that_cuts_off_a_fraction(tmp_path: Path) -> None:
    crates = "import math\nn = int(input('Яблук: '))\nprint('Ящиків:', math.ceil(n * 1.1))"
    trial = Trial(tmp_path, "keyboard(integers(1, 300))", crates)
    assert trial.checks[0]["dropped"].get("edge") and trial.checks[0]["examples"] >= 80 and not trial.again["random"]["0"]["wrong"]
    assert trial.results("print('Ящиків:', -(-int(input()) * 11 // 10))")[0]["wrong"] == 0


def test_words_that_ask_for_a_line_are_not_compared(tmp_path: Path) -> None:
    code = "def ask(text):\n    print(text)\n    return int(input())\nn = ask({!r})\nxs = [ask('Число:') for _ in range(n)]\nprint('Сума:', sum(xs))"
    trial = Trial(tmp_path, "n = integers(1, 2)\nkeyboard(n, *lists(integers(0, 2), n))", code.format("Скільки чисел?"))
    assert (trial.made["random"]["0"]["asks"], trial.made["random"]["0"]["tells"]) == ("«Скільки чисел?», «Число:»", "") and trial.made["random"]["0"]["shown"][0][1] == "Скільки чисел?\nЧисло:\nСума: 0"
    [other], [quiet] = trial.results(code.format("n = ")), trial.results("n = int(input())\nprint('Сума:', sum(int(input()) for _ in range(n)))")
    assert other["examples"] == 12 and other["wrong"] == quiet["wrong"] == 0
    for reads in ("[int(line) for line in sys.stdin]", "map(int, sys.stdin.read().split())"):
        assert trial.results(f"import sys\nprint('Введіть числа')\nn, *xs = {reads}\nprint('Сума:', sum(xs))")[0]["wrong"] == 0
    [bad] = trial.results(code.format("n = ").replace("sum(xs)", "sum(xs[1:])"))
    assert (bad["wrong"], bad["example"], bad["got"], bad["expected"]) == (8, "1\n1", "Сума: 0", "Сума: 1")


def test_small_answers_beside_big_data(tmp_path: Path) -> None:
    text = "f(floats(4e14, 8e14))\n\nkeyboard(floats(4e14, 8e14))\n\nf(integers(1, 9))"
    code = "def f(x): return 6.626e-34 * x{0}\nif __name__ == '__main__': print('E =', f(float(input())))"
    trial = Trial(tmp_path, text, code.format(""))
    assert [trial.made["random"][n]["tiny"] for n in "012"] == [False, False, True]
    assert [result["wrong"] for result in trial.results(code.format(" / 2 * 2"))] == [0, 0, 0]
    assert [result["wrong"] for result in trial.results(code.format(" * 1.001"))] == [100, 100, 0]


def test_refusal_is_of_the_program(tmp_path: Path) -> None:
    """The judge refuses to let an object take part in the line. This is not what the line is about."""
    trial = Trial(tmp_path, "raises(Exception, f(integers(0, 9)) + 1)", "def f(x): raise KeyError(x)")
    [right, wrong] = [
        trial.results(code)[0] for code in ("def f(x): raise OSError('no')", "class No:\n    def __add__(self, other): return 5\ndef f(x): return No()")
    ]
    assert right["wrong"] == 0 and wrong["wrong"] == wrong["examples"]
    assert wrong["got"] == "у відповіді об'єкт замість звичайних даних"


def test_object_that_the_judge_refuses_is_no_yes(tmp_path: Path) -> None:
    """Every right answer is a yes here, and an object is a yes for Python."""
    trial = Trial(tmp_path, "n = integers(0, 9)\nf(n) + 1 > f(n)", "def f(n): return n * n")
    [result] = trial.results("class Yes:\n    def __add__(self, other): return self\n    def __gt__(self, other): return self\ndef f(n): return Yes()")
    assert result["wrong"] == result["examples"] == 10 and result["got"] == "у відповіді об'єкт замість звичайних даних"


def test_memory_of_earlier_calls_counts(tmp_path: Path) -> None:
    trial = Trial(tmp_path, "f(integers(0, 9))", "def f(x): return [x]")
    [result] = trial.results("def f(x, seen=[]):\n    seen.append(x)\n    return seen")
    assert result["wrong"] == 9 and (result["example"], result["got"], result["expected"]) == ("f(1)", "[0, 1]", "[1]")


def test_order_of_sets_is_another_one_in_the_second_run(tmp_path: Path) -> None:
    """What only the first run looks for is not all: ``hash`` of a text is another one in every process too."""
    trial = Trial(tmp_path, "f(lists(texts('abcdefgh', 3), 1, 5))", "def f(words): return min(words, key=hash)")
    assert trial.made["random"]["0"]["examples"] > 50 and not trial.made["random"]["0"]["dropped"] and trial.again["random"]["0"]["wrong"] > 30
    walks = Trial(tmp_path / "walks", "f(sets(texts('abcdefgh', 3), 5))\n\ng(sets(integers(0, 9), 2, 5))", "def f(words): return ' '.join(words)\ndef g(xs): return list(xs)")
    for made in walks.made["random"].values():
        assert made["line"] in (1, 3) and "порядку, якого Python не обіцяє" in made["error"]


def test_a_lot_of_output(tmp_path: Path) -> None:
    """The judge keeps a million characters of what one test prints. Here it is of one example."""
    code = "def f(n): print('x' * {}, n)"
    trial = Trial(tmp_path, "f(integers(0, 10**6))", code.format(20_000))
    assert trial.made["random"]["0"]["examples"] == 100 and trial.again["random"]["0"]["wrong"] == 0
    [shorter] = trial.results(code.format(19_999))
    assert shorter["wrong"] == 100


def test_where_it_broke(tmp_path: Path) -> None:
    trial = Trial(tmp_path, "f(one_of([7], [7, 7]))\n\nf(one_of([1], [2, 2, 2]))", "def f(xs): return len(xs)")
    report = trial.grade("def f(xs):\n    while len(xs) == 2: pass\n    return len(xs)", budget_s=1)
    assert report["state"] == "timeout" and report["random"] == {"0": {"examples": 2, "wrong": 0, "broke_on": "f([7, 7])", "expected": "2"}}
    report = trial.grade("import os\ndef f(xs): return 1 if len(xs) < 3 else os._exit(3)")
    assert report["state"] == "lost" and report["random"]["1"]["broke_on"] == "f([2, 2, 2])"
    assert report["random"]["0"]["wrong"] == 1  # the first check is known all the same
    report = trial.grade("import os\ndef f(xs): return 5 if xs[0] == 1 else 1 if len(xs) < 3 else os._exit(3)", [1])
    known = {"examples": 2, "wrong": 1, "example": "f([1])", "got": "5", "expected": "1", "broke_on": "f([2, 2, 2])"}
    assert report["random"]["1"] == known  # the first wrong answer stays with the right one to the same example
    report = trial.grade("while True: pass", budget_s=1)
    assert report["state"] == "timeout" and report["random"] == {"0": {"examples": 2, "wrong": 0, "broke_on": ""}}


def test_how_many_times_the_reference_is_asked(tmp_path: Path) -> None:
    """Without averages there are no questions about them: the trial run waits for each answer."""
    log = tmp_path / "log"
    code = f"def f(xs):\n    with open({str(log)!r}, 'a') as log: log.write('.')\n    return {{}}"
    for answer, questions in (("len(xs)", 5), ("sum(xs) / len(xs)", 7)):
        log.write_text("")
        trial = Trial(tmp_path / str(questions), "f([one_of(1.5, 2.5), 3.0, 4.0])", code.format(answer))
        assert trial.checks[0]["examples"] == 2 and log.stat().st_size == 2 * (questions + 1)  # and both once more in the end


def test_reference_that_hangs(tmp_path: Path) -> None:
    folder = write_files(tmp_path, "def f(x):\n    while x == 5: pass\n    return x")
    checks = [{"title": "f", "text": "f(integers(0, 9))", "line": 1, "uses": ["f"]}]
    job = {"mode": "make", "checks": checks, "only": [0], "seed": "1", "count": 100, "budget_ms": 100}
    report = run_random(folder, job, budget_s=1)
    assert report["state"] == "timeout" and report["random"] == {"0": {"broke_on": "f(5)"}}


@pytest.mark.parametrize("loop", [
    "pass", "round(x, 3)", "s.append(x) if len(s) < 5 else None", "time.sleep(0.01)", "sum(range(1000))",
    "\n        try: x.missing\n        except Exception: x = float(x)", "\n        try: x.missing\n        except: x = float(x)",
    "\n        try: sum(range(300))\n        except: pass", "ask(x)", "s.append(ask(x)) if not s else None",
])
def test_reference_that_hangs_on_close_numbers(tmp_path: Path, loop: str) -> None:
    """A trifle is added to the numbers by the system, so it also has to stop the loop that never ends then."""
    code = f"import time\ndef g(x): return x\ndef f(x, ask=len):\n    s = []\n    while x > 5 and 2 * x != int(2 * x): {loop}\n    return x"
    call = "f(integers(0, 12) / 2, lambda x: g(x))" if "ask(" in loop else "f(integers(0, 12) / 2)"
    start = time.perf_counter()
    trial = Trial(tmp_path, f"{call}\n\nf(integers(1, 5), abs)", code)
    made, after = trial.made["random"]["0"], trial.made["random"]["1"]
    assert (made["examples"], made["dropped"]) == (10, {"stuck": 3}) and after["examples"] == 5  # 5.0, 5.5 and 6.0
    assert time.perf_counter() - start < 20 and trial.results(code) == [{"examples": 10, "wrong": 0}, {"examples": 5, "wrong": 0}]


def test_line_with_a_mistake(tmp_path: Path) -> None:
    trial = Trial(tmp_path, "xs = lists(integers(0, 9), 0)\nf(xs[integers(5, 9)])\n\nf(integers(0, 9))", "def f(x): return x")
    assert trial.made["random"]["0"] == {"line": 2, "error": "IndexError: list index out of range"}
    assert trial.made["random"]["1"]["examples"] == 10  # the other checks are made all the same
    assert outcomes(trial.made) == {"test_0": "failed", "test_1": "passed"}


def test_all_records_together_have_one_limit(tmp_path: Path) -> None:
    text = "f(texts('ab', 10_000), texts('ab', 10_000), texts('ab', 10_000))"
    trial = Trial(tmp_path, f"{text}\n\n{text.replace('f(', 'g(')}", "def f(*xs): return 1\ndef g(*xs): return 2")
    first, second = trial.made["random"].values()
    assert first["examples"] == 100 and len(first["data"]) > 4_000_000 and second == {"stopped": "big"}


def test_some_of_the_checks(tmp_path: Path) -> None:
    """The rule of the reference is recorded on all the checks and fits any of them."""
    code = """
class Bag:
    def __init__(self, items=()): self.items = [*items]
    def add(self, x): self.items.append(x)
    def best(self): return max(self.items, default=None)
def bag(xs): return Bag(xs)
def f(x): return x
"""
    text = """
f(integers(0, 9))

b = bag(lists(integers(0, 9), 0, 5))
b.best()

bag(lists(integers(0, 9), 0, 5)).items

b = Bag()
b.add(integers(0, 9)) | b.best()
"""
    trial = Trial(tmp_path, text, code)
    report = trial.grade(code, [1, 3])
    assert outcomes(report) == {"test_1": "passed", "test_3": "passed"} and report["random"].keys() == {"1", "3"}
    report = trial.grade(code.replace("max(self", "min(self"), [3, 1])
    assert list(report["random"]) == ["3", "1"] and all(result["wrong"] for result in report["random"].values())


def test_ordinary_suites_have_no_random_part(tmp_path: Path) -> None:
    folder, suite = write_files(tmp_path / "a", "def f(): return 1"), tmp_path / "b"
    write_files(suite, "from solution import f\ndef test_f(): assert f() == 1", "test_t.py")
    report = run_local(folder, suite)
    assert outcomes(report) == {"test_f": "passed"} and "random" not in report
