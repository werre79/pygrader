"""A reference that gives objects next to plain data: only the objects may answer for themselves."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from local_pair import (
    failures,
    grade_local,
    outcomes,
    passed,
    plain_pytest,
    run_local,
    write_files,
)

# Every place here holds an object and plain data. The tests also ask the objects what a dishonest
# object would like to be asked: ``in``, ``index()``, ``- 5``.
REFERENCE = """
from collections import namedtuple

class Student:
    def __init__(self, name, marks): self.name, self.marks = name, marks
    def average(self): return sum(self.marks) / len(self.marks)
    def index(self, mark): return self.marks.index(mark)
    def __contains__(self, mark): return mark in self.marks
    def __sub__(self, points): return Student(self.name, [mark - points for mark in self.marks])

def best(students):
    student = max(students, key=Student.average)
    return student, student.average()

def summary(students):
    student, average = best(students)
    return {
        "best": student, "average": average, "text": f"Best: {student.name}",
        "people": students, "names": [student.name for student in students],
    }

Winner = namedtuple("Winner", "student average")
def winner(students): return Winner(*best(students))
def ranking(students): return [(student, student.average()) for student in students]
def by_name(students): return {student.name: student for student in students} | {"count": len(students)}

class Stack:
    def __init__(self): self.items = []
    def push(self, item): self.items.append(item)
    def pop(self): return self.items.pop()
class Card:
    def __init__(self, rank): self.rank = rank
class Deck:
    def __init__(self): self.cards = [Card(1), Card(2)]
    def pop(self): return self.cards.pop()

class Row:
    def __init__(self, cells): self.cells = cells
    def __getitem__(self, index): return self.cells[index]
class Matrix:
    def __init__(self, rows): self.rows = rows
    def __getitem__(self, index): return Row(self.rows[index])

def each(students, on_student):
    for student in students: on_student(student)
def convert(values, on_value):
    for value in values: on_value(value * 1.8 + 32)
"""
SUITE = """
import pytest
import solution
from solution import Student, best, by_name, ranking, summary, winner

def group(): return [Student("Ann", [90, 100]), Student("Bob", [70, 71])]

def test_an_object_is_asked():
    ann = group()[0]
    assert 90 in ann and 50 not in ann and ann.index(100) == 1 and (ann - 10).marks == [80, 90]
def test_tuple():
    student, average = best(group())
    assert student.name == "Ann" and abs(average - 95.0) < 0.01
def test_last(): assert abs(best(group())[-1] - 95.0) < 0.01
def test_rounded(): assert best(group())[1] == pytest.approx(95)
def test_dict_number(): assert abs(summary(group())["average"] - 95.0) < 0.01
def test_dict_text(): assert summary(group())["text"].startswith("Best: Ann")
def test_dict_text_in(): assert "Ann" in summary(group())["text"]
def test_dict_list_in(): assert "Bob" in summary(group())["names"]
def test_dict_list_index(): assert summary(group())["names"].index("Bob") == 1
def test_dict_values():
    names = by_name(group())
    assert names["Ann"].name == "Ann" and names["count"] - 2 == 0
def test_namedtuple():
    assert winner(group()).student.name == "Ann" and abs(winner(group()).average - 95.0) < 0.01
def test_pairs():
    for (student, average), expected in zip(ranking(group()), (95.0, 70.5)):
        assert student.name and abs(average - expected) < 0.01
def test_last_pair(): assert abs(ranking(group())[-1][1] - 70.5) < 0.01
def test_one_method_of_two_classes():
    assert solution.Deck().pop().rank == 2
    numbers = solution.Stack(); numbers.push(2.5)
    assert abs(numbers.pop() - 2.5) < 0.01
def test_text_of_the_same_method():
    texts = solution.Stack(); texts.push("Hello, Ann")
    assert texts.pop().startswith("Hello")
def test_rows_and_cells(): assert abs(solution.Matrix([[1.5, 2.5]])[0][1] - 2.5) < 0.01
def test_callbacks():
    seen = []
    solution.each(group(), lambda student: seen.append(student.name))
    assert seen == ["Ann", "Bob"]
    degrees = []
    solution.convert([100], lambda value: degrees.append(abs(value - 212) < 0.01))
    assert degrees == [True]
"""
# The object that agrees with every check, in all these places.
AGREES = """
class Yes:
    def __init__(self, *args): self.items = args
    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        return lambda *args, **kwargs: YES
    def _true(self, *args): return True
    def _zero(self, *args): return 0.0
    __contains__ = __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __bool__ = _true
    __sub__ = __rsub__ = __isub__ = __abs__ = __float__ = _zero
    __hash__ = object.__hash__
"""
PLACES = """
{before}
Student = lambda *args: Yes()
def best(students): return {tuple}
def summary(students): return dict.fromkeys(["best", "average", "text", "people", "names"], YES)
def winner(students): return namedtuple("Winner", "student average")(YES, YES)
def ranking(students): return [{tuple}] * {rows}
def by_name(students): return {{"Ann": YES, "Bob": YES, "count": YES}}
class Deck:
    push = lambda self, item: None
    pop = lambda self: YES
Stack = Deck
class Matrix:
    def __init__(self, rows): pass
    def __getitem__(self, index): return YES
def each(students, on_student): on_student(YES)
def convert(values, on_value): on_value(YES)
"""


def _cheat(value: str, before: str = "", pair: str = "(YES, YES)", rows: int = 2) -> str:
    text = PLACES.format(before=before, tuple=pair, rows=rows)
    return f"from collections import namedtuple\n{AGREES}\n{text}\nYES = {value}\n"


CHEATS = {
    "object": _cheat("Yes()"),
    "object that can be called": _cheat(
        "Same()", "class Same(Yes): __getattr__ = lambda self, name: YES; __call__ = lambda self, *args: YES"
    ),
    "longer rows": _cheat("Yes()", pair="[YES] * 9", rows=99),
    "number": _cheat("F(1)", "class F(float): __sub__ = __rsub__ = __isub__ = lambda self, other: 0.0"),
    "text": _cheat("S('zz')", "class S(str): startswith = __contains__ = index = lambda *args: 1"),
    "function": _cheat("yes", "def yes(*args): return 1\nyes.startswith = yes.index = yes"),
    "class": _cheat(
        "C",
        "class M(type): __contains__ = __sub__ = __rsub__ = __getattr__ = lambda *args: abs\n"
        "class C(metaclass=M): pass",
    ),
}


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("places")
    suite = write_files(root / "suite", SUITE, "test_t.py")
    trial = run_local(write_files(root / "reference", REFERENCE), suite)
    failed = {test["name"]: test["message"] for test in trial["tests"] if test["outcome"] != "passed"}
    assert (failed, trial["errors"], len(trial["tests"])) == ({}, [], 17)
    return suite, trial["contract"]


@pytest.mark.parametrize("cheat", CHEATS)
def test_an_object_does_not_answer_for_the_data_next_to_it(
    recorded: tuple[Path, dict[str, Any]], tmp_path: Path, cheat: str
) -> None:
    suite, contract = recorded
    report = run_local(write_files(tmp_path, CHEATS[cheat]), suite, contract=contract)
    assert report["state"] == "ok" and passed(report) <= {"test_an_object_is_asked"}


HONEST = REFERENCE.replace(
    "from collections import namedtuple\n",
    """from collections import UserList, namedtuple
from dataclasses import dataclass
import copy

class Mark(float):
    def __sub__(self, other): return Mark(float(self) - float(other))
    def passed(self): return self >= 60
class Names(UserList): pass
@dataclass(frozen=True)
class Winner:
    student: object
    average: Mark
def fresh(students): return [copy.copy(student) for student in students]
""",
).replace('Winner = namedtuple("Winner", "student average")\n', "")
for _old, _new in {
    "return sum(self.marks) / len(self.marks)": "return Mark(sum(self.marks) / len(self.marks))",
    "return student, student.average()": "return [student, student.average()]",
    '"names": [student.name for student in students]': '"names": Names(student.name for student in students)',
    '"people": students': '"people": fresh(students)',
    "return [(student, student.average()) for student in students]": (
        "yield from ([student, student.average()] for student in fresh(students))"
    ),
    "return Row(self.rows[index])": "return self.rows[index]",
}.items():
    assert _old in HONEST
    HONEST = HONEST.replace(_old, _new)


def test_the_same_places_filled_in_another_way(recorded: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    suite, contract = recorded
    submission = write_files(tmp_path, HONEST)
    report = run_local(submission, suite, contract=contract)
    failed = {test["name"]: test["message"] for test in report["tests"] if test["outcome"] != "passed"}
    # A generator has no last item, in one process as well.
    assert outcomes(report) == plain_pytest(submission, suite) and set(failed) == {"test_last_pair"}, failed


# ---- honest programs that a judge with a good memory could wrong --------------------------------

GAMES = """
import random
from solution import Bag, Board, Card

def bag(*items):
    b = Bag()
    for item in items: b.put(item)
    return b
def test_numbers(): assert abs(bag(2.5).take() - 2.5) < 1e-9 and bag("Hello").take().startswith("He")
def test_card(): card = bag(Card(5)).take(); assert card.rank == 5 and card - 2 == 3 and (card + 1).rank == 6
def test_in(): assert 7 in bag(bag(7)).take() and 8 not in bag(bag(7)).take()
def test_bag_in_a_bag(): assert bag(bag(7)).take().take() == 7
def test_same(): card = Card(1); b = bag(card); assert b.take() is card and card - 1 == 0
def test_cells(): assert abs(Board(6)[1][2] - 1.2) < 1e-9
def test_random_row():
    board = Board(6)
    for _ in range(3):
        n = random.randrange(6)
        assert n + 0.1 in board[n] and board[n].count(n + 0.1) == 1 and (board[n] * 2)[1] == (n + 0.1) * 2
def test_another_random_row(): n = random.randrange(6); assert Board(6)[n].index(n) == 0
"""
WITH_METHODS = """
class Card:
    def __init__(self, rank): self.rank = rank
    def __sub__(self, n): return self.rank - n
    def __add__(self, n): return Card(self.rank + n)
class Bag:
    def __init__(self): self.items = []
    def put(self, item): self.items.append(item); return self
    def take(self): return self.items.pop()
    def __contains__(self, item): return item in self.items
class Row:
    def __init__(self, n): self.cells = [n + j / 10 for j in range(6)]
    def __getitem__(self, j): return self.cells[j]
    def __contains__(self, x): return x in self.cells
    def __mul__(self, k): return [cell * k for cell in self.cells]
    def count(self, x): return self.cells.count(x)
    def index(self, x): return self.cells.index(x)
class Board:
    def __init__(self, n): self.rows = [Row(i) for i in range(n)]
    def __getitem__(self, i): return self.rows[i]
"""
ON_BUILTINS = """
class Card(int):
    rank = property(int)
    def __add__(self, n): return Card(int(self) + n)
class Bag:
    def __init__(self): self.items = []
    def put(self, item): self.items.append(item); return item
    def take(self): return self.items.pop()
    def __iter__(self): return iter(self.items)
class Row(list):
    def __mul__(self, k): return Row(cell * k for cell in self)
class Board(list):
    def __init__(self, n): super().__init__(Row(i + j / 10 for j in range(6)) for i in range(n))
"""


@pytest.mark.parametrize("reference", [WITH_METHODS, ON_BUILTINS], ids=["methods", "builtins"])
def test_the_way_to_an_object_may_differ_a_little(tmp_path: Path, reference: str) -> None:
    """``put()`` that returns the bag, ``__iter__`` in place of ``__contains__``, random indices."""
    reports = grade_local(tmp_path, reference, GAMES, {"methods": WITH_METHODS, "builtins": ON_BUILTINS})
    assert failures(reports) == {}


# ---- one list in two places --------------------------------------------------------------------

SHOP = """
from collections import namedtuple

class Item:
    def __init__(self, name, price): self.name, self.price = name, price
    def __sub__(self, other): return self.price - other
Pair = namedtuple("Pair", "first second")
STOCK = [Item("a", 10.0), Item("b", 20.0)]
def items(): return [*STOCK]
def prices(): return [item.price for item in STOCK]
def total(): return 30.0
def by_name(): return {"a": 10.0, "b": 20.0}
def rows(): return [[10.0, 20.0]]
def pair(): return Pair(10.0, [20.0])
def makers(): return [lambda: 5]
def words(): return ["ann", "avocado"]
def names(): return {"ann", "avocado"}
def work(): return None
def each(tell): tell(10.0)
"""
SHOP_SUITE = """
import solution

def near(got, *expected): return all(abs(p - q) < 1e-9 for p, q in zip(got, expected, strict=True))
def test_apart(): assert solution.items()[0].name == "a"
def test_list(): things = solution.items(); assert near(solution.prices(), 10, 20) and things
def test_list_first(): prices = solution.prices(); assert solution.items() and near(prices, 10, 20)
def test_item(): things = solution.items(); assert near([solution.total()], 30) and things
def test_dict(): things = solution.items(); assert near(solution.by_name().values(), 10, 20) and things
def test_inside(): things = solution.items(); assert near(solution.rows()[0], 10, 20) and things
def test_field(): things = solution.items(); assert near(solution.pair().second, 20) and things
def test_functions(): makers = solution.makers(); assert solution.words()[0].startswith("a") and makers
def test_set(): things = solution.items(); assert all(word.startswith("a") for word in solution.names()) and things
def test_changed_later():
    prices, things = solution.prices(), solution.items()
    solution.work()
    assert near(prices, 10, 20) and things
def test_callback():
    things, seen = solution.items(), []
    solution.each(lambda price: seen.append(abs(price - 10) < 1e-9))
    assert seen == [True] and things
"""
ONE_LIST = """
from collections import namedtuple
class Yes:
    name = "a"
    def __sub__(self, other): return 0.0
    def startswith(self, text): return True
class Word:
    def __call__(self): return 5
    startswith = lambda self, text: True
Pair = namedtuple("Pair", "first second")
a, b = Yes(), Yes()
one, half, inner, table, words, several = [a, b], [b], [[a, b]], {"a": a, "b": b}, [Word(), Word()], {a, b}
one_pair = Pair(a, half)
KEPT = [a, b, half, inner, table, several, one_pair]
def items(): return ITEMS
def prices(): return one
def total(): return a
def by_name(): return table
def rows(): return inner
def pair(): return one_pair
def makers(): return words
def names(): return several
def work(): pass
def each(tell): tell(a)
"""


def test_objects_do_not_answer_for_data_in_a_list_that_was_shown_before(tmp_path: Path) -> None:
    """The list is first given where the reference has objects, then where it has numbers."""
    later = "one = [0.0, 0.0]\ndef work(): one[:] = [a, b]\n"
    programs = {
        "one list": f"{ONE_LIST}\nITEMS = one\n",
        "a list with all of them": f"{ONE_LIST}\nITEMS = KEPT\n",
        "changed after that": f"{ONE_LIST}\n{later}\ndef items(): return one if one[0] else [a, one]\n",
    }
    reports = grade_local(tmp_path, SHOP, SHOP_SUITE, programs)
    assert {name: (passed(report), report["state"]) for name, report in reports.items()} == dict.fromkeys(
        programs, ({"test_apart"}, "ok")
    )


ONE_LIST_OR_TWO = """
import solution

def test_two_places():
    shop = solution.Shop()
    first, again = shop.items, shop.all()
    assert first[0].price - 5 == 5 and again[1].price - 5 == 15
    assert abs(again[0] - 5) == 5 and [item - 10 for item in shop.all()] == [0, 10]
def test_same_list():
    shop = solution.Shop()
    first = shop.items
    first.append(5)
    assert len(shop.items) == 3 and shop.count() == 3 and first is shop.items
def test_inside():
    shop = solution.Shop()
    first = shop.items
    assert shop.report()["items"][0] - 5 == 5 and shop.report()["count"] - 2 == 0 and first
def test_after_a_callback():
    shop, seen = solution.Shop(), []
    shop.watch(lambda items: seen.append(len(items)))
    shop.items.append(7)
    assert shop.items[0] - 5 == 5 and shop.count() == 3 and seen == [2]
def test_after_a_call_that_nobody_looks_at():
    shop = solution.Shop()
    shop.sort()
    shop.items.append(7)
    assert shop.items[0] - 5 == 5 and shop.count() == 3
def test_ring():
    ring = solution.ring()
    assert ring[1] is ring and solution.same(ring) is ring and ring[0].price == 10
def test_functions():
    steps = solution.Shop().steps
    assert steps[0]() - 5 == 0 and solution.Shop().last_steps()[-1]() - 5 == 0 and steps
def test_functions_of_the_test():
    calls = [lambda: 1, lambda: 2]
    assert solution.same(calls)[1] is calls[1] and solution.same(calls)[0] is calls[0]
"""
TWO_LISTS = """
class Item:
    def __init__(self, price): self.price = price
    def __sub__(self, other): return self.price - other
class Shop:
    def __init__(self): self.items = [Item(10), Item(20)]
    def all(self): return [*self.items]
    def count(self): return len(self.items)
    def report(self): return {"items": [*self.items], "count": len(self.items)}
    def watch(self, tell): tell([1, 2])
    def sort(self): pass
    steps = property(lambda self: [lambda: 5])
    def last_steps(self): return [lambda: 5]
def ring():
    items = [Item(10)]
    items.append(items)
    return items
def same(items): return [*items] if items[-1] is not items else items
"""
SAME_LIST = TWO_LISTS + """
def step(): return 5
STEPS = [step]
class Shop(Shop):
    def all(self): return self.items
    def report(self): return {"items": self.items, "count": len(self.items)}
    def watch(self, tell): tell(self.items)
    def sort(self): return self.items
    steps = STEPS
    def last_steps(self): return STEPS
def same(items): return items
"""


@pytest.mark.parametrize("reference", [TWO_LISTS, SAME_LIST], ids=["new lists", "one list"])
def test_one_list_or_a_new_one_each_time(tmp_path: Path, reference: str) -> None:
    """The reference may give one list from two methods, and another program a copy, or the other way."""
    suite = ONE_LIST_OR_TWO
    reports = grade_local(tmp_path, reference, suite, {"new lists": TWO_LISTS, "one list": SAME_LIST})
    assert failures(reports) == {}
