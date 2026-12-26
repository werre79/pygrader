"""What a test and a submission hand to each other stays the same thing on the way there and back."""

from __future__ import annotations

from pathlib import Path

from local_pair import grade_local, outcomes, plain_pytest

# ---- values that the submission builds on int, str, dict, ... -----------------------------------

PLAIN = """
from collections import OrderedDict, deque

ROCK, PAPER, SCISSORS = 0, 1, 2
def winner(a, b): return (a - b) % 3
def best_against(move): return (move + 1) % 3

def load(text): return [dict(zip(("name", "mark"), line.split(","))) for line in text.splitlines()]
def passed(row): return int(row["mark"]) >= 60

def inventory(): return {}
def put(goods, name, number): goods[name] = goods.get(name, 0) + number
def total(goods): return sum(goods.values())

_cart = []
def cart(): return _cart
def buy(thing): _cart.append(thing)

def start(): return "idle"
def step(state, event): return {("idle", "coin"): "ready", ("ready", "push"): "idle"}[state, event]

def celsius(degrees): return float(degrees)
def fahrenheit(degrees): return degrees * 9 / 5 + 32
def vector(*parts): return parts
def norm(vector): return sum(part * part for part in vector) ** 0.5
def colours(*names): return frozenset(names)
def mixed(colours): return len(colours) > 1

def settings(): return {"size": 5}
def size(settings): return settings["size"]
def line(*people): return deque(people)
def serve(line): return line.popleft()

_recent = OrderedDict()
def visit(page): _recent[page] = True; _recent.move_to_end(page)
def recent(): return _recent
"""
CLASSES = """
from collections import OrderedDict, UserDict, UserList, deque
from enum import Enum, IntEnum

class Move(IntEnum):
    ROCK = 0
    PAPER = 1
    SCISSORS = 2
    @property
    def stronger(self): return Move((self + 1) % 3)
ROCK, PAPER, SCISSORS = Move
def winner(a, b): return 0 if a is b else 1 if b.stronger is a else 2
def best_against(move): return move.stronger

class Row(dict):
    @property
    def ok(self): return int(self["mark"]) >= 60
def load(text): return [Row(zip(("name", "mark"), line.split(","))) for line in text.splitlines()]
def passed(row): return row.ok

class Inventory(dict):
    def __iter__(self): return iter(sorted(self.keys()))
    def put(self, name, number): self[name] = self.get(name, 0) + number
    def total(self): return sum(self.values())
def inventory(): return Inventory()
def put(goods, name, number): goods.put(name, number)
def total(goods): return goods.total()

class Cart(list):
    def buy(self, thing): self.append(thing)
_cart = Cart()
def cart(): return _cart
def buy(thing): _cart.buy(thing)

class State(str, Enum):
    IDLE = "idle"
    READY = "ready"
def start(): return State.IDLE
def step(state, event):
    if state is State.IDLE and event == "coin": return State.READY
    if state.name == "READY" and event == "push": return State.IDLE
    raise KeyError(event)

class Celsius(float):
    def fahrenheit(self): return float(self) * 9 / 5 + 32
def celsius(degrees): return Celsius(degrees)
def fahrenheit(degrees): return degrees.fahrenheit()

class Vector(tuple):
    def norm(self): return sum(part * part for part in self) ** 0.5
def vector(*parts): return Vector(parts)
def norm(vector): return vector.norm()

class Colours(frozenset):
    def mixed(self): return len(self) > 1
def colours(*names): return Colours(names)
def mixed(colours): return colours.mixed()

class Settings(UserDict):
    def size(self): return self["size"]
def settings(): return Settings(size=5)
def size(settings): return settings.size()

class Line(deque):
    def serve(self): return self.popleft()
def line(*people): return Line(people)
def serve(line): return line.serve()

class Recent(OrderedDict):
    def visit(self, page): self[page] = True; self.move_to_end(page)
_recent = Recent()
def visit(page): _recent.visit(page)
def recent(): return _recent
"""
GIVEN_BACK = """
from collections import deque

import solution
from solution import cart, buy, celsius, colours, fahrenheit, inventory, line, load, mixed, norm, passed
from solution import put, recent, serve, settings, size, start, step, total, vector, visit

ROWS = "Ann,90\\nBob,40"

def test_constants():
    assert (solution.ROCK, solution.PAPER) == (0, 1)
    assert solution.winner(solution.ROCK, solution.ROCK) == 0
    assert solution.winner(solution.PAPER, solution.ROCK) == 1
    assert solution.winner(solution.best_against(solution.ROCK), solution.ROCK) == 1
def test_rows():
    assert load(ROWS) == [{"name": "Ann", "mark": "90"}, {"name": "Bob", "mark": "40"}]
    assert [row["name"] for row in load(ROWS) if passed(row)] == ["Ann"]
    assert not passed(sorted(load(ROWS), key=lambda row: row["mark"])[0])
def test_a_dict_changed_there():
    goods = inventory()
    put(goods, "pear", 3); put(goods, "apple", 2); put(goods, "pear", 1)
    assert goods == {"apple": 2, "pear": 4} and total(goods) == 6
def test_a_dict_changed_here():
    goods = inventory()
    goods["pear"] = 7
    assert total(goods) == 7
def test_a_list_seen_again():
    mine = cart()
    buy("milk")
    assert mine == ["milk"] and cart() is mine
def test_states():
    state = step(start(), "coin")
    assert state == "ready" and state.startswith("rea")
    assert step(state, "push") == "idle"
def test_numbers(): assert celsius(100) + 1 == 101 and fahrenheit(celsius(100)) == 212
def test_tuples(): assert vector(3, 4) == (3, 4) and norm(vector(3, 4)) == 5
def test_sets(): assert colours("red") == {"red"} and mixed(colours("red", "blue"))
def test_settings():
    chosen = settings()
    assert size(chosen) == 5
    chosen["size"] = 6
    assert size(chosen) == 6
def test_queue():
    people = line("Ann", "Bob")
    assert people == deque(["Ann", "Bob"]) and serve(people) == "Ann" and list(people) == ["Bob"]
def test_order():
    for page in "abca": visit(page)
    assert list(recent()) == ["b", "c", "a"]
    visit("b")
    assert list(recent()) == ["c", "a", "b"]
"""


def test_a_class_built_on_plain_data_works_in_place_of_it(tmp_path: Path) -> None:
    """The tests see plain data; the submission gets its own object back, with its methods."""
    report = grade_local(tmp_path, PLAIN, GIVEN_BACK, {"classes": CLASSES})["classes"]
    failed = {test["name"]: test["message"] for test in report["tests"] if test["outcome"] != "passed"}
    assert failed == {}
    assert outcomes(report) == plain_pytest(tmp_path / "program0", tmp_path / "suite")
