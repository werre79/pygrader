"""What a test asks about a class, an object or a module itself: the submission answers, not its stand-in."""

from __future__ import annotations

from pathlib import Path

import pytest
from local_pair import grade_local, outcomes, plain_pytest

SUITE = """
import types

import pytest
import solution
from solution import Color, Point, Stack, count

def test_no_dict(): assert not hasattr(Point(1, 2), "__dict__")
def test_dict_is_refused():
    with pytest.raises(AttributeError): Point(1, 2).__dict__
def test_has_slots(): assert hasattr(Point, "__slots__")
def test_object_has_slots(): assert hasattr(Point(1, 2), "__slots__")
def test_slots(): assert sorted(Point.__slots__) == ["x", "y"]
def test_own_str(): assert Point.__str__ is not object.__str__
def test_own_repr(): assert Point.__repr__ is not object.__repr__
def test_own_eq(): assert Point.__eq__ != object.__eq__
def test_own_hash(): assert Point.__hash__ not in (None, object.__hash__)
def test_own_str_by_type(): assert type(Point(1, 2)).__str__ is not object.__str__
def test_own_init_by_type(): assert type(Stack()).__init__ is not object.__init__
def test_inherited(): assert Stack.__str__ is object.__str__ and Stack.__eq__ is object.__eq__
def test_inherited_by_type(): assert type(Stack()).__repr__ is object.__repr__ and "object at" in repr(Stack())
def test_len(): assert hasattr(Stack, "__len__")
def test_iter(): assert hasattr(Stack, "__iter__")
def test_contains(): assert getattr(Stack, "__contains__", None) is not None
def test_getitem(): assert callable(Stack.__getitem__)
def test_add(): assert hasattr(Stack, "__add__") and hasattr(Stack(), "__add__")
def test_no_sub(): assert not hasattr(Stack, "__sub__") and not hasattr(Stack(), "__sub__")
def test_called_through_the_class(): stack = Stack(); stack.push(5); assert Stack.__len__(stack) == 1
def test_replaced(monkeypatch): monkeypatch.setattr(Stack, "__len__", lambda self: 42); assert len(Stack()) == 42
def test_put_back(): assert len(Stack()) == 0
def test_dir_of_a_class(): assert {"push", "__len__"} <= set(dir(Stack))
def test_dir_of_an_object(): assert "items" in dir(Stack()) and "__dict__" not in dir(Point(1, 2))
def test_dir_of_a_module(): assert "Stack" in dir(solution) and "helper" not in dir(solution)
def test_fields(): stack = Stack(); stack.push(5); assert vars(stack) == {"items": [5]} == stack.__dict__
def test_generator(): assert isinstance(count(3), types.GeneratorType) and list(count(3)) == [0, 1, 2]
def test_names(): assert [c.name for c in Color] == ["RED", "BLUE"] and len(Color) == 2 and Color["RED"] in Color
"""
COLOR = """
import enum
class Color(enum.Enum): RED = 1; BLUE = 2
"""
STACK = """
class Stack:
    def __init__(self): self.items = []
    def push(self, item): self.items.append(item)
    def __len__(self): return len(self.items)
    def __iter__(self): return iter(self.items)
    def __contains__(self, item): return item in self.items
    def __getitem__(self, index): return self.items[index]
    def __add__(self, other): return self
def count(n): yield from range(n)
"""
PROGRAMS = {
    "written": COLOR + STACK + """
class Point:
    __slots__ = ("x", "y")
    def __init__(self, x, y): self.x, self.y = x, y
    def __repr__(self): return f"Point({self.x}, {self.y})"
    __str__ = __repr__
    def __eq__(self, other): return (self.x, self.y) == (other.x, other.y)
    def __hash__(self): return hash((self.x, self.y))
""",
    "generated": COLOR + STACK + """
from dataclasses import dataclass
@dataclass(slots=True, unsafe_hash=True)
class Point:
    x: int
    y: int
    def __str__(self): return "a point"
""",
    "nothing": COLOR + """
helper = []
class Point:
    def __init__(self, x, y): self.x, self.y = x, y
class Stack:
    def push(self, item): self.last = item
    def __sub__(self, other): return self
def count(n): return iter(range(n))
""",
}  # fmt: skip


@pytest.mark.parametrize("reference", ["written", "generated"])
def test_questions_about_a_class_have_the_same_answers_as_in_plain_pytest(tmp_path: Path, reference: str) -> None:
    reports = grade_local(tmp_path, PROGRAMS[reference], SUITE, PROGRAMS)
    for number, (name, report) in enumerate(reports.items()):
        assert outcomes(report) == plain_pytest(tmp_path / f"program{number}", tmp_path / "suite"), name
