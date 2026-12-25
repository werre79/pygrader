import copy
import importlib
import io
import json
import math
import unittest
from collections import Counter, deque
from datetime import date
from decimal import Decimal
from fractions import Fraction
from itertools import islice

import pytest
import solution
import solution as s
from solution import *  # noqa: F403
from solution import Account, BankError, InsufficientFunds, Point, Stack, Vector


def test_in_place_sort():
    nums = [3, 1, 2]
    assert solution.bubble_sort(nums) is None
    assert nums == [1, 2, 3]


def test_in_place_sort_of_rows_keeps_row_identity():
    a, b, c = [3, "c"], [1, "a"], [2, "b"]
    rows = [a, b, c]
    expected = sorted(rows)
    solution.sort_rows(rows)
    assert rows == expected
    assert rows[0] is b and rows[2] is a
    assert a == [3, "c"]


def test_returned_argument_is_the_same_list():
    target = [1]
    assert solution.add_item(2, target) is target
    assert target == [1, 2]
    fresh = solution.copy_and_add(3, target)
    assert fresh == [1, 2, 3] and fresh is not target and target == [1, 2]


def test_nested_dict_set_deque_changes():
    m = [[1, 2], [3, 4]]
    row = m[1]
    solution.transpose_in_place(m)
    assert m == [[1, 3], [2, 4]] and m[1] is row
    stock = {"a": 1}
    solution.update_stock(stock, "b", 5)
    solution.update_stock(stock, "a", -1)
    assert stock == {"b": 5}
    tags = {"x"}
    solution.add_tag(tags, "y")
    assert tags == {"x", "y"}
    dq = deque([1, 2, 3])
    solution.rotate(dq)
    assert list(dq) == [3, 1, 2]


def test_argument_changed_before_the_error():
    items = []
    with pytest.raises(RuntimeError, match="stopped"):
        solution.fill_then_fail(items)
    assert items == ["half"]


def test_plain_types_round_trip():
    v = solution.many_types()
    assert v["big"] == 2**200 and v["float"] == 0.1 and math.isnan(v["nan"]) and v["inf"] == -math.inf
    assert v["bool"] is True and v["none"] is None and v["str"] == "Привіт\n\u0000\ud800" and v["bytes"] == b"\x00\xff"
    assert v["tuple"] == (1, (2, 3)) and v["set"] == {1, 2} and v["fs"] == frozenset({3}) and v["complex"] == 1 + 2j
    assert v["dec"] == Decimal("1.10") and v["frac"] == Fraction(1, 3) and v["date"] == date(2026, 12, 25)
    assert v["delta"].total_seconds() == 86405 and str(v["path"]) == "/a/b" and v["range"] == range(3)
    assert v[5] == "int key" and v[(1, 2)] == "tuple key"
    assert type(v["int"]) is int and isinstance(v["tuple"], tuple)


def test_standard_containers():
    assert solution.word_count("a b a") == Counter(a=2, b=1)
    assert solution.word_count("a b a").most_common(1) == [("a", 2)]
    assert solution.group(["ab", "ac", "b"]) == {"a": ["ab", "ac"], "b": ["b"]}
    assert list(solution.ordered([("z", 1), ("a", 2)])) == ["z", "a"]
    assert solution.last_n(range(5), 2) == deque([3, 4])
    assert sorted(solution.keys_view({"b": 1, "a": 2})) == ["a", "b"]


def test_generators():
    assert list(solution.countdown(3)) == [3, 2, 1]
    assert list(islice(solution.fib(), 8)) == [0, 1, 1, 2, 3, 5, 8, 13]
    g = solution.countdown(2)
    assert next(g) == 2 and next(g) == 1
    with pytest.raises(StopIteration):
        next(g)
    assert list(solution.squares([1, 2, 3])) == [1, 4, 9]


def test_functions_as_arguments():
    assert solution.bisect(lambda x: x * x - 2, 0, 2) == pytest.approx(math.sqrt(2))
    assert solution.bisect(math.cos, 0, 3) == pytest.approx(math.pi / 2)
    assert solution.apply_all([abs, str, lambda x: x + 1], -5) == [5, "-5", -4]
    seen = []
    assert solution.my_filter(lambda i: seen.append(i) or i > 1, [1, 2, 3]) == [2, 3]
    assert seen == [1, 2, 3]
    assert solution.total(x for x in range(5)) == 10


def test_error_inside_a_test_function_comes_back():
    def broken():
        raise LookupError("mine")

    with pytest.raises(LookupError, match="mine"):
        solution.apply_all([lambda x: broken()], 1)

    def flaky():
        raise ValueError("again")

    assert solution.retry(flaky, 3) == "gave up"


def test_closures_and_decorators():
    add5 = solution.make_adder(5)
    assert add5(1) == 6 and callable(add5)
    tick = solution.make_counter()
    assert [tick(), tick()] == [1, 2]


def test_decorator_output(capsys):
    @solution.logged
    def f(a, b=1):
        """Adds."""
        return a + b

    assert f(1, b=2) == 3
    assert capsys.readouterr().out == "call f\n"
    assert f.__name__ == "f" and f.__doc__ == "Adds."


def test_print(capsys):
    solution.greet("Олено")
    captured = capsys.readouterr()
    assert captured.out == "Вітаю, Олено!\n" and captured.err == "warn\n"


def test_input_through_monkeypatch(monkeypatch, capsys):
    answers = iter(["Ann", "20"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert solution.ask_age() == 20
    assert "Ann is 20" in capsys.readouterr().out


def test_input_through_stdin(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("Bob\n7\n"))
    assert solution.ask_age() == 7
    assert capsys.readouterr().out == "Name: Age: Bob is 7\n"
    monkeypatch.setattr("sys.stdin", io.StringIO("1\n2\n\n3\n"))
    assert solution.read_numbers() == [1, 2, 3]


def test_files(tmp_path):
    data = tmp_path / "in.txt"
    data.write_text("1\n2\n6\n", encoding="utf-8")
    assert solution.average_from_file(data) == 3
    assert solution.average_from_file(str(data)) == 3
    out = tmp_path / "sub" / "out.json"
    out.parent.mkdir()
    solution.save_report(out, [{"ім'я": 1}])
    assert json.loads(out.read_text(encoding="utf-8")) == [{"ім'я": 1}]
    solution.append_line(data, "9")
    assert data.read_text(encoding="utf-8").splitlines()[-1] == "9"
    with pytest.raises(FileNotFoundError):
        solution.average_from_file(tmp_path / "nope.txt")


def test_relative_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    solution.save_here()
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "done"


def test_exceptions():
    with pytest.raises(ZeroDivisionError):
        solution.average_from_file("/dev/null")
    with pytest.raises(json.JSONDecodeError):
        solution.parse("{")
    with pytest.raises(ValueError):
        solution.parse("{")
    with pytest.raises(SystemExit) as stop:
        solution.quit_now()
    assert stop.value.code == 3
    with pytest.raises(RecursionError):
        solution.recurse(0)
    with pytest.raises(TypeError):
        solution.make_adder()


def test_own_exceptions():
    acc = Account("Ann", 10)
    with pytest.raises(InsufficientFunds, match="need 50, have 10") as info:
        acc.withdraw(50)
    assert info.value.amount == 50 and info.value.balance == 10
    with pytest.raises(BankError):
        acc.withdraw(50)
    with pytest.raises(solution.NegativeAmount):
        acc.deposit(-1)
    with pytest.raises(ValueError):
        acc.deposit(0)
    assert issubclass(InsufficientFunds, BankError) and issubclass(BankError, Exception)


def test_class_basics(capsys):
    acc = Account("Ann")
    assert acc.balance == 0 and acc.owner == "Ann" and Account.bank == "PG" and acc.bank == "PG"
    acc.deposit(500).deposit(700)
    assert acc.balance == 1200 and acc.rich is True and acc.history == [("in", 500), ("in", 700)]
    assert str(acc) == "Ann: 1200" and repr(acc) == "Account('Ann', 1200)" and f"{acc}" == "Ann: 1200"
    acc.owner = "Eve"
    assert acc.owner == "Eve" and hasattr(acc, "owner") and not hasattr(acc, "nothing")
    with pytest.raises(AttributeError):
        _ = acc.nothing
    other = Account.from_string("Bob:7")
    assert other.balance == 7 and Account.valid(3) and not Account.valid(-3)
    print(acc)
    assert capsys.readouterr().out == "Eve: 1200\n"
    assert isinstance(acc, Account) and not isinstance(acc, Stack) and not isinstance(5, Account)


def test_inheritance():
    sav = solution.Savings("Kim", 100)
    sav.add_interest(0.05)
    assert sav.balance == 105.0 and isinstance(sav, Account) and issubclass(solution.Savings, Account)


def test_container_class():
    st = Stack()
    assert not st and len(st) == 0
    st.push(1)
    st.push("two")
    assert len(st) == 2 and st and "two" in st and 5 not in st and st[0] == 1 and list(st) == ["two", 1]
    st[0] = 9
    assert st[0] == 9 and st.pop() == "two"
    st.pop()
    with pytest.raises(IndexError):
        st.pop()
    assert [x for x in Stack([1, 2])] == [2, 1]


def test_operators():
    a, b = Vector(1, 2), Vector(3, 4)
    c = a + b
    assert c == Vector(4, 6) and c != a and (c.x, c.y) == (4, 6)
    assert a * 3 == Vector(3, 6) and 3 * a == Vector(3, 6) and -a == Vector(-1, -2)
    assert abs(b) == 5 and a < b and max(a, b) is b and sorted([b, a])[0] is a
    a += b
    assert (a.x, a.y) == (4, 6)
    assert len({Vector(1, 1), Vector(1, 1), Vector(2, 1)}) == 2
    assert repr(b) == "Vector(3, 4)"


def test_dataclass_enum_namedtuple():
    items = solution.build_items()
    assert [i.name for i in items] == ["pen", "cup"] and items[1].tags == ["kitchen"]
    assert items[0] == solution.Item("pen", 5.0)
    assert solution.favourite() == solution.Color.BLUE and solution.Color.BLUE.value == "b"
    assert solution.favourite() is solution.Color.BLUE and solution.Color("r").name == "RED"
    assert solution.Level.HIGH > solution.Level.LOW and solution.Level.HIGH == 2
    p = solution.midpoint(Point(0, 0), Point(2, 4))
    assert p == (1, 2) and p.y == 2 and isinstance(p, Point) and Point(5).y == 0


def test_enum_class_is_iterable():
    assert [c.name for c in solution.Color] == ["RED", "BLUE"] and len(solution.Color) == 2
    assert solution.Color["BLUE"].value == "b" and solution.Color.RED in solution.Color


def test_text_enum_is_a_key():
    assert solution.Suit.HEARTS == "hearts" and {"hearts": 1, "spades": 2}[solution.Suit.SPADES] == 2
    assert {solution.Suit.HEARTS: 1}["hearts"] == 1


def test_function_attributes_and_generator_methods():
    assert solution.fact(5) == 120 and solution.fact.cache_info().misses == 6
    avg = solution.averager()
    next(avg)
    assert avg.send(10) == 10 and avg.send(20) == 15


def test_context_manager():
    m = solution.Managed([])
    with m as inner:
        assert inner is m
    assert m.log == ["enter", "exit"]
    with solution.Managed([]) as q:
        raise KeyError("k")
    assert q.log[-1] == "error KeyError 'k'"
    with pytest.raises(ValueError):
        with solution.Managed([]):
            raise ValueError("v")


def test_linked_objects():
    head = solution.build_list([1, 2, 3])
    assert head.value == 1 and head.next.next.value == 3 and head.next.next.next is None
    seen = []
    solution.visit(head, lambda node: seen.append(node.value))
    assert seen == [1, 2, 3]


def test_types_as_values():
    assert solution.to_type("5", int) == 5 and solution.kind_of(3.0) is float
    assert solution.safe_div(1, 0) is None and solution.LIMIT == 10


def test_replace_a_student_function(monkeypatch):
    monkeypatch.setattr(solution, "helper", lambda: 41)
    assert solution.uses_helper() == 42
    monkeypatch.undo()
    assert solution.uses_helper() == 2


def test_import_styles():
    assert s.LIMIT == LIMIT  # noqa: F405
    assert importlib.import_module("solution").helper() == 1
    with pytest.raises(ImportError):
        importlib.import_module("solution.nothing")
    with pytest.raises(ImportError):
        from solution import does_not_exist  # noqa: F401


@pytest.mark.parametrize(("n", "want"), [(1, [1]), (3, [3, 2, 1])])
def test_parametrized(n, want):
    assert list(solution.countdown(n)) == want


@pytest.fixture
def account():
    return Account("Fix", 5)


def test_fixture_object(account):
    account.deposit(5)
    assert account.balance == 10


class TestUnittestStyle(unittest.TestCase):
    def setUp(self):
        self.stack = Stack([1])

    def test_len(self):
        self.assertEqual(len(self.stack), 1)
        self.assertIn(1, self.stack)

    def test_raises(self):
        with self.assertRaises(ValueError):
            solution.parse("nope")
