"""Patterns where copies of the data on both sides would hide a mistake."""
import copy
import random
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Sized
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import solution


def test_grid_rows_are_separate_lists():
    grid = solution.make_grid(2, 3)
    grid[0][0] = 7
    assert grid == [[7, 0, 0], [0, 0, 0]]


def test_generator_gives_a_new_list_each_time():
    assert list(solution.rows_so_far(3)) == [[0], [0, 1], [0, 1, 2]]


def test_items_returns_a_copy():
    basket = solution.Basket(["a"])
    basket.items().append("b")
    taken = basket.items()
    taken.clear()
    assert basket.size() == 1


def test_constructor_copies_its_argument():
    data = ["a"]
    basket = solution.Basket(data)
    data.append("b")
    assert basket.size() == 1
    basket.add("c")
    assert data == ["a", "b"]


def test_default_argument_is_not_shared():
    first, second = solution.Basket(), solution.Basket()
    first.add(1)
    assert second.items() == []


def test_unsubscribe():
    emitter, seen, other = solution.Emitter(), [], Mock()
    emitter.on(seen.append)
    emitter.on(other)
    emitter.fire(1)
    emitter.off(seen.append)
    emitter.fire(2)
    assert seen == [1] and other.call_count == 2


def test_dice_with_a_replaced_randint(monkeypatch):
    monkeypatch.setattr(random, "randint", lambda a, b: b)
    assert solution.roll() == 6
    monkeypatch.undo()
    assert {solution.roll() for _ in range(200)} == {1, 2, 3, 4, 5, 6}


def test_dice_with_a_seed():
    random.seed(5)
    expected = [random.randint(1, 6) for _ in range(5)]
    random.seed(5)
    assert [solution.roll() for _ in range(5)] == expected


@pytest.mark.parametrize("target", ["random.randint", "solution.random.randint"])
def test_guess_the_number(monkeypatch, capsys, target):
    answers = iter(["50", "25", "42"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    with patch(target, return_value=42):
        assert solution.guess_number() == 3
    assert capsys.readouterr().out == "less\nmore\nyes\n"


def test_missing_file_is_named_in_the_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="nofile.txt"):
        solution.first_line(tmp_path / "nofile.txt")


def test_named_temporary_file_and_relative_path(tmp_path, monkeypatch):
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
        file.write("one\ntwo\n")
        file.flush()
        assert solution.first_line(file.name) == "one"
    monkeypatch.chdir(tmp_path)
    Path("rel.txt").write_text("three\n")
    assert solution.first_line("rel.txt") == "three"


def test_calls_from_threads():
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(solution.make_grid, range(20), [2] * 20)) == [[[0, 0]] * n for n in range(20)]
    assert solution.parallel_squares([1, 2, 3]) == [1, 4, 9]


def test_docstring_and_protocols():
    assert "basket" in solution.Basket.__doc__ and solution.make_grid.__doc__ is None
    basket = solution.Basket()
    assert not isinstance(basket, Iterable) and not isinstance(basket, Sized) and not callable(basket)
    assert isinstance(solution.roll, Callable)
    assert type(basket).__name__ == "Basket"


def test_dict_keys_behave_like_a_set():
    assert solution.letters("noon") == {"n", "o"} and len(solution.letters("noon")) == 2


def test_same_list_passed_twice():
    data = [3, 1, 2]
    for _ in range(3):
        solution.bubble_sort(data)
    assert data == [1, 2, 3]


DATA = Path(__file__).parent / "samples" / "grades.csv"


def test_data_file_next_to_the_tests(monkeypatch):
    assert solution.first_line(DATA).strip() == "Ann,90"
    assert solution.first_line(path=str(DATA)).strip() == "Ann,90"
    monkeypatch.chdir(DATA.parent)
    assert solution.first_line("grades.csv").strip() == "Ann,90"


def test_copy_of_a_data_file(tmp_path):
    copy = tmp_path / "grades.csv"
    shutil.copy(DATA, copy)
    assert solution.first_line(copy).strip() == DATA.read_text().split()[0]


def test_subtests(subtests):
    for n, want in [(3, 6), (4, 24)]:
        with subtests.test(n=n):
            assert solution.fact(n) == want


def test_defaultdict_keeps_its_default():
    groups = solution.group(["ab", "b"])
    assert groups["z"] == [] and set(groups) == {"a", "b", "z"}


def test_generator_is_its_own_iterator():
    numbers = solution.fib()
    assert iter(numbers) is numbers


def test_exception_keeps_its_cause():
    with pytest.raises(solution.BankError, match="bad price") as caught:
        solution.parse_price("free")
    assert isinstance(caught.value.__cause__, ValueError)


def test_stopwatch_with_a_fake_clock(monkeypatch):
    ticks = iter([10.0, 12.5])
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks))
    assert solution.Stopwatch().stop() == 2.5


def test_українські_назви():
    assert solution.середнє([1, 3]) == {"середнє": 2}
    assert solution.first_line(DATA.with_name("оцінки.csv")) == "Оля,90"


def test_print_replaced_by_a_mock(capsys):
    with patch("builtins.print") as printed:
        solution.greet("Оля")
    assert printed.call_args_list[0].args == ("Вітаю, Оля!",)
    solution.greet("Ann")
    assert capsys.readouterr().out == "Вітаю, Ann!\n" and printed.call_count == 2


def test_fixture_of_conftest(rich):
    rich.withdraw(1)
    assert rich.balance == 999


def test_helper_imported_while_running():
    from helpers import near

    assert near(solution.LIMIT / 3, 3.3333333)


def test_error_of_the_submission_inside_its_with_block():
    with solution.Shop() as shop:
        shop.buy(5, 3)
    assert shop.errors[0].need == 5 and str(shop.errors[0]) == "need 5, have 3"
    with pytest.raises(KeyError):
        with shop:
            raise KeyError("k")
    assert [type(error).__name__ for error in shop.errors] == ["NotEnough", "KeyError"]


def test_errors_as_values():
    assert solution.describe_error(ValueError("bad")) == "ValueError: bad"
    assert solution.describe_error(solution.NotEnough(2, 1)) == "NotEnough: need 2, have 1"
    with pytest.raises(solution.NotEnough) as caught:
        solution.Shop().buy(4, 3)
    assert solution.describe_error(caught.value) == "NotEnough: need 4, have 3"
    error = solution.attempt(lambda: 1 / 0, ZeroDivisionError)
    assert isinstance(error, ZeroDivisionError) and str(error) == "division by zero"


def test_own_error_with_its_methods():
    error = solution.NotEnough(5, have=2)
    assert (error.need, error.have, error.missing) == (5, 2, 3) and str(error) == "need 5, have 2"
    assert error.advice("Ann") == "Ann, bring 3 more" and not hasattr(error, "other")
    assert isinstance(error, solution.NotEnough) and error.args == ("need 5, have 2",)
    with pytest.raises(TypeError):
        solution.NotEnough()
    with pytest.raises(solution.NotEnough) as caught:
        solution.Shop().buy(9, 1)
    assert caught.value.missing == 8 and caught.value.advice("Bob") == "Bob, bring 8 more"


def test_own_error_raised_by_a_callback():
    def fail():
        raise solution.NotEnough(1)

    error = solution.attempt(fail, solution.NotEnough)
    assert error.missing == 1
    with pytest.raises(solution.NotEnough, match="need 1, have 0"):
        solution.attempt(fail, KeyError)
    assert solution.attempt(lambda: {}["k"], KeyError).args == ("k",)


def test_error_class_of_the_tests():
    class Mine(Exception):
        pass

    def fail():
        raise Mine("x")

    error = solution.attempt(fail, KeyError, Mine)
    assert type(error) is Mine and str(error) == "x"


def test_message_to_its_end():
    with pytest.raises(solution.NotEnough, match=r"^need 2, have 1$"):
        solution.Shop().buy(2, 1)


def test_class_built_on_a_plain_type():
    shelf = solution.Shelf(["tea", "coffee"])
    assert shelf.tallest() == "coffee" and shelf == ["tea", "coffee"]
    assert isinstance(shelf, list) and issubclass(solution.Shelf, list) and isinstance(solution.Suit.HEARTS, str)
    assert not isinstance(shelf, dict) and not issubclass(solution.Shelf, dict)
    assert solution.Shelf, "a class is true, although it has __len__"


def test_own_mapping():
    settings = solution.Settings(lang="uk", size=3)
    assert settings == {"lang": "uk", "size": 3} and settings != {} and dict(settings)["size"] == 3
    assert "lang" in settings and settings.get("none", 5) == 5 and sorted(settings.keys()) == ["lang", "size"]


def test_copies_of_an_object():
    box = solution.Settings(tags=["a"])
    same, separate = copy.copy(box), copy.deepcopy(box)
    box.values["tags"].append("b")
    assert (same["tags"], separate["tags"]) == (["a", "b"], ["a"])
    func = solution.fact
    assert copy.copy(func) is func and copy.deepcopy([func]) == [func]
