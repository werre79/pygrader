import pytest
from solution import summarize_grades


def test_boundary_pass_and_floating_average() -> None:
    res = summarize_grades([59.5, 60.0, 70.0])
    assert res["count"] == 3
    assert res["average"] == pytest.approx(63.1666667, abs=1e-4)
    assert res["min"] == pytest.approx(59.5)
    assert res["max"] == pytest.approx(70.0)
    assert res["passed"] == 2


def test_empty_list_raises_value_error() -> None:
    with pytest.raises(ValueError):
        summarize_grades([])


def test_out_of_bounds_raises_value_error() -> None:
    with pytest.raises(ValueError):
        summarize_grades([-1, 80])
    with pytest.raises(ValueError):
        summarize_grades([50, 101])
