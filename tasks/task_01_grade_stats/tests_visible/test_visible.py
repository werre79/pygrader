import pytest
from solution import summarize_grades


def test_basic_summary() -> None:
    res = summarize_grades([100, 80, 60, 40])
    assert res["count"] == 4
    assert res["average"] == pytest.approx(70.0)
    assert res["min"] == 40
    assert res["max"] == 100
    assert res["passed"] == 3


def test_single_grade() -> None:
    res = summarize_grades([75])
    assert res["count"] == 1
    assert res["average"] == pytest.approx(75.0)
    assert res["min"] == 75
    assert res["max"] == 75
    assert res["passed"] == 1


def test_all_failing() -> None:
    res = summarize_grades([0, 25, 59])
    assert res["count"] == 3
    assert res["average"] == pytest.approx(28.0)
    assert res["min"] == 0
    assert res["max"] == 59
    assert res["passed"] == 0
