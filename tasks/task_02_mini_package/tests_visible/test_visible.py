import pytest
from calc import evaluate_records


def test_evaluate_basic_records() -> None:
    res = evaluate_records(["Ivan:80", "Olena:90", "Taras:70"])
    assert res["count"] == 3
    assert res["average"] == pytest.approx(80.0)
    assert res["min"] == pytest.approx(70.0)
    assert res["max"] == pytest.approx(90.0)


def test_evaluate_whitespace_and_blank_lines() -> None:
    res = evaluate_records(["  Anna : 95 ", "", "  Bohdan:65.5  ", "   "])
    assert res["count"] == 2
    assert res["average"] == pytest.approx(80.25)
    assert res["min"] == pytest.approx(65.5)
    assert res["max"] == pytest.approx(95.0)
