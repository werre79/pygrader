import importlib

import pytest
from calc import evaluate_records


def test_package_submodules_and_float_average() -> None:
    parser_mod = importlib.import_module("calc.parser")
    metrics_mod = importlib.import_module("calc.metrics")
    assert parser_mod is not None
    assert metrics_mod is not None

    res = evaluate_records(["A:70", "B:71", "C:73"])
    assert res["count"] == 3
    assert res["average"] == pytest.approx(71.3333333, abs=1e-4)
    assert res["min"] == pytest.approx(70.0)
    assert res["max"] == pytest.approx(73.0)


def test_malformed_lines_raise_value_error() -> None:
    for bad in [["no_colon"], [":80"], ["Ivan:abc"], ["Ivan:105"], ["Ivan:-1"]]:
        with pytest.raises(ValueError):
            evaluate_records(bad)


def test_empty_records_raise_value_error() -> None:
    with pytest.raises(ValueError):
        evaluate_records([])
    with pytest.raises(ValueError):
        evaluate_records(["   ", ""])
