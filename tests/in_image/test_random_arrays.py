"""Arrays and tables in a description of data: what is shown to a student gives the same data again.

Runs inside the image, see ``test_libraries_integration.py``.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pygrader_random import Block, Case, LineError, case_size, examples

NUMPY = """
arrays(floats(-9, 9), 3, 3) + 50 * np.eye(3)
arrays(integers(0, 9), integers(0, 3), 2)
arrays(integers(0, 9), (2, 2))
arrays(booleans(), 0, integers(0, 4))
arrays(texts("ab", 1, 3), 4)
arrays(integers(0, 9), 4).astype("float32")
arrays(one_of(1.5, float("nan"), float("inf")), 2)
np.arange(integers(1, 9))
np.random.rand(2)
np.array(floats(0, 1))
arrays(integers(1, 9), 3)[0]
one_of(np.sin, np.linalg.norm, np.int8)
lists(arrays(integers(0, 9), 2), 1, 3)
"""
PANDAS = """
pd.DataFrame({"city": lists(one_of("Львів", "Київ"), 3), "price": lists(one_of(1.5, float("nan")), 3)})
pd.DataFrame({"n": lists(integers(0, 9), 2)}, index=["a", "b"])
pd.DataFrame({"n": lists(integers(0, 9), 0, 3)})[["n"]]
pd.DataFrame({"day": pd.to_datetime(lists(one_of("2026-01-05", "2026-02-01"), 2))})
pd.Series(lists(floats(0, 5), 1, 5))
pd.Series(lists(integers(0, 9), 2), index=["x", "y"])
pd.Timestamp(2026, 1, integers(1, 28))
one_of(pd.NA, 1)
"""


def _cases(text: str) -> tuple[Block, list[Case]]:
    block = Block(text, ["f"], 1)
    return block, list(itertools.islice(examples(block, "seed"), 100))


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and repr(a.tolist()) == repr(b.tolist())
    if isinstance(a, (pd.DataFrame, pd.Series)):
        return a.equals(b) and a.index.equals(b.index)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(_same, a, b))
    return type(a) is type(b) and (a is b or bool(a == b))


@pytest.mark.parametrize("word", [*NUMPY.strip().split("\n"), *PANDAS.strip().split("\n")])
def test_arrays_and_tables(word: str) -> None:
    block, cases = _cases(f"f({word})")
    assert len(cases) > 1
    for case in cases:
        [value] = case["steps"][0][1].values()
        shown = block.show(case)
        assert _same(eval(shown, {"f": lambda x: x, "np": np, "pd": pd}), value), shown
        assert case_size(case) > 6


def test_data_of_every_example_is_its_own() -> None:
    _block, cases = _cases("base = np.zeros(2)\nm = arrays(integers(0, 9), 2)\nm[0] = 5\nk = one_of(base, base)\nf(m, k, m)")
    arrays = [value for case in cases for value in case["data"].values()]
    assert len(set(map(id, arrays))) == len(arrays) == 2 * len(cases)
    assert {case["data"]["m"][0] for case in cases} == {5}


def test_empty_array_is_of_the_same_kind() -> None:
    """``values[positions]`` works also when there are no positions."""
    for word, kind in (("integers(0, 9)", "i"), ("floats(0, 9)", "f"), ("booleans()", "b"), ("texts('ab', 1)", "U")):
        [case] = _cases(f"f(arrays({word}, 0, 2))")[1]
        [value] = case["steps"][0][1].values()
        assert value.shape == (0, 2) and value.dtype.kind == kind


def test_name_of_an_array() -> None:
    block, [case] = _cases("m = arrays(one_of([1]), 2)\nn = len(m)\nf(m) @ m + n")
    assert block.show(case) == "m = np.array([1, 1])\nf(m) @ m + 2"


def test_big_arrays() -> None:
    _block, cases = _cases("f(arrays(integers(0, 9), 100, 100))")
    assert len(cases) == 100  # numpy shows only the ends of such an array, so all would look the same
    with pytest.raises(LineError, match="10 000"):
        _cases("f(arrays(integers(0, 9), 101, 100))")
