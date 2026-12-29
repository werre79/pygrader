"""Checks with random data in tasks with numpy and pandas: through the judge and the program.

Runs inside the image, see ``test_libraries_integration.py``. The two programs are plain processes here.
"""

from __future__ import annotations

from pathlib import Path

from local_pair import Trial

ARRAYS = """
scaled(arrays(floats(-9, 9), integers(0, 5)))

solve(arrays(floats(-9, 9), 3, 3) + 50 * np.eye(3), arrays(floats(-9, 9), 3))

evens(arrays(integers(0, 9), integers(0, 6)))

clip(arrays(integers(-9, 9), 4))

total(arrays(integers(0, 9), integers(1, 3), 2))

parts(arrays(integers(0, 9), integers(1, 5)))

prices(pd.DataFrame({"city": lists(one_of("Львів", "Київ"), 4), "price": lists(integers(0, 9), 4)}))
"""
REFERENCE = """
import numpy as np
def scaled(a): return a * 0.1
def solve(a, b): return np.linalg.solve(a, b)
def evens(a): return a[a % 2 == 0]
def clip(a): a[a < 0] = 0
def total(a): return a.sum(axis=0)
def parts(a): return a.min(), a.max(), a.mean()
def prices(df): return df.groupby("city")["price"].sum()
"""


def test_other_right_programs(tmp_path: Path) -> None:
    trial = Trial(tmp_path, ARRAYS, REFERENCE, libraries=("numpy", "pandas"))
    assert [result["wrong"] for result in trial.again["random"].values()] == [0] * 7
    other = """
import numpy
def scaled(a): return [x / 10 for x in a]
def solve(a, b): return numpy.linalg.inv(a) @ b
def evens(a): yield from (x for x in a if not x % 2)
def clip(a): numpy.maximum(a, 0, out=a)
def total(a): return tuple(sum(column) for column in a.T)
def parts(a): return [float(min(a)), max(a), numpy.average(a)]
def prices(df):
    found = {}
    for city, price in zip(df["city"], df["price"]):
        found[city] = found.get(city, 0) + price
    return found
"""
    assert trial.results(other) == [{"examples": check["examples"], "wrong": 0} for check in trial.checks]


def test_numpy_calls_nothing_equal_here(tmp_path: Path) -> None:
    """``np.allclose([], 5)`` is true, but an answer is compared as plain data."""
    trial = Trial(tmp_path, ARRAYS, REFERENCE, libraries=("numpy", "pandas"))
    names = "scaled", "solve", "evens", "clip", "total", "parts", "prices"
    nothing = "np.array([])", "np.ma.masked_all(3)", "np.float64('nan')", "pd.NA", "pd.Series(dtype=float)"
    for first in (0, 3):
        code = "import numpy as np\nimport pandas as pd\n"
        code += "".join(f"def {name}(*a): return {nothing[(first + n) % 5]}\n" for n, name in enumerate(names))
        assert all(result["wrong"] for result in trial.results(code)), code


def test_empty_array_in_a_condition(tmp_path: Path) -> None:
    text = """
k = floats(1, 50)
x = root(k)
np.allclose(x ** 2, k)

k = floats(1, 50)
np.allclose(np.array(roots(k)) ** 2, k)

xs = arrays(integers(1, 3), integers(1, 4))
t = integers(0, 3)
np.sum(part(xs, t)) <= t
"""
    reference = """
import numpy as np
def root(k): return k ** 0.5
def roots(k): return [k ** 0.5]
def part(xs, t): return xs[np.cumsum(xs) <= t]
"""
    trial = Trial(tmp_path, text, reference, libraries=("numpy",))
    others = """
import numpy as np
def root(k): return np.array([-(k ** 0.5)])
def roots(k): return np.roots([1, 0, -k]).astype(complex)
def part(xs, t): return np.array([])
"""
    assert [result["wrong"] for result in trial.results(others)] == [0, 0, 0]  # the last one is empty in some examples
    empty = "import numpy as np\ndef root(k): return np.array([])\ndef roots(k): return []\ndef part(xs, t): return [t + 1]"
    results = trial.results(empty)
    assert [result["wrong"] == result["examples"] for result in results] == [True] * 3
    assert results[0]["got"] == "False (порожня відповідь: x = [])" == results[1]["got"].replace("roots(1.0)", "x")
