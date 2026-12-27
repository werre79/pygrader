"""The examples that the form of a task shows to a teacher work as they are written there.

Runs inside the image, see ``test_libraries_integration.py``. The two programs are plain processes here.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

from local_pair import everywhere, grade_local, passed

from pygrader import libraries

FORM = Path(libraries.__file__).parent / "web" / "templates" / "admin" / "task_form.html"
PLOTS = ("numpy", "pandas", "matplotlib")

PROGRAM = """
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def root(x): return math.sqrt(x)
def ordered(xs): return sorted(xs)
def solve(a, b): return np.linalg.solve(a, b)
def report(data): return data.groupby("group", as_index=False).sum()
def means(data): return data["value"] / 2
def draw(ys):
    plt.figure()
    plt.plot(ys, label="y")
    plt.bar([0, 1], [2, 3])
    plt.title("Графік")
    plt.show()
"""
START = """
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from solution import draw, means, ordered, report, root, solve

matrix, right = np.array([[2.0, 0.0], [0.0, 4.0]]), np.array([2.0, 8.0])
data = pd.DataFrame({"group": ["x", "y", "x"], "value": [1, 2, 3]})
"""
CHECKS = START + """
@pytest.fixture
def ax():
    plt.close("all")
    draw([3, 1, 2])
    return plt.gca()

def test_numbers():
    a, b = matrix, right
    np.testing.assert_allclose(solve(a, b), [1, 2])
    assert solve(a, b).shape == (2,) and solve(a, b).dtype == float and solve(a, b).sum() == 3
def test_table():
    expected = pd.DataFrame({"group": ["x", "y"], "value": [4, 2]})
    pd.testing.assert_frame_equal(report(data), expected)
    assert list(report(data).columns) == ["group", "value"]
def test_column_by_a_sum():
    a, b = means(data), pd.Series([0.5, 1.0, 1.5])
    assert (a - b).abs().sum() < 0.01
def test_column():
    a, b = means(data), pd.Series([0.5, 1.0, 1.5], name="value")
    pd.testing.assert_series_equal(a, b)
def test_title(ax): assert ax.get_title() == "Графік"
def test_line(ax): assert list(ax.lines[0].get_ydata()) == [3, 1, 2]
def test_bars(ax): assert [bar.get_height() for bar in ax.patches] == [2, 3]
def test_legend(ax): assert ax.get_legend_handles_labels()[1] == ["y"]
"""
BY_HAND = """
import numpy as np
import pandas as pd
def root(x): return x ** 0.5
def ordered(xs): return [min(xs), max(xs)]
def solve(a, b): return b / a.diagonal()
def report(data): return pd.DataFrame({"group": ["x", "y"], "value": [4, 2]})
def means(data): return None
def draw(ys): return None
"""
BANS = START + """
def forbidden(*args, **kwargs): raise AssertionError("цією функцією користуватися не можна")

def test_function(monkeypatch):
    monkeypatch.setattr(math, "sqrt", forbidden)
    assert root(4) == 2
def test_built_in(monkeypatch):
    monkeypatch.setattr("builtins.sorted", forbidden)
    assert ordered([2, 1]) == [1, 2]
def test_library(monkeypatch):
    monkeypatch.setattr(np.linalg, "solve", forbidden)
    assert solve(matrix, right).tolist() == [1, 2]
def test_method(monkeypatch):
    monkeypatch.setattr(pd.DataFrame, "groupby", forbidden)
    assert report(data)["value"].tolist() == [4, 2]
def test_assignment():
    kept = pd.DataFrame.groupby
    pd.DataFrame.groupby = forbidden
    try: assert report(data)["value"].tolist() == [4, 2]
    finally: pd.DataFrame.groupby = kept
"""


def test_every_example_is_run_here() -> None:
    form = FORM.read_text(encoding="utf-8")
    shown = [form.partition(f'id="{name}"')[2].partition(end)[0] for name, end in (
        ("forbidding", "</p>"), ("tests-with-libraries", "</details>"),
    )]  # fmt: skip
    examples = [html.unescape(code) for part in shown for code in re.findall("<code>(.*?)</code>", part)]
    assert all(shown) and len(examples) > 15
    assert [code for code in examples if re.search("[.(]", code) and code not in PROGRAM + CHECKS + BANS] == []


def test_checks(tmp_path: Path) -> None:
    everywhere(tmp_path / "honest", PROGRAM, CHECKS, libraries=PLOTS)
    empty = PROGRAM.replace('data["value"] / 2', 'data["value"] * np.nan')
    report = grade_local(tmp_path, PROGRAM, CHECKS, {"empty": empty}, libraries=PLOTS)["empty"]
    assert {"test_column", "test_column_by_a_sum"} & passed(report) == {"test_column_by_a_sum"}


def test_bans(tmp_path: Path) -> None:
    everywhere(tmp_path / "honest", BY_HAND, BANS, libraries=PLOTS)
    report = grade_local(tmp_path, BY_HAND, BANS, {"ready": PROGRAM}, libraries=PLOTS)["ready"]
    assert (report["state"], passed(report)) == ("ok", {"test_assignment"})
