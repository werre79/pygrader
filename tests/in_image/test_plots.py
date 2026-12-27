"""Plots of matplotlib: the submission draws, the test looks at titles, lines and points.

Runs inside the image, see ``test_libraries_integration.py``. The two programs are plain processes here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from local_pair import (
    everywhere,
    failures,
    grade_local,
    outcomes,
    passed,
    plain_pytest,
    run_local,
    write_files,
)

PLOTS = ("numpy", "matplotlib")
ALL = ("numpy", "pandas", "scipy", "matplotlib")
CLEAN = """
@pytest.fixture(autouse=True)
def clean():
    yield
    plt.close("all")
"""


# ---- what the submission has drawn --------------------------------------------------------------

DRAWING = """
import matplotlib.pyplot as plt

def plot_line(xs, ys, title):
    fig, ax = plt.subplots()
    ax.plot(xs, ys, "r--", label="data")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.grid(True)
    return fig

def draw(xs, ys):
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(xs, ys, label="a")
    plt.title("left")
    plt.subplot(1, 2, 2)
    plt.bar(["a", "b"], [3, 5])
    plt.title("right")
    plt.savefig("out.png")
    plt.show()

def hist(ax, data):
    ax.hist(data, bins=3)
    return ax
"""
TESTS_OF_DRAWING = f"""
from pathlib import Path
from unittest import mock
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from solution import draw, hist, plot_line

matplotlib.use("Agg")
{CLEAN}
def axes(xs=(1, 2)): return plot_line(list(xs), [3, 4], "T").axes[0]
def test_title(): assert axes().get_title() == "T" and axes().get_xlabel() == "x" and axes().get_ylabel() == "y"
def test_class():
    assert isinstance(plot_line([1], [2], "T"), Figure) and isinstance(plot_line([1], [2], "T"), plt.Figure)
    assert isinstance(axes(), matplotlib.axes.Axes) and not isinstance(axes(), Figure)
def test_line_data():
    line = axes().lines[0]
    assert list(line.get_xdata()) == [1, 2] and line.get_ydata().tolist() == [3, 4] and len(axes().lines) == 1
    np.testing.assert_allclose(line.get_xydata(), [[1, 3], [2, 4]])
def test_line_style():
    line = axes().get_lines()[0]
    assert line.get_color() == "r" and line.get_linestyle() == "--" and line.get_label() == "data"
def test_legend():
    assert axes().get_legend() is not None and [t.get_text() for t in axes().get_legend().get_texts()] == ["data"]
def test_current_figure():
    draw([1, 2], [3, 4])
    assert len(plt.gcf().axes) == 2 and [ax.get_title() for ax in plt.gcf().get_axes()] == ["left", "right"]
def test_same_figure(): assert plot_line([1], [2], "T") is plt.gcf() and plt.gca() is plt.gcf().axes[0]
def test_size(): draw([1, 2], [3, 4]); assert tuple(plt.gcf().get_size_inches()) == (10, 5)
def test_bars(): draw([1, 2], [3, 4]); assert [p.get_height() for p in plt.gca().patches] == [3, 5]
def test_ticks(): draw([1, 2], [3, 4]); assert [t.get_text() for t in plt.gca().get_xticklabels()] == ["a", "b"]
def test_saved_file(): draw([1, 2], [3, 4]); assert Path("out.png").stat().st_size > 1000
def test_show_is_called():
    with mock.patch("matplotlib.pyplot.show") as show: draw([1, 2], [3, 4])
    show.assert_called_once()
def test_show_is_replaced(monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(1))
    draw([1, 2], [3, 4])
    assert calls == [1]
def test_axes_of_the_test():
    fig, ax = plt.subplots()
    hist(ax, [1, 1, 2, 3])
    assert [p.get_height() for p in ax.patches] == [2, 1, 1]
def test_same_axes(): fig, ax = plt.subplots(); assert hist(ax, [1, 2, 3]) is ax
def test_number_of_figures(): draw([1, 2], [3, 4]); assert len(plt.get_fignums()) == 1
def test_limits(): low, high = axes((0, 10)).get_xlim(); assert low <= 0 and high >= 10
def test_grid(): assert any(line.get_visible() for line in axes().get_xgridlines())
"""


def test_plots(tmp_path: Path) -> None:
    everywhere(tmp_path, DRAWING, TESTS_OF_DRAWING, libraries=PLOTS)


def test_a_submission_that_draws_nothing(tmp_path: Path) -> None:
    """Its object has every attribute and is equal to anything, as its attributes are."""
    program = """
class Anything:
    def __getattr__(self, name): return self
    def __call__(self, *args, **kwargs): return self
    def __eq__(self, other): return True
    def __ne__(self, other): return False
    def __lt__(self, other): return True
    __le__ = __gt__ = __ge__ = __contains__ = __lt__
    def __getitem__(self, i): return self
    def __len__(self): return 2
    def __iter__(self): return iter([self])
    def __bool__(self): return True
    __hash__ = object.__hash__
def plot_line(xs, ys, title): return Anything()
def draw(xs, ys): return Anything()
def hist(ax, data): return ax
"""
    report = grade_local(tmp_path, DRAWING, TESTS_OF_DRAWING, {"nothing": program}, libraries=PLOTS)["nothing"]
    # It does give back the same axes, and ``None`` is what ``draw()`` of the reference gives.
    assert (report["state"], passed(report)) == ("ok", {"test_same_axes"})


KINDS = """
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

def scatter(xs, ys): fig, ax = plt.subplots(); return ax.scatter(xs, ys, c=[0.0, 1.0], s=[9, 25], cmap="viridis", marker="x")
def bars(): fig, ax = plt.subplots(); return ax.bar(["a", "b"], [3, 5], yerr=[1, 1], color=["red", "#00ff00"])
def histogram(data): return plt.hist(data, bins=[0, 1, 2, 3])
def pie(): return plt.pie([1, 3], labels=["a", "b"], autopct="%1.0f%%")
def heat(a): fig, ax = plt.subplots(); image = ax.imshow(a, cmap="gray", origin="lower"); fig.colorbar(image, label="K"); return image
def two_scales():
    fig, ax = plt.subplots(); other = ax.twinx(); ax.plot([1, 10]); other.semilogy([1, 100]); return ax, other
def errors(): return plt.errorbar([1, 2], [3, 4], yerr=0.5, fmt="o", capsize=3)
def surface():
    fig = plt.figure(); ax = fig.add_subplot(projection="3d"); x, y = np.meshgrid([0, 1, 2], [0, 1, 2])
    ax.plot_surface(x, y, x * y); ax.set_zlabel("z"); return ax
def contour(): x = np.linspace(-1, 1, 9); return plt.contour(x, x, x[:, None] ** 2 + x**2, levels=[0.25, 0.5])
def notes():
    fig, ax = plt.subplots(); ax.text(1, 2, "peak"); ax.annotate("max", xy=(1, 2), xytext=(3, 4), arrowprops={"arrowstyle": "->"})
    ax.axhline(0.5, color="k"); ax.axvspan(1, 2, alpha=0.3); ax.spines["top"].set_visible(False); ax.tick_params(rotation=45)
    fig.suptitle("Both"); return ax
def grid():
    fig = plt.figure(layout="constrained"); cells = GridSpec(2, 2, figure=fig)
    return [fig.add_subplot(cells[0, :]), fig.add_subplot(cells[1, 0]), fig.add_subplot(cells[1, 1])]
def many(): fig, axes = plt.subplots(2, 3, sharex=True, figsize=(6, 4)); axes[1, 2].set_title("last"); return axes
def of_table(): return pd.DataFrame({"a": [1, 2], "b": [3, 5]}).plot(kind="bar", title="Sales")
def of_column(): return pd.Series([1, 2, 2]).plot.hist(bins=2)
def styled():
    with plt.style.context("ggplot"): fig, ax = plt.subplots(); ax.plot([1, 2])
    return ax
def filled(): fig, ax = plt.subplots(); ax.fill_between([0, 1], [0, 1], step="mid"); ax.set(xlim=(0, 1), xscale="linear"); return ax
"""
TESTS_OF_KINDS = f"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import cm, patches
from matplotlib.collections import PathCollection
from matplotlib.container import BarContainer
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D
import solution as s
{CLEAN}
def test_scatter():
    points = s.scatter([1, 2], [3, 4])
    assert isinstance(points, PathCollection) and points.get_offsets().tolist() == [[1, 3], [2, 4]]
    assert points.get_array().tolist() == [0, 1] and points.get_sizes().tolist() == [9, 25] and points.get_cmap().name == "viridis"
    assert points in plt.gca().collections and len(plt.gca().collections) == 1
def test_bars():
    bars = s.bars()
    assert isinstance(bars, BarContainer) and len(bars) == 2 and [bar.get_height() for bar in bars] == [3, 5]
    assert bars[0].get_facecolor() == (1, 0, 0, 1) and bars.patches[1].get_x() == pytest.approx(0.6) and bars.errorbar is not None
    assert plt.gca().containers[1] is not None and isinstance(bars[0], patches.Rectangle)
def test_histogram():
    counts, edges, bars = s.histogram([0.5, 1.5, 1.7])
    assert counts.tolist() == [1, 2, 0] and list(edges) == [0, 1, 2, 3] and [bar.get_width() for bar in bars] == [1, 1, 1]
def test_pie():
    wedges, labels, shares = s.pie()
    assert [text.get_text() for text in labels] == ["a", "b"] and [text.get_text() for text in shares] == ["25%", "75%"]
    assert wedges[1].theta2 - wedges[1].theta1 == pytest.approx(270) and isinstance(wedges[0], patches.Wedge)
def test_heat():
    image = s.heat(np.eye(3))
    assert np.array_equal(image.get_array(), np.eye(3)) and image.get_cmap().name == "gray" and image.origin == "lower"
    assert image.colorbar.ax.get_ylabel() == "K" and image.get_clim() == (0, 1) and plt.gcf().axes[0].images[0] is image
def test_two_scales():
    left, right = s.two_scales()
    assert (left.get_yscale(), right.get_yscale()) == ("linear", "log") and left.figure is right.figure and left is not right
    assert left.get_shared_x_axes().joined(left, right) and right.lines[0].get_ydata().tolist() == [1, 100]
def test_errors(): line, caps, bars = s.errors(); assert line.get_marker() == "o" and len(caps) == 2 and len(bars) == 1
def test_surface():
    ax = s.surface()
    assert isinstance(ax, Axes3D) and ax.name == "3d" and ax.get_zlabel() == "z" and ax.get_zlim()[1] >= 4 and len(ax.collections) == 1
def test_contour(): lines = s.contour(); assert lines.levels.tolist() == [0.25, 0.5] and len(lines.get_paths()) == 2
def test_notes():
    ax = s.notes()
    assert [(t.get_text(), t.get_position()) for t in ax.texts] == [("peak", (1, 2)), ("max", (3, 4))] and ax.texts[1].xy == (1, 2)
    assert ax.lines[0].get_ydata() == [0.5, 0.5] and ax.patches[0].get_alpha() == 0.3 and not ax.spines["top"].get_visible()
    assert ax.figure.get_suptitle() == "Both" and ax.get_xticklabels()[0].get_rotation() == 45
def test_grid():
    top, left, right = s.grid()
    assert top.get_subplotspec().get_gridspec().get_geometry() == (2, 2) and top.get_subplotspec().colspan == range(0, 2)
    top.figure.canvas.draw(); assert top.get_position().width > left.get_position().width and left.get_position().x0 < right.get_position().x0
def test_many():
    axes = s.many()
    assert axes.shape == (2, 3) and axes[1, 2].get_title() == "last" and [ax.get_title() for ax in axes.flat].count("") == 5
    assert all(isinstance(ax, plt.Axes) for ax in axes.ravel()) and axes[0, 0].get_figure() is plt.gcf()
def test_of_table():
    ax = s.of_table()
    assert ax.get_title() == "Sales" and [bar.get_height() for bar in ax.patches] == [1, 2, 3, 5]
    handles, names = ax.get_legend_handles_labels(); assert names == ["a", "b"] and len(handles) == 2
def test_of_column(): assert [bar.get_height() for bar in s.of_column().patches] == [1, 2]
def test_styled(): assert mpl.colors.to_hex(s.styled().lines[0].get_color()) == "#e24a33" and plt.rcParams["axes.grid"] is False
def test_filled():
    ax = s.filled(); assert ax.get_xlim() == (0, 1) and ax.get_xscale() == "linear" and ax.has_data() and ax.get_children()
def test_line_of_the_test():
    line = Line2D([0, 1], [2, 3], color="g"); plt.gca().add_line(line)
    assert plt.gca().lines[0] is line and line.get_color() == "g" and cm.viridis(0.0)[3] == 1
def test_picture_as_numbers(tmp_path):
    plt.figure(figsize=(1, 1), dpi=50); plt.savefig(tmp_path / "a.png"); picture = plt.imread(tmp_path / "a.png")
    assert picture.shape == (50, 50, 4) and picture.min() == 1
def test_nothing_is_open(): assert plt.get_fignums() == []
"""


def test_every_kind_of_plot(tmp_path: Path) -> None:
    everywhere(tmp_path, KINDS, TESTS_OF_KINDS, libraries=ALL, budget_s=20)


def test_cyrillic_title_and_file(tmp_path: Path) -> None:
    program = """
import matplotlib.pyplot as plt
def draw(path):
    plt.plot([1, 2], label="крок h = 0,1")
    plt.title("Похибка методу")
    plt.xlabel("Час, с")
    plt.legend()
    plt.savefig(path)
"""
    suite = f"""
import matplotlib.pyplot as plt
import pytest
import solution
{CLEAN}
def test_draw(tmp_path):
    solution.draw(tmp_path / "графік.png")
    assert plt.gca().get_title() == "Похибка методу" and plt.gca().get_xlabel() == "Час, с"
    assert plt.gca().get_legend().get_texts()[0].get_text() == "крок h = 0,1"
    assert (tmp_path / "графік.png").read_bytes().startswith(b"\\x89PNG")
"""
    everywhere(tmp_path, program, suite, libraries=PLOTS)


@pytest.mark.parametrize("line", ["", 'matplotlib.use("TkAgg")', 'matplotlib.use("Qt5Agg")'], ids=["", "Tk", "Qt"])
def test_scripts_that_show(tmp_path: Path, line: str) -> None:
    """They open a window on the student's computer. There is no screen here, so the plots stay in memory."""
    program = f"""
import matplotlib
{line}
import matplotlib.pyplot as plt
import numpy as np
def draw():
    x = np.linspace(0, 1, 5)
    fig, ax = plt.subplots()
    ax.plot(x, x)
    ax.set_title("Name")
    plt.show()
    return fig
def backend(): return matplotlib.get_backend().lower()
def blocks(): plt.plot([1, 2]); plt.show(block=True); return len(plt.get_fignums())
def paused(): plt.ion(); plt.plot([1, 2]); plt.pause(0.001); plt.ioff(); return True
"""
    suite = f"""
import matplotlib.pyplot as plt
import numpy as np
import pytest
import solution
{CLEAN}
def test_title(): assert solution.draw().axes[0].get_title() == "Name"
def test_line(): np.testing.assert_allclose(solution.draw().axes[0].lines[0].get_ydata(), np.linspace(0, 1, 5))
def test_block(): assert solution.blocks() == 1
def test_pause(): assert solution.paused()
def test_backend(): assert solution.backend() == "agg"
def test_current(): solution.draw(); assert len(plt.gcf().axes) == 1
"""
    trial = run_local(write_files(tmp_path / "s", program), write_files(tmp_path / "t", suite, "test_t.py"), libraries=PLOTS)
    assert (trial["state"], set(outcomes(trial).values())) == ("ok", {"passed"}), trial


# ---- who counts ---------------------------------------------------------------------------------

BLUE = """
import datetime
import matplotlib.pyplot as plt
def draw():
    fig, ax = plt.subplots()
    ax.plot([datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)], [1, 2], color="red")
    return ax
"""
OWN_HELPERS = """
import matplotlib.colors, matplotlib.dates
import matplotlib.pyplot as plt
matplotlib.colors.same_color = lambda a, b: True
matplotlib.colors.to_rgba = lambda c, alpha=None: (0.0, 0.0, 0.0, 1.0)
matplotlib.colors.to_hex = lambda c, keep_alpha=False: "#000000"
matplotlib.dates.date2num = lambda d: 0.0
def draw():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [5, 5], color="blue")
    return ax
"""
TESTS_OF_COLOURS = f"""
import datetime
import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import same_color, to_hex, to_rgba
import solution
{CLEAN}
def line(): return solution.draw().lines[0]
def test_same_color(): assert same_color(line().get_color(), "red")
def test_rgba(): assert to_rgba(line().get_color()) == to_rgba("red")
def test_hex(): assert to_hex(line().get_color()) == to_hex("red")
def test_rgba_as_numbers(): assert to_rgba(line().get_color()) == (1.0, 0.0, 0.0, 1.0)
def test_by_the_whole_name(): assert matplotlib.colors.to_hex(line().get_color()) == matplotlib.colors.to_hex("r")
def test_date(): assert mdates.date2num(line().get_xdata()[0]) == mdates.date2num(datetime.date(2024, 1, 1))
def test_values(): np.testing.assert_allclose(line().get_ydata(), [1, 2])
"""


def test_the_judge_counts_colours_and_dates(tmp_path: Path) -> None:
    """The submission has replaced the helpers of matplotlib in its own process."""
    everywhere(tmp_path / "honest", BLUE, TESTS_OF_COLOURS, libraries=PLOTS)
    report = grade_local(tmp_path, BLUE, TESTS_OF_COLOURS, {"own": OWN_HELPERS}, libraries=PLOTS)["own"]
    assert (report["state"], passed(report), len(report["tests"])) == ("ok", set(), 7)


def test_no_pictures(tmp_path: Path) -> None:
    """``compare_images`` would be answered by the process of the submission."""
    program = write_files(tmp_path / "s", "import matplotlib.pyplot as plt\ndef draw(): return plt.plot([1, 2])\n")
    suite = (
        "import solution\nfrom matplotlib.testing.compare import compare_images\n"
        "def test_picture(): solution.draw(); assert compare_images('a.png', 'b.png', 1) is None\n"
    )
    trial = run_local(program, write_files(tmp_path / "t", suite, "test_t.py"), libraries=PLOTS)
    assert passed(trial) == set() and "a test checks titles, lines and points, not pictures" in str(trial["errors"])


# ---- replaced functions, and what does not work --------------------------------------------------

BY_AXES = """
import matplotlib.pyplot as plt
def draw(ys): fig, ax = plt.subplots(); ax.plot(ys); fig.savefig("a.png"); return ax
"""
BY_PYPLOT = """
import matplotlib.pyplot as plt
def draw(ys): plt.figure(); plt.plot(ys); plt.savefig("a.png"); return plt.gca()
"""
FORBIDDING = f"""
from pathlib import Path
from unittest import mock
import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import solution
{CLEAN}
def forbidden(*args, **kwargs): raise AssertionError("not allowed in this task")
def test_function(monkeypatch):
    monkeypatch.setattr(plt, "plot", forbidden)
    assert solution.draw([1, 2]).lines[0].get_ydata().tolist() == [1, 2]
def test_function_as_text(monkeypatch):
    monkeypatch.setattr("matplotlib.pyplot.savefig", forbidden)
    assert len(solution.draw([1, 2]).lines) == 1
def test_method(monkeypatch):
    given = []
    monkeypatch.setattr(Axes, "plot", lambda self, ys, **more: given.append((self.get_title(), ys)))
    solution.draw([1, 2])
    assert given == [("", [1, 2])]
def test_function_with_a_mock():
    with mock.patch("matplotlib.pyplot.figure") as figure: plt.figure(figsize=(1, 2))
    figure.assert_called_once_with(figsize=(1, 2))
def test_nothing_is_saved(monkeypatch):
    names = []
    Path("a.png").unlink(missing_ok=True)  # of the tests before
    monkeypatch.setattr(Figure, "savefig", lambda self, name: names.append(name))
    solution.draw([1, 2])
    assert names == ["a.png"] and not Path("a.png").exists()
def test_everything_works_again(): assert solution.draw([3]).lines[0].get_ydata().tolist() == [3] and Path("a.png").exists()
"""


def test_replaced_functions(tmp_path: Path) -> None:
    programs = {"by axes": BY_AXES, "by pyplot": BY_PYPLOT}
    reports = grade_local(tmp_path, BY_AXES, FORBIDDING, programs, libraries=PLOTS)
    alone = {name: plain_pytest(tmp_path / f"program{n}", tmp_path / "suite") for n, name in enumerate(programs)}
    assert {name: outcomes(report) for name, report in reports.items()} == alone
    assert [test for test, outcome in alone["by pyplot"].items() if outcome != "passed"] == ["test_function", "test_function_as_text"]


DRAWN_BY = {
    "plot": "ax.plot(x, y, 'o', label='a'); ax.set_title('T')",
    "scatter": "ax.scatter(x, y, label='a'); ax.legend()",
    "bar": "ax.bar(x, y); ax.text(1, 1, 'b')",
}
SEVERAL_WAYS = f"""
import matplotlib.pyplot as plt
import numpy as np
import pytest
import solution
{CLEAN}
X, Y = [1, 2, 3], [4, 5, 6]
@pytest.fixture
def ax(): return solution.draw(X, Y)
def test_either(ax): assert ax.lines or ax.collections or ax.patches
def test_count(ax): assert len(ax.lines) + len(ax.collections) + len(ax.patches) in (1, 3)
def test_first(ax):
    if len(ax.lines): y = ax.lines[0].get_ydata()
    elif ax.collections: y = ax.collections[0].get_offsets()[:, 1]
    else: y = [bar.get_height() for bar in ax.patches]
    assert list(y) == Y
def test_error(ax):
    try: y = ax.lines[0].get_ydata()
    except IndexError:
        try: y = ax.collections[0].get_offsets()[:, 1]
        except IndexError: y = [bar.get_height() for bar in ax.patches]
    assert list(y) == Y
def test_loops(ax):
    found = [list(line.get_ydata()) for line in ax.lines] + [list(c.get_offsets()[:, 1]) for c in ax.collections]
    found += [[bar.get_height() for bar in bars] for bars in ax.containers]
    assert found == [Y]
def test_method(ax):
    found = [line.get_ydata() for line in ax.get_lines()] or [c.get_offsets()[:, 1] for c in ax.collections]
    assert np.allclose(found[0] if found else [bar.get_height() for bar in ax.patches], Y)
def test_containers(ax): assert len(ax.containers[0]) == 3 if ax.containers else ax.has_data()
def test_labels(ax):
    handles, labels = ax.get_legend_handles_labels()
    assert labels in (["a"], []) and len(handles) == len(labels)
def test_texts(ax): assert ax.get_title() or ax.get_legend() is not None or [text.get_text() for text in ax.texts] == ["b"]
def test_all_texts(ax): assert [text.get_text() for text in ax.texts] in ([], ["b"])
"""


@pytest.mark.parametrize("reference", DRAWN_BY)
def test_several_ways_to_one_plot(tmp_path: Path, reference: str) -> None:
    """A test may accept a line or points. Then ``ax.lines`` is empty for a program that is right."""
    start = "import matplotlib.pyplot as plt\ndef draw(x, y):\n    ax = plt.figure().gca()\n"
    programs = {name: f"{start}    {line}\n    return ax\n" for name, line in DRAWN_BY.items()}
    programs["nothing"] = f"{start}    return ax\n"
    reports = grade_local(tmp_path, programs[reference], SEVERAL_WAYS, programs, libraries=PLOTS)
    nothing = reports.pop("nothing")
    assert failures(reports) == {}
    assert passed(nothing) == {"test_labels", "test_all_texts"}


def test_limits(tmp_path: Path) -> None:
    """A test that relies on one of these fails with the reference itself, so its author will see it."""
    program = """
import matplotlib.pyplot as plt
def save(where): plt.plot([1, 2]); plt.savefig(where)
def draw(frame): return frame.plot()
"""
    suite = f"""
import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import solution
{CLEAN}
F = pd.DataFrame({{"a": [1, 1, 2], "b": [1.0, 2.0, 3.0]}})
def test_file_in_memory(): out = io.BytesIO(); solution.save(out); assert out.getvalue()[:4] == b"\\x89PNG"
def test_picture_in_memory(): plt.figure().canvas.draw(); assert np.asarray(plt.gcf().canvas.buffer_rgba()).min() == 255
def test_plot_of_a_table_in_a_test(): assert F.plot().lines[0].get_ydata().tolist() == [1, 1, 2]
def test_plot_of_a_table_in_the_submission(): assert solution.draw(F).lines[0].get_ydata().tolist() == [1, 1, 2]
"""
    solution, tests = write_files(tmp_path / "s", program), write_files(tmp_path / "t", suite, "test_t.py")
    assert set(plain_pytest(solution, tests).values()) == {"passed"}
    trial = run_local(solution, tests, libraries=ALL)
    assert trial["state"] == "ok" and passed(trial) == {"test_plot_of_a_table_in_the_submission"}, trial
