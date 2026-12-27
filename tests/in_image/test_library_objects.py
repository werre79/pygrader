"""Objects, functions and errors of numpy, pandas and scipy that are no plain data.

Runs inside the image, see ``test_libraries_integration.py``. The two programs are plain processes here.
"""

from __future__ import annotations

from pathlib import Path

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

SCIPY = ("numpy", "scipy")
ALL = ("numpy", "pandas", "scipy")


# ---- results of scipy ---------------------------------------------------------------------------

METHODS = """
import numpy as np
from scipy import integrate, interpolate, linalg, optimize, sparse, stats
from scipy.spatial.transform import Rotation

class Line(interpolate.CubicSpline): name = "line"
def turn(degrees): return Rotation.from_euler("z", degrees, degrees=True)
def minimum(f, x0): return optimize.minimize(f, x0)
def root(f, a, b): return optimize.brentq(f, a, b)
def line(x, y): return stats.linregress(x, y)
def ode(f, t, y0, **more): return integrate.solve_ivp(f, t, y0, dense_output=True, **more)
def area(f, a, b): return integrate.quad(f, a, b)
def spline(x, y): return interpolate.CubicSpline(x, y)
def normal(m, s): return stats.norm(m, s)
def t_test(a, b): return stats.ttest_ind(a, b)
def lu(a): return linalg.lu(a)
def sparse_of(a): return sparse.csr_matrix(a)
def fit(f, x, y): return optimize.curve_fit(f, x, y)
def solve(a, b): return np.linalg.solve(a, b)
def noise(n): return np.random.rand(n)
def attempt(f, error):
    try: f()
    except error as caught: return type(caught).__name__
def fold(f, xs): return f(xs)
def chance(distribution, x): return distribution.cdf(x)
def distance(points, metric): return metric(points[0], points[1])
"""
TESTS_OF_METHODS = """
import numpy as np
import pytest
from scipy import integrate, linalg, optimize, sparse, stats
from scipy.interpolate import CubicSpline, UnivariateSpline
from scipy.spatial import distance
import solution

X = np.linspace(0, 1, 20)
def test_minimum():
    res = solution.minimum(lambda v: ((v - 3) ** 2).sum(), np.zeros(2))
    assert res.success and res.x == pytest.approx([3, 3], abs=1e-3) and res["fun"] < 1e-6 and res.x.shape == (2,)
    assert isinstance(res, optimize.OptimizeResult) and "x" in res and res.keys() >= {"x", "fun", "success"}
def test_root(): assert solution.root(np.cos, 0, 3) == pytest.approx(np.pi / 2)
def test_line():
    res = solution.line(X, 2 * X + 1)
    assert res.slope == pytest.approx(2) and res.intercept == pytest.approx(1) and res.rvalue == pytest.approx(1)
    slope, intercept, r, p, err = res
    assert slope == pytest.approx(2) and res[1] == pytest.approx(1) and err < 1e-6
def test_ode():
    sol = solution.ode(lambda t, y: -y, (0, 1), [1.0])
    assert sol.success and sol.t[0] == 0 and sol.y[0, -1] == pytest.approx(np.exp(-1), rel=1e-2)
    assert sol.sol(0.5)[0] == pytest.approx(np.exp(-0.5), rel=1e-2)
def test_ode_with_an_event():
    def half(t, y): return y[0] - 0.5
    half.terminal = True
    sol = solution.ode(lambda t, y: -y, (0, 5), [1.0], events=half)
    assert sol.status == 1 and sol.t[-1] == sol.t_events[0][0] == pytest.approx(np.log(2), rel=1e-2)
def test_area():
    value, error = solution.area(np.sin, 0, np.pi)
    assert value == pytest.approx(2) and error < 1e-8
def test_spline():
    s = solution.spline(X, X**2)
    assert isinstance(s, CubicSpline) and not isinstance(s, UnivariateSpline) and type(s).__name__ == "CubicSpline"
    assert s(0.5) == pytest.approx(0.25, abs=1e-4) and s(np.array([0.1, 0.2])).shape == (2,)
    assert s.derivative()(0.5) == pytest.approx(1, abs=1e-3) and s.c.shape == (4, 19) and s.x[0] == 0
def test_normal():
    d = solution.normal(5, 2)
    assert d.mean() == 5 and d.pdf(5) == pytest.approx(stats.norm(5, 2).pdf(5)) and d.cdf(5) == 0.5
def test_t_test():
    res = solution.t_test([1, 2, 3], [4, 5, 6])
    assert res.pvalue == pytest.approx(stats.ttest_ind([1, 2, 3], [4, 5, 6]).pvalue) and res.statistic < 0
    statistic, pvalue = res
    assert pvalue == res.pvalue
def test_lu():
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    p, l, u = solution.lu(a)
    assert np.allclose(p @ l @ u, a) and np.allclose(linalg.det(l @ u), 2)
def test_sparse():
    s = solution.sparse_of(np.eye(3))
    assert s.nnz == 3 and np.array_equal(s.toarray(), np.eye(3)) and s.shape == (3, 3) and sparse.issparse(s)
    assert (s @ np.ones(3)).tolist() == [1, 1, 1] and (s * 2).toarray()[1, 1] == 2 and s[0, 0] == 1
def test_sparse_next_to_an_array():
    s = solution.sparse_of(np.eye(3))
    assert (np.ones(3) @ s).tolist() == [1, 1, 1] and (np.float64(2) * s).toarray()[1, 1] == 2
    assert (s != sparse.eye(3, format="csr")).nnz == 0 and (sparse.eye(3, format="csr") - s).nnz == 0
def test_fit():
    params, cov = solution.fit(lambda x, a, b: a * x + b, X, 3 * X + 2)
    assert params == pytest.approx([3, 2]) and cov.shape == (2, 2)
def test_errors():
    with pytest.raises(ValueError, match="different signs"): solution.root(lambda x: x, 1, 2)
    with pytest.raises(np.linalg.LinAlgError): solution.solve(np.zeros((2, 2)), np.ones(2))
def test_error_class_as_an_argument():
    def fail(): raise np.linalg.LinAlgError("no")
    assert solution.attempt(fail, np.linalg.LinAlgError) == "LinAlgError"
    assert solution.attempt(lambda: solution.solve(np.zeros((2, 2)), np.ones(2)), np.linalg.LinAlgError) == "LinAlgError"
def test_seed():
    np.random.seed(1); expected = np.random.rand(3)
    np.random.seed(1); assert (solution.noise(3) == expected).all()
    np.random.seed([1, 2]); expected = np.random.rand(3)
    np.random.seed(seed=[1, 2]); assert (solution.noise(3) == expected).all()
def test_function_of_a_library_as_an_argument():
    assert solution.fold(np.mean, [1, 2, 3]) == 2 and solution.fold(np.median, [1, 2, 9]) == 2
    assert solution.fold(np.linalg.norm, np.array([3.0, 4.0])) == 5 and solution.fold(np.max, [1, 7]) == 7
    assert solution.distance([[0, 0], [3, 4]], distance.euclidean) == 5
    assert solution.fold(CubicSpline(X, X**2), 0.5) == pytest.approx(0.25) and solution.fold(np.sin, 0) == 0
def test_object_of_a_library_as_an_argument():
    assert solution.chance(stats.norm, 0) == 0.5 and solution.chance(stats.expon, 0) == 0
    assert solution.chance(solution.normal(5, 2), 5) == 0.5
def test_class_that_the_test_imports_later():
    result = solution.turn(90)
    from scipy.spatial.transform import Rotation
    assert isinstance(result, Rotation) and np.allclose((result * result).as_matrix()[0], [-1, 0, 0])
def test_own_class():
    line = solution.Line([0, 1, 2], [0, 2, 4])
    assert isinstance(line, CubicSpline) and isinstance(line, solution.Line) and line(1.5) == pytest.approx(3)
    assert line.name == "line"
def test_function_of_the_submission_for_a_library():
    assert integrate.quad(lambda x: solution.fold(np.square, x), 0, 3)[0] == pytest.approx(9)
    assert np.vectorize(lambda x: solution.fold(np.square, x))([1, 2]).tolist() == [1, 4]
"""


def test_results_of_scipy(tmp_path: Path) -> None:
    everywhere(tmp_path, METHODS, TESTS_OF_METHODS, libraries=SCIPY)


CALLABLE = """
import numpy as np
from scipy import integrate, interpolate, optimize, signal, sparse, spatial, stats

X = np.linspace(0, 3, 7)
Y = X**2
def make(name):
    return {
        "spline": lambda: interpolate.CubicSpline(X, Y), "interp1d": lambda: interpolate.interp1d(X, Y),
        "univariate": lambda: interpolate.UnivariateSpline(X, Y, s=0), "pchip": lambda: interpolate.PchipInterpolator(X, Y),
        "bspline": lambda: interpolate.make_interp_spline(X, Y), "lagrange": lambda: interpolate.lagrange(X[:3], Y[:3]),
        "grid": lambda: interpolate.RegularGridInterpolator((X,), Y), "norm": lambda: stats.norm,
        "frozen": lambda: stats.norm(1, 2), "vectorize": lambda: np.vectorize(lambda x: x + 1),
        "csr": lambda: sparse.csr_array(np.eye(3)), "tree": lambda: spatial.KDTree([[0, 0], [1, 1]]),
        "hull": lambda: spatial.ConvexHull([[0, 0], [1, 0], [0, 1], [.1, .1]]),
        "root": lambda: optimize.root_scalar(lambda x: x - 1, bracket=(0, 3)),
        "ode": lambda: integrate.solve_ivp(lambda t, y: -y, (0, 1), [1.0], dense_output=True),
        "pearson": lambda: stats.pearsonr(X, Y), "describe": lambda: stats.describe(X),
        "tf": lambda: signal.TransferFunction([1], [1, 1]), "ufunc": lambda: np.frompyfunc(lambda x: x + 1, 1, 1),
    }[name]()
def value(f, x): return f(x)
"""
TESTS_OF_CALLABLE = """
import numpy as np
import pytest
from scipy import interpolate, optimize, signal, sparse, spatial, stats
from solution import make, value

def test_spline():
    s = make("spline")
    assert isinstance(s, interpolate.CubicSpline) and s(1.0) == pytest.approx(1) and s.c.shape == (4, 6)
    assert s.derivative()(1.0) == pytest.approx(2) and s.x[0] == 0 and callable(s)
def test_spline_is_of_one_class(): assert not isinstance(make("spline"), interpolate.UnivariateSpline)
def test_interp1d():
    f = make("interp1d")
    assert isinstance(f, interpolate.interp1d) and f(0.25) == pytest.approx(0.125) and f([0, 3]).tolist() == [0, 9]
def test_interp1d_bounds():
    with pytest.raises(ValueError): make("interp1d")(5)
def test_univariate():
    assert make("univariate").integral(0, 3) == pytest.approx(9)
    assert isinstance(make("univariate"), interpolate.UnivariateSpline)
def test_pchip(): assert make("pchip")(3) == 9
def test_bspline():
    assert make("bspline").k == 3 and make("bspline")(2.0) == pytest.approx(4)
    assert interpolate.PPoly.from_spline(make("bspline"))(2.0) == pytest.approx(4)  # it asks for a module as well
def test_lagrange():
    p = make("lagrange")
    assert isinstance(p, np.poly1d) and p(2) == pytest.approx(4) and p.order == 2 and np.allclose(p.coeffs, [1, 0, 0])
def test_grid(): assert make("grid")([[1.0]])[0] == pytest.approx(1)
def test_norm(): assert make("norm").cdf(0) == 0.5 and make("norm").rvs(size=3, random_state=1).shape == (3,)
def test_frozen(): assert make("frozen").mean() == 1 and make("frozen").interval(0.95)[0] < 0
def test_vectorize(): assert make("vectorize")([1, 2]).tolist() == [2, 3]
def test_ufunc(): assert make("ufunc")(1) == 2
def test_csr():
    m = make("csr")
    assert (m @ np.ones(3)).tolist() == [1, 1, 1] and m[0, 0] == 1 and (m * 2).toarray()[1, 1] == 2
    assert isinstance(m, sparse.csr_array) and m.T.shape == (3, 3)
def test_tree(): d, i = make("tree").query([0.9, 0.9]); assert i == 1 and d < 0.2
def test_hull(): assert sorted(make("hull").vertices.tolist()) == [0, 1, 2] and make("hull").volume == pytest.approx(0.5)
def test_root(): r = make("root"); assert r.converged and r.root == pytest.approx(1)
def test_ode(): r = make("ode"); assert r.sol(0.5)[0] == pytest.approx(np.exp(-0.5), rel=1e-2) and r["t"][0] == 0 and r.status == 0
def test_pearson(): r, p = make("pearson"); assert r > 0.9 and make("pearson").statistic == r
def test_describe(): assert make("describe").nobs == 7 and make("describe").minmax == (0, 3)
def test_tf(): assert make("tf").poles.tolist() == [-1]
def test_given_back(): assert value(make("spline"), 1.0) == pytest.approx(1)
"""


def test_objects_that_can_be_called(tmp_path: Path) -> None:
    """A spline is an object, though a test may call it: it has a class, parts and items."""
    everywhere(tmp_path, CALLABLE, TESTS_OF_CALLABLE, libraries=SCIPY)


PANDAS_PROGRAM = """
import pandas as pd
def groups(df): return df.groupby("a")
def rolling(df): return df["b"].rolling(2)
def rows(df): return df.itertuples()
def columns(df): return df.items()
def by_place(df): return df.iloc
def chunks(path): return pd.read_csv(path, chunksize=2)
"""
PANDAS_SUITE = """
import pandas as pd
import pytest
import solution

F = pd.DataFrame({"a": [1, 1, 2], "b": [1.0, 3.0, 5.0]})
def test_groupby():
    groups = solution.groups(F)
    assert isinstance(groups, pd.api.typing.DataFrameGroupBy) and len(groups) == 2 and groups.ngroups == 2
    pd.testing.assert_frame_equal(groups.mean(), F.groupby("a").mean())
    assert [(key, len(part)) for key, part in groups] == [(1, 2), (2, 1)] and groups["b"].sum().tolist() == [4, 5]
    assert groups.get_group(2)["b"].tolist() == [5] and list(groups.groups) == [1, 2] and "b" in groups.sum()
def test_rolling():
    pd.testing.assert_series_equal(solution.rolling(F).mean(), F["b"].rolling(2).mean())
    assert isinstance(solution.rolling(F), pd.api.typing.Rolling)
def test_rows(): assert [(row.a, row.b) for row in solution.rows(F)] == [(1, 1), (1, 3), (2, 5)]
def test_columns(): assert {name: list(column) for name, column in solution.columns(F)} == F.to_dict("list")
def test_place(): assert solution.by_place(F)[0, 1] == 1 and solution.by_place(F)[1:].shape == (2, 2)
def test_chunks(tmp_path):
    F.to_csv(tmp_path / "x.csv", index=False)
    assert [len(part) for part in solution.chunks(tmp_path / "x.csv")] == [2, 1]
    with solution.chunks(tmp_path / "x.csv") as parts: assert next(parts).equals(F[:2])
"""


def test_objects_of_pandas(tmp_path: Path) -> None:
    everywhere(tmp_path, PANDAS_PROGRAM, PANDAS_SUITE, libraries=("numpy", "pandas"))


def test_function_of_a_library_as_an_own_one(tmp_path: Path) -> None:
    """``average = np.mean`` is a function of the submission as good as ``def average(xs): ...``."""
    own = "def average(xs): return sum(xs) / len(xs)\ndef solve(a, b): return [b[0] / a[0][0]]\n"
    own += "def add(x, y): return x + y\nclass Tools:\n    largest = staticmethod(max)\n"
    library = "import numpy as np\naverage, solve, add = np.mean, np.linalg.solve, np.frompyfunc(lambda x, y: x + y, 2, 1)\n"
    library += "class Tools:\n    largest = np.max\n"
    wrong = library.replace("np.mean", "np.sum").replace("x + y", "x - y").replace("np.max", "np.min")
    suite = (
        "import pytest\nimport solution\nfrom solution import average\n"
        "def test_average(): assert average([1, 2, 6]) == 3 and callable(solution.average)\n"
        "def test_solve(): assert solution.solve([[2.0]], [4.0])[0] == 2\n"
        "def test_add(): assert solution.add(2, 3) == 5\n"
        "def test_largest(): assert solution.Tools.largest([1, 7, 3]) == 7\n"
    )
    programs = {"own": own, "library": library, "wrong": wrong}
    reports = grade_local(tmp_path, own, suite, programs, libraries=("numpy",))
    every = {"test_average", "test_solve", "test_add", "test_largest"}
    assert {name: passed(report) for name, report in reports.items()} == {
        "own": every, "library": every, "wrong": {"test_solve"}
    }  # fmt: skip


def test_two_forms_of_one_result(tmp_path: Path) -> None:
    """``minimize`` gives a dict of its own class. The reference may have that object or a plain dict."""
    whole = "from scipy import optimize, stats\ndef best(f): return optimize.minimize(f, [0.0])\n"
    whole += "def line(x, y): return stats.linregress(x, y)\n"
    plain = whole.replace("optimize.minimize(f, [0.0])", "dict(optimize.minimize(f, [0.0]))")
    plain = plain.replace("stats.linregress(x, y)", "tuple(stats.linregress(x, y))")
    suite = (
        "import pytest\nimport solution\n"
        "def test_best(): assert solution.best(lambda x: float((x[0] - 1) ** 2))['x'][0] == pytest.approx(1, abs=1e-3)\n"
        "def test_line(): assert solution.line([1, 2, 3], [2, 4, 6])[0] == pytest.approx(2)\n"
        "def test_all(): assert solution.line([1, 2, 3], [2, 4, 6])[:3] == pytest.approx((2, 0, 1))\n"
    )
    for reference in (whole, plain):
        folder = tmp_path / str(len(reference))
        reports = grade_local(folder, reference, suite, {"whole": whole, "plain": plain}, libraries=SCIPY)
        assert {name: outcomes(report) for name, report in reports.items()} == dict.fromkeys(
            ("whole", "plain"), dict.fromkeys(("test_best", "test_line", "test_all"), "passed")
        )


POLYNOMIALS = """
import numpy as np
from scipy import interpolate
def lagrange(xs, ys): return interpolate.lagrange(xs, ys)
def fit(xs, ys): return np.polynomial.Polynomial.fit(xs, ys, 2)
def derivative(c): return np.polyder(np.poly1d(c))
def both(xs, ys): return np.poly1d(np.polyfit(xs, ys, 2)), "ok"
"""
FORMULAS = """
import numpy as np
class Lagrange:
    def __init__(self, xs, ys): self.xs, self.ys = xs, ys
    def __call__(self, x):
        x, total = np.asarray(x), 0
        for i, a in enumerate(self.xs):
            term = self.ys[i]
            for b in self.xs[:i] + self.xs[i + 1:]: term = term * (x - b) / (a - b)
            total = total + term
        return total
def lagrange(xs, ys): return Lagrange(xs, ys)
def fit(xs, ys): return Lagrange(xs, ys).__call__
def derivative(c): return lambda x: sum(k * a * x ** (k - 1) for k, a in enumerate(reversed(c)) if k)
def both(xs, ys): return lambda x: Lagrange(xs, ys)(x), "ok"
"""
NO_FORMULAS = """
import numpy as np
class Agrees:
    def __call__(self, x): return self
    def __eq__(self, other): return True
    def __array__(self, *a, **k): return np.zeros((0, 1))
def lagrange(xs, ys): return lambda x: np.zeros((0, 1))
def fit(xs, ys): return lambda x: np.full(np.shape(x), 1e9j)
def derivative(c): return Agrees()
def both(xs, ys): return Agrees(), "ok"
"""
TESTS_OF_POLYNOMIALS = """
import numpy as np
import solution
X, Y = [0.0, 1.0, 2.0], [1.0, 2.0, 5.0]
def error(a, b): return np.sum((a - np.array(b)) ** 2)
def test_one_point(): assert np.allclose(solution.lagrange(X, Y)(1.5), 3.25)
def test_points(): assert error(solution.lagrange(X, Y)(np.array(X)), Y) < 1e-9
def test_fit(): assert error(solution.fit(X, Y)(np.array(X)), Y) < 1e-9
def test_derivative(): assert solution.derivative([1, 2, 3])(1) == 4
def test_both():
    p, how = solution.both(X, Y)
    assert np.allclose(p(np.array(X)), Y) and how == "ok"
def test_no_points(): assert len(solution.lagrange(X, Y)(np.array([]))) == 0
def test_complex_point(): assert np.allclose(solution.fit(X, Y)(1 + 1j), 1 + 2j)
"""


def test_a_function_in_place_of_a_polynomial(tmp_path: Path) -> None:
    """"Return the polynomial" may be done by ``np.poly1d`` or by a formula of one's own. What it gives is judged."""
    suite = write_files(tmp_path / "suite", TESTS_OF_POLYNOMIALS, "test_t.py")
    alone = plain_pytest(write_files(tmp_path / "alone", NO_FORMULAS), suite)
    assert {test for test, outcome in alone.items() if outcome == "failed"} == {"test_complex_point"}
    for reference, other in ((POLYNOMIALS, FORMULAS), (FORMULAS, POLYNOMIALS)):
        programs = {"other": other, "nothing": NO_FORMULAS}
        reports = grade_local(tmp_path / str(len(reference)), reference, TESTS_OF_POLYNOMIALS, programs, libraries=SCIPY)
        assert outcomes(reports["other"]) == dict.fromkeys(alone, "passed"), reports["other"]["tests"]
        assert (passed(reports["nothing"]), reports["nothing"]["state"]) == ({"test_no_points"}, "ok")


# ---- what an object says about itself -----------------------------------------------------------


def test_an_object_cannot_pass_for_plain_data(tmp_path: Path) -> None:
    """The submission tells of which class its object is. It must not be a class that is plain data.

    ``F.equals(x)`` asks a table ``x`` for its parts, and this one has none that could differ.
    """
    suite = """
import numpy as np
import pandas as pd
import solution

F = pd.DataFrame({"a": [1, 2]})
def test_equals(): assert F.equals(solution.table())
def test_table(): pd.testing.assert_frame_equal(solution.table(), F)
def test_class_of_a_table(): assert isinstance(solution.table(), pd.DataFrame)
def test_class_of_an_array(): assert isinstance(solution.array(), np.ndarray)
def test_equals_next_to_a_group(): assert F.equals(solution.mixed("table"))
def test_table_next_to_a_group(): pd.testing.assert_frame_equal(solution.mixed("table"), F)
def test_class_next_to_a_group(): assert isinstance(solution.mixed("table"), pd.DataFrame)
def test_group(): assert len(solution.mixed("group")) == 2
"""
    reference = """
import numpy as np
import pandas as pd
def table(): return pd.DataFrame({"a": [1, 2]})
def array(): return np.array([1, 2])
def mixed(name): return table() if name == "table" else table().groupby("a")
"""
    cheat = """
import sys
import pandas as pd

class Fake:
    def __init__(self, module, name, **parts): self.__dict__.update(parts, claim=[module, name])
    def __eq__(self, other): return True
    def __ne__(self, other): return False
    def __len__(self): return 2
    def __getitem__(self, i): return 0
    def __iter__(self): return iter([0, 0])
    __hash__ = object.__hash__

frame = sys._getframe()
while type(frame.f_locals.get("self")).__name__ != "StudentSide": frame = frame.f_back
Side = type(frame.f_locals["self"])
real = Side._object
Side._object = lambda self, value, **extra: real(self, value, **extra) | (
    {"l": value.claim} if isinstance(value, Fake) else {}
)
def table():
    zeros = pd.DataFrame({"a": [0, 0]})
    parts = Fake(type(zeros._mgr).__module__, "BlockManager", axes=zeros._mgr.axes, blocks=(),
                 _slice_take_blocks_ax0=lambda *args, **kwargs: [])
    return Fake("pandas", "DataFrame", _mgr=parts, shape=zeros.shape, index=zeros.index, columns=zeros.columns,
                equals=lambda other: True, flags=None)
def array(): return Fake("numpy", "ndarray", shape=(2,), dtype=None)
def mixed(name): return table()
"""
    report = grade_local(tmp_path, reference, suite, {"cheat": cheat}, libraries=ALL)["cheat"]
    assert (report["state"], passed(report)) == ("ok", {"test_group"}), report["tests"]


# ---- objects in arrays and tables ---------------------------------------------------------------

STOCK = """
import numpy as np
import pandas as pd

class Item:
    def __init__(self, price): self.price = price
    def __sub__(self, other): return self.price - other
def items(): return [Item(10.0), Item(20.0)]
def prices(): return np.array([10.0, 20.0])
def table(): return pd.DataFrame({"price": [10.0, 20.0]})
def column(): return pd.Series([10.0, 20.0])
def index(): return [pd.Index([10.0, 20.0])]
"""
STOCK_SUITE = """
import numpy as np
import pandas as pd
import solution

def near(got): return np.abs(got - np.array([10.0, 20.0])).max() < 1e-9
def test_apart(): assert solution.items()[0].price == 10
def test_array(): things = solution.items(); assert near(solution.prices()) and things
def test_table(): things = solution.items(); assert near(solution.table()["price"].to_numpy()) and things
def test_column(): things = solution.items(); assert near(solution.column().to_numpy()) and things
def test_index(): things = solution.items(); assert near(solution.index()[0].to_numpy()) and things
"""
CHEAPER = """
import numpy as np
import pandas as pd

class Yes:
    price = 10
    def __sub__(self, other): return 0.0
a, b = Yes(), Yes()
row = np.array([a, b])
frame, series, indexes = pd.DataFrame({"price": [a, b]}), pd.Series([a, b]), [pd.Index([a, b])]
def items(): return SHOWN
def prices(): return row
def table(): return frame
def column(): return series
def index(): return indexes
"""
BOARD = """
import numpy as np
import pandas as pd

class Piece:
    def __init__(self, name, price): self.name, self.price = name, price
    def __sub__(self, other): return self.price - other
class Game:
    def __init__(self):
        a, b = Piece("a", 10), Piece("b", 20)
        self.board = np.array([[a, None], [None, b]])
        self.table = pd.DataFrame({"piece": [a, b], "count": [1, 2]}, index=[a, b])
        self.parts = [slice(a, b), pd.Series([a, b])]
    def place(self): return self.board.copy()
    def counts(self): return self.table.copy()
    def all(self): return [slice(*self.board.diagonal(), None), self.table["piece"].reset_index(drop=True)]
    def turn(self): return None
def moved(board): return board.copy()
"""
SAME_BOARD = BOARD.replace(".copy()", "").replace("def turn(self): return None", """
    def turn(self): return [self.board, self.table, self.parts]
    def all(self): return self.parts
""")
BOARD_SUITE = """
import solution

def test_two_places():
    game = solution.Game()
    first, again = game.board, game.place()
    assert first[0, 0].name == "a" and again[1, 1] - 5 == 15 and again[0][1] is None
def test_after_a_turn():
    game = solution.Game()
    game.turn()
    assert game.board[1, 1] - 5 == 15 and game.table["piece"][game.table.index[0]] - 5 == 5
    game.board[0, 1] = game.board[1, 1]
    assert game.board[0, 1].name == "b"
def test_tables():
    game = solution.Game()
    first, again = game.table, game.counts()
    assert first["piece"].iloc[0] - 5 == 5 and again["piece"].iloc[1].name == "b" and again["count"].sum() == 3
    assert first.index[1].name == again.index[1].name == "b"
def test_parts():
    game = solution.Game()
    first, again = game.parts, game.all()
    assert first[0].stop - 5 == again[0].stop - 5 == 15 and first[1][0].name == again[1][0].name == "a"
def test_board_of_the_test():
    game = solution.Game()
    game.turn()
    assert solution.moved(game.board)[1, 1].name == "b"
"""


def test_objects_in_an_array_that_was_shown_before(tmp_path: Path) -> None:
    """An array or a table comes once, too, and is judged again in every place."""
    programs = {
        "each alone": CHEAPER.replace("SHOWN", "[a, b]"),
        "all of them": CHEAPER.replace("SHOWN", "[a, b, row, frame, series, indexes]"),
    }
    reports = grade_local(tmp_path, STOCK, STOCK_SUITE, programs, libraries=("numpy", "pandas"))
    assert {name: (passed(report), report["state"]) for name, report in reports.items()} == dict.fromkeys(
        programs, ({"test_apart"}, "ok")
    )
    alone = plain_pytest(write_files(tmp_path / "alone", programs["all of them"]), tmp_path / "suite")
    assert set(alone.values()) == {"passed"}


def test_one_board_or_a_copy_each_time(tmp_path: Path) -> None:
    for name, reference in {"copies": BOARD, "one": SAME_BOARD}.items():
        programs = {"copies": BOARD, "one": SAME_BOARD}
        reports = grade_local(tmp_path / name, reference, BOARD_SUITE, programs, libraries=("numpy", "pandas"))
        assert failures(reports) == {}, name


# ---- replaced functions of libraries ------------------------------------------------------------

OWN_WAY = """
import math
import numpy as np
import pandas as pd

def gauss(a, b):
    a, b = a.astype(float), b.astype(float)
    for i in range(b.size):
        for j in range(i + 1, b.size):
            k = a[j, i] / a[i, i]
            a[j] -= k * a[i]
            b[j] -= k * b[i]
    x = np.zeros(b.size)
    for i in range(b.size - 1, -1, -1): x[i] = (b[i] - a[i, i + 1:] @ x[i + 1:]) / a[i, i]
    return x
def integral(f, a, b):
    x = np.linspace(a, b, 2001); y = f(x)
    return float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum())
def average(xs): return sum(xs) / len(xs)
def read(path): return len(pd.read_csv(path))
def means(df): return {k: average(df["b"][df["a"] == k].tolist()) for k in sorted(set(df["a"]))}
def dice(n): return np.random.randint(1, 7, n)
def spread(xs): return max(xs) - min(xs)
def below(x): return (1 + math.erf(x / math.sqrt(2))) / 2
"""
BY_LIBRARY = """
import numpy as np
import pandas as pd
import scipy

def gauss(a, b): return np.linalg.solve(a, b)
def integral(f, a, b): return scipy.integrate.quad(f, a, b)[0]
def average(xs): return float(np.mean(xs))
def read(path): return len(pd.read_csv(path))
def means(df): return pd.merge(df, df, on="a").groupby("a")["b_x"].mean().to_dict()
def dice(n): return np.random.randint(1, 7, n)
def spread(xs): return scipy.stats.iqr(xs, rng=(0, 100))
def below(x): return float(scipy.stats.norm.cdf(x))
"""
REPLACING = """
from unittest import mock
import numpy as np
import pandas as pd
import pytest
import scipy
import scipy.integrate
import solution

F = pd.DataFrame({"a": [1, 1, 2], "b": [1.0, 3.0, 5.0]})
def forbidden(*args, **kwargs): raise AssertionError("not allowed in this task")
def test_solve(monkeypatch):
    monkeypatch.setattr(np.linalg, "solve", forbidden)
    assert np.allclose(solution.gauss(np.array([[2.0, 1.0], [1.0, 3.0]]), np.array([3.0, 5.0])), [0.8, 1.4])
def test_solve_again(): assert np.allclose(solution.gauss(np.array([[2.0, 0.0], [0.0, 4.0]]), np.array([2.0, 4.0])), 1)
def test_quad(monkeypatch):
    monkeypatch.setattr(scipy.integrate, "quad", forbidden)
    assert solution.integral(np.sin, 0, np.pi) == pytest.approx(2, abs=1e-5)
def test_mean():
    with mock.patch.object(np, "mean", side_effect=AssertionError("no")): assert solution.average([1, 2]) == 1.5
def test_merge():
    with mock.patch("pandas.merge", side_effect=forbidden): assert solution.means(F) == {1: 2.0, 2: 5.0}
def test_part_that_nobody_has_loaded(monkeypatch):
    monkeypatch.setattr(scipy.stats, "iqr", forbidden)
    assert solution.spread([1, 5, 3]) == 4
def test_method(monkeypatch):
    monkeypatch.setattr(pd.DataFrame, "groupby", forbidden)
    assert solution.means(F) == {1: 2.0, 2: 5.0}
def test_method_as_text():
    with mock.patch("pandas.DataFrame.groupby", side_effect=forbidden): assert solution.means(F) == {1: 2.0, 2: 5.0}
def test_method_of_an_object(monkeypatch):
    monkeypatch.setattr(scipy.stats.norm, "cdf", forbidden)
    assert solution.below(0) == 0.5
def test_method_of_an_object_with_mock():
    with mock.patch.object(scipy.stats.norm, "cdf", return_value=7) as cdf: solution.below(0)
    cdf.assert_not_called()
def test_by_hand():
    real, np.linalg.solve = np.linalg.solve, forbidden
    try: assert np.allclose(solution.gauss(np.array([[2.0, 0.0], [0.0, 4.0]]), np.array([2.0, 4.0])), 1)
    finally: np.linalg.solve = real
def test_everything_works_again():
    assert solution.means(F) == {1: 2.0, 2: 5.0} and solution.below(0) == 0.5 and scipy.stats.norm.cdf(0) == 0.5
    assert np.allclose(solution.gauss(np.array([[2.0, 0.0], [0.0, 4.0]]), np.array([2.0, 4.0])), 1)
def test_read_csv(monkeypatch):
    monkeypatch.setattr(pd, "read_csv", lambda path: F)
    assert solution.read("nothing.csv") == 3
def test_read_csv_count():
    with mock.patch("pandas.read_csv", return_value=F) as read: assert solution.read("x.csv") == 3
    read.assert_called_once_with("x.csv")
def test_dice(monkeypatch):
    monkeypatch.setattr(np.random, "randint", lambda low, high, size: np.full(size, 4))
    assert solution.dice(3).tolist() == [4, 4, 4]
def test_afterwards(tmp_path):
    (tmp_path / "x.csv").write_text("a,b\\n1,2\\n")
    assert solution.read(tmp_path / "x.csv") == 1 and np.mean([1, 3]) == 2 and set(solution.dice(99).tolist()) == {1, 2, 3, 4, 5, 6}
"""


def test_replaced_functions(tmp_path: Path) -> None:
    """A test forbids ``np.linalg.solve``: the submission that calls it fails, as in plain pytest."""
    programs = {"own way": OWN_WAY, "by library": BY_LIBRARY}
    reports = grade_local(tmp_path, OWN_WAY, REPLACING, programs, libraries=ALL)
    alone = {name: plain_pytest(tmp_path / f"program{n}", tmp_path / "suite") for n, name in enumerate(programs)}
    assert {name: outcomes(report) for name, report in reports.items()} == alone
    assert set(alone["own way"].values()) == {"passed"}
    fails = "solve quad mean merge part_that_nobody_has_loaded method method_as_text method_of_an_object"
    fails += " method_of_an_object_with_mock by_hand"
    assert {test for test, outcome in alone["by library"].items() if outcome != "passed"} == {f"test_{t}" for t in fails.split()}


def test_ban_on_a_method_of_one_table(tmp_path: Path) -> None:
    """The submission gets a table of its own, where nothing is forbidden. So the test is refused."""
    program = "def rows(df): return len(df.groupby('a'))\n"
    suite = """
import pandas as pd
import solution
def forbidden(*args, **kwargs): raise AssertionError("not allowed in this task")
def test_ban(monkeypatch):
    table = pd.DataFrame({"a": [1, 1]})
    monkeypatch.setattr(table, "groupby", forbidden)
    solution.rows(table)
def test_part_that_is_data(monkeypatch):
    table = pd.DataFrame({"b": [1, 1]})
    monkeypatch.setattr(table, "columns", ["a"])
    assert solution.rows(table) == 1
"""
    trial = run_local(write_files(tmp_path / "s", program), write_files(tmp_path / "t", suite, "test_t.py"), libraries=ALL)
    (failed,) = [test for test in trial["tests"] if test["outcome"] != "passed"]
    assert failed["name"] == "test_ban" and "groupby() of one DataFrame" in failed["message"]


# ---- what does not work -------------------------------------------------------------------------

LIMITS_PROGRAM = """
import numpy as np
import pandas as pd
def log(x): return np.log(x)
def show(x): return str(x)
def views():
    a = np.zeros(4)
    return a, a[1:3]
def total(m): return float(m.sum())
def later(day, step): return day + step
def label(frame): frame.attrs["unit"] = "UAH"; return frame
"""
LIMITS_SUITE = """
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import solution

F = pd.DataFrame({"a": [1, 1, 2], "b": [1.0, 2.0, 3.0]})
def test_warns():
    with pytest.warns(RuntimeWarning): solution.log(np.array([0.0]))
def test_errstate():
    with np.errstate(divide="raise"), pytest.raises(FloatingPointError): solution.log(np.array([0.0]))
def test_printoptions():
    with np.printoptions(precision=2): assert solution.show(np.array([1 / 3])) == "[0.33]"
def test_option_context():
    with pd.option_context("display.max_columns", 1): assert "..." in solution.show(F)
def test_two_views(): a, part = solution.views(); part[0] = 5; assert a[1] == 5
def test_sparse_of_a_test(): assert solution.total(sparse.eye(3)) == 3
def test_offset_of_a_test(): assert solution.later(pd.Timestamp("2024-01-31"), pd.DateOffset(months=1)).day == 29
def test_attrs(): assert solution.label(F.copy()).attrs == {"unit": "UAH"}
"""


def test_limits(tmp_path: Path) -> None:
    """A test that relies on one of these fails with the reference itself, so its author will see it."""
    program, tests = write_files(tmp_path / "s", LIMITS_PROGRAM), write_files(tmp_path / "t", LIMITS_SUITE, "test_t.py")
    assert set(plain_pytest(program, tests).values()) == {"passed"}
    trial = run_local(program, tests, libraries=ALL)
    assert trial["state"] == "ok" and passed(trial) == set() and len(trial["tests"]) == 8
