"""Static discovery: it must list exactly what pytest will run, and refuse unsafe tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from pygrader.suite_discovery import discover_tests


def _suite(tests_dir: Path, **files: str) -> Path:
    tests_dir.mkdir(parents=True, exist_ok=True)
    for stem, code in files.items():
        (tests_dir / f"{stem}.py").write_text(code, encoding="utf-8")
    return tests_dir


def test_lists_functions_and_methods_with_their_files(tmp_path: Path) -> None:
    suite = _suite(
        tmp_path,
        helpers="def test_not_collected():\n    pass\n",
        test_b="def helper():\n    return 1\n\ndef test_alpha():\n    assert helper()\n",
        test_a="class TestGroup:\n    def test_beta(self):\n        assert True\n",
    )
    assert discover_tests(suite) == [("test_a.py", "TestGroup.test_beta"), ("test_b.py", "test_alpha")]


def test_same_name_in_two_files_is_two_tests(tmp_path: Path) -> None:
    code = "def test_same():\n    pass\n"
    assert len(discover_tests(_suite(tmp_path, test_a=code, test_b=code))) == 2


@pytest.mark.parametrize(
    "code",
    [
        "@pytest.mark.parametrize('x', [1, 2])\ndef test_p(x):\n    assert x\n",
        "@pytest.fixture(params=[1, 2])\ndef x(request):\n    return request.param\n\ndef test_p(x):\n    assert x\n",
        "def pytest_generate_tests(metafunc):\n    metafunc.parametrize('x', [1])\n\ndef test_p(x):\n    assert x\n",
        "def test_p(subtests):\n    with subtests.test():\n        assert True\n",
    ],
    ids=["parametrize", "fixture-params", "generate-tests", "subtests"],
)
def test_a_test_with_many_cases_is_one_entry(tmp_path: Path, code: str) -> None:
    assert discover_tests(_suite(tmp_path, test_p="import pytest\n\n" + code)) == [("test_p.py", "test_p")]


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("def not_a_test():\n    pass\n", "No static tests found"),
        ("def test_a():\n    pass\n\ndef test_a():\n    pass\n", "Two tests are called test_a"),
        (
            (
                "class TestBase:\n    def test_a(self):\n        pass\n\n"
                "class TestChild(TestBase):\n    def test_b(self):\n        pass\n"
            ),
            "inherit",
        ),
        ("from helpers import Mixin\n\nclass TestX(Mixin):\n    def test_b(self):\n        pass\n", "inherit"),
        (
            (
                "import unittest\n\nclass Base(unittest.TestCase):\n    def test_a(self):\n        pass\n\n"
                "class CalcTests(Base):\n    def test_b(self):\n        pass\n"
            ),
            "inherit",
        ),
        ("class TestOuter:\n    class TestInner:\n        def test_a(self):\n            pass\n", "Nested"),
    ],
    ids=["no-tests", "same-name", "inherited-class", "mixin-base", "inherited-testcase", "nested-class"],
)
def test_rejects_what_it_cannot_list(tmp_path: Path, code: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        discover_tests(_suite(tmp_path, test_x=code))


@pytest.mark.parametrize(
    "line",
    [
        "eval(text())",
        "exec(text())",
        "compile(text(), 'x', 'exec')",
        "__import__('os') and eval('1')",
    ],
)
def test_rejects_calls_that_run_what_the_submission_returned(tmp_path: Path, line: str) -> None:
    code = f"from solution import text\n\ndef test_a():\n    assert {line}\n"
    with pytest.raises(ValueError, match=r"^test_x\.py, line \d+: .*would run what the submission returns$"):
        discover_tests(_suite(tmp_path, test_x=code))


@pytest.mark.parametrize("line", ["import pickle", "from pickle import loads", "import marshal as m", "import shelve"])
def test_rejects_modules_that_run_what_the_submission_wrote(tmp_path: Path, line: str) -> None:
    suite = _suite(tmp_path, test_x="def test_a():\n    pass\n", helpers=line + "\n")
    with pytest.raises(ValueError, match=r"^helpers\.py, line 1: .*would run what the submission writes$"):
        discover_tests(suite)


@pytest.mark.parametrize(
    ("imports", "line"),
    [
        ("import pandas as pd", "pd.read_pickle(p)"),
        ("import pandas as pd", "all(map(pd.read_pickle, p))"),
        ("import pandas.io", "pandas.io.pickle.read_pickle(p)"),
        ("from pandas import read_pickle as read_it", "read_it(p)"),
        ("from pandas import *", "read_pickle(p)"),
        ("pd = pytest.importorskip('pandas')", "pd.read_pickle(p)"),
        ("import numpy as np", "np.load(p, allow_pickle=True)"),
        ("import numpy as np", "np.load(p, allow_pickle=flag)"),
        ("import numpy as np", "np.load(file=p, allow_pickle=1)"),
        ("import numpy as np", "np.load(p, None, True)"),
        ("import numpy as np", "np.load(p, *flag)"),
        ("import numpy as np", "np.load(p, **flag)"),
        ("import numpy.lib.npyio as files", "files.load(p, None, flag)"),
        ("from numpy import load", "load(p, None, True)"),
        ("from numpy import *", "load(p, None, True)"),
        ("import runpy", "runpy.run_path(p)"),
        ("from runpy import run_path", "run_path(p)"),
    ],
)
def test_rejects_files_that_run_when_they_are_read(tmp_path: Path, imports: str, line: str) -> None:
    """The submission has written the file, so its code would run beside the tests."""
    helpers = f"import pytest\n{imports}\n\ndef read(p, flag=False):\n    return {line}\n"
    suite = _suite(tmp_path, test_x="def test_a():\n    pass\n", helpers=helpers)
    with pytest.raises(ValueError, match=r"^helpers\.py, line 5: .* in tests would run what the submission writes$"):
        discover_tests(suite)


@pytest.mark.parametrize(
    ("imports", "line"),
    [
        ("import numpy as np", "np.load(p)"),
        ("import numpy as np", "np.load(p, allow_pickle=False)"),
        ("import numpy as np", "np.load(p, 'r', False)"),
        ("import runpy", "runpy.run_module('solution')"),
        ("from solution import Truck", "Truck().load('sand', 5, 2)"),
        ("import solution", "solution.Library().load('books.csv', ';', 'utf-8')"),
        ("from solution import load", "load('level', 3, 'easy')"),
        ("from numpy import *\nfrom solution import load", "load('level', 3, 'easy')"),
        ("from solution import Robot", "Robot().run_path(['N', 'E'])"),
        ("from solution import run_path", "run_path('NNE')"),
    ],
)
def test_accepts_files_with_data_only(tmp_path: Path, imports: str, line: str) -> None:
    """And functions of the submission, whatever they are called: they run in its own process."""
    code = f"{imports}\n\ndef test_a(tmp_path):\n    p = tmp_path\n    assert {line}\n"
    assert discover_tests(_suite(tmp_path, test_x=code)) == [("test_x.py", "test_a")]


def _collected_by_pytest(tests_dir: Path) -> list[tuple[str, str]]:
    listing = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "."],
        cwd=tests_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    node_ids = [line.split("::") for line in listing.stdout.splitlines() if "::" in line]
    return [(file, ".".join(names)) for file, *names in node_ids]


@pytest.mark.parametrize(
    "code",
    [
        "def testcamel():\n    assert True\n",
        "import unittest\n\nclass CalcTests(unittest.TestCase):\n    def test_m(self):\n        pass\n",
        "import unittest\n\nclass TestUnit(unittest.TestCase):\n    def testCamel(self):\n        pass\n",
        "class TestWithInit:\n    def __init__(self):\n        pass\n\n    def test_x(self):\n        pass\n",
        "class TestMethods(object):\n    def testcamel(self):\n        pass\n\n    def helper(self):\n        pass\n",
        "class NotATest:\n    def test_x(self):\n        pass\n",
        "class TestBare:\n    class Helper:\n        pass\n\n    def test_c(self):\n        pass\n",
        (
            "import pytest\nfrom pytest import fixture\n\n@pytest.fixture\ndef test_data():\n    return 1\n\n"
            "@pytest.fixture(scope='module')\ndef test_file():\n    return 2\n\n"
            "class TestAll:\n    @fixture\n    def test_row(self):\n        return 3\n\n"
            "    def test_sum(self, test_data, test_file, test_row):\n        pass\n"
        ),
    ],
    ids=[
        "camelcase-function",
        "testcase-without-test-prefix",
        "testcase-camelcase-method",
        "class-with-init",
        "camelcase-method",
        "plain-class-without-test-prefix",
        "helper-class-inside",
        "fixtures-named-like-tests",
    ],
)
def test_matches_what_pytest_collects(tmp_path: Path, code: str) -> None:
    suite = _suite(tmp_path, test_plain="def test_ok():\n    assert True\n", test_case=code)
    assert sorted(discover_tests(suite)) == sorted(_collected_by_pytest(suite))
