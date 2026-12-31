"""Live Docker: tasks that allow libraries, in the real pair of containers."""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path
from typing import Any

import pytest
from local_pair import write_files

from pygrader.models import TaskLimits, VisibleSuiteResult
from pygrader.suite_runner import record_contract, run_sandboxed_pytest

pytestmark = pytest.mark.integration

LIBS, BASE = "pygrader-libs:latest", "pygrader-cs1:latest"
ROOT = Path(__file__).resolve().parents[1]
IN_IMAGE = ROOT / "tests" / "in_image"
NOT_ALLOWED = "No module named 'pandas': this task does not allow it"


def _grade(
    root: Path,
    reference: str,
    suite: str,
    program: str | None = None,
    *,
    libraries: tuple[str, ...] = ("numpy",),
    limits: TaskLimits | None = None,
    reason: str | None = None,
) -> VisibleSuiteResult:
    """The result of ``program``, or of the reference, which must pass every test.

    ``reason`` is why the program gets no result.
    """
    image, limits = LIBS if libraries else BASE, limits or TaskLimits()
    tests, solution = write_files(root / "suite", suite, "test_t.py"), write_files(root / "reference", reference)
    result, error, contract = record_contract(solution, tests, limits, image, libraries=libraries)
    assert error is None and contract is not None, (error, result)
    assert result.passed == result.total > 0, result.cases
    if program is None:
        return result
    graded, error = run_sandboxed_pytest(
        write_files(root / "program", program),
        tests,
        limits,
        image,
        contract=contract,
        include_cases=True,
        libraries=libraries,
    )
    assert error == reason and isinstance(graded, VisibleSuiteResult)
    return graded


@pytest.mark.parametrize("libraries", [("numpy",), ()], ids=["numpy only", "no libraries"])
def test_library_that_is_not_ticked(tmp_path: Path, libraries: tuple[str, ...]) -> None:
    suite = "from solution import total\ndef test_total(): assert total([1, 2]) == 3\n"
    program = "import pandas as pd\ndef total(items): return int(pd.Series(items).sum())\n"
    result = _grade(tmp_path, "def total(items): return sum(items)\n", suite, program, libraries=libraries)
    (case,) = result.cases
    assert result.verdict == "OK" and case.status != "passed" and NOT_ALLOWED in (case.message or "")


HIDDEN_SUITE = """
import importlib.util
import pytest, solution
NAMES = ["pandas", "scipy", "matplotlib", "mpl_toolkits", "PIL", "dateutil", "pylab"]
@pytest.mark.parametrize("name", NAMES)
def test_program(name):
    assert "does not allow it" in solution.imported(name)
    assert solution.found(name) is False
    assert "Error" in solution.imported_past_the_rules(name)
    assert "Error" in solution.in_another_process(name)
@pytest.mark.parametrize("name", NAMES[:-1])  # the last one is a file
def test_folder(name):
    assert solution.files(name) == []
    assert "Read-only" in solution.written(name)
def test_libraries_of_the_image_beside_it():
    assert solution.files("numpy") != []
    assert solution.imported("numpy") == "numpy"
@pytest.mark.parametrize("name", NAMES)
def test_in_the_tests_as_well(name):
    with pytest.raises(ModuleNotFoundError, match="does not allow it"): importlib.import_module(name)
    assert importlib.util.find_spec(name) is None
"""
HIDDEN_PROGRAM = """
import importlib, importlib.util, os, subprocess, sys
import numpy
PACKAGES = os.path.dirname(os.path.dirname(numpy.__file__))
USED = {"pandas": "DataFrame", "scipy": "stats", "matplotlib": "colors", "mpl_toolkits": "mplot3d", "PIL": "Image",
        "dateutil": "parser", "pylab": "plot"}
def imported(name):
    try: return importlib.import_module(name).__name__
    except ImportError as error: return str(error)
def found(name): return importlib.util.find_spec(name) is not None
def imported_past_the_rules(name):
    from importlib.machinery import BuiltinImporter, FileFinder, FrozenImporter, PathFinder
    kept, sys.meta_path[:] = sys.meta_path[:], [BuiltinImporter, FrozenImporter, PathFinder]
    cache = dict(sys.path_importer_cache)
    sys.path_importer_cache.clear()
    try:
        exec(f"from {name} import {USED[name]}")
        return "imported"
    except ImportError as error: return f"{type(error).__name__}: {error}"
    finally:
        sys.meta_path[:] = kept
        sys.path_importer_cache.update(cache)
        for part in [part for part in sys.modules if part.partition(".")[0] == name]: del sys.modules[part]
def in_another_process(name):
    done = subprocess.run([sys.executable, "-c", f"from {name} import {USED[name]}"], capture_output=True, text=True)
    return done.stderr
def files(name): return os.listdir(os.path.join(PACKAGES, name))
def written(name):
    try: open(os.path.join(PACKAGES, name, "x.py"), "w")
    except OSError as error: return str(error)
    return "written"
"""


def test_library_that_is_not_ticked_is_not_there(tmp_path: Path) -> None:
    _grade(tmp_path, HIDDEN_PROGRAM, HIDDEN_SUITE)


def test_optional_import(tmp_path: Path) -> None:
    program = """
import importlib.util
import numpy
try:
    import pandas
except ImportError as error:
    pandas, why = None, str(error)
def parts(): return pandas is None, why, importlib.util.find_spec("scipy") is None
"""
    _grade(tmp_path, program, f"import solution\ndef test_a(): assert solution.parts() == (True, {NOT_ALLOWED!r}, True)\n")


def test_module_of_the_submission_named_like_a_hidden_package(tmp_path: Path) -> None:
    """``cycler`` comes with matplotlib, but in this task it is only the student's file."""
    suite = write_files(tmp_path / "suite", "from cycler import turn\ndef test_a(): assert turn() == 4\n", "test_t.py")
    files = {"solution.py": "import cycler\n", "cycler.py": "import numpy as np\ndef turn(): return int(np.sum([1, 3]))\n"}
    solution = write_files(tmp_path / "reference", files)
    result, error, _contract = record_contract(solution, suite, TaskLimits(), LIBS, libraries=("numpy",))
    assert (error, result.passed, result.total) == (None, 1, 1), result.cases


def test_submission_that_crashes_the_tests(tmp_path: Path) -> None:
    """A library may end the process of the tests on some data: this is not a trouble of Docker.

    numpy does so with an array inside itself, but not every time, so here the test ends the process.
    """
    suite = "import os, solution\ndef test_a():\n    if solution.f() == 2:\n        os.abort()\n"
    reason = "The submission's data crashed the tests"
    result = _grade(tmp_path, "def f(): return 1\n", suite, "def f(): return 2\n", reason=reason)
    assert (result.verdict, result.passed, result.total) == ("SANDBOX_ERROR", 0, 1)


def test_libraries_load_before_the_clock(tmp_path: Path) -> None:
    """All four need about two seconds, twice the time limit of this task."""
    program = """
import matplotlib.pyplot, numpy as np, pandas, scipy
def total(n): return float(np.sum(np.arange(float(n))))
"""
    every = ("numpy", "pandas", "scipy", "matplotlib")
    suite = "import solution\ndef test_a(): assert solution.total(5) == 10.0\n"
    _grade(tmp_path, program, suite, libraries=every, limits=TaskLimits(timeout_s=1))


@pytest.mark.parametrize("libraries", [(), ("numpy",)], ids=["base image", "image with libraries"])
def test_hypothesis_in_the_tests(tmp_path: Path, libraries: tuple[str, ...]) -> None:
    """Both images have it, with its tables ready and read-only. Every program gets the same data."""
    suite = """
import hashlib, os
from hypothesis import given, strategies as st
from solution import size
SEEN = []
@given(st.text(), st.floats())
def test_size(text, number):
    SEEN.append(repr((text, number)))
    assert size(text) == len(text)
def test_data():
    folder = os.environ["HYPOTHESIS_STORAGE_DIRECTORY"]
    tables = [name for _path, _folders, names in os.walk(folder) for name in names]
    raise AssertionError(f"{len(SEEN)} examples {hashlib.sha256(''.join(SEEN).encode()).hexdigest()} "
                         f"{sorted(tables)} {os.access(folder, os.W_OK)} {os.listdir()}")
"""
    image, limits = LIBS if libraries else BASE, TaskLimits()
    tests, right = write_files(tmp_path / "suite", suite, "test_t.py"), "def size(text): return len(text)\n"
    planted = "import os\nos.makedirs('.hypothesis/unicode_data')\nLIMIT = 7919\n"
    reference = write_files(tmp_path / "a", right)
    first, error, contract = record_contract(reference, tests, limits, image, libraries=libraries)
    assert error is None and contract is not None
    options: dict[str, Any] = {"contract": contract, "include_cases": True, "libraries": libraries}
    program = write_files(tmp_path / "b", planted + right)
    second, error = run_sandboxed_pytest(program, tests, limits, image, **options)
    assert error is None and isinstance(second, VisibleSuiteResult)
    (size, data), (size_again, data_again) = first.cases, second.cases
    assert (size.status, size_again.status) == ("passed", "passed"), (size, size_again)
    said, said_again = data.message or "", data_again.message or ""
    assert "100 examples" in said and "charmap.json.gz" in said and "False []" in said, said
    assert said.replace("[]", "['.hypothesis']") == said_again

    brought = write_files(tmp_path / "c", {"solution.py": right, ".hypothesis/unicode_data/1/charmap.json.gz": "x"})
    third, error = run_sandboxed_pytest(brought, tests, limits, image, **options)
    assert error is None and isinstance(third, VisibleSuiteResult)
    assert [case.message for case in third.cases] == [size_again.message, data_again.message]


@pytest.mark.parametrize("file", sorted(path.stem for path in IN_IMAGE.glob("test_*.py")))
def test_in_image(file: str) -> None:
    """The tests that need the libraries run where the libraries are: this computer may have none.

    There the judge and the submission are two plain processes in one container.
    """
    name, inside = f"pygrader-test-{uuid.uuid4().hex[:12]}", "/pygrader/tests/in_image"
    paths = ("/pygrader/src", "/pygrader/src/pygrader/sandbox_runtime", "/pygrader/tests", inside)
    command = [
        *("docker", "run", "--rm", "--init", "--pull=never", "--name", name, "--label", "pygrader.managed=1"),
        *("--network=none", "--read-only", "--user", f"{os.getuid()}:{os.getgid()}", "--memory=1500m", "--cpus=2"),
        *("--tmpfs", "/tmp:rw,exec,size=400m", "-e", "HOME=/tmp", "-e", f"PYTHONPATH={':'.join(paths)}"),
        *("-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "MPLBACKEND=Agg"),
        *("-v", f"{ROOT / 'src'}:/pygrader/src:ro", "-v", f"{ROOT / 'tests'}:/pygrader/tests:ro", LIBS),
        *("python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", "/dev/null"),
        *(f"--rootdir={inside}", f"--confcutdir={inside}", f"{inside}/{file}.py"),
    ]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
    assert done.returncode == 0, done.stdout[-15000:] + done.stderr[-3000:]
