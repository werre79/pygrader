"""The two programs that run inside the sandbox containers, and the input of the judge.

``pygrader_judge.py`` runs the tests, ``pygrader_student.py`` runs the submission, and
``pygrader_wire.py`` is the format they talk in. ``pygrader_places.py`` knows where each value comes
to the tests and what the reference solution has there, ``pygrader_proxies.py`` is what they hold in
place of the submission's objects, ``pygrader_replaced.py`` repeats for the submission what a test
replaces, ``pygrader_libraries.py`` loads what the task allows, ``pygrader_arrays.py`` and
``pygrader_tables.py`` add the types of numpy and pandas to the format, and ``pygrader_answers.py``
finds arrays that numpy would call equal to anything. ``pygrader_random.py`` makes random data and
compares what the submission answers with what the reference did, and ``pygrader_edges.py`` finds for it
the numbers that the reference rounds. They are mounted into the containers as plain files and never
imported here, so they may use only the standard library (the judge also pytest, and the files about
arrays, tables and answers what their first lines say).
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pygrader.libraries import hidden_modules

RUNTIME_DIR = Path(__file__).parent
RUNTIME_FILES = (
    "pygrader_wire.py",
    "pygrader_libraries.py",
    "pygrader_arrays.py",
    "pygrader_tables.py",
    "pygrader_answers.py",
    "pygrader_places.py",
    "pygrader_proxies.py",
    "pygrader_replaced.py",
    "pygrader_random.py",
    "pygrader_edges.py",
    "pygrader_judge.py",
    "pygrader_student.py",
)

# What the reference solution may hand to the tests, as the judge records it: the modules the
# tests import, and the places where they get a function, a class or an object.
Contract = dict[str, Any]


def _read_files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): base64.b64encode(path.read_bytes()).decode("ascii")
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def module_names(submission_dir: Path) -> dict[str, bool]:
    """Every module a test could import, and whether it is a package: ``{"calc": True, "calc.parser": False}``."""
    found: dict[str, bool] = {}
    for file in sorted(submission_dir.rglob("*.py")):
        parts = file.relative_to(submission_dir).with_suffix("").parts
        if not all(part.isidentifier() for part in parts):
            continue
        for depth in range(1, len(parts)):
            found[".".join(parts[:depth])] = True
        if parts[-1] != "__init__":
            found.setdefault(".".join(parts), False)
    return found


def judge_config(
    submission_dir: Path, tests_dir: Path, contract: Contract | None, libraries: Sequence[str] = ()
) -> dict[str, Any]:
    """What the judge reads from its standard input; the caller adds the limits and the paths.

    Without a contract the judge records one, and then it may import any module of the submission.
    """
    return {
        "tests": _read_files(tests_dir),
        "contract": contract,
        "modules": module_names(submission_dir) if contract is None else {},
        "libraries": list(libraries),
        "hidden": list(hidden_modules(libraries)),
    }


def random_config(
    submission_dir: Path, entry_file: str, job: dict[str, Any], contract: Contract | None, libraries: Sequence[str] = ()
) -> dict[str, Any]:
    """``judge_config`` for the suite that PyGrader writes itself: one test for each check in ``job["only"]``.

    ``job`` has the mode, "make" for examples and answers of the reference or "check" for a submission,
    and all the checks. It stays in the memory of the judge. Its code is a file of the tests, so what
    is replaced there is replaced for the submission too.
    """
    module = entry_file.removesuffix(".py").replace("/", ".")
    suite = "import pygrader_random\n" + "".join(
        f"def test_{number}(): pygrader_random.run({number}, {module!r})\n" for number in job["only"]
    )
    files = {"pygrader_random.py": (RUNTIME_DIR / "pygrader_random.py").read_bytes(), "test_random.py": suite.encode()}
    return {
        "tests": {name: base64.b64encode(data).decode("ascii") for name, data in files.items()},
        "contract": contract,
        "modules": module_names(submission_dir) if contract is None else {},
        "libraries": list(libraries),
        "hidden": list(hidden_modules(libraries)),
        "random": job,
    }


def student_args(libraries: Sequence[str]) -> list[str]:
    """What the submission's process gets after its socket and its folder."""
    return [",".join(libraries), ",".join(hidden_modules(libraries))]
