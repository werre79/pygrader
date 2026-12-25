"""The two programs that run inside the sandbox containers, and the input of the judge.

``pygrader_judge.py`` runs the tests, ``pygrader_student.py`` runs the submission, and
``pygrader_wire.py`` is the format they talk in. ``pygrader_proxies.py`` is what the tests hold in
place of the submission's objects. They are mounted into the containers as plain files and never
imported here, so they may use only the standard library (the judge also pytest).
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

RUNTIME_DIR = Path(__file__).parent
RUNTIME_FILES = ("pygrader_wire.py", "pygrader_proxies.py", "pygrader_judge.py", "pygrader_student.py")

# What the reference solution may hand to the tests, as the judge records it: the modules the
# tests import, and the places where they get a function, a class or an object.
Contract = dict[str, Any]


def _read_files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): base64.b64encode(path.read_bytes()).decode("ascii")
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def _module_names(submission_dir: Path) -> dict[str, bool]:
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


def judge_config(submission_dir: Path, tests_dir: Path, contract: Contract | None) -> dict[str, Any]:
    """What the judge reads from its standard input; the caller adds the limits and the paths.

    Without a contract the judge records one, and then it may import any module of the submission.
    """
    return {
        "tests": _read_files(tests_dir),
        "contract": contract,
        "modules": _module_names(submission_dir) if contract is None else {},
    }
