"""The checks with random data in real containers: a program that goes down there loses one check."""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_web import _make_settings

from pygrader.config import Settings
from pygrader.contracts import ensure_random
from pygrader.ingest import ingest_submission
from pygrader.models import RandomCheckResult, TaskSpec
from pygrader.random_suite import run_checks
from pygrader.sandbox import RUN_DIR_PREFIX, sandbox_image
from pygrader.task_store import ResolvedTask, TaskStore, read_random

pytestmark = pytest.mark.integration

TEXT = """
top_k(lists(integers(0, 9), 1, 6), integers(1, 3))

# площа круга
round(area(floats(0.1, 9)), 2)
"""
RIGHT = """
import math

def top_k(xs, k):
    return sorted(set(xs), reverse=True)[:k]

def area(r):
    return math.pi * r ** 2
"""


def _docker(*args: str) -> list[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=True).stdout.split()


def _left() -> tuple[list[str], list[str], list[Path]]:
    ours = "label=pygrader.managed=1"
    folders = [p for p in Path("/tmp").glob(f"{RUN_DIR_PREFIX}*") if p.is_dir()]
    return _docker("ps", "-aq", "--filter", ours), _docker("volume", "ls", "-q", "--filter", ours), folders


@pytest.fixture(autouse=True)
def _nothing_is_left() -> Iterator[None]:
    before = _left()
    yield
    assert _left() == before


def _task(settings: Settings, text: str, reference: str, libraries: tuple[str, ...] = ()) -> ResolvedTask:
    spec = TaskSpec.model_validate({
        "id": "demo", "title": "Demo", "description": "", "entry_file": "solution.py", "random_data": text,
        "weights": {"visible_tests": 30, "hidden_tests": 30, "static_analysis": 20, "random_data": 20},
        "limits": {"timeout_s": 4}, "libraries": libraries,
    })  # fmt: skip
    store, tests = TaskStore.from_settings(settings), {"test_t.py": b"def test_a(): pass"}
    store.create_version(
        "demo", spec, visible=tests, hidden=tests, reference=("solution.py", reference.encode()), base_version=None
    )
    return store.resolve_version("demo", 1)


@pytest.fixture(scope="module")
def trial(tmp_path_factory: pytest.TempPathFactory) -> tuple[ResolvedTask, Settings, str, Any]:
    """The trial run of the reference: the examples are made and answered in real containers."""
    settings = _make_settings(tmp_path_factory.mktemp("random"))
    task = _task(settings, TEXT, RIGHT)
    image = sandbox_image((), settings)
    return task, settings, image, ensure_random(task.spec, task.root, settings, image, make=True)


def _run(trial: Any, folder: Path, program: str) -> list[RandomCheckResult]:
    task, _settings, image, (checks, contract) = trial
    ingest_submission(folder / "work", "solution.py", code_text=program)  # readable for the user of the container
    result, error = run_checks(folder / "work", task.spec, checks, image, contract=contract)
    assert (result.verdict, error) == ("OK", None)
    return result.checks


def test_trial(trial: Any) -> None:
    task, settings, image, (checks, contract) = trial
    record = read_random(task.root)
    assert record is not None and record["checks"] == checks and [c["examples"] for c in checks] == [100, 100]
    assert ensure_random(task.spec, task.root, settings, image) == (checks, contract)


def test_right_and_wrong(trial: Any, tmp_path: Path) -> None:
    top, area = _run(trial, tmp_path, RIGHT)
    assert (top.status, area.status, top.examples, area.examples) == ("passed", "passed", 100, 100)
    top, area = _run(trial, tmp_path, RIGHT.replace("set(xs)", "xs"))
    assert (top.status, area.status) == ("failed", "passed") and top.example is not None and top.got != top.expected


@pytest.mark.parametrize(("body", "note"), [
    ("while True: pass", "не відповіла за 4 с"),
    ("os._exit(1)", "завершилася посеред перевірки"),
    ("hold = [bytes(range(256)) * 40_000 for _ in range(1000)]", "вичерпала пам'ять (256 МіБ)"),
])  # fmt: skip
def test_program_that_goes_down(trial: Any, tmp_path: Path, body: str, note: str) -> None:
    program = "import os\n" + RIGHT.replace("return sorted", f"{body}\n    return sorted")
    top, area = _run(trial, tmp_path, program)
    assert (top.status, top.note, area.status) == ("failed", note, "passed")
    assert top.example is not None and top.example.startswith("top_k([")


def test_somebody_stops_the_container(trial: Any, tmp_path: Path) -> None:
    """The work gets its points: the program is asked again in a new pair."""
    killed: list[str] = []

    def kill() -> None:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not killed:
            for name in _docker("ps", "--filter", "label=pygrader.managed=1", "--format", "{{.Names}}"):
                if name.startswith("pygrader_student"):
                    time.sleep(1)  # the program is loading
                    killed.extend(_docker("kill", name))
            time.sleep(0.05)

    thread = threading.Thread(target=kill)
    thread.start()
    checks = _run(trial, tmp_path, f"import time\ntime.sleep(2)\n{RIGHT}")
    thread.join()
    assert killed and [check.status for check in checks] == ["passed", "passed"]


def test_task_with_libraries(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    text = "n = integers(1, 4)\nsolve(arrays(floats(-9, 9), n, n) + 50 * np.eye(n), arrays(floats(-9, 9), n))"
    task = _task(settings, text, "import numpy as np\n\ndef solve(a, b):\n    return np.linalg.solve(a, b)\n", ("numpy",))
    image = sandbox_image(task.spec.libraries, settings)
    checks, contract = ensure_random(task.spec, task.root, settings, image, make=True)
    assert checks[0]["examples"] == 100
    trial = task, settings, image, (checks, contract)
    [check] = _run(trial, tmp_path, "import numpy as np\n\ndef solve(a, b):\n    return list(np.linalg.inv(a) @ b)\n")
    assert check.status == "passed"
    [check] = _run(trial, tmp_path, "def solve(a, b):\n    return b\n")
    assert check.status == "failed" and check.example is not None and "np.array" in check.example
