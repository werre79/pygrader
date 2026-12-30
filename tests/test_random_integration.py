"""The checks with random data in real containers: a program that goes down there loses one check."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_admin import samples
from test_web import PROJECT_ROOT, _make_settings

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
    folders = [p for p in Path("/tmp").glob(f"{RUN_DIR_PREFIX}{os.getpid()}_*") if p.is_dir()]  # other tests may run beside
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


# What the samples in the help of the form are about, written in two ways: both are right.
SOLUTION = """
import bisect
import numpy as np

class Stack:
    def __init__(self):
        self.items = []
    def push(self, item):
        self.items.append(item)
    def pop(self):
        return self.items.pop()
    def __len__(self):
        return len(self.items)

def top_k(xs, k): return sorted(xs, reverse=True)[:k]
def solve(a, b): return np.linalg.solve(a, b)
def unique(xs): return list(set(xs))
def average(xs): return sum(xs) / len(xs)
def search(x, seq): return bisect.bisect_left(seq, x)
def add(xs, x): xs.append(x)

if __name__ == "__main__":
    n = int(input())
    print("Sum:", sum(int(x) for x in input().split()))
"""
OTHER = """
import numpy as np

class Stack:
    def __init__(self):
        self.top = None
        self.size = 0
    def push(self, item):
        self.top = (item, self.top)
        self.size += 1
        return self
    def pop(self):
        if self.top is None:
            raise IndexError
        item, self.top = self.top
        self.size -= 1
        return item
    def __len__(self):
        return self.size

def top_k(xs, k):
    xs = xs.copy()
    found = []
    for _ in range(min(k, len(xs))):
        found.append(max(xs))
        xs.remove(max(xs))
    return tuple(found)

def solve(a, b): return (np.linalg.inv(a) @ b).tolist()
def unique(xs): return dict.fromkeys(reversed(xs))
def average(xs): return np.mean(xs)
def search(x, seq): return sum(y <= x for y in seq)
def add(xs, x): xs += [x]

numbers = []
if __name__ == "__main__":
    for _ in range(int(input("How many? ")) and 1):
        numbers += map(int, input("Numbers: ").split())
    total = 0
    for number in numbers:
        total += number
    print("Sum:", total)
"""


def test_samples_of_the_help(tmp_path: Path) -> None:
    form = (PROJECT_ROOT / "src/pygrader/web/templates/admin/task_form.html").read_text(encoding="utf-8")
    given = samples(form)
    settings = _make_settings(tmp_path)
    task = _task(settings, "\n\n".join(given), SOLUTION, ("numpy",))
    image = sandbox_image(("numpy",), settings)
    checks, contract = ensure_random(task.spec, task.root, settings, image, make=True)
    trial = (task, settings, image, (checks, contract))
    assert len(checks) == len(given)  # how many examples each has depends on the speed of the computer
    for number, program in enumerate((SOLUTION, OTHER)):
        results = _run(trial, tmp_path / str(number), program)
        assert [(check.title, check.got, check.expected) for check in results if check.status != "passed"] == []
