"""When a contract is recorded, reused, refused, and what it depends on."""

from __future__ import annotations

import io
import json
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from pygrader import contracts
from pygrader.config import Settings
from pygrader.contracts import ReferenceFailsError, ensure_contracts
from pygrader.models import TaskSpec, VisibleSuiteResult
from pygrader.models import TestCaseResult as CaseResult
from pygrader.sandbox import cleanup_orphan_run_dirs
from pygrader.tasks import InfraConfigError, load_task

TASKS = Path(__file__).resolve().parents[1] / "tasks"
IMAGE = "sha256:image"
Task = tuple[TaskSpec, Path, Settings, str]  # what ``ensure_contracts`` takes


class FakeRecorder:
    """Stands in for ``record_contract``; keeps the names of the files it was given."""

    def __init__(self) -> None:
        self.staged: list[list[str]] = []
        self.ran_in: list[tuple[str, tuple[str, ...]]] = []
        self.folders: list[Path] = []
        self.failing: str | None = None

    def __call__(
        self, reference: Path, suite: Path, _limits: Any, image: str, *, libraries: tuple[str, ...], **_kwargs: Any
    ) -> tuple[Any, None, dict[str, Any]]:
        self.ran_in.append((image, libraries))
        files = sorted(p.relative_to(reference).as_posix() for p in reference.rglob("*") if p.is_file())
        self.staged.append(files)
        self.folders.append(reference.parent)
        status = "failed" if suite.name == self.failing else "passed"
        case = CaseResult(name="test_x", status=status, duration_ms=1, message=None)
        passed = int(status == "passed")
        result = VisibleSuiteResult(verdict="OK", duration_ms=1, passed=passed, total=1, cases=[case])
        return result, None, {"modules": {}, "places": [suite.name]}


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> FakeRecorder:
    fake = FakeRecorder()
    monkeypatch.setattr(contracts, "record_contract", fake)
    return fake


@pytest.fixture
def task(tmp_path: Path) -> Task:
    root = tmp_path / "tasks" / "task_01_grade_stats"
    shutil.copytree(TASKS / "task_01_grade_stats", root)
    settings = Settings(
        base_dir=tmp_path,
        tasks_dir=tmp_path / "tasks",
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data/p.db",
        runs_dir=tmp_path / "data/runs",
    )
    return load_task("task_01_grade_stats", tmp_path / "tasks"), root, settings, IMAGE


def _stored(settings: Settings) -> list[Path]:
    return sorted(settings.contracts_root.iterdir())


def test_recorded_once_and_then_read_from_disk(
    task: Task, recorder: FakeRecorder
) -> None:
    first = ensure_contracts(*task)
    assert first == {
        "tests_visible": {"modules": {}, "places": ["tests_visible"]},
        "tests_hidden": {"modules": {}, "places": ["tests_hidden"]},
    }
    assert ensure_contracts(*task) == first
    assert recorder.staged == [["solution.py"], ["solution.py"]]
    (stored,) = _stored(task[2])
    assert json.loads(stored.read_bytes()) == first


@pytest.mark.parametrize("changed", ["tests_visible/test_visible.py", "tests_hidden/test_hidden.py", "reference/solution.py"])
def test_any_change_of_the_task_is_recorded_again(
    task: Task, recorder: FakeRecorder, changed: str
) -> None:
    _spec, root, settings, _image = task
    ensure_contracts(*task)
    path = root / changed
    path.write_bytes(path.read_bytes() + b"\n")
    ensure_contracts(*task)
    assert len(recorder.staged) == 4 and len(_stored(settings)) == 2


def test_another_image_or_other_libraries_are_recorded_again(task: Task, recorder: FakeRecorder) -> None:
    spec, root, settings, image = task
    ensure_contracts(*task)
    ensure_contracts(spec, root, settings, "sha256:rebuilt")
    ensure_contracts(spec.model_copy(update={"libraries": ("numpy",)}), root, settings, image)
    assert recorder.ran_in[::2] == [(image, ()), ("sha256:rebuilt", ()), (image, ("numpy",))]
    assert len(_stored(settings)) == 3


def test_a_new_sandbox_runtime_is_recorded_again(
    task: Task,
    recorder: FakeRecorder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ensure_contracts(*task)
    newer = tmp_path / "runtime"
    shutil.copytree(contracts.RUNTIME_DIR, newer)
    (newer / "pygrader_judge.py").write_text("# newer", encoding="utf-8")
    monkeypatch.setattr(contracts, "RUNTIME_DIR", newer)
    ensure_contracts(*task)
    assert len(recorder.staged) == 4


def test_bytecode_next_to_the_tests_changes_nothing(
    task: Task, recorder: FakeRecorder
) -> None:
    ensure_contracts(*task)
    cache = task[1] / "tests_visible" / "__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "test_visible.pyc").write_bytes(b"junk")
    ensure_contracts(*task)
    assert len(recorder.staged) == 2


def test_reference_under_another_name_is_renamed_like_a_submission(
    task: Task, recorder: FakeRecorder
) -> None:
    reference = task[1] / "reference"
    (reference / "solution.py").rename(reference / "my answer.py")
    ensure_contracts(*task)
    assert recorder.staged[0] == ["solution.py"]


@pytest.mark.parametrize("packed", [False, True], ids=["folder", "zip"])
def test_package_reference(tmp_path: Path, recorder: FakeRecorder, packed: bool) -> None:
    root = tmp_path / "tasks" / "task_02_mini_package"
    shutil.copytree(TASKS / "task_02_mini_package", root)
    reference = root / "reference"
    if packed:
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zf:
            for path in sorted((reference / "calc").glob("*.py")):
                zf.write(path, f"project/calc/{path.name}")
        shutil.rmtree(reference / "calc")
        (reference / "answer.zip").write_bytes(archive.getvalue())
    settings = Settings(
        base_dir=tmp_path,
        tasks_dir=tmp_path / "tasks",
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data/p.db",
        runs_dir=tmp_path / "data/runs",
    )
    ensure_contracts(load_task("task_02_mini_package", tmp_path / "tasks"), root, settings, IMAGE)
    assert recorder.staged[0] == ["calc/__init__.py", "calc/metrics.py", "calc/parser.py"]


def test_failing_reference_stores_nothing_and_shows_where(
    task: Task, recorder: FakeRecorder
) -> None:
    recorder.failing = "tests_hidden"
    with pytest.raises(ReferenceFailsError, match="does not pass the tests of this task$") as caught:
        ensure_contracts(*task)
    assert caught.value.details == "tests_hidden: test_x: failed"
    assert [caught.value.results[suite][0].passed for suite in ("tests_visible", "tests_hidden")] == [1, 0]
    assert not task[2].contracts_root.exists()


def test_old_image_names_the_command(task: Task, monkeypatch: pytest.MonkeyPatch) -> None:
    """The images from before the last version have no Hypothesis: the teacher has to build them again."""

    def fails(message: str) -> str:
        case = CaseResult(name="test_x", status="error", duration_ms=1, message=message)
        result = VisibleSuiteResult(verdict="OK", duration_ms=1, passed=0, total=1, cases=[case])
        monkeypatch.setattr(contracts, "record_contract", lambda *_args, **_kwargs: (result, None, {"modules": {}}))
        with pytest.raises(ReferenceFailsError) as caught:
            ensure_contracts(*task)
        return caught.value.details

    details = fails("ImportError while importing test module\n" * 50 + "E   ModuleNotFoundError: No module named 'hypothesis'")
    assert details.startswith("В образах ще немає бібліотеки Hypothesis. Виконайте `pygrader build-images`; tests_visible: test_x")
    assert len(details) == 1000
    assert "build-images" not in fails("E   ModuleNotFoundError: No module named 'hypothesis_of_mine'")


def test_refused_test_files_are_no_failure_of_the_reference(task: Task) -> None:
    """Rules may become stricter after a task was published: its teacher has to read what to repair."""
    for suite in ("tests_visible", "tests_hidden"):
        shutil.rmtree(task[1] / suite)
        (task[1] / suite).mkdir()
        (task[1] / suite / "test_x.py").write_text(
            "import runpy\n\ndef test_a():\n    runpy.run_path('a.py')\n", encoding="utf-8"
        )
    with pytest.raises(ReferenceFailsError, match="^The tests of this task cannot be run") as caught:
        ensure_contracts(*task)
    reason = "test_x.py, line 4: run_path in tests would run what the submission writes"
    assert [part.partition(": ")[0] for part in caught.value.details.split("; ")] == ["tests_visible", "tests_hidden"]
    assert caught.value.details.count(reason) == 2 and reason not in str(caught.value)
    assert not task[2].contracts_root.exists()


def test_task_without_reference(task: Task, recorder: FakeRecorder) -> None:
    shutil.rmtree(task[1] / "reference")
    with pytest.raises(InfraConfigError, match="task_01_grade_stats has no reference solution"):
        ensure_contracts(*task)
    assert recorder.staged == []


def test_what_a_killed_recording_leaves_is_removed_at_the_next_start(
    task: Task, recorder: FakeRecorder, tmp_path: Path
) -> None:
    ensure_contracts(*task)
    assert not any(folder.exists() for folder in recorder.folders)
    (tmp_path / "left" / recorder.folders[0].name / "submission").mkdir(parents=True)
    assert cleanup_orphan_run_dirs(tmp_root=tmp_path / "left") == 1


def test_reference_that_no_student_could_submit(
    task: Task, recorder: FakeRecorder
) -> None:
    (task[1] / "reference" / "solution.py").rename(task[1] / "reference" / "solution.txt")
    with pytest.raises(InfraConfigError, match="is not accepted"):
        ensure_contracts(*task)
    assert recorder.staged == []


def test_damaged_file_is_an_error_not_a_free_pass(
    task: Task, recorder: FakeRecorder
) -> None:
    ensure_contracts(*task)
    _stored(task[2])[0].write_text('{"tests_vis', encoding="utf-8")
    with pytest.raises(InfraConfigError, match="Damaged contract file"):
        ensure_contracts(*task)


def test_first_submissions_at_once_record_only_once(
    task: Task, recorder: FakeRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    together = threading.Barrier(4)

    def slow_recorder(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.05)
        return recorder(*args, **kwargs)

    monkeypatch.setattr(contracts, "record_contract", slow_recorder)

    def grade(_number: int) -> Any:
        together.wait()
        return ensure_contracts(*task)

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(grade, range(4)))
    assert all(result == results[0] for result in results)
    assert len(recorder.staged) == 2 and len(_stored(task[2])) == 1
