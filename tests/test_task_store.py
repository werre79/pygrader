from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pygrader.models import TaskSpec
from pygrader.task_store import TaskExistsError, TaskStore, VersionConflictError
from pygrader.tasks import TaskNotFoundError

REPO_TASKS = Path(__file__).resolve().parents[1] / "tasks"
VISIBLE = {"test_visible.py": b"def test_a():\n    assert True\n"}
HIDDEN = {"test_hidden.py": b"def test_b():\n    assert True\n"}
REFERENCE = ("solution.py", b"def f():\n    return 1\n")


def _spec(task_id: str = "demo_sum", title: str = "Demo") -> TaskSpec:
    return TaskSpec(id=task_id, title=title, description="d", entry_file="solution.py")


def _store(tmp_path: Path, builtin: Path | None = None) -> TaskStore:
    return TaskStore(builtin if builtin is not None else REPO_TASKS, tmp_path / "web")


def _create(store: TaskStore, *, base: int | None = None, title: str = "Demo") -> int:
    return store.create_version(
        "demo_sum",
        _spec(title=title),
        visible=VISIBLE,
        hidden=HIDDEN,
        reference=REFERENCE,
        base_version=base,
    )


def test_create_version_writes_immutable_versions_atomically(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert _create(store) == 1
    v1_spec = (tmp_path / "web/demo_sum/versions/v1/task.json").read_bytes()
    assert _create(store, base=1, title="Demo 2") == 2

    versions = tmp_path / "web/demo_sum/versions"
    assert sorted(p.name for p in versions.iterdir()) == ["v1", "v2"]
    meta = store.read_meta("demo_sum")
    assert meta.latest_version == 2
    assert meta.published_version is None
    assert (versions / "v1/task.json").read_bytes() == v1_spec
    assert (versions / "v1/tests_hidden/test_hidden.py").read_bytes() == HIDDEN["test_hidden.py"]
    assert (versions / "v1/reference/solution.py").read_bytes() == REFERENCE[1]


def test_hidden_task_is_found_when_asked_for(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _create(store)
    with pytest.raises(TaskNotFoundError):
        store.resolve_published("demo_sum", even_hidden=True)  # a draft has no works yet
    store.publish("demo_sum", 1)
    store.set_hidden("demo_sum", True)
    assert store.resolve_published("demo_sum", even_hidden=True).version == 1
    with pytest.raises(TaskNotFoundError):
        store.resolve_published("demo_sum")


def test_unpublished_or_hidden_web_task_is_not_public(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _create(store)
    with pytest.raises(TaskNotFoundError):
        store.resolve_published("demo_sum")

    store.publish("demo_sum", 1)
    resolved = store.resolve_published("demo_sum")
    assert resolved.version == 1
    assert resolved.source == "web"
    assert resolved.root == (tmp_path / "web/demo_sum/versions/v1").resolve()

    store.set_hidden("demo_sum", True)
    with pytest.raises(TaskNotFoundError):
        store.resolve_published("demo_sum")
    assert [t.spec.id for t in store.list_published()[0]] == [
        "task_01_grade_stats",
        "task_02_mini_package",
    ]


def test_published_version_stays_while_newer_draft_exists(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _create(store)
    store.publish("demo_sum", 1)
    _create(store, base=1, title="Draft")
    assert store.resolve_published("demo_sum").version == 1
    assert store.resolve_published("demo_sum").spec.title == "Demo"
    assert store.resolve_version("demo_sum", 2).spec.title == "Draft"


def test_create_version_conflicts_on_stale_base(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _create(store)
    _create(store, base=1)
    with pytest.raises(VersionConflictError):
        _create(store, base=1)


def test_id_taken_is_case_insensitive_across_builtin_and_web(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.is_id_taken("TASK_01_GRADE_STATS")
    with pytest.raises(TaskExistsError):
        store.create_version(
            "Task_01_grade_stats",
            _spec("Task_01_grade_stats"),
            visible=VISIBLE,
            hidden=HIDDEN,
            reference=REFERENCE,
            base_version=None,
        )
    _create(store)
    assert store.is_id_taken("DEMO_SUM")
    with pytest.raises(TaskExistsError):
        _create(store)


def test_builtin_task_resolves_with_its_directory(tmp_path: Path) -> None:
    resolved = _store(tmp_path).resolve_published("task_01_grade_stats")
    assert resolved.source == "builtin"
    assert resolved.version is None
    assert resolved.root == (REPO_TASKS / "task_01_grade_stats").resolve()


def test_list_published_skips_broken_task_and_reports_it(tmp_path: Path) -> None:
    builtin = tmp_path / "builtin"
    shutil.copytree(REPO_TASKS / "task_01_grade_stats", builtin / "task_01_grade_stats")
    (builtin / "broken_task").mkdir()
    (builtin / "broken_task/task.json").write_text("{not json", encoding="utf-8")

    tasks, errors = _store(tmp_path, builtin).list_published()

    assert [t.spec.id for t in tasks] == ["task_01_grade_stats"]
    assert len(errors) == 1 and "broken_task" in errors[0]


def test_suite_files_and_reference_round_trip(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _create(store)
    resolved = store.resolve_version("demo_sum", 1)
    assert store.suite_files(resolved, "tests_visible") == VISIBLE
    assert store.suite_files(resolved, "tests_hidden") == HIDDEN
    assert store.reference_file(resolved) == REFERENCE
    builtin = store.resolve_published("task_01_grade_stats")
    assert store.reference_file(builtin)[0] == "solution.py"
    assert "test_visible.py" in store.suite_files(builtin, "tests_visible")


def test_create_version_skips_leftover_dir_from_interrupted_save(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _create(store)
    leftover = tmp_path / "web/demo_sum/versions/v2"
    leftover.mkdir()
    (leftover / "task.json").write_text("{}", encoding="utf-8")

    assert _create(store, base=1) == 3
    assert store.read_meta("demo_sum").latest_version == 3


def test_new_task_with_leftover_versions_dir_can_be_created(tmp_path: Path) -> None:
    leftover = tmp_path / "web/demo_sum/versions/v1"
    leftover.mkdir(parents=True)
    (leftover / "task.json").write_text("{}", encoding="utf-8")
    store = _store(tmp_path)
    version = _create(store)
    assert store.read_meta("demo_sum").latest_version == version
    assert store.resolve_version("demo_sum", version).spec.title == "Demo"
