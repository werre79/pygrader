"""Task lookup across read-only built-in tasks and versioned web-created tasks.

Built-in tasks live in ``tasks/<id>/`` (tracked in git, never written here). Web tasks live in
``data/tasks/<id>/`` as immutable ``versions/vN`` directories plus a ``meta.json`` naming the
published version. The first trial run adds the examples with random data to its version, and they
never change either. Students only ever see a published, non-hidden version.
"""

from __future__ import annotations

import os
import shutil
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, ValidationError

from pygrader.models import TaskSpec
from pygrader.random_data import RECORD_FILE
from pygrader.tasks import InfraConfigError, TaskNotFoundError, load_task
from pygrader.utils import SAFE_TASK_ID_RE

if TYPE_CHECKING:
    from pygrader.config import Settings

Suite = Literal["tests_visible", "tests_hidden"]
_SUITES: tuple[Suite, ...] = ("tests_visible", "tests_hidden")
_META = "meta.json"
_TRIAL = "trial.json"
# One web server process per data dir: a process-wide lock serializes meta/version writes.
_WRITE_LOCK = threading.Lock()


class TaskExistsError(Exception):
    """Raised when creating a task whose id is already used (case-insensitively)."""


class VersionConflictError(Exception):
    """Raised when a task was changed since the edit form was opened."""


class TaskMeta(BaseModel):
    """Mutable state of a web task; version directories themselves never change."""

    latest_version: int
    published_version: int | None = None
    hidden: bool = False


class _Trial(BaseModel):
    submission_id: str


class _RecordedCheck(BaseModel):
    """Lines of a description, the examples that they gave, and the answers of the reference."""

    title: str
    text: str
    line: int
    uses: list[str]
    examples: int
    typed: bool  # the program reads the examples from the keyboard
    asks: str  # what the reference prints before it reads a line and a program may say in other words
    tells: str  # the same, but it differs from one example to another, so it is compared
    dropped: dict[str, int]  # {"refused:ValueError": 36}: examples that nobody is asked about
    refusal: str
    edge: str  # the simplest example that is left out because a trifle in it changes the answer
    tiny: bool  # some number of the answers is so small that zero is accepted too
    live: list[str]  # data that the reference changes, and the answers depend on that
    always: str  # the answer that is right in all examples, when there is one
    signs: str  # lines without words, such as ``-----``, that the reference prints in every example
    loose: list[str]  # what is not compared in these answers: the "order" of pairs, the "layout" of a text
    stopped: str | None  # why there are less examples than usual
    shown: list[list[str]]  # some examples with their answers, for the teacher
    data: str  # all of them, only the judge reads this


class _RandomRecord(BaseModel):
    format: Literal[1]
    clock: list[str]  # where the reference looks at the clock
    checks: list[_RecordedCheck] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class ResolvedTask:
    """A task spec plus the directory holding its ``tests_visible``/``tests_hidden``."""

    spec: TaskSpec
    root: Path
    version: int | None
    source: Literal["builtin", "web"]


@dataclass(frozen=True, slots=True)
class AdminTaskRow:
    """One line of the admin task list."""

    task_id: str
    title: str
    source: Literal["builtin", "web"]
    meta: TaskMeta | None


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def read_random(version_root: Path) -> dict[str, Any] | None:
    """The recorded examples of a version, or ``None`` before its first trial run."""
    try:
        return _RandomRecord.model_validate_json((version_root / RECORD_FILE).read_bytes()).model_dump()
    except FileNotFoundError:
        return None
    except (OSError, ValidationError) as exc:
        raise InfraConfigError(
            f"Файл {RECORD_FILE} із випадковими даними цієї версії пошкоджено. "
            "Відкрийте завдання, збережіть завдання ще раз і запустіть пробний запуск нової версії"
        ) from exc


def write_random(version_root: Path, record: dict[str, Any]) -> None:
    _atomic_write(version_root / RECORD_FILE, _RandomRecord.model_validate(record).model_dump_json().encode())


def _highest_version(versions_dir: Path) -> int:
    if not versions_dir.is_dir():
        return 0
    numbers = [
        int(p.name[1:]) for p in versions_dir.iterdir() if p.name.startswith("v") and p.name[1:].isdigit()
    ]
    return max(numbers, default=0)


def _read_dir_files(directory: Path) -> dict[str, bytes]:
    if not directory.is_dir():
        return {}
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir()) if p.is_file()}


class TaskStore:
    """Resolves, lists and versions tasks; see the module docstring for the layout."""

    def __init__(self, builtin_dir: Path, web_dir: Path) -> None:
        self.builtin_dir = builtin_dir
        self.web_dir = web_dir

    @classmethod
    def from_settings(cls, settings: Settings) -> TaskStore:
        return cls(settings.tasks_dir, settings.web_tasks_root)

    # --- lookup -------------------------------------------------------------------------

    def _builtin_ids(self) -> list[str]:
        if not self.builtin_dir.is_dir():
            return []
        return sorted(
            p.name for p in self.builtin_dir.iterdir() if p.is_dir() and (p / "task.json").is_file()
        )

    def _web_ids(self) -> list[str]:
        if not self.web_dir.is_dir():
            return []
        return sorted(
            p.name
            for p in self.web_dir.iterdir()
            if p.is_dir() and SAFE_TASK_ID_RE.match(p.name) and (p / _META).is_file()
        )

    def _task_dir(self, task_id: str) -> Path:
        if not SAFE_TASK_ID_RE.match(task_id):
            raise TaskNotFoundError(f"Unknown task: {task_id}")
        return self.web_dir / task_id

    def is_builtin(self, task_id: str) -> bool:
        return task_id in self._builtin_ids()

    def is_id_taken(self, task_id: str) -> bool:
        wanted = task_id.casefold()
        return any(i.casefold() == wanted for i in [*self._builtin_ids(), *self._web_ids()])

    def read_meta(self, task_id: str) -> TaskMeta:
        meta_path = self._task_dir(task_id) / _META
        if not meta_path.is_file():
            raise TaskNotFoundError(f"Task not found: {task_id}")
        try:
            return TaskMeta.model_validate_json(meta_path.read_bytes())
        except (OSError, ValidationError) as exc:
            raise InfraConfigError(f"Invalid task metadata for {task_id}: {exc}") from exc

    def resolve_version(self, task_id: str, version: int) -> ResolvedTask:
        """Return any version of a web task (admin use: drafts included)."""
        versions_dir = self._task_dir(task_id) / "versions"
        if version < 1:
            raise TaskNotFoundError(f"Task version not found: {task_id} v{version}")
        root = versions_dir / f"v{version}"
        if not (root / "task.json").is_file():
            raise TaskNotFoundError(f"Task version not found: {task_id} v{version}")
        try:
            spec = TaskSpec.model_validate_json((root / "task.json").read_bytes())
        except (OSError, ValidationError) as exc:
            raise InfraConfigError(f"Invalid task configuration for {task_id} v{version}: {exc}") from exc
        if spec.id != task_id:
            raise InfraConfigError(f"Task ID mismatch in {task_id} v{version}: got {spec.id}")
        return ResolvedTask(spec=spec, root=root.resolve(), version=version, source="web")

    def resolve_published(self, task_id: str, *, even_hidden: bool = False) -> ResolvedTask:
        """Return the version students may use; built-in ids take precedence.

        ``even_hidden``: for the teacher, who often corrects the tests after the last day.
        """
        if self.is_builtin(task_id):
            spec = load_task(task_id, self.builtin_dir)
            root = (self.builtin_dir / task_id).resolve()
            return ResolvedTask(spec=spec, root=root, version=None, source="builtin")
        meta = self.read_meta(task_id)
        if meta.published_version is None or (meta.hidden and not even_hidden):
            raise TaskNotFoundError(f"Task not found: {task_id}")
        return self.resolve_version(task_id, meta.published_version)

    def list_published(self) -> tuple[list[ResolvedTask], list[str]]:
        """Published tasks sorted by id; broken tasks are skipped and reported as strings."""
        tasks: list[ResolvedTask] = []
        errors: list[str] = []
        builtin = self._builtin_ids()
        for task_id in sorted({*builtin, *self._web_ids()}):
            try:
                tasks.append(self.resolve_published(task_id))
            except TaskNotFoundError:
                continue
            except InfraConfigError as exc:
                errors.append(f"{task_id}: {exc}")
        return tasks, errors

    def list_all(self) -> tuple[list[AdminTaskRow], list[str]]:
        """Every task for the admin page, drafts and hidden ones included."""
        rows: list[AdminTaskRow] = []
        errors: list[str] = []
        for task_id in self._builtin_ids():
            try:
                spec = load_task(task_id, self.builtin_dir)
            except InfraConfigError as exc:
                errors.append(f"{task_id}: {exc}")
                continue
            rows.append(AdminTaskRow(task_id, spec.title, "builtin", None))
        builtin = set(self._builtin_ids())
        for task_id in self._web_ids():
            if task_id in builtin:
                continue
            try:
                meta = self.read_meta(task_id)
                spec = self.resolve_version(task_id, meta.latest_version).spec
            except (TaskNotFoundError, InfraConfigError) as exc:
                errors.append(f"{task_id}: {exc}")
                continue
            rows.append(AdminTaskRow(task_id, spec.title, "web", meta))
        rows.sort(key=lambda r: r.task_id)
        return rows, errors

    def suite_files(self, resolved: ResolvedTask, suite: Suite) -> dict[str, bytes]:
        return _read_dir_files(resolved.root / suite)

    def reference_file(self, resolved: ResolvedTask) -> tuple[str, bytes] | None:
        files = _read_dir_files(resolved.root / "reference")
        if not files:
            return None
        name = next(iter(files))
        return name, files[name]

    # --- writes -------------------------------------------------------------------------

    def create_version(
        self,
        task_id: str,
        spec: TaskSpec,
        *,
        visible: dict[str, bytes],
        hidden: dict[str, bytes],
        reference: tuple[str, bytes],
        base_version: int | None,
    ) -> int:
        """Write a new immutable version; ``base_version=None`` creates the task."""
        if spec.id != task_id:
            raise ValueError(f"Spec id {spec.id!r} does not match task id {task_id!r}")
        task_dir = self._task_dir(task_id)
        with _WRITE_LOCK:
            if base_version is None:
                if self.is_id_taken(task_id):
                    raise TaskExistsError(task_id)
                meta = TaskMeta(latest_version=0)
            else:
                meta = self.read_meta(task_id)
                if meta.latest_version != base_version:
                    raise VersionConflictError(task_id)
            versions_dir = task_dir / "versions"
            # Skip numbers left by a save interrupted between rename and meta write.
            version = max(meta.latest_version, _highest_version(versions_dir)) + 1
            versions_dir.mkdir(parents=True, exist_ok=True)
            tmp = versions_dir / f".tmp-{uuid.uuid4().hex}"
            try:
                tmp.mkdir()
                (tmp / "task.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
                for suite, files in (("tests_visible", visible), ("tests_hidden", hidden)):
                    (tmp / suite).mkdir()
                    for name, data in files.items():
                        (tmp / suite / Path(name).name).write_bytes(data)
                (tmp / "reference").mkdir()
                ref_name, ref_bytes = reference
                (tmp / "reference" / Path(ref_name).name).write_bytes(ref_bytes)
                os.rename(tmp, versions_dir / f"v{version}")
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
            self._write_meta(task_id, meta.model_copy(update={"latest_version": version}))
        return version

    def _write_meta(self, task_id: str, meta: TaskMeta) -> None:
        _atomic_write(self._task_dir(task_id) / _META, meta.model_dump_json().encode("utf-8"))

    def publish(self, task_id: str, version: int) -> None:
        with _WRITE_LOCK:
            self.resolve_version(task_id, version)
            meta = self.read_meta(task_id)
            self._write_meta(task_id, meta.model_copy(update={"published_version": version}))

    def set_hidden(self, task_id: str, hidden: bool) -> None:
        with _WRITE_LOCK:
            meta = self.read_meta(task_id)
            self._write_meta(task_id, meta.model_copy(update={"hidden": hidden}))

    def write_trial(self, task_id: str, version: int, submission_id: str) -> None:
        root = self.resolve_version(task_id, version).root
        _atomic_write(root / _TRIAL, _Trial(submission_id=submission_id).model_dump_json().encode())

    def read_trial(self, task_id: str, version: int) -> str | None:
        path = self.resolve_version(task_id, version).root / _TRIAL
        if not path.is_file():
            return None
        try:
            return _Trial.model_validate_json(path.read_bytes()).submission_id
        except (OSError, ValidationError):
            return None
