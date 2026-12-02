"""Task directory discovery and JSON specification validation."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import ValidationError

from pygrader.models import TaskSpec

_SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class TaskNotFoundError(Exception):
    """Raised when a requested task ID is missing or invalid."""


class InfraConfigError(Exception):
    """Raised when a task's configuration JSON is malformed or invalid."""


def _resolve_task_dir(task_id: str, tasks_dir: Path) -> Path:
    if not _SAFE_TASK_ID_RE.match(task_id):
        raise TaskNotFoundError(f"Unknown task: {task_id}")
    base = tasks_dir.resolve()
    candidate = (base / task_id).resolve()
    if candidate.parent != base or not (candidate / "task.json").is_file():
        raise TaskNotFoundError(f"Task not found: {task_id}")
    return candidate


def load_task(task_id: str, tasks_dir: Path) -> TaskSpec:
    """Load and validate ``task.json`` for a single task ID."""
    task_dir = _resolve_task_dir(task_id, tasks_dir)
    spec_path = task_dir / "task.json"
    try:
        raw_json = spec_path.read_text(encoding="utf-8")
        spec = TaskSpec.model_validate_json(raw_json)
    except (OSError, UnicodeDecodeError, ValidationError, ValueError) as exc:
        raise InfraConfigError(f"Invalid task configuration for {task_id}: {exc}") from exc
    if spec.id != task_id:
        raise InfraConfigError(f"Task ID mismatch in {spec_path}: expected {task_id}, got {spec.id}")
    return spec


def list_tasks(tasks_dir: Path) -> list[TaskSpec]:
    """Return sorted specifications for all tasks containing ``task.json``."""
    if not tasks_dir.is_dir():
        return []
    specs: list[TaskSpec] = []
    for entry in sorted(tasks_dir.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and (entry / "task.json").is_file():
            specs.append(load_task(entry.name, tasks_dir))
    return specs
