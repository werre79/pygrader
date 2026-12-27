"""The code of submissions: it stays in ``data/runs/<id>/submission/`` until the teacher deletes it."""

from __future__ import annotations

from pathlib import Path

from pygrader.config import Settings


def code_dir(settings: Settings, submission_id: str) -> Path:
    """Where the files of a submission lie; there is no such folder if its code was not kept."""
    return settings.runs_dir / submission_id / "submission"


def read_code(settings: Settings, submission_id: str) -> dict[str, bytes]:
    """All files of a submission by their relative paths, sorted; empty if its code was not kept."""
    root = code_dir(settings, submission_id)
    try:
        paths = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
        return {name: paths[name].read_bytes() for name in sorted(paths)}
    except FileNotFoundError:
        return {}  # it is being deleted right now
