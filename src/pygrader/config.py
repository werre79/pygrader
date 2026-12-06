"""Application configuration and binary discovery helpers."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


def resolve_ruff_bin(ruff_bin: str | None = None) -> str:
    """Resolve the ruff binary path, checking sibling of ``sys.executable`` when unactivated."""
    if ruff_bin is not None and ruff_bin != "ruff":
        return ruff_bin

    found = shutil.which("ruff")
    if found:
        return found

    sibling = Path(sys.executable).with_name("ruff")
    if sibling.is_file():
        return str(sibling)

    return "ruff"


@dataclass(slots=True)
class Settings:
    """Runtime settings for paths, Docker images, external binaries, and worker concurrency."""

    base_dir: Path
    tasks_dir: Path
    data_dir: Path
    db_path: Path
    runs_dir: Path
    cs1_image: str = "pygrader-cs1:latest"
    ruff_bin: str | None = None
    docker_bin: str = "docker"
    max_workers: int = 2
    # Upper bound on submissions queued or running in the web worker pool (excess → HTTP 503).
    max_queued_submissions: int = 20


def get_settings() -> Settings:
    """Build default settings anchored on ``PYGRADER_BASE_DIR`` or the project root."""
    env_base = os.environ.get("PYGRADER_BASE_DIR")
    base_dir = Path(env_base).resolve() if env_base else Path(__file__).resolve().parents[2]
    data_dir = base_dir / "data"
    return Settings(
        base_dir=base_dir,
        tasks_dir=base_dir / "tasks",
        data_dir=data_dir,
        db_path=data_dir / "pygrader.db",
        runs_dir=data_dir / "runs",
        ruff_bin=resolve_ruff_bin(),
    )
