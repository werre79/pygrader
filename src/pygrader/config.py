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
    # The same with numpy, pandas, scipy and matplotlib, for the tasks that allow them.
    libs_image: str = "pygrader-libs:latest"
    ruff_bin: str | None = None
    docker_bin: str = "docker"
    max_workers: int = 2
    # Upper bound on submissions queued or running in the web worker pool (excess → HTTP 503).
    max_queued_submissions: int = 20
    # Web-created tasks (versioned); ``None`` → ``data_dir / "tasks"``.
    web_tasks_dir: Path | None = None
    # Records of the reference solutions; ``None`` → ``data_dir / "contracts"``.
    contracts_dir: Path | None = None
    # Teacher login password; ``None`` disables the admin pages.
    admin_password: str | None = None
    # Session signing key; ``None`` → generated once into ``data_dir / ".secret_key"``.
    secret_key: str | None = None

    @property
    def web_tasks_root(self) -> Path:
        """Directory holding web-created tasks."""
        return self.web_tasks_dir if self.web_tasks_dir is not None else self.data_dir / "tasks"

    @property
    def contracts_root(self) -> Path:
        """Directory holding what the trial runs recorded; safe to delete, it is recorded again."""
        return self.contracts_dir if self.contracts_dir is not None else self.data_dir / "contracts"


def close_data_dir(data_dir: Path) -> None:
    """Create the data folder and keep the other accounts of the computer out of it.

    It holds the programs and names of students, their scores and the hidden tests.
    """
    data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(data_dir, 0o700)
    except OSError as exc:
        print(
            f"Warning: other accounts of this computer may be able to read {data_dir}: {exc.strerror}",
            file=sys.stderr,
        )


def default_base_dir(module_file: Path, *, cwd: Path) -> Path:
    """Project root for a source checkout, else ``cwd`` (non-editable installs).

    In a checkout ``src/pygrader/config.py`` sits two levels below a root holding ``tasks/``;
    from ``site-packages`` that path points into the virtualenv, so fall back to ``cwd``.
    """
    checkout_root = module_file.resolve().parents[2]
    if (checkout_root / "tasks").is_dir():
        return checkout_root
    return cwd.resolve()


def _positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def get_settings() -> Settings:
    """Build settings from ``PYGRADER_*`` environment variables and project defaults.

    ``PYGRADER_BASE_DIR`` (else :func:`default_base_dir`), ``PYGRADER_MAX_WORKERS`` (2),
    ``PYGRADER_MAX_QUEUED`` (20), ``PYGRADER_ADMIN_PASSWORD`` and ``PYGRADER_SECRET_KEY``
    (unset or empty → ``None``).
    """
    env_base = os.environ.get("PYGRADER_BASE_DIR")
    base_dir = (
        Path(env_base).resolve()
        if env_base
        else default_base_dir(Path(__file__), cwd=Path.cwd())
    )
    data_dir = base_dir / "data"
    return Settings(
        base_dir=base_dir,
        tasks_dir=base_dir / "tasks",
        data_dir=data_dir,
        db_path=data_dir / "pygrader.db",
        runs_dir=data_dir / "runs",
        ruff_bin=resolve_ruff_bin(),
        max_workers=_positive_int_env("PYGRADER_MAX_WORKERS", 2),
        max_queued_submissions=_positive_int_env("PYGRADER_MAX_QUEUED", 20),
        admin_password=os.environ.get("PYGRADER_ADMIN_PASSWORD") or None,
        secret_key=os.environ.get("PYGRADER_SECRET_KEY") or None,
    )
