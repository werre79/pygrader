"""Shared filesystem cleanup, path validation, and UTF-8 sanitization helpers."""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from pygrader.libraries import MODULES

# Import names of Python itself, of pytest, of what pytest needs and of the libraries. A module of a
# submission must not have such a name: an ``import`` would find the wrong one of the two.
RESERVED_MODULES = frozenset(sys.stdlib_module_names).union(*MODULES.values()) | {
    "sitecustomize",
    "usercustomize",
    "pytest",
    "_pytest",
    "pluggy",
    "iniconfig",
    "packaging",
    "pygments",
}
# Only tests import these, so a submission may have such a module as long as the tests do not ask for it.
TEST_LIBRARIES = frozenset({"hypothesis", "sortedcontainers"})

SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def sanitize_utf8_text(value: str) -> str:
    """Replace lone UTF-16 surrogates so strings serialize cleanly to UTF-8/JSON."""
    try:
        value.encode("utf-8")
        return value
    except UnicodeEncodeError:
        return value.encode("utf-8", errors="replace").decode("utf-8")


def validate_rel_posix_path(raw_path: str) -> PurePosixPath:
    """Validate a relative POSIX path and reject traversal, null bytes, or drive markers."""
    if not raw_path or "\x00" in raw_path or "\\" in raw_path or raw_path.startswith("/"):
        raise ValueError(f"Unsafe relative path: {raw_path!r}")
    try:
        raw_path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"Path must be valid UTF-8: {raw_path!r}") from exc

    parts = raw_path.split("/")
    cleaned_parts: list[str] = []
    for idx, part in enumerate(parts):
        if part == "" and idx == len(parts) - 1:
            continue
        if part in ("", ".", "..") or ":" in part:
            raise ValueError(f"Unsafe path segment in {raw_path!r}")
        cleaned_parts.append(part)
    if not cleaned_parts:
        raise ValueError(f"Empty relative path: {raw_path!r}")
    return PurePosixPath(*cleaned_parts)


def sanitize_display_filename(raw_name: str | None, fallback: str) -> str:
    """Return a safe basename for display metadata, stripping directory components, controls, and surrogates."""
    if not raw_name or "\x00" in raw_name:
        return fallback
    candidate = PurePosixPath(raw_name.replace("\\", "/")).name
    candidate = "".join(ch for ch in candidate if ord(ch) >= 32 and ord(ch) != 127)
    if not candidate.strip() or candidate in {".", ".."}:
        return fallback
    try:
        candidate.encode("utf-8")
    except UnicodeEncodeError:
        return fallback
    return candidate


def _chmod_on_permission_error(_func: object, target: str, exc: BaseException) -> None:
    if isinstance(exc, PermissionError):
        try:
            os.chmod(target, 0o700)
        except OSError:
            pass


def cleanup_tree(path: Path, *, fallback_ignore_errors: bool = True, retries: int = 4) -> None:
    """Remove a directory tree, recovering read-only or chmod-000 entries when possible."""
    if not path.exists():
        return
    for _ in range(retries):
        try:
            shutil.rmtree(path, onexc=_chmod_on_permission_error)
        except OSError:
            pass
        if not path.exists():
            return
    if fallback_ignore_errors and path.exists():
        shutil.rmtree(path, ignore_errors=True)


def pid_is_alive(pid: int) -> bool:
    """Return whether a process with ``pid`` exists on this host (signal 0 probe)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, but belongs to another user
    except OSError:
        return False
    return True


def start_stopwatch(clock: Callable[[], float] = time.monotonic) -> Callable[[], int]:
    """Start timing now; the returned function gives whole elapsed milliseconds (never < 0)."""
    started = clock()

    def elapsed_ms() -> int:
        return max(0, round((clock() - started) * 1000))

    return elapsed_ms
