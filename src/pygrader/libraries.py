"""The libraries that a task may allow, and what the sandbox hides when a task does not allow them.

Only the standard library is used here: the tests that run inside the image import this file too.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

LIBRARIES = ("numpy", "pandas", "scipy", "matplotlib")
LOCK_LABEL = "pygrader.lock"  # on the image: the fingerprint of the list it was built from

# The modules of each library that programs import, and then the rest of what it needs in ``site-packages``.
MODULES = {
    "numpy": ("numpy",),
    "pandas": ("pandas",),
    "scipy": ("scipy",),
    "matplotlib": ("matplotlib", "mpl_toolkits", "pylab", "PIL"),
}
_NEEDS = {
    "numpy": ("numpy.libs",),
    "pandas": ("dateutil",),
    "scipy": ("scipy.libs",),
    "matplotlib": (
        "pillow.libs", "contourpy", "cycler", "dateutil", "fontTools", "kiwisolver", "pyparsing"
    ),
}  # fmt: skip
_PINNED = re.compile(r"^([a-z0-9-]+)==([\w.]+)", re.MULTILINE)


def complete(names: Iterable[str]) -> tuple[str, ...]:
    """The same libraries in the usual order, once each, with ``numpy``, which all the others need."""
    wanted = set(names)
    if unknown := wanted - set(LIBRARIES):
        raise ValueError(f"unknown libraries: {', '.join(sorted(unknown))}; possible: {', '.join(LIBRARIES)}")
    return tuple(name for name in LIBRARIES if name in wanted or (wanted and name == "numpy"))


def _hidden(libraries: Sequence[str]) -> list[str]:
    visible = {part for name in libraries for part in (*MODULES[name], *_NEEDS[name])}
    every = (part for name in LIBRARIES for part in (*MODULES[name], *_NEEDS[name]))
    return [part for part in dict.fromkeys(every) if part not in visible]


def library_of(module: str) -> str:
    """The library that brings ``module`` along: ``matplotlib`` for ``mpl_toolkits``."""
    return next(name for name in LIBRARIES if module in (*MODULES[name], *_NEEDS[name]))


def hidden_modules(libraries: Sequence[str]) -> tuple[str, ...]:
    """What cannot be imported in a task that allows ``libraries``."""
    return tuple(part for part in _hidden(libraries) if "." not in part)


def hidden_folders(libraries: Sequence[str]) -> tuple[str, ...]:
    """The folders of ``site-packages`` that are empty in the containers of such a task."""
    return tuple(part for part in _hidden(libraries) if part != "pylab")  # that one is a file


@dataclass(frozen=True, slots=True)
class LibraryLock:
    """What ``docker/libs.lock`` says: its fingerprint and the version of each library."""

    fingerprint: str
    versions: dict[str, str]


def read_lock(base_dir: Path) -> LibraryLock | None:
    """The list of exact versions, or ``None`` where PyGrader was installed without ``docker/``."""
    try:
        raw = (base_dir / "docker" / "libs.lock").read_bytes()
    except OSError:
        return None
    pinned = dict(_PINNED.findall(raw.decode()))
    return LibraryLock(hashlib.sha256(raw).hexdigest(), {name: pinned[name] for name in LIBRARIES})
