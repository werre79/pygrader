"""The libraries of the task: loaded before the first test, while all the others cannot be imported."""

from __future__ import annotations

import importlib
import importlib.machinery
import os
import pkgutil
import shutil
import sys
from collections.abc import Iterable, Sequence
from typing import Any

FONTS = "/opt/matplotlib"  # made with the image: a container would need 1.5 s to look through its fonts

_allowed: frozenset[str] = frozenset()
_hidden: frozenset[str] = frozenset()


def choose(allowed: Sequence[str], hidden: Iterable[str], load: Iterable[str]) -> None:
    """Before the first import of the submission or the tests: load ``load``, refuse ``hidden``.

    The container has empty folders in place of the hidden libraries. Alone they would be packages
    without contents, and ``try: import pandas`` would not go the other way.
    """
    global _allowed, _hidden
    _allowed, _hidden = frozenset(allowed), frozenset(hidden)
    for folder in sys.path:
        finder = pkgutil.get_importer(folder)
        if folder.endswith("site-packages") and type(finder) is importlib.machinery.FileFinder:
            finder.__class__ = _Packages
    sys.meta_path.append(_Refusal)  # type: ignore[arg-type]
    if "matplotlib" in load:
        _copy_fonts()
    for name in load:
        importlib.import_module(name)
    if "numpy" in allowed:
        import pygrader_arrays

        pygrader_arrays.register()
    if "pandas" in allowed:
        import pygrader_tables

        pygrader_tables.register()


def is_library(module: object) -> bool:
    """Whether a module of this name belongs to a library of the task, and not to the submission."""
    return isinstance(module, str) and module.partition(".")[0] in _allowed


class _Packages(importlib.machinery.FileFinder):
    """``site-packages`` without the hidden libraries."""

    def find_spec(self, fullname: str, target: Any = None) -> Any:
        return None if fullname in _hidden else super().find_spec(fullname, target)


class _Refusal:
    """The last finder: nobody has the module, so the submission has no file of this name either."""

    @staticmethod
    def find_spec(fullname: str, path: Any = None, target: Any = None) -> None:
        # ``importlib.util.find_spec("pandas")`` asks whether the module exists: the answer is None.
        if fullname in _hidden and sys._getframe(2).f_code.co_name != "find_spec":
            raise ModuleNotFoundError(f"No module named {fullname!r}: this task does not allow it", name=fullname)


def _copy_fonts() -> None:
    """matplotlib keeps its list of fonts in a folder where it can write."""
    folder = os.environ.get("MPLCONFIGDIR")
    if folder and os.path.isdir(FONTS):
        shutil.copytree(FONTS, folder, dirs_exist_ok=True)
