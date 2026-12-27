"""The libraries of the task: loaded before the first test, while all the others cannot be imported."""

from __future__ import annotations

import importlib
import importlib.machinery
import os
import pkgutil
import shutil
import sys
import types
from collections.abc import Iterable, Sequence
from typing import Any

FONTS = "/opt/matplotlib"  # made with the image: a container would need 1.5 s to look through its fonts
_PLOTTING = frozenset({"matplotlib", "mpl_toolkits", "pylab"})
# The parts of matplotlib that only compute. The tests use their own: the process of the submission
# could answer that any two colours are the same.
_COMPUTING = frozenset({"matplotlib.colors", "matplotlib.dates"})

_allowed: frozenset[str] = frozenset()
_hidden: frozenset[str] = frozenset()


def choose(allowed: Sequence[str], hidden: Iterable[str], *, plots: bool) -> None:
    """Before the first import of the submission or the tests: load ``allowed``, refuse ``hidden``.

    The container has empty folders in place of the hidden libraries. Alone they would be packages
    without contents, and ``try: import pandas`` would not go the other way. ``plots``: this is the
    process that draws.
    """
    global _allowed, _hidden
    _allowed, _hidden = frozenset(allowed), frozenset(hidden)
    if "matplotlib" in allowed:
        _allowed |= _PLOTTING
    for folder in sys.path:
        finder = pkgutil.get_importer(folder)
        if folder.endswith("site-packages") and type(finder) is importlib.machinery.FileFinder:
            finder.__class__ = _Packages
    sys.meta_path.append(_Refusal)  # type: ignore[arg-type]
    for name in allowed:
        if name != "matplotlib":
            importlib.import_module(name)
        elif plots:
            _load_plots()
    if "numpy" in allowed:
        import pygrader_arrays

        pygrader_arrays.register()
    if "pandas" in allowed:
        import pygrader_tables

        pygrader_tables.register()


def is_library(module: object) -> bool:
    """Whether a module of this name belongs to a library of the task, and not to the submission."""
    return isinstance(module, str) and module.partition(".")[0] in _allowed


def is_shared(module: object) -> bool:
    """Whether the tests have their own copy of this module of a library."""
    return is_library(module) and (module in _COMPUTING or str(module).partition(".")[0] not in _PLOTTING)


def is_plotting(module: object) -> bool:
    """Whether the tests use this module in the process of the submission: the plots are there."""
    return is_library(module) and not is_shared(module)


def is_stdlib(module: object) -> bool:
    return isinstance(module, str) and module.partition(".")[0] in sys.stdlib_module_names


def is_known(module: object) -> bool:
    """Whether both processes have this module: it belongs to Python itself or to a library of the task."""
    return is_stdlib(module) or is_shared(module)


def find(module: str, path: Iterable[str]) -> Any:
    """``DataFrame`` of the module ``pandas`` in this process, or None."""
    found: Any = sys.modules.get(module)
    for name in path:
        found = getattr(found, name, None)
    return found


def place_of(value: Any) -> tuple[str, list[str]]:
    """Where both processes have this module, class, function or object: ``("pandas", ["DataFrame"])``.

    The module is "" when they do not. A test may have replaced any function already, so only
    builtins are used here.
    """
    if issubclass(type(value), types.ModuleType):
        module = value.__name__
        return (module, []) if is_known(module) and sys.modules.get(module) is value else ("", [])
    module = getattr(value, "__module__", None)
    if is_known(module):
        for name in (getattr(value, "__name__", None), getattr(value, "__qualname__", None)):
            if type(name) is str and find(module, path := name.split(".")) is value:
                return module, path
    # ``scipy.stats.norm`` has no name. Its class is in ``scipy.stats._continuous_distns``.
    module = type(value).__module__
    while is_shared(module):
        for name, one in list(getattr(sys.modules.get(module), "__dict__", {}).items()):
            if one is value:
                return module, [name]
        module = module.rpartition(".")[0]
    return "", []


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


def _load_plots() -> None:
    """matplotlib keeps its list of fonts in a folder where it can write."""
    folder = os.environ.get("MPLCONFIGDIR")
    if folder and os.path.isdir(FONTS):
        shutil.copytree(FONTS, folder, dirs_exist_ok=True)
    importlib.import_module("matplotlib.pyplot")
    # ``matplotlib.use("TkAgg")`` works on the student's computer. Without a screen the plots stay in memory.
    sys.modules["matplotlib"].use.__kwdefaults__["force"] = False
