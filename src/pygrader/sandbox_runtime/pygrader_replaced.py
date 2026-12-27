"""What a test replaces is replaced for the submission too: ``monkeypatch.setattr(math, "sqrt", forbidden)``.

This part of the judge notices the replacement and has it repeated in the student process first.
``wire.REPLACED`` keeps what is replaced in each of the two.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib
import importlib.machinery
import os
import random
import re
import sys
import types
from collections.abc import Callable, Iterator
from functools import partial  # by name: a test may replace ``functools.partial``
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pygrader_libraries as libraries
import pygrader_wire as wire
from pygrader_proxies import Missing, Remote

if TYPE_CHECKING:
    from pygrader_judge import StudentPeer

_CHANGED_BY_PYTEST = frozenset({"sys", "threading", "warnings"})  # also during a test
_OWN_OF_SYS = frozenset(  # each of the two processes has its own
    ("argv", "stdin", "stdout", "stderr", "__stdin__", "__stdout__", "__stderr__", "modules", "path", "meta_path",
     "path_hooks", "path_importer_cache")
)  # fmt: skip
_DOTTED = re.compile(r"\w+(\.\w+)+")

PEER: StudentPeer  # set once by watch_all()


class WatchedModule(types.ModuleType):
    """``math`` or ``builtins``: what a test replaces here is replaced for the submission too."""

    def __setattr__(self, name: str, value: object) -> None:
        __tracebackhide__ = True
        if name == "__import__" and value is not wire.REPLACED.real(self, name):
            PEER.refuse("a test cannot replace __import__() for the submission")
        if name[:2] == "__" or isinstance(value, types.ModuleType) or PEER.is_busy():
            super().__setattr__(name, value)  # Python has loaded a part of a package
        else:
            _replace(self, name, value)

    def __delattr__(self, name: str) -> None:
        __tracebackhide__ = True
        _replace(self, name, wire.GONE)


# The tests have a module ``builtins`` of their own: pytest cannot work without a ``len`` that a test forbids.
BUILTINS = WatchedModule("builtins")


def module_of_tests(spec: Any) -> types.ModuleType:
    module = types.ModuleType(spec.name)
    vars(module)["__builtins__"] = vars(BUILTINS)
    return module


def watch(module: object) -> None:
    """From now on what a test replaces in this module of Python or of a library is replaced for both."""
    if type(module) is types.ModuleType and module.__name__ not in _CHANGED_BY_PYTEST and libraries.is_known(module.__name__):
        module.__class__ = WatchedModule
        if module is os:
            watch(os.path)


def watch_all(peer: StudentPeer, tests_dir: Path) -> None:
    """Before the tests are loaded."""
    global PEER
    PEER = peer
    vars(BUILTINS).update(vars(builtins))
    sys.modules["builtins"] = BUILTINS
    _tell_seeds()
    _watch_loading(f"{tests_dir}/")
    names: set[str] = set()
    for node in syntax(tests_dir):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _DOTTED.fullmatch(node.value):
            names.add(node.value)  # ``mock.patch("calendar.isleap")``
    for name in sorted(filter(libraries.is_stdlib, names)):
        parts = name.split(".")
        with contextlib.suppress(Exception):  # ``math.sqrt`` is not a module
            for end in range(1, len(parts) + 1):
                watch(importlib.import_module(".".join(parts[:end])))


def _tell_seeds() -> None:
    seed = random.seed

    def forwarding_seed(a: Any = None, version: int = 2) -> None:
        seed(a, version)
        PEER.tell("seed", a, n="random")

    random.seed = forwarding_seed
    if libraries.is_library("numpy"):
        numpy_random = importlib.import_module("numpy.random")
        numpy_seed = numpy_random.seed

        def forwarding_numpy_seed(seed: Any = None) -> None:
            numpy_seed(seed)
            PEER.tell("seed", seed, n="numpy.random")

        numpy_random.seed = forwarding_numpy_seed


def _watch_loading(tests_dir: str) -> None:
    """Whatever Python loads from here on: a library loads many of its parts when they are first used."""
    monkeypatch = importlib.import_module("_pytest.monkeypatch")
    noticed = {"setattr": _noticed(setattr), "delattr": _noticed(delattr)}
    for module in (monkeypatch, sys.modules.get("unittest.mock")):
        if module is not None:
            vars(module).update(noticed)
    for name, module in list(sys.modules.items()):
        _watch_library(name, module)
    loader: Any = importlib.machinery.SourceFileLoader
    exec_module = loader.exec_module

    def create_module(_loader: Any, spec: Any) -> types.ModuleType | None:
        if str(spec.origin).startswith(tests_dir):  # a helper file of the tests
            return module_of_tests(spec)
        if spec.name != "unittest.mock":
            return None
        module = types.ModuleType(spec.name)
        vars(module).update(noticed)
        return module

    def exec_and_watch(self: Any, module: types.ModuleType) -> None:
        __tracebackhide__ = True
        exec_module(self, module)
        _watch_library(module.__name__, module)

    loader.create_module, loader.exec_module = create_module, exec_and_watch


def _watch_library(name: str, module: object) -> None:
    if libraries.is_shared(name) and "._" not in name:
        watch(module)


def syntax(tests_dir: Path) -> Iterator[ast.AST]:
    for file in sorted(tests_dir.rglob("*.py")):
        with contextlib.suppress(SyntaxError):  # pytest reports it as a collection error
            yield from ast.walk(ast.parse(file.read_bytes()))


# ---- one replacement ----------------------------------------------------------------------------
# A test may have replaced any function already, so only builtins and what is imported by name is here.


def _replace(owner: Any, name: str, value: Any) -> None:
    """``math.sqrt`` or ``pd.DataFrame.groupby`` is ``value`` from now on, in both processes."""
    __tracebackhide__ = True
    module, path = (owner.__name__, []) if isinstance(owner, WatchedModule) else libraries.place_of(owner)
    given: Any = ()
    kind = ""
    if value is wire.REPLACED.real(owner, name):
        given = None
    elif value is not wire.GONE:
        if isinstance(owner, type):
            kind, value_there = kind_in_class(value)
            given = (value_there,)
        else:
            given = (value,)
    PEER.tell("patch", given, n=module, o=[*path, name], k=kind)
    wire.REPLACED.put(owner, name, value)


def _noticed(change: Callable[..., None]) -> Callable[..., None]:
    """``setattr`` for ``monkeypatch`` and ``mock``: neither a class nor ``sys`` tells what is replaced there."""

    def noticed(owner: Any, name: str, *value: Any) -> None:
        __tracebackhide__ = True
        cls = type(owner)
        if cls is WatchedModule or (owner is sys and name in _OWN_OF_SYS) or PEER.is_busy():
            change(owner, name, *value)
        elif libraries.place_of(owner)[0]:
            _replace(owner, name, *value or (wire.GONE,))
        elif wire.is_data_of_library(cls) and callable(getattr(cls, name, None)):
            PEER.refuse(f"a test cannot replace {name}() of one {cls.__name__}, only of the class")
        else:
            change(owner, name, *value)

    return noticed


def kind_in_class(value: Any) -> tuple[str, Any]:
    """How a class holds what a test puts there: a function gets ``self``, a ``Mock`` does not."""
    __tracebackhide__ = True
    cls = type(value)
    if cls in (staticmethod, classmethod):
        return cls.__name__, value.__func__
    if cls is property and value.fset is None and value.fdel is None:
        return "property", value.fget
    if cls.__module__ == "unittest.mock" and hasattr(cls, "__get__"):  # ``PropertyMock``
        return "property", lambda _self: value()
    if cls in (types.FunctionType, partial) or not callable(value) or issubclass(cls, Remote | Missing | type):
        return "", value
    if cls is types.MethodType or not hasattr(cls, "__get__"):
        return "staticmethod", value
    PEER.refuse(f"a test cannot put an object of type {type(value).__name__} into a class for the submission")
