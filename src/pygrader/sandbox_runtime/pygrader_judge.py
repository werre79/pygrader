"""Runs the task's tests in a container that the submission never enters.

Tests import the submission as usual (``from solution import f``) but get a proxy: each call goes
over a socket to the student's container and only data comes back. Expected values, test files and
the report never share a process, or even a container, with student code.
"""

from __future__ import annotations

import annotationlib
import ast
import base64
import builtins
import collections
import contextlib
import errno
import functools
import importlib
import importlib.machinery
import inspect
import io
import json
import os
import random
import re
import shutil
import socket
import sys
import tempfile
import threading
import types
import weakref
from collections.abc import Callable, Iterable, Iterator
from itertools import chain  # by name: a test may replace ``itertools.chain``
from pathlib import Path, PosixPath
from typing import Any, NoReturn

import pygrader_libraries as libraries
import pygrader_wire as wire
from pygrader_proxies import (
    Kept,
    Missing,
    ModuleName,
    Remote,
    StudentClass,
    StudentFinder,
    StudentFunction,
    StudentGenerator,
    StudentGoneError,
    StudentIterator,
    StudentModule,
    StudentObject,
    Unexpected,
    describe,
    error_class,
    items_of,
    keep_origin,
    key_text,
    object_class,
    unexpected,
)

CONNECT_TIMEOUT_S = 30.0
MAX_MESSAGE_CHARS = 2000
MAX_OUTPUT_CHARS = 1024 * 1024  # of one test, in each of the two streams
TRANSPORT_S = 0.0002  # one question and its answer, when the submission has nothing to compute
MAX_ROUTES = 8  # ways to one object: ``best()[0]`` and ``best().student`` of a namedtuple, ...
MAX_ROUTE_CHARS = 200
MAX_RECORDED_ROUTES = 20_000

_NOT_DATA = frozenset(  # tags of ``decode_other``
    ("ref", "mod", "own", "type", "exc", "err", "ntclass", "inherited", "named")
)

_GIVES = frozenset(("call", "op", "set", "patch", "seed"))  # questions that bring data to the submission

_STREAM_METHODS = frozenset(
    ("read", "readline", "write", "seek", "tell", "truncate", "flush", "close", "getvalue")
)

_UNWATCHED = frozenset({"sys", "threading", "warnings"})  # pytest changes them itself, also during a test
_DOTTED = re.compile(r"\w+(\.\w+)+")
_INDEX = re.compile(r"\[[^]]*]")


class _WatchedModule(types.ModuleType):
    """``math`` or ``builtins``: what a test replaces here is replaced for the submission too."""

    def __setattr__(self, name: str, value: object) -> None:
        __tracebackhide__ = True
        real = wire.REPLACED.real(self, name)
        if name == "__import__" and value is not real:
            PEER.refuse("a test cannot replace __import__() for the submission")
        if name[:2] == "__" or isinstance(value, types.ModuleType) or PEER.is_busy():
            super().__setattr__(name, value)  # Python has loaded a part of a package
            return
        PEER.tell("patch", None if value is real else (value,), n=f"{self.__name__}.{name}")
        wire.REPLACED.put(self, name, value)

    def __delattr__(self, name: str) -> None:
        __tracebackhide__ = True
        PEER.tell("patch", (), n=f"{self.__name__}.{name}")
        wire.REPLACED.put(self, name, wire.GONE)


# The tests have a module ``builtins`` of their own: pytest cannot work without a ``len`` that a test forbids.
_BUILTINS = _WatchedModule("builtins")


def _give_builtins(tests_dir: Path) -> None:
    vars(_BUILTINS).update(vars(builtins))
    sys.modules["builtins"] = _BUILTINS

    def create_module(_loader: Any, spec: Any) -> types.ModuleType | None:  # for a helper file of the tests
        return _module_of_tests(spec) if str(spec.origin).startswith(f"{tests_dir}/") else None

    importlib.machinery.SourceFileLoader.create_module = create_module  # type: ignore[method-assign]


def _module_of_tests(spec: Any) -> types.ModuleType:
    module = types.ModuleType(spec.name)
    vars(module)["__builtins__"] = vars(_BUILTINS)
    return module


def watch(module: object) -> None:
    """From now on what a test replaces in this standard module is replaced for the submission too."""
    if type(module) is not types.ModuleType or module.__name__ in _UNWATCHED or not _is_stdlib(module.__name__):
        return
    module.__class__ = _WatchedModule
    if module is os:
        watch(os.path)


def _watch_modules(tests_dir: Path) -> None:
    """Those that the tests import, or name in a text: ``mock.patch("calendar.isleap")``."""
    seed = random.seed

    def forwarding_seed(a: Any = None, version: int = 2) -> None:
        seed(a, version)
        PEER.tell("seed", a)

    random.seed = forwarding_seed
    names: set[str] = set()
    for node in _syntax(tests_dir):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _DOTTED.fullmatch(node.value):
            names.add(node.value)
    for name in sorted(filter(_is_stdlib, names)):
        parts = name.split(".")
        with contextlib.suppress(Exception):  # ``math.sqrt`` is not a module
            for end in range(1, len(parts) + 1):
                watch(importlib.import_module(".".join(parts[:end])))


def _check_opened_files(tests_dir: Path, files: str) -> None:
    """``open()`` in a test refuses a path that leads to another place than it says.

    The submission can leave a link to ``/proc/self/fd/9``, or return this path: it is whatever the
    test has open, such as the file with the expected text. The check looks at the file that did
    open, so the submission cannot change the link in between.
    """
    original = io.open
    folders = (f"{tests_dir}/", f"{files}/", "/proc/", "/dev/")

    def opener(path: Any, flags: int) -> int:
        __tracebackhide__ = True
        opened = os.open(path, flags, 0o666)
        says, leads = os.path.abspath(os.fsdecode(path)), os.readlink(f"/proc/self/fd/{opened}")
        if any(says.startswith(folder) != leads.startswith(folder) for folder in folders):
            os.close(opened)
            raise PermissionError(errno.EACCES, "This path leads to a file in another place", str(path))
        return opened

    @functools.wraps(original)
    def checked(file: Any, *args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        if not isinstance(file, int) and len(args) < 7 and kwargs.get("opener") is None:
            kwargs["opener"] = opener
        return original(file, *args, **kwargs)

    io.open = builtins.open = checked


# ---- the connection -----------------------------------------------------------------------------


class StudentPeer(wire.Codec):
    """Talks to the student process. Whatever arrives from it is data to check, never to trust.

    ``contract`` is what the trial run of the reference recorded. Without it the run is a trial.
    ``modules`` are those the tests import, ``places`` is where it hands over a function, a class or
    an object. ``mixed`` are the places where it hands over plain data as well, and ``asked`` tells
    then by which way each object came to the test and what it was asked there: see ``may_ask``.
    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        budget_s: float,
        contract: dict[str, Any] | None,
        modules: dict[str, bool],
        tests_dir: Path,
        files: str,
    ) -> None:
        super().__init__()
        self._tests_dir = tests_dir
        self._lent = Path(files) / "suite"
        self._sock = sock
        self._lock = threading.RLock()  # tests may call the submission from several threads
        self._left_s = self._budget_s = budget_s
        self._record = contract is None
        if contract is None:
            contract = {"modules": modules, "places": ()}
        self.modules = contract["modules"]
        self._contract = frozenset(contract["places"])
        self._mixed = frozenset(contract.get("mixed", ()))
        self._asked: dict[str, Any] = contract.get("asked") or {}
        self._answers: Any = None
        if libraries.is_library("numpy"):
            from pygrader_answers import Answers

            self._answers = Answers(None if self._record else contract.get("answers", {}))
        self.imported = imported_names(tests_dir)
        self.recorded: dict[str, Any] = {"modules": {}, "places": set()}
        self._plain_places: set[str] = set()
        self._plain_routes: set[str] = set()
        # ``reason`` is for whoever repairs the judge: never shown, it may quote a hidden test.
        self.state, self.detail, self.reason = "ok", "", ""
        self.collecting = True
        self.calls = 0
        self._dropped: list[int] = []
        self._exports: list[Any] = [None]  # number 0 is sys.stdin
        self._export_numbers: dict[Any, int] = {}
        self._forms: dict[int, dict[str, Any]] = {}  # of exported functions
        self._errors: list[BaseException] = []
        self._exception_classes: dict[int, type[BaseException]] = {}
        self._object_classes: dict[tuple[Any, ...], type[StudentObject]] = {}
        self._objects: weakref.WeakValueDictionary[tuple[int, str], StudentObject] = weakref.WeakValueDictionary()
        # Where the value being read comes from. ``places`` in general, so that other programs have the
        # same ones: ``solution.best()[]`` for the items of a result, ``.next`` for an attribute of any
        # object. The first is the value's own. ``way`` exactly, step by step: ``solution.best()``, then
        # ``[0]``. The field of a namedtuple has two names for one step, ``[0]`` and ``.student``.
        self._places: tuple[str, ...] = ()
        self._way: tuple[Any, tuple[str, ...]] = (None, ("",))
        self._careful = False
        # A list that is shared keeps its place: an object that the submission adds to it later is an
        # item of the same list.
        self._origins: dict[int, tuple[Any, ...]] = {}
        self._attribute, self._ignored = "", False
        self._messages = 0
        self._callbacks = 0  # that are running now, one inside another
        self._changed: dict[int, Any] = {}  # shared lists and arrays, during one call
        self._unfinished_call = False  # reading what such a list is like while a callback runs
        self._stepped: set[int] = set()  # generators that were asked for an item
        self._busy = 0  # the thread that is writing or reading a message
        # Plain copies of objects, see ``base``: those that can change, until the submission runs again.
        self._copies: dict[int, Any] = {}
        self._constants: dict[int, Any] = {}
        # Why the running test cannot pass, even if it catches every exception: see JudgePlugin.
        self.foul: str | None = None
        self.unread: tuple[object, ...] = ()  # files of pytest: no test looks at what is printed there
        self._printed: collections.Counter[str] = collections.Counter()
        self._output_error: BaseException | None = None
        self._new_test = False
        # The submission's process gets the same folder and arguments when a test changes them.
        self._cwd, self._argv = os.getcwd(), list(sys.argv)

    @property
    def student_ms(self) -> int:
        return round((self._budget_s - self._left_s) * 1000)

    def is_busy(self) -> bool:
        """This thread is in the middle of a message: there can be no question to the submission now."""
        return self._busy == threading.get_ident()

    def start_test(self, name: str) -> None:
        self.foul, self._new_test = None, True
        if self._answers is not None:
            self._answers.start(name)
        self._printed.clear()

    # -- values --

    def message(self, value: object = None, *, route: str = "callback", **header: Any) -> list[Any]:
        self._dropped += self.collect()
        if self._dropped:
            header["d"] = self._dropped
        self._places, self._way, self._careful = ("argument",), (None, (f"{route} argument",)), False
        self._busy = threading.get_ident()
        try:
            parts = super().message(value, **header)
        except wire.NotPlainError as exc:
            self.foul = str(exc)  # ``pytest.raises(Exception)`` must not take it for a refusal
            raise
        finally:
            self._busy = 0
        self._dropped = []
        return parts

    def release(self, numbers: Iterable[int]) -> None:
        for number in (numbers := list(numbers)):
            del self._origins[number]
        super().release(numbers)

    def _share(self, part: Any, number: int | None = None) -> None:
        number = self._reserve() if number is None else number
        self._origins[number] = (self._places, self._way, self._careful)
        super()._share(part, number)

    def _refill(self, number: int, part: Any, data: Any) -> None:
        here = self._places, self._way, self._careful, self._ignored, self._unfinished_call
        (self._places, self._way, self._careful), self._ignored = self._origins[number], False
        self._unfinished_call = self._callbacks > 0
        super()._refill(number, part, data)
        self._places, self._way, self._careful, self._ignored, self._unfinished_call = here
        self._changed[number] = part

    def _places_inside(self) -> tuple[str, ...]:
        items = tuple(map(items_of, self._places[:4]))
        # A list or dict where the reference has an object: its items are the items of that object.
        return items if self._record or self._contract.isdisjoint(self._places) else (*items, "[]")

    def _read_item(self, data: Any, depth: int, *names: str) -> Any:
        way, self._way = self._way, (self._way, names)
        value = self._answer(self._dec(data, depth))
        self._saw((data,))
        self._way = way
        return value

    def _saw(self, items: Iterable[Any]) -> None:
        """Remember where the reference has plain data, also as the items of a generator."""
        if self._record and not self._ignored and not all(
            item is None or (type(item) is dict and item.get("t") in _NOT_DATA and item.get("k") != "iter")
            for item in items
        ):
            self._plain_places.update(self._places)
            self._plain_routes.update(map(_any_item, self._routes()))

    def _answer(self, value: Any) -> Any:
        """``value``, or what fails a test in its place when numpy would call it equal to anything.

        A test may still ignore it, or see that it is false.
        """
        if self._answers is None or self._ignored or self._unfinished_call:
            return value
        if not self._places[0] or self._places[0].startswith("callback"):
            return value
        wrong = self._answers.look(value, self._routes)
        return value if wrong is None else Unexpected(self, wrong[0], self._routes()[0], value, wrong[1])

    def _look_at_changes(self) -> None:
        """At the end of a call: before that a list may be empty for a moment, while a callback runs."""
        for number, part in self._changed.items() if self._answers is not None else ():
            if number in self._origins:
                _places, self._way, _careful = self._origins[number]
                if wrong := self._answers.look(part, self._routes):
                    self.foul = str(unexpected(wrong[0], self._routes()[0], wrong[1]))
        self._changed.clear()

    def _look_inside(self, owner: Any, name: str, operands: tuple[Any, ...], count: Any) -> None:
        """To numpy an object with items is an array, as a list is. And a generator may give no items."""
        if self._answers is None or name not in ("len", "next", "getitem"):
            return
        first = name == "len" or (name == "getitem" and type(operands[1]) is int and operands[1] == 0)
        if name == "next" and owner._pg_id not in self._stepped:
            self._stepped.add(owner._pg_id)
            first = True
        if first and type(count) is int:
            wrong = self._answers.look(range(count), lambda: tuple(chain.from_iterable(owner._pg_routes)))
            if wrong is not None:
                what = "generator" if name == "next" else type(owner).__name__
                self.foul = str(unexpected(f"an empty {what}", self.spot(owner), wrong[1]))

    def dec_all(self, data: Any, depth: int) -> list[Any]:
        plain = type(data) is not list or wire.JSON_SCALARS.issuperset(map(type, data))
        if plain and not self._record:
            return super().dec_all(data, depth)  # only an object needs to know where it is
        places, self._places = self._places, self._places_inside()
        if plain:
            values = super().dec_all(data, depth)
            way, self._way = self._way, (self._way, ("[*]",))
            self._saw(values)
            self._way = way
        else:
            values = [self._read_item(item, depth, f"[{index}]") for index, item in enumerate(data)]
        self._places = places
        return values

    @contextlib.contextmanager
    def at(self, *keys: object) -> Iterator[None]:
        steps = ("[*]" if key is wire.ANY else "[key]" if key is wire.KEY else f"[{key_text(key)}]" for key in keys)
        way, self._way = self._way, (self._way, tuple(steps))
        try:
            yield
        finally:
            self._way = way

    def dec_pairs(self, data: Any, depth: int) -> list[tuple[Any, Any]]:
        if type(data) is not list:
            raise wire.ProtocolError("expected a list of pairs")
        places, self._places, pairs = self._places, self._places_inside(), []
        for raw_key, raw_value in data:
            key = self._read_item(raw_key, depth, "[key]")
            name = "" if type(raw_value) in wire.JSON_SCALARS and not self._record else f"[{key_text(key)}]"
            pairs.append((key, self._read_item(raw_value, depth, name)))
        self._places = places
        return pairs

    def dec_fields(self, data: dict[str, Any], depth: int) -> list[Any]:
        """A test reaches a field by its position or by its name, as it does an object's attribute."""
        places, inside, values = self._places, self._places_inside(), []
        for index, (name, item) in enumerate(zip(data["f"], data["v"], strict=True)):
            self._places = (f"{places[0]}.{name}", f".{name}", *inside)
            values.append(self._read_item(item, depth, f"[{index}]", f".{name}"))
        self._places = places
        return values

    def _routes(self) -> tuple[str, ...]:
        """The names of the way to the value being read: ``solution.best()[0]``."""
        way, steps = self._way, []
        while way is not None:
            way, names = way
            steps.append(names)
        routes = ("",)
        for names in reversed(steps):
            routes = tuple(route + name for route in routes for name in names)[:MAX_ROUTES]
        return tuple(map(_short, routes))

    def _read_value(
        self,
        message: dict[str, Any],
        place: str,
        routes: tuple[str, ...],
        careful: bool = False,
        attribute: str = "",
        ignored: bool = False,
    ) -> Any:
        """The value of a message and, before it, the changes in what was shared earlier.

        ``attribute`` tells about a value that a test asked for by name: "any" when it may be a
        function in any case, "data" when that depends on the reference. A value that the test
        ``ignored`` tells nothing about the objects in it: ``stack.push(5)`` may return the stack.
        """
        self._places, self._way, self._careful = (place,), (None, routes), careful
        self._attribute, self._ignored = attribute, ignored
        self._messages += 1
        self._busy = threading.get_ident()
        try:
            value = self.unpack(message)
        finally:
            self._busy = 0
        self._saw((message["v"],))
        value = self._answer(value)
        if not self._callbacks:
            self._look_at_changes()
        return value

    def encode_other(self, value: Any, depth: int) -> Any:
        if isinstance(value, Remote | Kept):
            return {"t": "own", "id": value._pg_id}
        if isinstance(value, Unexpected):
            return self._enc(value._pg_value, depth)
        if isinstance(value, Missing):
            value._pg_fail()
        if id(value) in wire.INHERITED_NAMES:
            return {"t": "inherited", "n": wire.INHERITED_NAMES[id(value)]}
        if isinstance(value, type):
            if value in wire.BUILTIN_CLASS_NAMES:
                return {"t": "type", "v": wire.BUILTIN_CLASS_NAMES[value]}
            if "_pg_id" in vars(value):
                return {"t": "own", "id": vars(value)["_pg_id"]}
            if issubclass(value, BaseException) and not libraries.is_library(value.__module__):  # a class of the tests
                return {"t": "type", "v": wire.nearest_builtin(value).__name__}
        if isinstance(value, BaseException):
            if "_pg_id" in vars(value):
                return {"t": "own", "id": vars(value)["_pg_id"]}
            try:
                args = wire.Codec()._enc(wire.error_args(value), 0)
            except wire.NotPlainError:
                args = [str(value)]
            return {"t": "err", "c": self.encode_other(type(value), depth), "v": args}
        if isinstance(value, tuple) and hasattr(type(value), "_fields"):
            return wire.encode_namedtuple(self, value, depth)
        try:
            return self.enc_base(value, depth)
        except wire.NotPlainError:
            pass
        module, name = getattr(value, "__module__", None), getattr(value, "__name__", None)
        if _is_known(module) and isinstance(name, str) and getattr(sys.modules.get(module), name, None) is value:
            return {"t": "std", "m": module, "n": name}  # math.sin runs locally on the other side
        if isinstance(value, io.TextIOBase):
            return self._export("stream", value)
        if callable(value):
            data = self._export("cb", value)
            number = data["id"]
            if number not in self._forms:
                self._forms[number] = self._form(value, name if isinstance(name, str) else "function")
            return data | self._forms[number]
        if hasattr(type(value), "__next__"):
            return self._export("gen", value)
        if type(value) is object:
            return self._export("object", value)
        raise wire.NotPlainError(f"a test cannot pass an object of type {type(value).__name__} to the submission")

    def _export(self, tag: str, value: Any) -> dict[str, Any]:
        try:
            number = self._export_numbers.setdefault(value, len(self._exports))
        except TypeError:  # unhashable
            number = len(self._exports)
        if number == len(self._exports):
            self._exports.append(value)
        return {"t": tag, "id": number}

    def _form(self, value: Any, name: str) -> dict[str, Any]:
        """How a function looks: decorators of the submission read its parameters and annotations."""
        doc = value.__doc__ if isinstance(value, types.FunctionType | types.MethodType) else None
        form = {"n": name, "d": doc, "p": self._parameters(value, follow_wrapped=False)}
        if hasattr(value, "__wrapped__"):
            form["w"] = self._parameters(value, follow_wrapped=True)
        return form

    def _parameters(self, value: Any, *, follow_wrapped: bool) -> tuple[list[Any], Any]:
        look = functools.partial(inspect.signature, annotation_format=annotationlib.Format.FORWARDREF)
        try:
            signature = look(value, follow_wrapped=follow_wrapped)
        except Exception:  # noqa: BLE001 - some built-in functions do not tell
            signature = look(lambda *args, **kwargs: None)
        return [
            [p.name, p.kind.value, _boxed(p.default, _plain_form), _boxed(p.annotation, self._annotation)]
            for p in signature.parameters.values()
        ], _boxed(signature.return_annotation, self._annotation)

    def _annotation(self, value: Any) -> Any:
        if type(value) is str:
            return value
        own = isinstance(value, type) and "_pg_id" in vars(value)  # an exception of the submission
        if own or isinstance(value, Remote) or (isinstance(value, type) and _is_stdlib(value.__module__)):
            return self.encode_other(value, 0)
        return {"t": "source", "v": repr(value)}  # ``list[int]``, ``int | None``

    def _reference_has(self, *places: str) -> bool:
        if self._record:
            self.recorded["places"].update(places)
        return self._record or not self._contract.isdisjoint(places)

    def _provenance(self) -> tuple[bool, bool, tuple[str, ...]]:
        """About something that is not plain data: is it trusted, what ``may_ask`` needs to know."""
        routes = self._routes()
        if self._record and self._ignored:
            return True, False, routes
        if self._record and len(self._asked) < MAX_RECORDED_ROUTES:
            for route in routes:
                self._asked.setdefault(route, set())
        trusted = self._reference_has(*self._places)
        return trusted, self._careful or self._contract.intersection(self._places) <= self._mixed, routes

    def may_ask(self, owner: Any, question: str) -> bool:
        """Whether ``owner`` itself may answer ``x.startswith("A")``, ``x - 5`` or ``5 in x``.

        It hears the expected value and could agree to anything, so only where the reference has an
        object too. A place may be mixed: ``student, average = best()``. There the reference's object
        must have come to the test by the same way and must have been asked the same. Any index will
        do when no item is plain data: tests like ``board[random.randrange(8)]``.
        """
        if self._record:
            for route in chain.from_iterable(owner._pg_routes):
                self._asked.setdefault(route, set()).add(question)
            return True
        if not (owner._pg_trusted and owner._pg_careful):
            return owner._pg_trusted
        asked = [
            [self._asked.get(route, self._asked.get(_any_item(route))) for route in routes]
            for routes in owner._pg_routes
        ]
        # The submission may put one object in several places of a list: all of them must be right.
        return all(any(one is not None for one in ways) for ways in asked) and any(
            question in (one or ()) for ways in asked for one in ways
        )

    def spot(self, owner: Any) -> str:
        """Where the test got an object that must not answer for plain data."""
        return owner._pg_routes[-1][0] if owner._pg_trusted else owner._pg_path

    def lacks(self, what: str, error: BaseException) -> None:
        """The submission has no ``what``: a test that uses it cannot pass, whatever error it expects.

        ``pytest.raises(ValueError)`` must not take a module that fails to import for a refusal.
        """
        if not self._reference_has(f"no {what}"):
            self.foul = describe(error)

    def refuse(self, text: str) -> NoReturn:
        """A test asks for something that does not work here: it fails with the reference as well."""
        __tracebackhide__ = True
        self.foul = text
        raise wire.NotPlainError(text)

    def decode_other(self, tag: str, data: dict[str, Any]) -> Any:
        """Something that is not plain data: it is trusted only where the reference has one too."""
        attribute = self._attribute if self._way[0] is None else ""  # it is not for what is inside a list
        if tag == "ref":
            return self._stand_in(data, attribute)
        trusted, careful, routes = self._provenance()
        place, known = self._places[0], attribute == "any"
        if tag == "mod":
            value, what = ModuleName(data["n"]), "a module"
            # Only a module of the submission: ``helpers`` may be the tests' own.
            trusted = trusted and value in self.modules
            known = self._reference_has(f"{place} is module {value}")
        elif tag == "own":
            value, what = self._exports[data["id"]], "an object of the tests"
            known = False
        elif tag == "type":
            value, what = wire.BUILTIN_CLASSES[data["v"]], "a class"
        elif tag == "exc":
            value, what = self._exception_class(data, 0), "a class"
        elif tag == "err":
            value, what = self._exception(data["x"]), "an exception"
        elif tag == "ntclass":
            defaults = tuple(self.dec_all(data["v"], 0))
            value, what = wire.namedtuple_class(data["n"], tuple(data["f"]), defaults), "a class"
        elif tag in ("inherited", "named"):
            value = super().decode_other(tag, data)
            what = "a class" if isinstance(value, type) else "a function"
        else:
            return super().decode_other(tag, data)
        if tag == "err" and trusted:
            vars(value).update(_pg_routes=(routes,), _pg_careful=careful)
        return value if trusted or known else Unexpected(self, what, place, value)

    def _stand_in(self, data: dict[str, Any], attribute: str) -> Any:
        ref, kind, place = data["id"], data["k"], self._places[0]
        if type(ref) is not int or kind not in ("call", "class", "obj", "iter"):
            raise wire.ProtocolError("malformed object")
        if kind == "iter":
            iterator = StudentGenerator if data["c"] == "generator" else StudentIterator
            return iterator(self, ref, place, False, (self._routes(),), self._careful)
        base = self._dec(data["b"], 0) if "b" in data else None  # always: its lists and dicts have numbers
        trusted, careful, routes = self._provenance()
        # A decorator may give a function or an object that can be called: the test sees no difference.
        name = place if attribute and "call" in data.get("s", ("call",)) else ""
        # Where the reference has plain data next to objects, an object built on data comes as data.
        plain = "b" in data and careful and not any(
            route in self._asked or _any_item(route) in self._asked for route in routes
        )
        if kind == "obj" and trusted and not plain:
            return self._object(ref, data, name, True, careful, routes)
        if kind == "class" and trusted:
            self._reference_has(f"{name}()")  # an abstract class of the reference gives no objects
            return StudentClass(self, ref, name, True, (routes,), careful)
        if name and (trusted or attribute == "any"):
            return StudentFunction(self, ref, name, trusted, (routes,), careful)
        if kind == "obj":
            return keep_origin(base, ref) if "b" in data else self._object(ref, data, place, False, careful, routes)
        function = StudentFunction(self, ref, "", trusted, (routes,), careful)
        what = "a function" if kind == "call" else "a class"
        return function if trusted else Unexpected(self, what, place, function)

    def _object(
        self, ref: int, data: dict[str, Any], path: str, trusted: bool, careful: bool, routes: tuple[str, ...]
    ) -> StudentObject:
        """One stand-in for one object, so that ``is`` works; another one where it is not trusted."""
        proxy, earlier = self._objects.get((ref, path)), ()
        if proxy is None:
            plain = wire.BUILTIN_CLASSES[data["p"]]
            key = (_safe_name(data["c"], "StudentObject"), tuple(data["s"]), plain)
            cls = self._object_classes.get(key)
            if cls is None:
                cls = self._object_classes[key] = object_class(*key)
            proxy = self._objects[ref, path] = cls(self, ref, path, trusted)
        elif self._ignored:
            return proxy
        elif self._record or proxy._pg_message == self._messages:
            earlier, careful = proxy._pg_routes, careful or proxy._pg_careful
        for slot, value in (
            ("_pg_routes", (*(one for one in earlier if one != routes), routes)[-MAX_ROUTES:]),
            ("_pg_careful", careful),
            ("_pg_message", self._messages),
            ("_pg_hash", data.get("h")),
        ):
            object.__setattr__(proxy, slot, value)
        return proxy

    def new_contract(self) -> dict[str, Any]:
        places = self.recorded["places"]
        mixed = places & self._plain_places
        asked: dict[str, set[str]] = {}
        for route, questions in self._asked.items() if mixed else ():
            anywhere = _any_item(route)
            asked.setdefault(route if anywhere in self._plain_routes else anywhere, set()).update(questions)
        return {
            **self.recorded,
            "places": sorted(places),
            "mixed": sorted(mixed),
            "asked": {route: sorted(questions) for route, questions in asked.items()},
            "answers": {} if self._answers is None else self._answers.facts(),
        }

    # -- exceptions --

    def _exception_class(self, desc: Any, depth: int) -> type[BaseException]:
        if depth > 16:
            raise wire.ProtocolError("exception hierarchy is too deep")
        if desc["t"] == "type":
            cls = wire.BUILTIN_CLASSES[desc["v"]]
            if not issubclass(cls, BaseException):
                raise wire.ProtocolError("not an exception class")
            return cls
        ref, module, name = desc["id"], desc["m"], desc["n"]
        known = self._exception_classes.get(ref)
        if known is not None:
            return known
        cls = getattr(sys.modules.get(module), name, None) if _is_known(module) else None
        if not (isinstance(cls, type) and issubclass(cls, Exception)) or _steers_the_run(module, name):
            bases = tuple(self._exception_class(base, depth + 1) for base in desc["b"][:8]) or (Exception,)
            cls = error_class(self, ref, str(module), _safe_name(name, "StudentError"), bases)
        self._exception_classes[ref] = cls
        return cls

    def _exception(self, info: Any, depth: int = 0) -> BaseException:
        own = info.get("own")
        if own is not None:
            return self._errors[own].with_traceback(None)  # the test's own error came back
        text = str(info["s"])
        cls = self._exception_class(info["c"], 0)
        if not issubclass(cls, Exception | SystemExit) or issubclass(cls, KeyboardInterrupt | GeneratorExit):
            return RuntimeError(f"{cls.__name__}: {text}")  # it would stop pytest itself
        plain = {str(name): wire.Codec().unpack({"v": value}) for name, value in info["d"].items()}
        try:
            exc = _new_exception(cls, plain.pop("", (text,)))
        except (TypeError, ValueError):
            return RuntimeError(f"{cls.__name__}: {text}")
        for name, value in plain.items():
            if name.isidentifier() and not name.startswith("_") and not hasattr(BaseException, name):
                try:
                    setattr(exc, name, value)
                except (AttributeError, TypeError, ValueError):
                    continue
        exc.__dict__["_pg_text"] = text
        if "i" in info:
            exc.__dict__["_pg_id"] = int(info["i"])
        if "f" in info and depth < 8:
            exc.__cause__ = self._exception(info["f"], depth + 1)
        if "w" in info:
            file, line, function = info["w"]
            exc.__dict__["_pg_place"] = f"{str(file)[:80]}, line {int(line)}, in {str(function)[:80]}"
        return exc

    # -- requests from the tests --

    def get(self, owner: Any, name: str) -> Any:
        __tracebackhide__ = True
        module = isinstance(owner, StudentModule)
        start = owner.__name__ if module else "" if owner._pg_trusted else owner._pg_path
        kind = "any"
        if not module and name in wire.PLAIN_NAMES and not self.may_ask(owner, name):
            kind, start = "data", self.spot(owner)  # but a test that asks for ``x.speak()`` expects an object
            copy = self.base(owner) if isinstance(owner, StudentObject) else None
            if copy is not None and hasattr(copy[0], name):
                return getattr(copy[0], name)
        return self._request(
            "get", f"{start}.{name}", owner=owner, step=f".{name}", attribute=kind, id=owner._pg_id, n=name
        )

    def names(self, owner: Any) -> Any:
        """``dir(owner)``"""
        __tracebackhide__ = True
        return self._request("dir", "", id=owner._pg_id)

    def set(self, owner: Any, name: str, value: object) -> None:
        __tracebackhide__ = True
        self._request("set", "", value, owner=owner, step=f".{name}", id=owner._pg_id, n=name)

    def delete(self, owner: Any, name: str) -> None:
        __tracebackhide__ = True
        self._request("del", "", id=owner._pg_id, n=name)

    def call(
        self, target: Remote, args: tuple[Any, ...], kwargs: dict[str, Any], path: str, ignored: bool = False
    ) -> Any:
        __tracebackhide__ = True
        value = args, tuple(kwargs.items())
        return self._request("call", path, value, owner=target, step="()", ignored=ignored, id=target._pg_id)

    def _lend(self, value: Any) -> Any:
        """A path to a data file of the suite becomes a path to a copy the submission can open.

        Its container never sees the tests' own directory; test code itself is not lent.
        """
        if type(value) not in (str, PosixPath) or not f"{value}/".startswith(f"{self._tests_dir}/"):
            return value
        copy = self._lent / Path(value).relative_to(self._tests_dir)
        for file in (value, *Path(value).rglob("*")):
            target = self._lent / Path(file).relative_to(self._tests_dir)
            if Path(file).is_file() and not str(file).endswith(".py") and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)
        return type(value)(copy)

    def op(self, name: str, operands: tuple[Any, ...], path: str, *, owner: Any = None, step: str = "") -> Any:
        __tracebackhide__ = True
        try:
            result = self._request("op", path, (operands,), owner=owner, step=step, n=name)
        except (StopIteration, IndexError):
            self._look_inside(owner, name, operands, 0)
            raise
        self._look_inside(owner, name, operands, result if name == "len" else 2)
        return result

    def leave(self, target: StudentObject, cls: type | None, exc: BaseException | None) -> Any:
        """``__exit__()``: it hides an error of the ``with`` block only where the reference does so too.

        Otherwise an object that hides everything would pass every test with its checks in there.
        """
        __tracebackhide__ = True
        hidden = self.op("exit", (target, cls, exc), ".__exit__()")
        if cls is None or not hidden:
            return hidden
        name = "an error of the submission" if "_pg_id" in vars(cls) else wire.nearest_builtin(cls).__name__
        if self._reference_has(f"with hides {name}"):
            return hidden
        self.foul = f"__exit__() hides {name}, but in the reference solution it does not"
        return False

    def base(self, target: StudentObject) -> tuple[Any] | None:
        """A plain copy of an object whose class extends int, str, list, ... (else None).

        It is made once until the submission runs again: ``0 <= x <= 5`` must see one value.
        """
        __tracebackhide__ = True
        ref = target._pg_id
        for known in (self._copies, self._constants):
            if ref in known:
                return known[ref]
        copy = self._request("base", "" if target._pg_trusted else target._pg_path, owner=target, id=ref)
        lasting = copy is None or type(copy).__hash__ is not None
        result = (self._constants if lasting else self._copies)[ref] = None if copy is None else (copy,)
        return result

    def tell(self, query: str, value: object, **header: Any) -> None:
        """Repeat in the student process what a test did to ``random``, ``math`` or ``print`` here."""
        __tracebackhide__ = True
        if self.state == "ok":
            self._request(query, "", value, **header)

    def serves(self, name: str) -> bool:
        if self._record and name in self.modules:
            self.recorded["modules"][name] = self.modules[name]
        return name in self.modules

    def load(self, module: types.ModuleType) -> None:
        __tracebackhide__ = True
        name = module.__name__
        module.__dict__["_pg_peer"] = self
        try:
            module.__dict__["_pg_id"] = self._request("import", name, n=name)
            module.__dict__.pop("_pg_error", None)
        except StudentGoneError:
            raise
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - any error the student's module raised
            error = exc if isinstance(exc, Exception) else ImportError(f"{name} called sys.exit() on import")
            if not self.collecting:
                self.lacks(name, error)
                raise error from None
            # Keep collecting, so the report lists every test as failed instead of losing the file.
            module.__dict__["_pg_error"] = error

    def run_script(self, name: str) -> None:
        __tracebackhide__ = True
        self._request("main", "", n=name)

    def module_attribute(self, module: StudentModule, name: str) -> Any:
        __tracebackhide__ = True
        if name == "__all__":
            return self._star_names(module)
        error = module.__dict__.get("_pg_error")
        wanted = self.collecting and (module.__name__, name) in self.imported
        if error is not None:
            if wanted:
                return Missing(self, error)
            self.lacks(module.__name__, error)
            raise error.with_traceback(None)
        try:
            value = self.get(module, name)
        except AttributeError:
            if wanted and f"{module.__name__}.{name}" not in self.modules:
                return Missing(self, ImportError(f"cannot import name {name!r} from {module.__name__!r}"))
            raise
        if type(value) is not ModuleName:
            return value
        watch(found := importlib.import_module(value))
        return found

    def _star_names(self, module: StudentModule) -> list[str]:
        """``from solution import *`` takes the names the reference has: never a new ``abs``."""
        prefix = f"{module.__name__}.* "
        error = module.__dict__.get("_pg_error")
        names = [] if error is not None else self._request("names", prefix, id=module.__dict__["_pg_id"])
        if self._record:
            self.recorded["places"].update(prefix + name for name in names)
        else:
            expected = [place.removeprefix(prefix) for place in self._contract if place.startswith(prefix)]
            names = [name for name in expected if error is not None or name in names]
        self.imported.update((module.__name__, name) for name in names)
        return names

    # -- the conversation --

    def _request(
        self,
        query: str,
        place: str,
        value: object = None,
        *,
        owner: Any = None,
        step: str = "",
        attribute: str = "",
        ignored: bool = False,
        **header: Any,
    ) -> Any:
        """One question to the submission; the test gets the answer from ``owner`` by this ``step``."""
        __tracebackhide__ = True
        routes, careful = (place,), False
        if owner is not None and not isinstance(owner, StudentModule):
            ways = chain.from_iterable(owner._pg_routes or (("error",),))
            routes = tuple(_short(way + step) for way in ways)[-MAX_ROUTES:]
            careful = owner._pg_careful
        with self._lock:
            if self.is_busy():
                raise RuntimeError("the submission cannot be asked in the middle of a message")
            if self.state != "ok":
                raise StudentGoneError(self.detail)
            self.calls += 1
            shown = wire.REPLACED.show(False)
            # Where the reference has plain data there are no questions to an object.
            gives = query in _GIVES and (query != "op" or (getattr(owner, "_pg_trusted", True) and len(value[0]) > 1))
            try:
                result, error = self._exchange(query, value, header, gives, place, routes, careful, attribute, ignored)
            finally:
                wire.REPLACED.show(shown)
            broken, self._output_error = self._output_error, None
        if broken is not None:
            raise broken
        if error is not None:
            raise error
        return result

    def _exchange(self, query: str, value: Any, header: dict[str, Any], gives: bool, *origin: Any) -> tuple[Any, Any]:
        __tracebackhide__ = True
        if query == "call":
            args, named = value
            value = tuple(map(self._lend, args)), tuple((name, self._lend(arg)) for name, arg in named)
        cwd = _current_dir()
        if cwd not in (None, self._cwd):
            self._cwd = cwd
            header["w"] = self._lend(cwd)
        if sys.argv != self._argv:
            self._argv = list(sys.argv)
            header["a"] = [self._lend(str(arg)) for arg in sys.argv]
        if self._new_test:
            self._new_test, header["t"] = False, 1
        if query != "base":
            self._copies.clear()
        if gives and self._answers is not None:
            self._answers.give(value)
        parts = self.message(value, route=origin[1][-1], q=query, **header)
        try:
            return self._read(self._talk(parts), *origin)
        except wire.DeadlineError:
            self._lose("timeout", f"Execution timed out after {self._budget_s:g}s")
        except wire.PeerClosedError:
            self._lose("lost", "the submission's process ended before the tests did")
        except wire.ProtocolError as exc:
            self.reason = str(exc)
            self._lose("protocol", "the submission's process sent invalid data")
        except BaseException:
            if self.state == "ok":
                # A signal handler of the test broke off the wait. The late answer would be taken
                # for the answer to the next question, so there can be no next question.
                self.state, self.detail = "timeout", "a test stopped waiting for the submission"
            raise

    def _read(self, reply: dict[str, Any], *origin: Any) -> tuple[Any, BaseException | None]:
        value = self._read_value(reply, *origin)
        if "stop" in reply:
            return None, StopIteration()
        if "x" not in reply:
            return value, None
        try:
            return None, self._exception(reply["x"])
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise wire.ProtocolError(f"malformed exception: {type(exc).__name__}") from None

    def _lose(self, state: str, detail: str) -> NoReturn:
        __tracebackhide__ = True
        self.state, self.detail = state, detail
        raise StudentGoneError(detail) from None

    def _talk(self, parts: list[Any]) -> dict[str, Any]:
        __tracebackhide__ = True
        while True:
            started = wire.monotonic()
            try:
                wire.send_frame(self._sock, parts, started + self._left_s)
                reply = wire.recv_frame(self._sock, started + self._left_s)
            finally:
                # Only waiting for the student counts, and not the way there and back.
                self._left_s -= max(0.0, wire.monotonic() - started - TRANSPORT_S)
            for name in ("stdout", "stderr"):
                if type(reply.get(name)) is str:
                    self._show(name, reply[name])
            if "q" not in reply:
                return reply
            parts = self._serve(reply)
            self._copies.clear()

    def _show(self, name: str, text: str) -> None:
        """Print for the submission. pytest keeps it in a file, and a container has a limit for files."""
        stream = getattr(sys, name)
        if stream is None or any(stream is file for file in self.unread):
            return
        text = text[: MAX_OUTPUT_CHARS - self._printed[name]]
        self._printed[name] += len(text)
        try:
            stream.write(text)
        except (OSError, ValueError):
            pass  # the test has closed it
        except BaseException as exc:  # noqa: BLE001 - a test that does not want any output
            self._output_error = exc  # the submission is still talking, so later

    def _serve(self, message: dict[str, Any]) -> list[Any]:
        """Answer a question the submission asks while it runs: a callback or ``input()``."""
        self._callbacks += 1
        given = self._answers and self._answers.given
        try:
            query, ref = message["q"], message["id"]
            name = getattr(self._exports[ref], "__qualname__", query)
            args, kwargs = self._read_value(message, "callback argument", (f"callback {name}",))
            wire.REPLACED.show(True)  # the code of the test runs
            try:
                if query == "input":
                    result = _BUILTINS.input(*args)
                elif query == "stream" and args[0] in _STREAM_METHODS and (ref == 0 or _is_text(self._exports[ref])):
                    result = getattr(sys.stdin if ref == 0 else self._exports[ref], args[0])(*args[1:])
                elif query == "next":
                    result = next(self._exports[ref])
                elif query == "cb":
                    result = self._exports[ref](*args, **dict(kwargs))
                else:
                    raise wire.ProtocolError("unknown question")
            finally:
                wire.REPLACED.show(False)
            return self.message(result)
        except StopIteration:
            return self.message(stop=1)
        except (StudentGoneError, wire.ProtocolError, wire.PeerClosedError, wire.DeadlineError):
            raise
        except BaseException as exc:  # noqa: BLE001 - goes to the submission and may come back
            self._errors.append(exc)
            return self.message(x={"e": self.encode_other(exc, 0), "own": len(self._errors) - 1})
        finally:
            self._callbacks -= 1
            if self._answers is not None:
                self._answers.given = given  # one program asks more often than another


def _new_exception(cls: type[BaseException], args: tuple[Any, ...]) -> BaseException:
    if "_pg_id" not in vars(cls) and libraries.is_library(cls.__module__):
        with contextlib.suppress(Exception):
            return cls(*args)  # ``AxisError(2, 1)`` keeps both numbers for its text
    # Not ``cls(...)``: the constructor of the submission's class has already run over there.
    base = wire.nearest_builtin(cls)
    exc = base.__new__(cls, *args)
    base.__init__(exc, *args)
    return exc


def _current_dir() -> str | None:
    try:
        return os.getcwd()
    except FileNotFoundError:
        return None  # the test has removed it


def _is_text(value: object) -> bool:
    return isinstance(value, io.TextIOBase)


def _plain_form(value: Any) -> Any:
    return wire.Codec()._enc(value, 0)


def _boxed(value: Any, encode: Callable[[Any], Any]) -> list[Any] | None:
    """``[value]`` of a parameter, None when it has none, ``[]`` when only the tests can have it."""
    if value is inspect.Parameter.empty:
        return None
    try:
        return [encode(value)]
    except wire.NotPlainError:
        return []


def _is_stdlib(module: object) -> bool:
    return isinstance(module, str) and module.partition(".")[0] in sys.stdlib_module_names


def _is_known(module: object) -> bool:
    """A module that both sides have: of Python itself, or of a library that the task allows."""
    return _is_stdlib(module) or libraries.is_library(module)


def _steers_the_run(module: str, name: str) -> bool:
    """Exceptions that tell unittest or pytest to skip a test, or to end it as if all were well."""
    return name.startswith("_") or module.partition(".")[0] in ("unittest", "doctest", "bdb")


def _short(route: str) -> str:
    return route if len(route) <= MAX_ROUTE_CHARS else "*" + route[-MAX_ROUTE_CHARS:]


def _any_item(route: str) -> str:
    """``f()[*].x`` of ``f()[3].x``."""
    return _INDEX.sub("[*]", route)


def _safe_name(name: object, default: str) -> str:
    return name if isinstance(name, str) and name.isidentifier() and len(name) <= 80 else default


# ---- pytest -------------------------------------------------------------------------------------


class JudgePlugin:
    """Collects one verdict per test function; a parametrized test passes when all its cases do."""

    def __init__(self, peer: StudentPeer, tests_dir: Path, files: str) -> None:
        self.peer = peer
        self.tests: dict[str, dict[str, Any]] = {}
        self.errors: list[dict[str, str]] = []
        self._unfinished: collections.Counter[str] = collections.Counter()
        self._tests_dir = tests_dir
        self._files = files
        self._session: Any = None

    def pytest_load_initial_conftests(self, early_config: Any) -> None:
        early_config.pluginmanager.rewrite_hook.create_module = _module_of_tests  # it loads the test files

    def pytest_sessionstart(self, session: Any) -> None:
        self._session = session
        vars(tempfile)["tempdir"] = self._files  # ``tempfile`` in a test: a file the submission can open

    def pytest_collection_finish(self, session: Any) -> None:
        self._unfinished.update(_test_name(item.nodeid) for item in session.items)
        for module in sorted({module for module, _name in self.peer.imported}):
            # A test may import a helper module only while it runs, when its file is gone.
            if (self._tests_dir / f"{module.replace('.', '/')}.py").is_file():
                with contextlib.suppress(Exception):
                    importlib.import_module(module)
        self.peer.collecting = False
        # The submission can plant a symlink, or return a path, that makes a test read its own
        # source, where the expected text is. From here on there is no source to read.
        for file in self._tests_dir.rglob("*.py"):
            file.unlink()

    def pytest_collectreport(self, report: Any) -> None:
        if report.failed:
            self.errors.append({"where": report.nodeid, "message": str(report.longrepr)[-MAX_MESSAGE_CHARS:]})

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        wire.REPLACED.show(True)
        self.peer.start_test(_test_name(nodeid))

    def pytest_runtest_setup(self) -> None:
        self.peer.unread = (sys.stdout, sys.stderr)  # before any fixture, such as ``capsys``

    def pytest_runtest_call(self) -> None:
        wire.REPLACED.show(True)

    def pytest_runtest_makereport(self, call: Any) -> None:
        # Runs just before pytest writes the report. A test that reads the error must not see this.
        wire.REPLACED.show(False)  # pytest needs ``os.getcwd`` to describe a failure
        place = call.excinfo and vars(call.excinfo.value).pop("_pg_place", None)
        if place:
            BaseException.add_note(call.excinfo.value, place)

    def pytest_runtest_logreport(self, report: Any) -> None:
        if self.peer.state != "ok":
            self._session.shouldstop = self.peer.detail  # nothing left to ask
        if self.peer.foul is not None and report.passed:
            # ``pytest.raises(Exception)`` must not take a missing function for a refusal.
            report.outcome, report.longrepr = "failed", self.peer.foul
        case = report.nodeid
        name = _test_name(case)
        self._unfinished[name] -= report.when == "teardown"
        entry = self.tests.setdefault(name, {"outcome": "passed", "ms": 0.0, "message": None})
        entry["ms"] += report.duration * 1000
        if report.passed or entry["outcome"] in ("failed", "error"):
            return
        entry["outcome"] = "skipped" if report.skipped else "failed" if report.when == "call" else "error"
        crash = getattr(report.longrepr, "reprcrash", None)
        text = crash.message if crash is not None else str(report.longrepr)
        if isinstance(report.longrepr, tuple):
            text = report.longrepr[2]  # (file, line, "Skipped: why")
        prefix = f"{case.rpartition('::')[2]}: " if case != name else ""
        entry["message"] = (prefix + text)[:MAX_MESSAGE_CHARS]

    def report(self) -> dict[str, Any]:
        peer = self.peer
        for name, entry in self.tests.items():
            if entry["outcome"] == "passed" and self._unfinished[name]:
                entry.update(outcome="error", message="The test did not finish")
        return {
            "state": peer.state,
            "detail": peer.detail,
            "reason": peer.reason,
            "tests": [
                {"file": nodeid.partition("::")[0], "name": ".".join(nodeid.split("::")[1:]), **entry}
                for nodeid, entry in self.tests.items()
            ],
            "errors": self.errors,
            "contract": peer.new_contract(),
            "student_ms": peer.student_ms,
            "calls": peer.calls,
        }


def _test_name(case: str) -> str:
    """``test_a.py::test_b`` of ``test_a.py::test_b[1-2]``."""
    return case.partition("[")[0]


def _syntax(tests_dir: Path) -> Iterator[ast.AST]:
    for file in sorted(tests_dir.rglob("*.py")):
        with contextlib.suppress(SyntaxError):  # pytest reports it as a collection error
            yield from ast.walk(ast.parse(file.read_bytes()))


def imported_names(tests_dir: Path) -> set[tuple[str, str]]:
    """Every ``from module import name`` in the test files, and ``(module, "")`` for ``import module``."""
    found: set[tuple[str, str]] = set()
    for node in _syntax(tests_dir):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.update((node.module, alias.name) for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update((alias.name, "") for alias in node.names)
    return found


PEER: StudentPeer  # set once by main(); StudentFinder.get_code() reaches it through sys.modules


def main() -> None:
    global PEER
    config = json.load(sys.stdin)
    # Not in the shared directory, and under a name the submission cannot guess.
    tests_dir = Path(tempfile.mkdtemp(prefix="tests_"))
    for name, data in config["tests"].items():
        file = tests_dir / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(base64.b64decode(data))
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(config["socket"])
    listener.listen(1)

    import pytest  # after the socket exists, so the student process can already connect

    names = config["libraries"]
    libraries.choose(names, config["hidden"], [name for name in names if name != "matplotlib"])

    report: dict[str, Any] = {"state": "no_student", "detail": "the submission's container did not connect"}
    listener.settimeout(CONNECT_TIMEOUT_S)
    try:
        sock, _ = listener.accept()
    except TimeoutError:
        _write_report(config["report"], report)
        return
    listener.close()
    os.unlink(config["socket"])
    PEER = StudentPeer(
        sock,
        budget_s=config["budget_s"],
        contract=config["contract"],
        modules=config["modules"],
        tests_dir=tests_dir,
        files=config["files"],
    )
    sys.meta_path.insert(-1, StudentFinder(PEER))  # before the one that refuses
    _check_opened_files(tests_dir, config["files"])
    _give_builtins(tests_dir)
    _watch_modules(tests_dir)
    plugin = JudgePlugin(PEER, tests_dir, config["files"])
    exit_code = pytest.main(
        [
            str(tests_dir),
            "-q",
            "-p",
            "no:cacheprovider",
            "--continue-on-collection-errors",
            f"--rootdir={tests_dir}",
            f"--basetemp={config['files']}/pytest",
        ],
        plugins=[plugin],
    )
    wire.REPLACED.show(False)
    finished = (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED, pytest.ExitCode.NO_TESTS_COLLECTED)
    if PEER.state == "ok" and exit_code not in finished:
        PEER.state, PEER.detail = "broken", "the test run was broken off before its end"
    _write_report(config["report"], plugin.report())


def _write_report(path: str, report: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(report), encoding="ascii")


if __name__ == "__main__":
    main()
