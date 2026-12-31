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
import gc
import importlib
import inspect
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import types
import weakref
from collections.abc import Callable, Iterator
from itertools import chain, islice  # by name: a test may replace ``itertools.chain``
from pathlib import Path, PosixPath
from typing import Any, NoReturn

import pygrader_libraries as libraries
import pygrader_replaced as replaced
import pygrader_wire as wire
from pygrader_places import MAX_ROUTES, Places, short_route
from pygrader_proxies import (
    Kept,
    Missing,
    ModuleName,
    PlotFinder,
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
    inside,
    is_remote,
    keep_origin,
    object_class,
    unexpected,
)

CONNECT_TIMEOUT_S = 30.0
MAX_MESSAGE_CHARS = 2000
MAX_OUTPUT_CHARS = 1024 * 1024  # of one test, in each of the two streams
TRANSPORT_S = 0.0002  # one question and its answer, when the submission has nothing to compute

_GIVES = frozenset(("call", "op", "set", "patch", "seed"))  # questions that bring data to the submission

_STREAM_METHODS = frozenset(
    ("read", "readline", "write", "seek", "tell", "truncate", "flush", "close", "getvalue")
)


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
        if not flags & (os.O_WRONLY | os.O_RDWR):
            PEER.notice(path)
        return opened

    @functools.wraps(original)
    def checked(file: Any, *args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        if not isinstance(file, int) and len(args) < 7 and kwargs.get("opener") is None:
            kwargs["opener"] = opener
        return original(file, *args, **kwargs)

    io.open = builtins.open = checked


# ---- the connection -----------------------------------------------------------------------------


class StudentPeer(Places):
    """Talks to the student process. Whatever arrives from it is data to check, never to trust."""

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
        super().__init__(contract)
        self._tests_dir = tests_dir
        self._lent = Path(files) / wire.LENT
        self._sock = sock
        self._lock = threading.RLock()  # tests may call the submission from several threads
        self._left_s = self._budget_s = budget_s
        self._enough_s: float | None = None  # see ``hurry``
        self.modules = modules if contract is None else contract["modules"]  # that the tests may import
        self.imported = imported_names(tests_dir)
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
        self._attribute = ""
        self._stepped: set[int] = set()  # generators that were asked for an item
        self._busy = 0  # the thread that is writing or reading a message
        # Plain copies of objects, see ``base``: those that can change, until the submission runs again.
        self._copies: dict[int, Any] = {}
        self._constants: dict[int, Any] = {}
        self.unread: tuple[object, ...] = ()  # files of pytest: no test looks at what is printed there
        self._printed: collections.Counter[str] = collections.Counter()
        self._output_error: BaseException | None = None
        self._new_test = False
        self.job: dict[str, Any] = {}  # the checks with random data, see ``pygrader_random.run``
        self.results: dict[str, dict[str, Any]] = {}
        self._unsent = False  # the submission has something that cannot be written as data
        # In the trial run: the files that came with the reference, as they were, and the last that a test borrowed.
        self._brought = {str(file): _state(file) for file in Path(files).rglob("*") if file.is_file()} if self._record else {}
        self.borrowed = ""
        self._early_foul: str | None = None  # while the tests are loaded: it is of all of them
        # The submission gets the same folder, arguments and limit for recursion when a test changes them.
        self._cwd, self._argv = os.getcwd(), list(sys.argv)
        self._limit = self._usual_limit = wire.getrecursionlimit()

    @property
    def student_ms(self) -> int:
        return round((self._budget_s - self._left_s) * 1000)

    def hurry(self, limit_ms: float | None) -> None:
        """The submission has this time for all the questions from now on, and then it is broken off. ``None``: no limit."""
        self._enough_s = None if limit_ms is None else self._left_s - limit_ms / 1000

    def is_busy(self) -> bool:
        """This thread is in the middle of a message: there can be no question to the submission now."""
        return self._busy == threading.get_ident()

    def start_test(self, name: str) -> None:
        self.foul, self._new_test = self._early_foul, True
        if self._unsent:
            # Perhaps a change of a list that the last test has. Every answer would tell about it, and
            # fail, until that test is no longer in memory.
            self._unsent = False
            for error in ("last_exc", "last_value", "last_traceback"):
                vars(sys).pop(error, None)
            gc.collect()
        if self._answers is not None:
            self._answers.start(name)
        self._came.clear()
        self._learned.clear()
        self._printed.clear()

    def notice(self, name: Any) -> None:
        """In the trial run: a test opens this file or gives its name. A student may not have one that came with the reference."""
        place, same = "", False
        with contextlib.suppress(Exception):  # the test has removed the file, or its own folder
            place = os.path.abspath(os.fsdecode(name))
            same = place in self._brought and _state(place) == self._brought[place]
        if same:
            self.borrowed = os.path.basename(place)
            self.foul = (
                f"Файл «{self.borrowed}» прийшов разом з еталоном, у студента його може не бути. Покладіть його поруч"
                f" із тестами й відкривайте через Path(__file__).parent, або нехай тест створить його сам."
            )
            if self.collecting:
                self._early_foul = self.foul

    def _notice_all(self, *values: Any) -> None:
        for text in _texts(values) if self._brought else ():
            self.notice(text)

    def start_example(self) -> None:
        """One test of random data asks about a hundred examples: each is like a test for what the submission prints."""
        self._printed.clear()
        self._new_test = True

    # -- values --

    def message(self, value: object = None, *, route: str = "callback", **header: Any) -> list[Any]:
        self._dropped += self.collect()
        if self._dropped:
            header["d"] = self._dropped
        self._start("argument", (f"{route} argument",))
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

    def count_items(self, owner: Any, count: int) -> None:
        """A generator, or an object with items, has none where the reference solution gives some."""
        if self._answers is None:
            return
        ways = tuple(chain.from_iterable(owner._pg_routes))
        if self._record:
            self._answers.learn_count(count, ways, loose=_is_plot(owner))
        elif wrong := self._answers.look(range(count), lambda: ways, above=not owner._pg_trusted):
            what = "generator" if isinstance(owner, StudentIterator) else type(owner).__name__
            self.foul = str(unexpected(f"an empty {what}", owner._pg_routes[-1][0], wrong[1]))

    def _look_inside(self, owner: Any, name: str, operands: tuple[Any, ...], count: int) -> None:
        """The test asks for the first item."""
        if name == "next" and owner._pg_id not in self._stepped:
            self._stepped.add(owner._pg_id)
            self.count_items(owner, count)
        elif (name == "getitem" and type(operands[1]) is int and operands[1] == 0) or (
            name == "iter" and self._record and _is_plot(owner)  # the way to its iterator is the same
        ):
            self.count_items(owner, count)

    def _read_value(
        self,
        message: dict[str, Any],
        place: str,
        routes: tuple[str, ...],
        careful: bool = False,
        attribute: str = "",
        ignored: bool = False,
        source: str = "",
    ) -> Any:
        """The value of a message and, before it, the changes in what was shared earlier.

        ``attribute`` tells about a value that a test asked for by name: "any" when it may be a
        function in any case, "data" when that depends on the reference. A value that the test
        ``ignored`` tells nothing about the objects in it: ``stack.push(5)`` may return the stack.
        ``source``: what has given it, see ``Places``.
        """
        self._start(place, routes, careful, ignored, source)
        self._attribute = attribute
        self._busy = threading.get_ident()
        try:
            value = self.unpack(message)
            self._saw((message["v"],))
            self._learn(value)
            value = self._answer(value)
            self._keep_ways(value)
            if not self._callbacks:
                self._finish_call()
        finally:
            self._busy = 0
        return value

    def encode_other(self, value: Any, depth: int) -> Any:
        if is_remote(value) or isinstance(value, Kept | StudentModule):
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
            if issubclass(value, tuple) and hasattr(value, "_fields"):
                defaults = self.enc_all(value._field_defaults.values(), depth)
                return {"t": "ntclass", "n": value.__name__, "f": list(value._fields), "v": defaults}
            if issubclass(value, BaseException) and not libraries.place_of(value)[0]:  # a class of the tests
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
        module, path = libraries.place_of(value)
        if module:
            return {"t": "std", "m": module, "n": path}  # ``math.sin`` runs locally on the other side
        if isinstance(value, io.TextIOBase):
            return self._export("stream", value)
        if callable(value):
            data = self._export("cb", value)
            number = data["id"]
            if number not in self._forms:
                name = getattr(value, "__name__", None)
                self._forms[number] = self._form(value, name if isinstance(name, str) else "function")
            marks = vars(value) if isinstance(value, types.FunctionType) else {}  # ``event.terminal = True``
            return data | self._forms[number] | {"a": [[name, _boxed(mark, _plain_form)] for name, mark in marks.items()]}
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
        if own or is_remote(value) or (isinstance(value, type) and libraries.is_stdlib(value.__module__)):
            return self.encode_other(value, 0)
        return {"t": "source", "v": repr(value)}  # ``list[int]``, ``int | None``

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
        if type(data["id"]) is not int or data["k"] not in ("call", "class", "obj", "iter"):
            raise wire.ProtocolError("malformed object")
        base = self._dec(data["b"], 0) if "b" in data else None  # always: its lists and dicts have numbers
        return self._put(data, base, attribute)

    def _put(self, data: dict[str, Any], base: Any, attribute: str) -> Any:
        """``base`` is the plain data that the object is built on, if it has come with it."""
        ref, kind, place = data["id"], data["k"], self._places[0]
        about = {name: data[name] for name in data if name not in ("id", "h", "b")}  # to do the same again
        if kind == "iter":
            iterator = StudentGenerator if data["c"] == "generator" else StudentIterator
            return iterator(self, ref, place, False, (self._routes(),), self._careful, about)
        trusted, careful, routes = self._provenance()
        # A decorator may give a function or an object that can be called: the test sees no difference.
        name = place if attribute and "call" in data.get("s", ("call",)) else ""
        # Where the reference has plain data next to objects, an object built on data comes as data.
        plain = base is not None and careful and not self._was_asked(routes)
        if kind == "obj" and trusted and not plain:
            return self._object(ref, data, name, True, careful, routes)
        if kind == "class" and trusted:
            self._reference_has(f"{name}()")  # an abstract class of the reference gives no objects
            return StudentClass(self, ref, name, True, (routes,), careful, about)
        if name and (trusted or attribute == "any"):
            return StudentFunction(self, ref, name, trusted, (routes,), careful, about)
        if kind == "obj" and base is not None:
            return keep_origin(base, ref)
        if kind == "obj":
            return self._object(ref, data, place, False, careful, routes)
        function = StudentFunction(self, ref, "" if trusted else place, trusted, (routes,), careful, about)
        if trusted or (kind == "call" and self.may_call(function)):
            return function
        return Unexpected(self, "a function" if kind == "call" else "a class", place, function)

    def _object(
        self, ref: int, data: dict[str, Any], path: str, trusted: bool, careful: bool, routes: tuple[str, ...]
    ) -> StudentObject:
        """One stand-in for one object, so that ``is`` works; another one where it is not trusted."""
        proxy = self._objects.get((ref, path))
        if proxy is None:
            proxy = self._objects[ref, path] = self._class_of_object(data, trusted)(self, ref, path, trusted)
        elif self._ignored:
            return proxy
        self._route(proxy, routes, careful)
        object.__setattr__(proxy, "_pg_hash", data.get("h"))
        return proxy

    def _class_of_object(self, data: dict[str, Any], trusted: bool) -> type[StudentObject]:
        key = data["c"], tuple(data["s"]), data["p"], tuple(data.get("l", ())), data.get("a"), trusted
        cls = self._object_classes.get(key)
        if cls is None:
            library = None
            if trusted and "l" in data:
                module, name = map(str, data["l"])
                library = module, name
            cls = self._object_classes[key] = object_class(
                _safe_name(data["c"], "StudentObject"),
                tuple(data["s"]),
                wire.BUILTIN_CLASSES[data["p"]],
                library,
                float(data["a"]) if "a" in data else None,
                {name: data[name] for name in ("k", "c", "s", "p", "l", "a") if name in data},
            )
        return cls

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
        cls = getattr(sys.modules.get(module), name, None) if libraries.is_known(module) else None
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

    def own(self, owner: Any, name: str) -> Any:
        """``vars(owner)[name]`` as it stands there, also a ``staticmethod``; all the names for ""."""
        __tracebackhide__ = True
        start = owner.__name__ if isinstance(owner, StudentModule) else "" if owner._pg_trusted else owner._pg_path
        place = f"{start}.{name}"
        return self._request("own", place, owner=owner, step=f".{name}", attribute="any", id=owner._pg_id, n=name)

    def set(self, owner: Any, name: str, value: object) -> None:
        __tracebackhide__ = True
        kind, value = replaced.kind_in_class(value) if type(owner) is StudentClass else ("", value)
        self._request("set", "", value, owner=owner, step=f".{name}", id=owner._pg_id, n=name, k=kind)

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
        self._look_inside(owner, name, operands, 2)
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

    def tell(self, query: str, value: object, **header: Any) -> Any:
        """Repeat in the student process what a test did to ``random``, ``math`` or ``print`` here."""
        __tracebackhide__ = True
        return self._request(query, "", value, **header) if self.state == "ok" else None

    def serves(self, name: str) -> bool:
        if libraries.is_plotting(name):
            return True
        if self._record and name in self.modules:
            self.recorded["modules"][name] = self.modules[name]
        return name in self.modules

    def load(self, module: types.ModuleType) -> None:
        __tracebackhide__ = True
        name = module.__name__
        inside(module)["_pg_peer"] = self
        try:
            inside(module)["_pg_id"] = self._request("import", name, n=name)
            inside(module).pop("_pg_error", None)
        except StudentGoneError:
            raise
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - any error the student's module raised
            error = exc if isinstance(exc, Exception) else ImportError(f"{name} called sys.exit() on import")
            if not self.collecting:
                self.lacks(name, error)
                raise error from None
            # Keep collecting, so the report lists every test as failed instead of losing the file.
            inside(module)["_pg_error"] = error

    def run_script(self, name: str) -> None:
        __tracebackhide__ = True
        self._request("main", "", n=name, **({"f": 1} if self.job else {}))

    def module_attribute(self, module: StudentModule, name: str) -> Any:
        __tracebackhide__ = True
        if name == "__all__":
            return self._star_names(module)
        error = inside(module).get("_pg_error")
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
        return value

    def _star_names(self, module: StudentModule) -> list[str]:
        """``from solution import *`` takes the names the reference has: never a new ``abs``."""
        prefix = f"{module.__name__}.* "
        error = inside(module).get("_pg_error")
        names = [] if error is not None else self._request("names", prefix, id=module._pg_id)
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
        routes, careful, source = (place,), False, ""
        if owner is not None and not isinstance(owner, StudentModule):
            ways = chain.from_iterable(owner._pg_routes or (("error",),))
            routes = tuple(short_route(way + step) for way in ways)[-MAX_ROUTES:]
            careful = owner._pg_careful
            if not owner._pg_trusted and not isinstance(owner, StudentIterator):
                source = "object"
            elif self._record and _is_plot(owner):
                source = "plot"
        origin = place, routes, careful, attribute, ignored, source
        with self._lock:
            if self.is_busy():
                raise RuntimeError("the submission cannot be asked in the middle of a message")
            if self.state != "ok":
                raise StudentGoneError(self.detail)
            self.calls += 1
            limit = wire.getrecursionlimit()
            if limit != self._limit and not self._callbacks:
                self._limit = limit
                header["r"] = 0 if limit == self._usual_limit else limit
            gives = query in _GIVES and (query != "op" or len(value[0]) > 1)
            with wire.Room(wire.FRAMES + wire.FREE_FRAMES):
                shown = wire.REPLACED.show(False)
                try:
                    result, error = self._exchange(query, value, header, gives, *origin)
                finally:
                    wire.REPLACED.show(shown)
            broken, self._output_error = self._output_error, None
        if broken is not None:
            raise broken
        if error is not None:
            raise error
        if type(result) is ModuleName:
            replaced.watch(result := importlib.import_module(result))
        return result

    def _exchange(self, query: str, value: Any, header: dict[str, Any], gives: bool, *origin: Any) -> tuple[Any, Any]:
        __tracebackhide__ = True
        if query == "call":
            args, named = value
            value = tuple(map(self._lend, args)), tuple((name, self._lend(arg)) for name, arg in named)
            self._notice_all(*value[0], *(arg for _name, arg in value[1]))
        else:
            self._notice_all(value)
        cwd = _current_dir()
        if cwd not in (None, self._cwd):
            self._cwd = cwd
            header["w"] = self._lend(cwd)
        if sys.argv != self._argv:
            self._argv = list(sys.argv)
            self._notice_all(self._argv)
            header["a"] = [self._lend(str(arg)) for arg in sys.argv]
        if self._new_test:
            self._new_test, header["t"] = False, 1
        if self._enough_s is not None:
            header["s"] = max(0.0, self._left_s - self._enough_s) + 0.01
        if query != "base":
            self._copies.clear()
        asked: frozenset[str] = frozenset()
        if gives and self._answers is not None:
            letters = self._answers.letters([*value[0], *dict(value[1]).values()] if query == "call" else [value])
            if origin[-1] == "object":  # with the reference solution, which has plain data there, it was no question
                asked = letters
            else:
                self._answers.give(value, self._way_of, letters)
        parts, started = self.message(value, route=origin[1][-1], q=query, **header), wire.monotonic()
        try:
            reply = self._talk(parts)
            if self._enough_s is not None and wire.monotonic() - started > header["s"]:
                self._left_s = min(self._left_s, self._enough_s - 0.001)  # it is over, though short questions back do not count
            if self._answers is not None:
                self._answers.asked = asked
            return self._read(reply, *origin)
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
        self._unsent |= "unsent" in reply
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
            with wire.Room(-wire.FRAMES):
                wire.REPLACED.show(True)  # the code of the test runs
                try:
                    if query == "input":
                        result = replaced.BUILTINS.input(*args)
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
            self._notice_all(result)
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


def _texts(value: Any, depth: int = 6) -> Iterator[str | PosixPath]:
    """Every path and every line of text in plain data, as far as somebody would write it in a test."""
    if type(value) is PosixPath:
        yield value
    elif type(value) is str:
        yield from value.splitlines()[:100]  # what is typed in has several
    elif type(value) in (list, tuple, set, dict) and depth:
        for item in islice(value.values() if type(value) is dict else value, 100):
            yield from _texts(item, depth - 1)


def _state(file: Path | str) -> tuple[int, ...]:
    """Another one after a change."""
    about = os.stat(file)
    return about.st_ino, about.st_size, about.st_mtime_ns


def _is_text(value: object) -> bool:
    return isinstance(value, io.TextIOBase)


def _is_plot(owner: Any) -> bool:
    """A plot of matplotlib or a part of one: ``ax.lines``, ``ax.get_lines``. The trial run asks about the reference."""
    return libraries.is_plotting(owner._pg_data.get("l", ("",))[0])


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


def _steers_the_run(module: str, name: str) -> bool:
    """Exceptions that tell unittest or pytest to skip a test, or to end it as if all were well."""
    return name.startswith("_") or module.partition(".")[0] in ("unittest", "doctest", "bdb")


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
        early_config.pluginmanager.rewrite_hook.create_module = replaced.module_of_tests  # it loads the test files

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


def imported_names(tests_dir: Path) -> set[tuple[str, str]]:
    """Every ``from module import name`` in the test files, and ``(module, "")`` for ``import module``."""
    found: set[tuple[str, str]] = set()
    for node in replaced.syntax(tests_dir):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.update((node.module, alias.name) for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update((alias.name, "") for alias in node.names)
    return found


def _uses_hypothesis(tests_dir: Path) -> bool:
    """Whether the tests import it, also as ``pytest.importorskip("hypothesis")``."""
    names = {module for module, _name in imported_names(tests_dir)}
    names.update(str(node.value) for node in replaced.syntax(tests_dir) if isinstance(node, ast.Constant))
    return any(name.partition(".")[0] == "hypothesis" for name in names)


def _prepare_hypothesis(budget_s: float) -> None:
    """The same data for every submission, however fast it is, and one example for a failure.

    Looking for a simpler example runs the submission hundreds of times: its time is for all tests.
    """
    hypothesis: Any = importlib.import_module("hypothesis")
    phases = [hypothesis.Phase[name] for name in ("explicit", "generate", "target", "shrink")]
    hypothesis.settings.register_profile(
        "pygrader",
        derandomize=True,  # and no database of examples
        deadline=None,
        max_examples=100,
        phases=phases,
        report_multiple_bugs=False,
        suppress_health_check=[hypothesis.HealthCheck.too_slow],
    )
    hypothesis.settings.load_profile("pygrader")
    engine: Any = importlib.import_module("hypothesis.internal.conjecture.engine")
    engine.MAX_SHRINKING_SECONDS = min(1.0, budget_s / 10)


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

    # For a report about endless recursion it compares the locals of every two calls. With objects of a
    # submission among them that is half a million questions. When it cannot, it shows the ends.
    importlib.import_module("_pytest._code").Traceback.recursionindex = None

    names = config["libraries"]
    libraries.choose(names, config["hidden"], plots=False)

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
    if job := config.get("random"):
        PEER.job, PEER._answers = job, None  # nothing is left to the comparisons of numpy there
    if _uses_hypothesis(tests_dir):
        with contextlib.suppress(ModuleNotFoundError):  # an older image: the tests will say so
            _prepare_hypothesis(config["budget_s"])
    sys.meta_path.insert(-1, StudentFinder(PEER))  # before the one that refuses
    if libraries.is_library("matplotlib"):
        sys.meta_path.insert(0, PlotFinder(PEER))
    _check_opened_files(tests_dir, config["files"])
    replaced.watch_all(PEER, tests_dir)
    plugin = JudgePlugin(PEER, tests_dir, config["files"])
    exit_code = pytest.main(
        [
            str(tests_dir),
            "-q",
            "-p",
            "no:cacheprovider",
            "--continue-on-collection-errors",
            f"--rootdir={tests_dir}",
            f"--basetemp={config['files']}/{wire.TEMPORARY}",
        ],
        plugins=[plugin],
    )
    wire.REPLACED.show(False)
    finished = (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED, pytest.ExitCode.NO_TESTS_COLLECTED)
    if PEER.state == "ok" and exit_code not in finished:
        PEER.state, PEER.detail = "broken", "the test run was broken off before its end"
    _write_report(config["report"], plugin.report() | ({"random": PEER.results} if PEER.job else {}))


def _write_report(path: str, report: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(report), encoding="ascii")


if __name__ == "__main__":
    main()
