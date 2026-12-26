"""Runs the task's tests in a container that the submission never enters.

Tests import the submission as usual (``from solution import f``) but get a proxy: each call goes
over a socket to the student's container and only data comes back. Expected values, test files and
the report never share a process, or even a container, with student code.
"""

from __future__ import annotations

import ast
import base64
import builtins
import collections
import contextlib
import errno
import functools
import importlib
import io
import json
import os
import random
import shutil
import socket
import sys
import tempfile
import threading
import time
import types
import weakref
from collections.abc import Iterable
from pathlib import Path, PosixPath
from typing import Any, NoReturn

import pygrader_wire as wire
from pygrader_proxies import (
    Kept,
    Missing,
    ModuleName,
    Remote,
    StudentClass,
    StudentFinder,
    StudentFunction,
    StudentGoneError,
    StudentIterator,
    StudentModule,
    StudentObject,
    Unexpected,
    describe,
    error_class,
    items_of,
    keep_origin,
    object_class,
)

CONNECT_TIMEOUT_S = 30.0
MAX_MESSAGE_CHARS = 2000
TRANSPORT_S = 0.0002  # one question and its answer, when the submission has nothing to compute

_watched_originals: dict[tuple[str, str], object] = {}


class _WatchedModule(types.ModuleType):
    """``random``, ``time`` or ``print``: what a test replaces here is replaced for the submission too."""

    def __setattr__(self, name: str, value: object) -> None:
        __tracebackhide__ = True
        if self is builtins and name != "print":
            super().__setattr__(name, value)
            return
        original = _watched_originals.setdefault((self.__name__, name), getattr(self, name, None))
        super().__setattr__(name, value)
        PEER.tell("patch", None if value is original else (value,), n=f"{self.__name__}.{name}")


def _watch_modules() -> None:
    seed = random.seed

    def forwarding_seed(a: Any = None, version: int = 2) -> None:
        seed(a, version)
        PEER.tell("seed", a)

    random.seed = forwarding_seed
    random.__class__ = time.__class__ = builtins.__class__ = _WatchedModule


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

    ``contract`` is what the trial run of the reference recorded: the modules the tests import and
    every place where it hands over a function, class or object. Without it the run is a trial.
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
        self._contract = frozenset() if contract is None else frozenset(contract["places"])
        self.modules = modules if contract is None else contract["modules"]
        self.imported = imported_names(tests_dir)
        self.recorded: dict[str, Any] = {"modules": {}, "places": set()}
        # ``reason`` is for whoever repairs the judge: never shown, it may quote a hidden test.
        self.state, self.detail, self.reason = "ok", "", ""
        self.collecting = True
        self.calls = 0
        self._dropped: list[int] = []
        self._exports: list[Any] = [None]  # number 0 is sys.stdin
        self._export_numbers: dict[Any, int] = {}
        self._errors: list[BaseException] = []
        self._exception_classes: dict[int, type[BaseException]] = {}
        self._object_classes: dict[tuple[Any, ...], type[StudentObject]] = {}
        self._objects: weakref.WeakValueDictionary[tuple[int, str], StudentObject] = weakref.WeakValueDictionary()
        # Where the value being read comes from, see ``_read_value``. A list that is shared keeps
        # its place: an object that the submission adds to it later is an item of the same list.
        self._places: tuple[str, ...] = ()
        self._top, self._attribute = None, ""
        self._origins: dict[int, tuple[str, ...]] = {}
        self.decoding = False
        # Why the running test cannot pass, even if it catches every exception: see JudgePlugin.
        self.foul: str | None = None
        # The submission's process gets the same folder and arguments when a test changes them.
        self._cwd, self._argv = os.getcwd(), list(sys.argv)

    @property
    def student_ms(self) -> int:
        return round((self._budget_s - self._left_s) * 1000)

    # -- values --

    def message(self, value: object = None, **header: Any) -> bytes:
        self._dropped += self.collect()
        if self._dropped:
            header["d"] = self._dropped
        self._places = ("argument",)
        try:
            raw = super().message(value, **header)
        except wire.NotPlainError as exc:
            self.foul = str(exc)  # ``pytest.raises(Exception)`` must not take it for a refusal
            raise
        self._dropped = []
        return raw

    def release(self, numbers: Iterable[int]) -> None:
        for number in (numbers := list(numbers)):
            del self._origins[number]
        super().release(numbers)

    def _share(self, part: Any) -> None:
        self._origins[self._next] = self._places
        super()._share(part)

    def _refill(self, number: int, part: Any, data: Any) -> None:
        places, self._places = self._places, self._origins[number]
        super()._refill(number, part, data)
        self._places = places

    def _where(self, data: Any) -> tuple[str, ...]:
        """The places of a value: the first is its own, by the others other programs have it too."""
        if data is self._top:
            return self._places
        items = tuple(map(items_of, self._places))
        # A list or dict where the reference has an object: its items are the items of that object.
        return items if self._record or self._contract.isdisjoint(self._places) else (*items, "[]")

    def dec_fields(self, data: dict[str, Any], depth: int) -> list[Any]:
        """A test reaches a field by its position or by its name, as it does an object's attribute."""
        places, top = self._places, self._top
        own, *others = self._where(data)
        items = (items_of(own), *map(items_of, others[:1]))
        self._attribute, values = "", []
        for name, item in zip(data["f"], data["v"], strict=True):
            self._places, self._top = (f"{own}.{name}", f".{name}", *items), item
            values.append(self._dec(item, depth))
        self._places, self._top = places, top
        return values

    def _read_value(self, message: dict[str, Any], place: str, attribute: str = "") -> Any:
        """The value of a message and, before it, the changes in what was shared earlier.

        ``attribute`` tells about a value that a test asked for by name: "any" when it may be a
        function in any case, "data" when that depends on the reference.
        """
        self._places, self._top, self._attribute = (place,), message.get("v"), attribute
        self.decoding = True
        try:
            return self.unpack(message)
        finally:
            self.decoding = False

    def encode_other(self, value: Any, depth: int) -> Any:
        if isinstance(value, Remote | Kept):
            return {"t": "own", "id": value._pg_id}
        if isinstance(value, Unexpected):
            return self._enc(value._pg_value, depth)
        if isinstance(value, Missing):
            value._pg_fail()
        if isinstance(value, type):
            if value in wire.BUILTIN_CLASS_NAMES:
                return {"t": "type", "v": wire.BUILTIN_CLASS_NAMES[value]}
            if "_pg_id" in vars(value):
                return {"t": "own", "id": vars(value)["_pg_id"]}
            if issubclass(value, BaseException):  # a class of the tests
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
        if _is_stdlib(module) and isinstance(name, str) and getattr(sys.modules.get(module), name, None) is value:
            return {"t": "std", "m": module, "n": name}  # math.sin runs locally on the other side
        if isinstance(value, io.TextIOBase):
            return self._export("stream", value)
        if callable(value):
            doc = value.__doc__ if isinstance(value, types.FunctionType) else None
            return {**self._export("cb", value), "n": name if isinstance(name, str) else "function", "d": doc}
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

    def _reference_has(self, *places: str) -> bool:
        if self._record:
            self.recorded["places"].update(places)
        return self._record or not self._contract.isdisjoint(places)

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
        places = self._where(data)
        attribute = self._attribute if data is self._top else ""  # it is not for what is inside a list
        if tag == "ref":
            return self._stand_in(data, places, attribute)
        known = attribute == "any"
        if tag == "mod":
            value, what = ModuleName(data["n"]), "a module"
            known = self._reference_has(f"{places[0]} is module {data['n']}")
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
        else:
            return super().decode_other(tag, data)
        return value if self._reference_has(*places) or known else Unexpected(self, what, places[0], value)

    def _stand_in(self, data: dict[str, Any], places: tuple[str, ...], attribute: str) -> Any:
        ref, kind, place = data["id"], data["k"], places[0]
        if type(ref) is not int or kind not in ("call", "class", "obj", "iter"):
            raise wire.ProtocolError("malformed object")
        if kind == "iter":
            return StudentIterator(self, ref, place, False)
        base = self._dec(data["b"], 0) if "b" in data else None  # always: its lists and dicts have numbers
        trusted = self._reference_has(*places)
        # A decorator may give a function or an object that can be called: the test sees no difference.
        name = place if attribute and "call" in data.get("s", ("call",)) else ""
        if kind == "obj" and trusted:
            return self._object(ref, data, name, True)
        if kind == "class" and trusted:
            self._reference_has(f"{name}()")  # an abstract class of the reference gives no objects
            return StudentClass(self, ref, name, True)
        if name and (trusted or attribute == "any"):
            return StudentFunction(self, ref, name, trusted)
        if kind == "obj":
            return keep_origin(base, ref) if "b" in data else self._object(ref, data, place, False)
        function = StudentFunction(self, ref, "", trusted)
        what = "a function" if kind == "call" else "a class"
        return function if trusted else Unexpected(self, what, place, function)

    def _object(self, ref: int, data: dict[str, Any], path: str, trusted: bool) -> StudentObject:
        """One stand-in for one object, so that ``is`` works; another one where it is not trusted."""
        proxy = self._objects.get((ref, path))
        if proxy is None:
            plain = wire.BUILTIN_CLASSES[data["p"]]
            key = (_safe_name(data["c"], "StudentObject"), tuple(data["s"]), plain, trusted)
            cls = self._object_classes.get(key)
            if cls is None:
                cls = self._object_classes[key] = object_class(*key)
            proxy = self._objects[ref, path] = cls(self, ref, path, trusted)
        object.__setattr__(proxy, "_pg_hash", data.get("h"))
        return proxy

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
        cls = getattr(sys.modules.get(module), name, None) if _is_stdlib(module) else None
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
        # Not ``cls(...)``: the constructor of the submission's class has already run over there.
        base, args = wire.nearest_builtin(cls), plain.pop("", (text,))
        try:
            exc = base.__new__(cls, *args)
            base.__init__(exc, *args)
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
        trusted = module or owner._pg_trusted
        start = owner.__name__ if module else "" if trusted else owner._pg_path
        kind = "any"
        if not trusted and name in wire.PLAIN_NAMES:
            kind = "data"  # but a test that asks for ``x.speak()`` expects an object
            copy = self.base(owner) if isinstance(owner, StudentObject) else None
            if copy is not None and hasattr(copy[0], name):
                return getattr(copy[0], name)
        return self._request("get", f"{start}.{name}", attribute=kind, id=owner._pg_id, n=name)

    def set(self, owner: Any, name: str, value: object) -> None:
        __tracebackhide__ = True
        self._request("set", "", value, id=owner._pg_id, n=name)

    def delete(self, owner: Any, name: str) -> None:
        __tracebackhide__ = True
        self._request("del", "", id=owner._pg_id, n=name)

    def call(self, target: Remote, args: tuple[Any, ...], kwargs: dict[str, Any], path: str) -> Any:
        __tracebackhide__ = True
        args = tuple(self._lend(arg) for arg in args)
        named = tuple((name, self._lend(arg)) for name, arg in kwargs.items())
        return self._request("call", path, (args, named), id=target._pg_id)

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

    def op(self, name: str, operands: tuple[Any, ...], path: str) -> Any:
        __tracebackhide__ = True
        return self._request("op", path, (operands,), n=name)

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
        """A plain copy of an object whose class extends int, str, list, ... (else None)."""
        __tracebackhide__ = True
        return self._request("base", "" if target._pg_trusted else target._pg_path, id=target._pg_id)

    def tell(self, query: str, value: object, **header: Any) -> None:
        """Repeat in the student process what a test did to ``random``, ``time`` or ``print`` here."""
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
        return importlib.import_module(value) if type(value) is ModuleName else value

    def _star_names(self, module: StudentModule) -> list[str]:
        """``from solution import *`` takes the names the reference has: never a new ``abs``."""
        prefix = f"{module.__name__}.* "
        error = module.__dict__.get("_pg_error")
        names = [] if error is not None else self._request("names", "", id=module.__dict__["_pg_id"])
        if self._record:
            self.recorded["places"].update(prefix + name for name in names)
        else:
            expected = [place.removeprefix(prefix) for place in self._contract if place.startswith(prefix)]
            names = [name for name in expected if error is not None or name in names]
        self.imported.update((module.__name__, name) for name in names)
        return names

    # -- the conversation --

    def _request(
        self, query: str, place: str, value: object = None, *, attribute: str = "", **header: Any
    ) -> Any:
        __tracebackhide__ = True
        with self._lock:
            if self.state != "ok":
                raise StudentGoneError(self.detail)
            self.calls += 1
            cwd = _current_dir()
            if cwd not in (None, self._cwd):
                self._cwd = cwd
                header["w"] = self._lend(cwd)
            if sys.argv != self._argv:
                self._argv = list(sys.argv)
                header["a"] = [self._lend(str(arg)) for arg in sys.argv]
            raw = self.message(value, q=query, **header)
            try:
                reply = self._talk(raw)
                result, error = self._read(reply, place, attribute)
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
        if error is not None:
            raise error
        return result

    def _read(self, reply: dict[str, Any], place: str, attribute: str) -> tuple[Any, BaseException | None]:
        value = self._read_value(reply, place, attribute)
        if "stop" in reply:
            return None, StopIteration()
        if "x" not in reply:
            return value, None
        try:
            return None, self._exception(reply["x"])
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise wire.ProtocolError(f"malformed exception: {type(exc).__name__}") from None

    def _lose(self, state: str, detail: str) -> None:
        __tracebackhide__ = True
        self.state, self.detail = state, detail
        raise StudentGoneError(detail) from None

    def _talk(self, raw: bytes) -> dict[str, Any]:
        __tracebackhide__ = True
        while True:
            started = wire.monotonic()
            try:
                wire.send_frame(self._sock, raw, started + self._left_s)
                reply = wire.recv_frame(self._sock, started + self._left_s)
            finally:
                # Only waiting for the student counts, and not the way there and back.
                self._left_s -= max(0.0, wire.monotonic() - started - TRANSPORT_S)
            for key, stream in (("o", sys.stdout), ("e", sys.stderr)):
                if type(reply.get(key)) is str:
                    stream.write(reply[key])
            if "q" not in reply:
                return reply
            raw = self._serve(reply)

    def _serve(self, message: dict[str, Any]) -> bytes:
        """Answer a question the submission asks while it runs: a callback or ``input()``."""
        try:
            args, kwargs = self._read_value(message, "callback argument")
            query, ref = message["q"], message["id"]
            if query == "input":
                result = builtins.input(*args)
            elif query == "stream" and args[0] in ("read", "readline", "write"):
                result = getattr(sys.stdin if ref == 0 else self._exports[ref], args[0])(args[1])
            elif query == "next":
                result = next(self._exports[ref])
            elif query == "cb":
                result = self._exports[ref](*args, **dict(kwargs))
            else:
                raise wire.ProtocolError("unknown question")
            return self.message(result)
        except StopIteration:
            return self.message(stop=1)
        except (StudentGoneError, wire.ProtocolError, wire.PeerClosedError, wire.DeadlineError):
            raise
        except BaseException as exc:  # noqa: BLE001 - goes to the submission and may come back
            self._errors.append(exc)
            return self.message(x={"e": self.encode_other(exc, 0), "own": len(self._errors) - 1})


def _current_dir() -> str | None:
    try:
        return os.getcwd()
    except FileNotFoundError:
        return None  # the test has removed it


def _is_stdlib(module: object) -> bool:
    return isinstance(module, str) and module.partition(".")[0] in sys.stdlib_module_names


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

    def pytest_sessionstart(self, session: Any) -> None:
        self._session = session
        tempfile.tempdir = self._files  # ``tempfile`` in a test: a file the submission can open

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

    def pytest_runtest_logstart(self) -> None:
        self.peer.foul = None

    def pytest_runtest_makereport(self, call: Any) -> None:
        # Runs just before pytest writes the report. A test that reads the error must not see this.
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
            "contract": {**peer.recorded, "places": sorted(peer.recorded["places"])},
            "student_ms": peer.student_ms,
            "calls": peer.calls,
        }


def _test_name(case: str) -> str:
    """``test_a.py::test_b`` of ``test_a.py::test_b[1-2]``."""
    return case.partition("[")[0]


def imported_names(tests_dir: Path) -> set[tuple[str, str]]:
    """Every ``from module import name`` in the test files, and ``(module, "")`` for ``import module``."""
    found: set[tuple[str, str]] = set()
    for file in sorted(tests_dir.rglob("*.py")):
        try:
            tree = ast.parse(file.read_bytes())
        except SyntaxError:
            continue  # pytest reports it as a collection error
        for node in ast.walk(tree):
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
    sys.meta_path.append(StudentFinder(PEER))
    _watch_modules()
    _check_opened_files(tests_dir, config["files"])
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
    finished = (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED, pytest.ExitCode.NO_TESTS_COLLECTED)
    if PEER.state == "ok" and exit_code not in finished:
        PEER.state, PEER.detail = "broken", "the test run was broken off before its end"
    _write_report(config["report"], plugin.report())


def _write_report(path: str, report: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(report), encoding="ascii")


if __name__ == "__main__":
    main()
