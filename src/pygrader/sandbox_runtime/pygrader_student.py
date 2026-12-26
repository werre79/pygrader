"""Runs the submission in its own container and answers the judge's calls over a socket.

Everything in this process belongs to the student: the submission can read and rewrite this
module. So nothing here is trusted; the judge checks every byte that leaves this container.
"""

from __future__ import annotations

import builtins
import collections.abc
import contextlib
import copy
import functools
import importlib
import io
import operator
import os
import random
import runpy
import socket
import sys
import threading
import time
import traceback
import types
from typing import Any

import pygrader_wire as wire

MAX_OUTPUT_BYTES = 1024 * 1024
CONNECT_TIMEOUT_S = 30.0
SUBMISSION_DIR = ""  # set by main()

OPS: dict[str, Any] = {
    "len": len, "bool": bool, "str": str, "repr": repr, "format": format, "hash": hash,
    "int": int, "float": float, "complex": complex, "index": operator.index, "round": round,
    "abs": abs, "neg": operator.neg, "pos": operator.pos, "invert": operator.invert,
    "iter": iter, "next": next, "reversed": reversed, "contains": operator.contains,
    "getitem": operator.getitem, "setitem": operator.setitem, "delitem": operator.delitem,
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le,
    "gt": operator.gt, "ge": operator.ge, "isinstance": isinstance, "issubclass": issubclass,
    "copy": copy.copy, "deepcopy": copy.deepcopy, "base": lambda cls: wire.nearest_builtin(cls).__name__,
    "enter": lambda obj: type(obj).__enter__(obj),
    "exit": lambda obj, cls, exc: type(obj).__exit__(obj, cls, exc, None),
    "divmod": divmod,
}  # fmt: skip
for _name in wire.BINARY[:-1]:
    OPS[_name] = getattr(operator, f"__{_name}__")
    OPS["i" + _name] = getattr(operator, f"__i{_name}__")


class _Sink(io.RawIOBase):
    """Collects printed bytes up to a limit; the rest is dropped."""

    def __init__(self) -> None:
        self.data = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, chunk: Any) -> int:
        room = MAX_OUTPUT_BYTES - len(self.data)
        if room > 0:
            self.data += bytes(chunk[:room])
        return len(chunk)

    def take(self) -> str:
        text = self.data.decode("utf-8", "replace")
        self.data.clear()
        return text


class JudgeFunction:
    """A function defined in the tests and passed as an argument, e.g. ``bisect(f, a, b)``."""

    def __init__(self, side: StudentSide, ref: int, name: str, doc: str | None) -> None:
        self._side = side
        self._ref = ref
        self.__name__ = self.__qualname__ = name  # for ``functools.wraps``
        self.__doc__ = doc

    def __call__(self, *args: object, **kwargs: object) -> Any:
        return self._side.ask("cb", self._ref, args, kwargs)

    def __get__(self, instance: object, owner: type | None = None) -> Any:
        return self if instance is None else functools.partial(self, instance)


class JudgeIterator:
    """An iterator or generator created by the tests."""

    def __init__(self, side: StudentSide, ref: int) -> None:
        self._side = side
        self._ref = ref

    def __iter__(self) -> JudgeIterator:
        return self

    def __next__(self) -> Any:
        return self._side.ask("next", self._ref)


class JudgeStream(io.TextIOBase):
    """A text stream of the tests: ``sys.stdin`` or a ``StringIO`` argument."""

    def __init__(self, side: StudentSide, ref: int) -> None:
        self._side = side
        self._ref = ref

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> str:  # type: ignore[override]
        return self._side.ask("stream", self._ref, ("read", -1 if size is None else size))

    def readline(self, size: int = -1) -> str:  # type: ignore[override]
        return self._side.ask("stream", self._ref, ("readline", size))

    def write(self, text: str) -> int:
        return self._side.ask("stream", self._ref, ("write", text))


class StudentSide(wire.Codec):
    def __init__(self, sock: socket.socket) -> None:
        super().__init__()
        self._sock = sock
        self._lock = threading.RLock()  # the submission may start threads that call back
        self._objects: list[object] = []
        self._ids: dict[int, int] = {}
        # What the tests have lent, by its number there, and the number of each by its id() here.
        self._from_judge: dict[int, object] = {}
        self._lent: dict[int, int] = {}
        self._operators: dict[type, list[str]] = {}
        self._imported: set[str] = set()
        self._patched: dict[tuple[str, str], object] = {}
        self._out, self._err = _Sink(), _Sink()
        sys.stdout = io.TextIOWrapper(io.BufferedWriter(self._out), "utf-8", "backslashreplace", write_through=True)
        sys.stderr = io.TextIOWrapper(io.BufferedWriter(self._err), "utf-8", "backslashreplace", write_through=True)
        sys.stdin = JudgeStream(self, 0)  # type: ignore[assignment]
        builtins.input = lambda prompt="": self.ask("input", 0, (str(prompt),))

    # ---- values -----------------------------------------------------------------------------

    def _ref(self, value: object, kind: str, **extra: Any) -> dict[str, Any]:
        index = self._ids.get(id(value))
        if index is None:
            index = self._ids[id(value)] = len(self._objects)
            self._objects.append(value)  # keeps the object alive, so its id() stays unique
        return {"t": "ref", "id": index, "k": kind, "c": type(value).__name__, **extra}

    def _object(self, value: object, **extra: Any) -> dict[str, Any]:
        cls = type(value)
        operators = self._operators.get(cls)
        if operators is None:
            members: dict[str, Any] = {}
            for base in reversed(cls.__mro__):  # getattr() would also find methods of ``type``
                members.update(vars(base))
            operators = [n for n in wire.OPERATORS if members.get(f"__{n}__") is not None]
            self._operators[cls] = operators
        with contextlib.suppress(Exception):  # it has none, or the student's ``__hash__`` fails
            extra["h"] = hash(value)
        return self._ref(value, "obj", s=operators, p=wire.nearest_builtin(cls).__name__, **extra)

    def encode_other(self, value: Any, depth: int) -> Any:
        cls = type(value)
        if id(value) in self._lent:
            return {"t": "own", "id": self._lent[id(value)]}
        if isinstance(value, types.ModuleType):
            return {"t": "mod", "n": value.__name__}
        if isinstance(value, type):
            return self._encode_class(value, depth)
        if isinstance(value, BaseException):
            return {"t": "err", "x": self.describe_exception(value)}
        if _is_plain_namedtuple(cls):
            return wire.encode_namedtuple(self, value, depth)
        if _is_student_class(cls):
            # A class built on list, int, ... may be the point of the task or a detail of the
            # solution, so both forms are sent and the judge picks the one the reference has.
            return self._object(value, **self._base_form(value, depth))
        try:
            return self.enc_base(value, depth)
        except wire.NotPlainError:
            pass
        # An open file is an iterator, and the result of a ``@contextmanager`` function can be
        # called, but both are there to be used in ``with``.
        if hasattr(cls, "__enter__") or not (hasattr(cls, "__next__") or callable(value)):
            return self._object(value)
        return self._ref(value, "iter" if hasattr(cls, "__next__") else "call")

    def _base_form(self, value: object, depth: int) -> dict[str, Any]:
        """The plain data that an object is built on; nothing for an object that has none."""
        first = self._next
        encode = wire.encode_namedtuple if hasattr(type(value), "_fields") else wire.Codec.enc_base
        try:
            return {"b": encode(self, value, depth)}
        except wire.NotPlainError:
            self.release(range(first, self._next))
            self._next = first
            return {}

    def _encode_class(self, cls: type, depth: int) -> dict[str, Any]:
        if issubclass(cls, BaseException):
            return self.describe_class(cls)
        if cls in wire.BUILTIN_CLASS_NAMES:
            return {"t": "type", "v": wire.BUILTIN_CLASS_NAMES[cls]}
        if _is_plain_namedtuple(cls):
            wire.remember_namedtuple(cls)
            defaults = [self._enc(v, depth) for v in cls._field_defaults.values()]
            return {"t": "ntclass", "n": cls.__name__, "f": list(cls._fields), "v": defaults}
        return self._ref(cls, "class")

    def decode_other(self, tag: str, data: dict[str, Any]) -> Any:
        if tag == "own":
            return self._objects[data["id"]]
        if tag == "type":
            return wire.BUILTIN_CLASSES[data["v"]]
        if tag == "std":
            return getattr(importlib.import_module(data["m"]), data["n"])
        if tag == "err":
            args = wire.Codec().unpack(data)
            try:
                return self._dec(data["c"], 0)(*args)
            except Exception:  # noqa: BLE001 - any constructor may refuse; keep the message
                return RuntimeError(*args)
        if tag not in ("cb", "gen", "stream", "object"):
            return super().decode_other(tag, data)
        ref = data["id"]
        if ref not in self._from_judge:  # the same function twice must stay one function here
            value = (
                JudgeFunction(self, ref, data["n"], data["d"]) if tag == "cb"
                else JudgeIterator(self, ref) if tag == "gen"
                else JudgeStream(self, ref) if tag == "stream" else object()
            )  # fmt: skip
            self._from_judge[ref] = value
            self._lent[id(value)] = ref
        return self._from_judge[ref]

    # ---- exceptions -------------------------------------------------------------------------

    def describe_class(self, cls: type) -> dict[str, Any]:
        if wire.BUILTIN_CLASSES.get(cls.__name__) is cls:
            return {"t": "type", "v": cls.__name__}
        bases = [self.describe_class(b) for b in cls.__bases__ if issubclass(b, BaseException)]
        return {**self._ref(cls, "exc"), "t": "exc", "m": cls.__module__, "n": cls.__name__, "b": bases}

    def describe_exception(self, exc: BaseException, depth: int = 0) -> dict[str, Any]:
        info: dict[str, Any] = {"c": self.describe_class(type(exc)), "s": _safe_str(exc), "d": {}}
        if hasattr(exc, "_pygrader_own"):
            info["own"] = exc._pygrader_own
        if _is_student_class(type(exc)):
            info["i"] = self._ref(exc, "err")["id"]  # its methods and properties stay here
        for name, value in {"": wire.error_args(exc), **vars(exc)}.items():
            if name.startswith("_"):
                continue
            try:
                info["d"][name] = wire.Codec()._enc(value, 0)
            except wire.NotPlainError:
                continue
        if exc.__cause__ is not None and depth < 8:
            info["f"] = self.describe_exception(exc.__cause__, depth + 1)
        for frame in reversed(traceback.extract_tb(exc.__traceback__)):
            if frame.filename.startswith(SUBMISSION_DIR + "/"):
                info["w"] = [frame.filename.removeprefix(SUBMISSION_DIR + "/"), frame.lineno, frame.name]
                break
        exc.__traceback__ = exc.__context__ = None  # they would keep every frame of the call alive
        return info

    # ---- talking to the judge ---------------------------------------------------------------

    def _output(self) -> dict[str, str]:
        sys.stdout.flush()
        sys.stderr.flush()
        out, err = self._out.take(), self._err.take()
        return ({"o": out} if out else {}) | ({"e": err} if err else {})

    def ask(self, query: str, ref: int, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        """Ask the judge something in the middle of its call: a callback, ``input()``, ..."""
        with self._lock:
            question = self.message((args, tuple((kwargs or {}).items())), q=query, id=ref, **self._output())
            wire.send_frame(self._sock, question)
            while "q" in (message := wire.recv_frame(self._sock)):
                self._answer(message)
            self.release(message.get("d", ()))
            value = self.unpack(message)
        if "stop" in message:
            raise StopIteration
        if "x" in message:
            exc = self._dec(message["x"]["e"], 0)
            exc._pygrader_own = message["x"]["own"]
            raise exc
        return value

    def _answer(self, message: dict[str, Any]) -> None:
        value: Any = None
        header: dict[str, Any] = {}
        try:
            value = self._dispatch(message)
        except StopIteration:
            header["stop"] = 1
        except BaseException as exc:  # noqa: BLE001 - every student error is reported to the judge
            header["x"] = self.describe_exception(exc)
        header |= self._output()
        try:
            raw = self.message(value, **header)
        except Exception as exc:  # noqa: BLE001 - the result cannot be sent as data
            raw = wire.dump({**header, "v": None, "x": self.describe_exception(exc)})
        wire.send_frame(self._sock, raw)

    def _dispatch(self, message: dict[str, Any]) -> Any:
        self.release(message.get("d", ()))
        value = self.unpack(message)
        if "w" in message:
            os.chdir(message["w"])
        if "a" in message:
            sys.argv[:] = message["a"]
        query, name = message["q"], message.get("n", "")
        target: Any = self._objects[message["id"]] if "id" in message else None
        if query == "call":
            args, kwargs = value
            return target(*args, **dict(kwargs))
        if query == "op":
            return OPS[name](*value[0])
        if query == "get":
            return getattr(target, name)
        if query == "set":
            return setattr(target, name, value)
        if query == "del":
            return delattr(target, name)
        if query == "base":
            try:
                return (wire.base_value(target),)
            except wire.NotPlainError:
                kinds = ((collections.abc.Mapping, dict), (collections.abc.Set, set))
                return next(((convert(target),) for kind, convert in kinds if isinstance(target, kind)), None)
        if query == "import":
            if name in self._imported:
                sys.modules.pop(name, None)  # the test asked again, so it wants a fresh run
            self._imported.add(name)
            return self._ref(importlib.import_module(name), "module")["id"]
        if query == "main":
            runpy.run_module(name, run_name="__main__")
            return None
        if query == "names":
            return _public_names(target)
        if query == "patch":
            module, _, attribute = name.partition(".")
            owner = importlib.import_module(module)
            original = self._patched.setdefault((module, attribute), getattr(owner, attribute, None))
            return setattr(owner, attribute, original if value is None else value[0])
        if query == "seed":
            return random.seed(value)
        raise wire.ProtocolError(f"unknown request {query!r}")

    def serve(self) -> None:
        while True:
            self._answer(wire.recv_frame(self._sock))


def _public_names(module: types.ModuleType) -> list[str]:
    """What ``from solution import *`` takes, without functions the solution itself imported."""
    names = getattr(module, "__all__", None)
    if names is not None:
        return list(names)
    return [
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and not isinstance(value, types.ModuleType)
        and (not callable(value) or _is_student_module(getattr(value, "__module__", None)))
    ]


def _is_student_module(name: object) -> bool:
    return str(getattr(sys.modules.get(str(name)), "__file__", "")).startswith(SUBMISSION_DIR + "/")


def _is_student_class(cls: type) -> bool:
    return _is_student_module(cls.__module__)


@functools.cache
def _is_plain_namedtuple(cls: type) -> bool:
    """A namedtuple is data, unless the submission gave it methods or constants of its own."""
    if not (issubclass(cls, tuple) and hasattr(cls, "_fields")):
        return False
    bare = dir(collections.namedtuple("bare", cls._fields))
    for name in dir(cls):
        if name not in bare and name[:2] != "__":
            return False
        if _is_student_module(getattr(getattr(cls, name, None), "__module__", None)):
            return False  # ``__str__``, ``__add__``, ``__new__``, ...
    return True


def _safe_str(exc: BaseException) -> str:
    try:
        return str(exc)[:4000]
    except Exception:  # noqa: BLE001 - __str__ may be the student's own code
        return ""


def _connect(path: str) -> socket.socket:
    deadline = time.monotonic() + CONNECT_TIMEOUT_S
    while True:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(path)
            return sock
        except OSError:
            sock.close()
            if time.monotonic() > deadline:
                raise
            time.sleep(0.005)


def main() -> None:
    global SUBMISSION_DIR
    socket_path, SUBMISSION_DIR = sys.argv[1:3]
    del sys.argv[1:]  # they are not arguments for the submission
    side = StudentSide(_connect(socket_path))
    sys.path.insert(0, SUBMISSION_DIR)
    try:
        side.serve()
    except wire.PeerClosedError:
        os._exit(0)


if __name__ == "__main__":
    main()
