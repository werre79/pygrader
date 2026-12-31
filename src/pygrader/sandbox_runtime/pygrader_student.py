"""Runs the submission in its own container and answers the judge's calls over a socket.

Everything in this process belongs to the student: the submission can read and rewrite this
module. So nothing here is trusted; the judge checks every byte that leaves this container.
"""

from __future__ import annotations

__builtins__ = dict(vars(__import__("builtins")))  # a test may forbid ``len`` to the submission, not to this file

import builtins
import collections.abc
import contextlib
import copy
import functools
import importlib
import importlib.machinery
import inspect
import io
import operator
import os
import runpy
import signal
import socket
import sys
import tempfile
import threading
import time
import traceback
import types
import typing
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Any

import pygrader_edges as edges
import pygrader_libraries as libraries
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

    def __init__(self, number: int) -> None:
        self.data = bytearray()
        self._number = number

    def writable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._number

    def write(self, chunk: Any) -> int:
        room = MAX_OUTPUT_BYTES - len(self.data)
        if room > 0:
            self.data += bytes(chunk[:room])
        return len(chunk)

    def take(self) -> str:
        text = self.data.decode("utf-8", "replace")
        self.data.clear()
        return text


class _Output(io.BufferedWriter):
    """``sys.stdout.buffer``. ``sys.stdout = TextIOWrapper(sys.stdout.buffer)`` closes it on the way."""

    def close(self) -> None:
        self.flush()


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
    """A text stream of the tests: a ``StringIO`` or an open file as an argument."""

    def __init__(self, side: StudentSide, ref: int) -> None:
        self._side = side
        self._ref = ref
        self._closed = False

    def _ask(self, method: str, *args: Any) -> Any:
        return self._side.ask("stream", self._ref, (method, *args))

    def __getattr__(self, name: str) -> Any:
        if name == "getvalue":
            self._ask(name)  # a file does not have it
            return functools.partial(self._ask, name)
        raise AttributeError(f"a text stream of a test has no {name!r} here")

    def readable(self) -> bool:
        return True

    writable = seekable = readable

    def read(self, size: int | None = -1) -> str:  # type: ignore[override]
        return self._ask("read", size)

    def readline(self, size: int = -1) -> str:  # type: ignore[override]
        return self._ask("readline", size)

    def write(self, text: str) -> int:
        return self._ask("write", text)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._ask("seek", offset, whence)

    def tell(self) -> int:
        return self._ask("tell")

    def truncate(self, size: int | None = None) -> int:
        return self._ask("truncate", size)

    def flush(self) -> None:
        self._ask("flush")

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if not self._closed:
            self._ask("close")
            self._closed = True

    def __del__(self) -> None:
        """It is the test that owns the stream."""


class JudgeInput(JudgeStream):
    """``sys.stdin``. A program may ask for its bytes or open it again to choose an encoding."""

    encoding = "utf-8"

    @functools.cached_property
    def buffer(self) -> io.BufferedReader:
        return io.BufferedReader(_Bytes(self))

    def detach(self) -> io.BufferedReader:  # type: ignore[override]
        return self.buffer

    def reconfigure(self, **_options: Any) -> None:
        """Nothing to do: the judge sends text."""


class _Bytes(io.RawIOBase):
    def __init__(self, text: JudgeInput) -> None:
        self._text, self._rest = text, b""

    def readable(self) -> bool:
        return True

    def readinto(self, chunk: Any) -> int:
        data = self._rest or self._text.read(len(chunk)).encode()
        size = min(len(chunk), len(data))
        chunk[:size], self._rest = data[:size], data[size:]
        return size


class _LateError(BaseException):
    """The judge waits no longer. The submission catches every ``Exception``, perhaps."""


class StudentSide(wire.Codec):
    def __init__(self, sock: socket.socket) -> None:
        super().__init__()
        self._sock = sock
        self._deadline = 0.0  # of the present question, if it has one
        self._lock = threading.RLock()  # the submission may start threads that call back
        self._objects: list[object] = []
        self._ids: dict[int, int] = {}
        # What the tests have lent, by its number there, and the number of each by its id() here.
        self._from_judge: dict[int, object] = {}
        self._lent: dict[int, int] = {}
        self._about: dict[type, dict[str, Any]] = {}  # what _object() tells about a class
        self._imported: set[str] = set()
        self._own_limit = 0  # for recursion, while one of a test is in its place
        self._sinks = {"stdout": _Sink(1), "stderr": _Sink(2)}
        self._outputs = {name: _Output(sink) for name, sink in self._sinks.items()}
        self._open_streams()
        builtins.input = lambda *prompt: self.ask("input", 0, tuple(map(str, prompt)))

    def _open_streams(self) -> None:
        """New ones for each test, as from pytest: a submission may have replaced or closed its own."""
        for name, output in self._outputs.items():
            stream = io.TextIOWrapper(output, "utf-8", "backslashreplace", write_through=True)
            setattr(sys, name, stream)
            setattr(sys, f"__{name}__", stream)
        sys.stdin = sys.__stdin__ = JudgeInput(self, 0)  # type: ignore[assignment, misc]

    # ---- values -----------------------------------------------------------------------------

    def _ref(self, value: object, kind: str, **extra: Any) -> dict[str, Any]:
        index = self._ids.get(id(value))
        if index is None:
            index = self._ids[id(value)] = len(self._objects)
            self._objects.append(value)  # keeps the object alive, so its id() stays unique
        return {"t": "ref", "id": index, "k": kind, "c": type(value).__name__, **extra}

    def _object(self, value: object, **extra: Any) -> dict[str, Any]:
        cls = type(value)
        about = self._about.get(cls)
        if about is None:
            members: dict[str, Any] = {}
            for base in reversed(cls.__mro__[:-1]):  # getattr() would also find methods of ``type``
                members.update(vars(base))
            names = (*wire.OPERATORS, *wire.FROM_OBJECT)
            about = self._about[cls] = {
                "s": [name for name in names if members.get(f"__{name}__") is not None],
                "p": wire.nearest_builtin(cls).__name__,
                **_for_libraries(cls),
            }
        with contextlib.suppress(Exception):  # it has none, or the student's ``__hash__`` fails
            extra["h"] = hash(value)
        return self._ref(value, "obj", **about, **extra)

    def encode_other(self, value: Any, depth: int) -> Any:
        cls = type(value)
        if id(value) in self._lent:
            return {"t": "own", "id": self._lent[id(value)]}
        if id(value) in wire.INHERITED_NAMES:
            return {"t": "inherited", "n": wire.INHERITED_NAMES[id(value)]}
        if id(value) in wire.NAMES:
            return {"t": "named", "v": wire.NAMES[id(value)]}
        if isinstance(value, types.ModuleType):
            return {"t": "mod", "n": value.__name__}
        if isinstance(value, type):
            return self._encode_class(value, depth)
        if isinstance(value, BaseException):
            return {"t": "err", "x": self.describe_exception(value)}
        if _is_plain_namedtuple(cls):
            return wire.encode_namedtuple(self, value, depth)
        of_library = libraries.is_library(cls.__module__)
        if _is_student_class(cls) or (of_library and issubclass(cls, dict | tuple)):
            # A class built on list, int, ... may be the point of the task or a detail of the
            # solution, so both forms are sent and the judge picks the one the reference has.
            # ``linregress()`` too gives a tuple with a class of its own.
            return self._object(value, **self._base_form(value, depth))
        try:
            return self.enc_base(value, depth)
        except wire.NotPlainError:
            pass
        # An open file is an iterator, and the result of a ``@contextmanager`` function can be
        # called, but both are there to be used in ``with``. A spline can be called as well, but it
        # has a class and parts, and no name as ``np.mean`` has.
        steps = hasattr(cls, "__next__")
        function = callable(value) and cls is not staticmethod and not (of_library and not hasattr(value, "__name__"))
        if hasattr(cls, "__enter__") or not (steps or function):
            return self._object(value)
        module = getattr(value, "__module__", None)
        about = {"l": [module, ""]} if libraries.is_plotting(module) else {}
        return self._ref(value, "iter" if steps else "call", **about)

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
            return functools.reduce(getattr, data["n"], importlib.import_module(data["m"]))
        if tag == "err":
            args, cls = wire.Codec().unpack(data), self._dec(data["c"], 0)
            for make in (cls, functools.partial(cls.__new__, cls)):  # any constructor may refuse
                with contextlib.suppress(Exception):
                    return make(*args)
            return RuntimeError(*args)
        if tag == "ntclass":
            return wire.namedtuple_class(data["n"], tuple(data["f"]), tuple(self.dec_all(data["v"], 0)))
        if tag not in ("cb", "gen", "stream", "object"):
            return super().decode_other(tag, data)
        ref = data["id"]
        if ref not in self._from_judge:  # the same function twice must stay one function here
            value = (
                self._function(ref, data) if tag == "cb" else JudgeIterator(self, ref) if tag == "gen"
                else JudgeStream(self, ref) if tag == "stream" else object()
            )  # fmt: skip
            self._from_judge[ref] = value
            self._lent[id(value)] = ref
        for name, box in data.get("a", ()):
            if box:
                setattr(self._from_judge[ref], name, wire.Codec()._dec(box[0], 0))
        return self._from_judge[ref]

    def _function(self, ref: int, data: dict[str, Any]) -> types.FunctionType:
        """A function of the tests: ``bisect(f, a, b)``, or one under a decorator of the submission.

        It has the same name and parameters, because decorators and programs like ``curry`` read them.
        """
        signature = self._signature(data["p"])
        parameters = tuple(signature.parameters.values())
        defaults = [p.default for p in parameters]
        header = str(signature.replace(
            parameters=[
                p.replace(annotation=p.empty, default=p.empty if p.default is p.empty else _Source(f"_defaults[{n}]"))
                for n, p in enumerate(parameters)
            ],
            return_annotation=signature.empty,
        ))  # fmt: skip
        values = "".join(f"{p.name}, " for p in parameters)
        code = _compiled(f"def function{header}: return _pygrader_call({values})")
        space = {"__name__": "tests", "_defaults": defaults, "_pygrader_call": self._caller(ref, parameters)}
        exec(code, space)  # noqa: S102 - its text comes from the judge
        function: Any = space["function"]
        function.__name__ = function.__qualname__ = data["n"]
        function.__code__ = function.__code__.replace(co_name=data["n"], co_qualname=data["n"])
        function.__doc__ = data["d"]
        annotations = {p.name: p.annotation for p in parameters if p.annotation is not p.empty}
        if signature.return_annotation is not signature.empty:
            annotations["return"] = signature.return_annotation
        function.__annotate__ = lambda _format: dict(annotations)  # ``functools.wraps`` copies this one
        if "w" in data:
            function.__signature__ = self._signature(data["w"])
        return function

    def _caller(self, ref: int, parameters: tuple[inspect.Parameter, ...]) -> Callable[..., Any]:
        """Passes on what the function was called with. Values left out are for the tests to fill in."""
        if all(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty for p in parameters):
            return lambda *values: self.ask("cb", ref, values)

        def call(*values: Any) -> Any:
            args: list[Any] = []
            named: dict[str, Any] = {}
            pairs = list(zip(parameters, values, strict=True))
            # ``f(1, 2, 3)`` with ``*rest`` gives all that stand before it, ``f(x=1)`` only some.
            by_position = max(
                (n for n, (p, value) in enumerate(pairs)
                 if p.kind is p.VAR_POSITIONAL and value or p.kind is p.POSITIONAL_ONLY and value is not p.default),
                default=-1,
            )  # fmt: skip
            for number, (p, value) in enumerate(pairs):
                if p.kind is p.VAR_POSITIONAL:
                    args += value
                elif p.kind is p.VAR_KEYWORD:
                    named |= value
                elif number <= by_position:
                    args.append(value)
                elif value is not p.default:
                    if p.kind is p.KEYWORD_ONLY or len(args) < number:
                        named[p.name] = value
                    else:
                        args.append(value)
            return self.ask("cb", ref, tuple(args), named)

        return call

    def _signature(self, data: Any) -> inspect.Signature:
        parameters, returned = data
        return inspect.Signature(
            [
                inspect.Parameter(
                    name,
                    kind,
                    default=_unboxed(default, lambda value: wire.Codec()._dec(value, 0), _Source("...")),
                    annotation=_unboxed(annotation, self._annotation, Any),
                )
                for name, kind, default, annotation in parameters
            ],
            return_annotation=_unboxed(returned, self._annotation, Any),
        )

    def _annotation(self, data: Any) -> Any:
        if type(data) is not dict:
            return data  # as text
        if data["t"] != "source":
            return self.decode_other(data["t"], data)
        try:
            return eval(data["v"], {}, _Imports())  # ``list[int]``, ``int | None``
        except Exception:  # noqa: BLE001 - a class that only the tests have
            return Any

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
        printed = {}
        for name, sink in self._sinks.items():
            with contextlib.suppress(Exception):  # the submission's own stream may have no ``flush()``
                getattr(sys, name).flush()
            self._outputs[name].flush()
            if sink.data:
                printed[name] = sink.take()
        return printed

    def ask(self, query: str, ref: int, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        """Ask the judge something in the middle of its call: a callback, ``input()``, ..."""
        with self._lock, wire.Room(wire.FRAMES + wire.FREE_FRAMES):
            shown = wire.REPLACED.show(False)
            try:
                question = self.message((args, tuple((kwargs or {}).items())), q=query, id=ref, **self._output())
                wire.send_frame(self._sock, question)
                while "q" in (message := wire.recv_frame(self._sock)):
                    self._answer(message)
                self.release(message.get("d", ()))
                value = self.unpack(message)
                error = self._dec(message["x"]["e"], 0) if "x" in message else None
            finally:
                wire.REPLACED.show(shown)
        if self._deadline and wire.monotonic() > self._deadline:
            raise _LateError
        if "stop" in message:
            raise StopIteration
        if error is not None:
            error._pygrader_own = message["x"]["own"]
            raise error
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
            parts = self.message(value, **header)
        except Exception as exc:  # noqa: BLE001 - the result cannot be sent as data
            parts = wire.dump({**header, "v": None, "x": self.describe_exception(exc), "unsent": 1})
        wire.send_frame(self._sock, parts)

    def _dispatch(self, message: dict[str, Any]) -> Any:
        self.release(message.get("d", ()))
        value = self.unpack(message)
        if "t" in message:
            self._open_streams()
        if "w" in message:
            os.chdir(message["w"])
        if "a" in message:
            sys.argv[:] = message["a"]
        query, name = message["q"], message.get("n", "")
        target: Any = self._objects[message["id"]] if "id" in message else None
        if query == "patch":
            *path, attribute = message["o"]
            owner = functools.reduce(getattr, path, importlib.import_module(name))
            new = wire.REPLACED.real(owner, attribute) if value is None else value[0] if value else wire.GONE
            return wire.REPLACED.put(owner, attribute, _in_class(message["k"], new))
        if query == "set":
            value = _in_class(message["k"], value)
        with wire.Room(-wire.FRAMES), _anew() if "f" in message else contextlib.nullcontext():
            shown = wire.REPLACED.show(True)  # from here on the code of the submission runs
            try:
                with self._hurry(message["s"]) if "s" in message else contextlib.nullcontext():
                    return self._perform(query, name, target, value)
            except _LateError:
                raise TimeoutError("there was no answer in time") from None
            finally:
                wire.REPLACED.show(shown)

    @contextlib.contextmanager
    def _hurry(self, seconds: float) -> Iterator[None]:
        """Break the code of the submission off after this time. Only a trial run asks for it, about the reference."""

        def ring(_number: int, frame: types.FrameType | None) -> None:
            while frame is not None and frame.f_code is not StudentSide.ask.__code__:  # never in the middle of a message
                if frame.f_code is StudentSide._perform.__code__:
                    raise _LateError
                frame = frame.f_back

        outer, self._deadline = self._deadline, wire.monotonic() + seconds  # a function of a test may ask in the middle
        before = signal.signal(signal.SIGALRM, ring)
        left = signal.setitimer(signal.ITIMER_REAL, seconds, 0.05)  # again and again: a bare ``except:`` catches this too
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, *left)
            signal.signal(signal.SIGALRM, before or signal.SIG_DFL)
            self._deadline = outer

    def _perform(self, query: str, name: str, target: Any, value: Any) -> Any:
        if query == "call":
            args, kwargs = value
            return target(*args, **dict(kwargs))
        if query == "op":
            return OPS[name](*value[0])
        if query == "get":
            return getattr(target, name)
        if query == "own":
            return vars(target)[name] if name else list(vars(target))
        if query == "set":
            return setattr(target, name, value)
        if query == "del":
            return delattr(target, name)
        if query == "base":
            try:
                return wire.base_value(target)
            except wire.NotPlainError:
                kinds = ((collections.abc.Mapping, dict), (collections.abc.Set, set))
                return next((convert(target) for kind, convert in kinds if isinstance(target, kind)), None)
        if query == "import":
            if name in self._imported and not libraries.is_library(name):
                sys.modules.pop(name, None)  # the test asked again, so it wants a fresh run
            self._imported.add(name)
            return self._ref(importlib.import_module(name), "module")["id"]
        if query == "main":
            runpy.run_module(name, run_name="__main__")
            return None
        if query == "names":
            return _public_names(target)
        if query == "dir":
            return dir(target)
        if query == "way":  # only in a trial run
            edges.watch(SUBMISSION_DIR)
            return edges.move(value)
        if query == "seed":
            return sys.modules[name].seed(value)  # ``random`` or ``numpy.random``
        raise wire.ProtocolError(f"unknown request {query!r}")

    def serve(self) -> None:
        wire.REPLACED.show(False)
        while True:
            message = wire.recv_frame(self._sock)
            if "r" in message:
                self._set_limit(message["r"])
            with wire.Room(wire.FRAMES):
                self._answer(message)

    def _set_limit(self, limit: int) -> None:
        """A test has called ``sys.setrecursionlimit()``; 0 when it has put back what it had found."""
        own = self._own_limit or wire.getrecursionlimit()
        wire.setrecursionlimit(limit or own)
        self._own_limit = own if limit else 0


class _Source:
    """Shown as this text: a piece of code, or a value that only the tests have."""

    def __init__(self, text: str) -> None:
        self._text = text

    def __repr__(self) -> str:
        return self._text


class _Imports(dict[str, Any]):
    """The names in an annotation such as ``collections.abc.Callable[[int], float]``."""

    def __missing__(self, name: str) -> Any:
        if hasattr(builtins, name):
            raise KeyError(name)
        return typing if name == "typing" else importlib.import_module(name)


@functools.cache
def _compiled(source: str) -> types.CodeType:
    return compile(source, "<tests>", "exec")


def _unboxed(box: Any, decode: Callable[[Any], Any], unknown: Any) -> Any:
    """See ``_boxed`` of the judge."""
    return inspect.Parameter.empty if box is None else decode(box[0]) if box else unknown


def _in_class(kind: str, value: Any) -> Any:
    """``staticmethod``: a ``Mock`` in a class gets no ``self``."""
    return getattr(builtins, kind)(value) if kind else value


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


def _forget_submission() -> None:
    """A program that is run again begins with the first line of each of its files, as in a new process."""
    for name, module in [*sys.modules.items()]:
        about = getattr(module, "__dict__", {})
        with contextlib.suppress(Exception):  # whatever the submission has put there
            if any(str(place).startswith(SUBMISSION_DIR + "/") for place in (about.get("__file__"), *about.get("__path__", ()))):
                del sys.modules[name]


@contextlib.contextmanager
def _anew() -> Iterator[None]:
    """A program that is run again begins as in a new process, in a folder with its files as they came.

    So it does not see what the run before has saved. Its functions, which the tests may have loaded before,
    stay in the folder where they are, with the files that they have opened there.
    """
    _forget_submission()
    before = os.open(".", os.O_RDONLY)  # and not its name: the submission may have removed it
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            _bring_files(folder)
            os.chdir(folder)
            try:
                yield
            finally:
                os.fchdir(before)
    finally:
        os.close(before)


def _is_student_class(cls: type) -> bool:
    return _is_student_module(cls.__module__)


def _for_libraries(cls: type) -> dict[str, Any]:
    """The class for ``isinstance(x, CubicSpline)``, and which of the two goes first in ``array * x``."""
    about: dict[str, Any] = {}
    for is_wanted in libraries.is_shared, libraries.is_plotting:
        bases = [base for base in cls.__mro__ if is_wanted(base.__module__)]
        if bases:
            about["l"] = [bases[0].__module__, bases[0].__qualname__]
            break
    priority = getattr(cls, "__array_priority__", None)
    if type(priority) in (int, float):
        about["a"] = priority
    return about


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


def _bring_files(folder: str, taken: Collection[str] = ()) -> None:
    """Copy the files of the submission to its working folder: at home ``open("words.txt")`` finds them there.

    Code stays where it is. A test may import from its current folder, which is the same one, and what it
    finds there runs beside the tests. ``taken`` are the names that the judge needs itself.
    """
    code = tuple(importlib.machinery.all_suffixes())
    for file in Path(SUBMISSION_DIR).rglob("*"):
        name = file.relative_to(SUBMISSION_DIR)
        if name.parts[0] in taken or name.name.endswith(code) or not file.is_file():
            continue
        copy = folder / name
        with contextlib.suppress(OSError):  # the submission will say what it does not find
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(file.read_bytes())  # without its mode, so it can be changed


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
    socket_path, SUBMISSION_DIR, allowed, hidden = sys.argv[1:5]
    del sys.argv[1:]  # they are not arguments for the submission
    names = allowed.split(",") if allowed else []
    # Before the connection: no test runs yet, and the time limit starts with their first question.
    libraries.choose(names, hidden.split(","), plots=True)
    _bring_files(".", {os.path.basename(socket_path), wire.LENT, wire.TEMPORARY})
    side = StudentSide(_connect(socket_path))
    sys.path.insert(0, SUBMISSION_DIR)
    try:
        side.serve()
    except wire.PeerClosedError:
        os._exit(0)


if __name__ == "__main__":
    main()
