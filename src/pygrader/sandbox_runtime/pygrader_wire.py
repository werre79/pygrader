"""Wire format between the judge and the student process: JSON and the bytes of arrays, data only.

Both containers run this file, so it uses nothing but the standard library. There is no pickle:
whatever bytes the peer sends, a decoded value is built from the fixed list of types below. Where a
task allows a library, ``pygrader_arrays`` and ``pygrader_tables`` add its types to the list.
"""

from __future__ import annotations

__builtins__ = dict(vars(__import__("builtins")))  # a test may forbid ``len`` to the submission, not to this file

import base64
import builtins
import collections
import contextlib
import datetime
import decimal
import fractions
import functools
import itertools
import json
import math
import operator
import pathlib
import socket
import struct
import sys
import types
from collections.abc import Callable, Iterable
from sys import getrecursionlimit, setrecursionlimit  # by name: a test may replace them
from time import monotonic  # by name as well
from typing import Any

MAX_FRAME_BYTES = 16 * 1024 * 1024
MAX_RAW_BYTES = 32 * 1024 * 1024  # of arrays, beside the text of one message
MIN_PACKED = 16  # so many numbers of a library in one list go as an array
MAX_CONTAINERS = 500_000
MAX_DEPTH = 64
MAX_NAMEDTUPLE_FIELDS = 64
LENT = "suite"  # in the shared folder: copies of the files of the tests
TEMPORARY = "pytest"  # and there: ``tmp_path``
FRAMES = 1000  # of the stack, for one exchange: a value of MAX_DEPTH takes about half of them
FREE_FRAMES = 5  # of an exchange do not count for the code it calls; with more, endless recursion would not end

# Special methods an object of the submission may have: ``__len__``, ``__add__``, ``__radd__``, ...
UNARY = ("len", "bool", "iter", "next", "reversed", "contains", "getitem", "setitem", "delitem",
         "int", "float", "complex", "index", "round", "abs", "neg", "pos", "invert", "enter")  # fmt: skip
BINARY = ("add", "sub", "mul", "truediv", "floordiv", "mod", "matmul", "and", "or", "xor",
          "lshift", "rshift", "pow", "divmod")  # fmt: skip
OPERATORS = ("call", "exit", *UNARY, *BINARY, *("r" + n for n in BINARY), *("i" + n for n in BINARY[:-1]))
# What a class has from ``object`` when it defines none of its own: ``Point.__str__ is object.__str__``.
FROM_OBJECT = ("str", "repr", "format", "hash", "eq", "ne", "lt", "le", "gt", "ge",
               "init", "new", "setattr", "delattr")  # fmt: skip
INHERITED = {f"__{name}__": getattr(object, f"__{name}__") for name in FROM_OBJECT}
INHERITED_NAMES = {id(method): name for name, method in INHERITED.items()}

_HEADER = struct.Struct(">II")  # the size of the text and of the bytes after it
_SMALL = 64 * 1024  # bytes that are quicker to copy than to send alone
_I64 = 2**63
_ANYWHERE = contextlib.nullcontext()


GONE: Any = object()  # in place of a function that a test has deleted


class Replacements:
    """What the running test has replaced in Python and its libraries: ``math.sqrt``, ``pd.DataFrame.groupby``.

    It is there only while code of the tests or of the submission runs. The exchange between the two
    processes needs the real functions, so it puts the others aside for its time.
    """

    def __init__(self) -> None:
        # By id(), the module, class or object, then the real function and the new one.
        self._names: dict[tuple[int, str], tuple[Any, Any, Any]] = {}
        self._shown = True

    def real(self, owner: Any, name: str) -> Any:
        """What was there before the test, or GONE: a class may have the method from its base."""
        known = self._names.get((id(owner), name))
        if known:
            return known[1]
        return getattr(owner, name, GONE) if isinstance(owner, types.ModuleType) else vars(owner).get(name, GONE)

    def put(self, owner: Any, name: str, value: Any) -> None:
        real = self.real(owner, name)
        _place(owner, name, value)  # first: a class such as ``str`` refuses
        if value is real:
            self._names.pop((id(owner), name), None)
            return
        self._names[id(owner), name] = owner, real, value
        if not self._shown:
            _place(owner, name, real)

    def show(self, shown: bool) -> bool:
        """Put the replacements in their places, or the real functions. The answer is how it was."""
        before, self._shown = self._shown, shown
        if before is not shown:
            for (_, name), (owner, real, value) in tuple(self._names.items()):
                _place(owner, name, value if shown else real)
        return before


def _place(owner: Any, name: str, value: Any) -> None:
    if isinstance(owner, types.ModuleType):  # past its own ``__setattr__``
        if value is GONE:
            vars(owner).pop(name, None)
        else:
            vars(owner)[name] = value
    elif value is not GONE:
        setattr(owner, name, value)
    elif name in vars(owner):
        delattr(owner, name)


REPLACED = Replacements()


class Room:
    """``with Room(frames):`` the stack may grow by so many frames more, or fewer, than before.

    An exchange takes room of its own, however deep the code that asks already is: a ``RecursionError``
    in the middle of a message would end the whole conversation. When it is too deep even for the way
    back, the error comes at once, before anything is sent. The code that an exchange calls, a function
    of the tests or of the submission, goes without that room. If it calls ``sys.setrecursionlimit()``,
    its limit stays.
    """

    __slots__ = ("_before", "_frames", "_given")

    def __init__(self, frames: int) -> None:
        self._frames = frames

    def __enter__(self) -> None:
        self._before = min(getrecursionlimit(), 2**30)
        self._given = self._before + self._frames
        try:
            setrecursionlimit(self._before)
            setrecursionlimit(self._given)
        except RecursionError:
            raise RecursionError("maximum recursion depth exceeded") from None  # as Python itself says it

    def __exit__(self, *_error: object) -> None:
        if getrecursionlimit() == self._given:
            setrecursionlimit(self._before)


class ProtocolError(Exception):
    """The peer sent something that is not a valid message."""


class PeerClosedError(Exception):
    """The peer closed the connection (its process ended)."""


class DeadlineError(Exception):
    """The peer did not answer in time."""


class NotPlainError(Exception):
    """A value cannot cross the boundary. It is not the submission that refuses it."""


def _arm(sock: socket.socket, deadline: float | None) -> None:
    if deadline is None:
        sock.settimeout(None)
        return
    left = deadline - monotonic()
    if left <= 0:
        raise DeadlineError
    sock.settimeout(left)


def dump(message: dict[str, Any], raw: Iterable[Any] = ()) -> list[Any]:
    """The pieces of one frame; a big array is one of them, and not copied."""
    text, raw = json.dumps(message, separators=(",", ":")).encode("ascii"), list(raw)
    size = sum(map(len, raw))
    if len(text) > MAX_FRAME_BYTES or size > MAX_RAW_BYTES:
        raise NotPlainError(f"value is too large to transfer ({len(text) + size} bytes)")
    return [_HEADER.pack(len(text), size) + text, *raw]


def send_frame(sock: socket.socket, parts: Iterable[Any], deadline: float | None = None) -> None:
    try:
        for part in parts:
            _arm(sock, deadline)
            sock.sendall(part)
    except TimeoutError:
        raise DeadlineError from None
    except OSError:
        raise PeerClosedError from None


def _recv_exact(sock: socket.socket, size: int, deadline: float | None) -> bytearray:
    data = bytearray(size)
    left = memoryview(data)
    while left:
        _arm(sock, deadline)
        try:
            received = sock.recv_into(left)
        except TimeoutError:
            raise DeadlineError from None
        except OSError:
            raise PeerClosedError from None
        if not received:
            raise PeerClosedError
        left = left[received:]
    return data


def recv_frame(sock: socket.socket, deadline: float | None = None) -> dict[str, Any]:
    size, raw_size = _HEADER.unpack(_recv_exact(sock, _HEADER.size, deadline))
    if size > MAX_FRAME_BYTES or raw_size > MAX_RAW_BYTES:
        raise ProtocolError("frame is too large")
    text = _recv_exact(sock, size, deadline)
    return parse(text, _recv_exact(sock, raw_size, deadline))


def parse(text: Any, raw: Any) -> dict[str, Any]:
    """The message of a frame; the bytes that came beside the text are its ``raw``."""
    # Counting brackets first keeps a small hostile frame from inflating into gigabytes of objects.
    if text.count(b"[") + text.count(b"{") > 4 * MAX_CONTAINERS:
        raise ProtocolError("frame has too many containers")
    try:
        message = json.loads(text)
    except (ValueError, RecursionError):
        raise ProtocolError("frame is not valid JSON") from None
    if type(message) is not dict:
        raise ProtocolError("frame is not an object")
    message["raw"] = raw
    return message


BUILTIN_CLASSES = {
    name: value for name, value in vars(builtins).items() if isinstance(value, type)
} | {"NoneType": type(None)}
BUILTIN_CLASS_NAMES = {value: name for name, value in BUILTIN_CLASSES.items()}


def nearest_builtin(cls: type) -> type:
    """The class that stands for ``cls`` in a process that does not have ``cls``."""
    return next(base for base in cls.__mro__ if base in BUILTIN_CLASS_NAMES)


def error_args(exc: BaseException) -> tuple[Any, ...]:
    """The arguments that make an equal exception: ``OSError`` keeps the file name apart."""
    if isinstance(exc, OSError) and exc.filename is not None and len(exc.args) == 2:
        return (*exc.args, exc.filename)
    return exc.args


# What ``defaultdict`` may fill in. ``defaultdict(object)`` would answer every key with something true.
_DEFAULTS = {
    cls.__name__: cls
    for cls in (int, float, complex, bool, str, bytes, list, tuple, set, frozenset, dict)
}  # fmt: skip

_namedtuple_classes: dict[tuple[str, tuple[str, ...]], type] = {}


def remember_namedtuple(cls: type) -> None:
    _namedtuple_classes.setdefault((cls.__name__, tuple(cls._fields)), cls)  # type: ignore[attr-defined]


def namedtuple_class(name: str, fields: tuple[str, ...], defaults: tuple[Any, ...] = ()) -> type:
    cls = _namedtuple_classes.get((name, fields))
    if cls is None:
        if len(fields) > MAX_NAMEDTUPLE_FIELDS or len(_namedtuple_classes) > 256:
            raise ProtocolError("too many namedtuple fields or classes")
        cls = collections.namedtuple(name, fields)  # type: ignore[misc]  # validates the names itself
        _namedtuple_classes[(name, fields)] = cls
    if defaults:
        cls.__new__.__defaults__ = defaults  # type: ignore[attr-defined]
    return cls


ANY: Any = object()  # in ``Codec.at``: any item of the value
KEY: Any = object()  # a name inside it, such as that of a column


class Codec:
    """Encode and decode plain values; subclasses handle everything that is not plain.

    Lists, dicts and sets keep their identity. Each one that crosses gets the next number in a
    table that both processes keep in step, and from then on it is sent as that number. Every
    message also carries what this side has changed in them, so ``[[0] * 3] * 3`` or a method
    that returns its internal list misbehaves in the tests as it would in one process. Arrays of a
    library are shared in the same way, see ``KINDS``.
    """

    def __init__(self) -> None:
        self._shared: dict[int, Any] = {}
        self._numbers: dict[int, int] = {}  # id(container) -> its number
        self._contents: dict[int, Any] = {}  # what the peer knows to be inside
        self._wrappers: dict[int, Any] = {}  # the ``UserDict`` whose ``data`` has this number
        self._next = 0
        self._budget = MAX_CONTAINERS
        self._unfinished: set[int] = set()  # arrays whose items are being written
        self._raw: list[Any] | None = None  # bytes for the message being written, None when there is none
        self._raw_size = 0
        self._given: Any = b""  # bytes of the message being read
        self._taken = 0

    # -- messages --

    def message(self, value: object = None, **header: Any) -> list[Any]:
        """One frame: ``value`` and every change made here since the previous message."""
        first, self._budget = self._next, MAX_CONTAINERS
        self._raw, self._raw_size = [], 0
        changed = self._changes()
        try:
            if changed:
                header["m"] = [[n, self._enc_inside(self._shared[n])] for n in changed]
            header["v"] = self._enc(value, 0)
            parts = dump(header, self._raw)
        except BaseException:
            self.release(range(first, self._next))
            self._next = first
            raise
        finally:
            self._raw = None
        self._note(changed, first)
        return parts

    def _changes(self) -> list[int]:
        """The numbers of what is no longer as the peer knows it."""
        changed = [n for n, part in self._shared.items() if not unchanged(part, self._contents[n])]
        for number in changed[:]:
            part, before = self._shared[number], self._contents[number]
            kind = KINDS.get(container_kind(type(part)))
            if kind is not None and kind.is_another(part, before):
                del self._numbers[id(part)]
                self._shared[number], self._contents[number] = before, kind.keep(before)
                self._numbers[id(before)] = number
                changed.remove(number)
        return changed

    def put(self, data: Any) -> Any:
        """Send these bytes beside the text; the answer tells ``take`` where they are."""
        if self._raw is None:  # a value that is described on its own, such as a default of a function
            return _b64(data)
        start, size = self._raw_size, len(data)
        if size >= _SMALL:
            self._raw.append(memoryview(data))
        elif self._raw and type(self._raw[-1]) is bytearray:
            self._raw[-1] += data
        else:
            self._raw.append(bytearray(data))
        self._raw_size += size
        return [start, size]

    def take(self, place: Any) -> Any:
        """The bytes of ``put``, in the same order: none twice, or a short message could ask for gigabytes."""
        if type(place) is str:
            return base64.b64decode(place, validate=True)
        start, size = place
        if type(start) is not int or type(size) is not int or start != self._taken:
            raise ProtocolError("malformed place of bytes")
        if not 0 <= size <= len(self._given) - start:
            raise ProtocolError("bytes that were not sent")
        self._taken += size
        return memoryview(self._given)[start : start + size]

    def unpack(self, message: dict[str, Any]) -> Any:
        """The value inside a peer's message, after applying the changes it carries."""
        first, changed = self._next, []
        self._given, self._taken = message.get("raw", b""), 0
        try:
            for number, data in message.get("m") or ():
                part = self._shared[number]
                if container_kind(type(part)) not in KINDS:
                    container_kind(type(part)).clear(part)
                self._refill(number, part, data)
                changed.append(number)
            self._settle(changed)
            value = self._dec(message["v"], 0)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise ProtocolError(f"malformed message: {type(exc).__name__}") from None
        except RecursionError:
            raise ProtocolError("value is nested too deeply") from None
        finally:
            self._given = b""
        self._note(changed, first)
        return value

    def release(self, numbers: Iterable[int]) -> None:
        for number in numbers:
            del self._numbers[id(self._shared[number])]
            del self._shared[number]
            self._contents.pop(number, None)
            self._wrappers.pop(number, None)

    def collect(self) -> list[int]:
        """Release containers that nothing on this side refers to any more; return their numbers.

        One that has just been changed stays for one more message, which tells the peer about it:
        ``basket.items().append(x)`` drops the list right after changing it.
        """
        dropped = []
        for number in list(self._shared):
            if _references(self._shared, number) <= _TABLE_ONLY and unchanged(
                self._shared[number], self._contents[number]
            ):
                self.release((number,))
                dropped.append(number)
        return dropped

    def shared(self, number: int) -> Any:
        return self._wrappers.get(number, self._shared[number])

    def _reserve(self) -> int:
        """The next number, for a value whose items have to be read before it can be made."""
        self._next += 1
        return self._next - 1

    def _share(self, part: Any, number: int | None = None) -> None:
        number = self._reserve() if number is None else number
        self._shared[number] = part
        self._numbers[id(part)] = number

    def _note(self, changed: list[int], first: int) -> None:
        for number in (*changed, *range(first, self._next)):
            part = self._shared[number]
            kind = container_kind(type(part))
            self._contents[number] = (
                KINDS[kind].keep(part) if kind in KINDS else bytes(part) if kind is bytearray else list(flat(part))
            )

    # -- values --

    def enc_base(self, value: Any, depth: int = 0) -> Any:
        """Encode an instance of a subclass (``IntEnum``, ``class Stack(list)``) as its base type.

        Its own storage is read, never through overridden methods. A container is shared as it is:
        the peer changes the object itself, and gives the object back and not a copy of it.
        """
        part = value.data if isinstance(value, collections.UserDict | collections.UserList) else value
        if container_kind(type(part)) is None:
            return self._enc(base_value(value), depth)
        data = self._enc_container(part, depth)
        if part is not value:
            self._wrappers[self._numbers[id(part)]] = value
        return data

    def encode_other(self, value: object, depth: int) -> Any:
        return self.enc_base(value, depth)

    def decode_other(self, tag: str, data: dict[str, Any]) -> Any:
        if tag == "inherited":
            return INHERITED[data["n"]]
        if tag == "named":
            return NAMED[data["v"]]
        raise ProtocolError("unknown value tag")

    def namedtuple(self, name: str, fields: tuple[str, ...], values: list[Any]) -> Any:
        return namedtuple_class(name, fields)._make(values)  # type: ignore[attr-defined]

    def _enc(self, value: Any, depth: int) -> Any:
        kind = type(value)
        if value is None or kind is bool or kind is str:
            return value
        if kind is int:
            return value if -_I64 <= value < _I64 else {"t": "int", "v": hex(value)}
        if kind is float:
            return value if math.isfinite(value) else {"t": "float", "v": repr(value)}
        if kind in _MUTABLE or kind in KINDS:
            return self._enc_container(value, depth)
        self._spend(depth)
        encoder = _ENCODERS.get(kind)
        if encoder is not None:
            return encoder(self, value, depth + 1)
        return self.encode_other(value, depth + 1)

    def _spend(self, depth: int) -> None:
        self._budget -= 1
        if self._budget < 0:
            raise NotPlainError("value has too many nested containers")
        if depth >= MAX_DEPTH:
            raise NotPlainError("value is nested too deeply")

    def _enc_container(self, part: Any, depth: int) -> Any:
        number = self._numbers.get(id(part))
        if number in self._unfinished:  # the other side makes an array after its items
            raise NotPlainError(f"an object of type {type(part).__name__} contains itself")
        if number is not None:
            return {"t": "same", "v": number}
        self._spend(depth)
        self._share(part, number := self._reserve())
        kind = container_kind(type(part))
        if kind in KINDS:
            self._unfinished.add(number)
        try:
            return _ENCODERS[kind](self, part, depth + 1)
        finally:
            self._unfinished.discard(number)

    def enc_all(self, values: Any, depth: int) -> Any:
        """A list of the encoded items, or one array for a long list of numbers of a library."""
        if type(values) is list:
            kinds = set(map(type, values))
            if _is_json_as_is(values, kinds):
                return values
            if len(kinds) == 1 and len(values) >= MIN_PACKED and (pack := PACKED.get(*kinds)):
                return pack(self, values)
        return [self._enc(item, depth) for item in values]

    def enc_pairs(self, mapping: Any, depth: int) -> list[Any]:
        return [[self._enc(k, depth), self._enc(v, depth)] for k, v in contents(mapping)]

    def _enc_inside(self, part: Any) -> Any:
        kind = container_kind(type(part))
        if kind in KINDS:
            return KINDS[kind].whole(self, part, 1)
        if isinstance(part, dict):
            return self.enc_pairs(part, 1)
        return _b64(part) if isinstance(part, bytearray) else self.enc_all(contents(part), 1)

    def _dec(self, data: Any, depth: int) -> Any:
        kind = type(data)
        if kind in JSON_SCALARS:
            return data
        if depth > 2 * MAX_DEPTH:
            raise ProtocolError("value is nested too deeply")
        if kind is list or data.get("t") == "many":
            return self._read_into([], data, depth + 1)
        tag = data.get("t")
        if type(tag) is not str:
            raise ProtocolError("value has no tag")
        decoder = _DECODERS.get(tag)
        if decoder is None:
            return self.decode_other(tag, data)
        try:
            return decoder(self, data["v"], data, depth + 1)
        except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError) as exc:
            raise ProtocolError(f"malformed {tag} value: {type(exc).__name__}") from None

    def dec_all(self, data: Any, depth: int) -> list[Any]:
        if type(data) is dict:
            return _DECODERS["many"](self, data["v"], data, depth)
        if type(data) is not list:
            raise ProtocolError("expected a list")
        if JSON_SCALARS.issuperset(map(type, data)):
            return data
        return [self._dec(item, depth) for item in data]

    def dec_fields(self, data: dict[str, Any], depth: int) -> list[Any]:
        return self.dec_all(data["v"], depth)

    def at(self, *_keys: object) -> contextlib.AbstractContextManager[Any]:
        """While it lasts, what is read lies in the value under one of these keys. The judge wants to know."""
        return _ANYWHERE

    def dec_pairs(self, data: Any, depth: int) -> list[tuple[Any, Any]]:
        if type(data) is not list:
            raise ProtocolError("expected a list of pairs")
        return [(self._dec(k, depth), self._dec(v, depth)) for k, v in data]

    def _read_into(self, part: Any, data: Any, depth: int) -> Any:
        """A new container gets its number before its items are read: it may be one of them."""
        self._share(part)
        self._fill(part, data, depth)
        return part

    def _refill(self, _number: int, part: Any, data: Any) -> None:
        self._fill(part, data, 1)

    def _settle(self, _changed: list[int]) -> None:
        """All the changes of a message are made, and its value is not read yet: here the judge looks at them."""

    def _fill(self, part: Any, data: Any, depth: int) -> None:
        kind = container_kind(type(part))
        if kind in KINDS:
            _checked(KINDS[kind].refill)(self, part, data)
        elif kind in DICTS:
            for key, value in self.dec_pairs(data, depth):
                kind.__setitem__(part, key, value)
        elif kind is bytearray:
            kind.extend(part, base64.b64decode(data, validate=True))
        elif kind is set:
            kind.update(part, self.dec_all(data, depth))
        else:
            kind.extend(part, self.dec_all(data, depth))


# ---- types of a library -------------------------------------------------------------------------


class Kind:
    """Does for a value that can change in place, such as an array, what this file does for lists."""

    def whole(self, codec: Codec, value: Any, depth: int) -> dict[str, Any]:
        """All of the value as JSON: ``{"t": tag, "v": ...}``."""
        raise NotImplementedError

    def make(self, codec: Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
        """The value again, from what ``whole`` gave."""
        raise NotImplementedError

    def keep(self, value: Any) -> Any:
        """What the value is like now, for ``unchanged``."""
        raise NotImplementedError

    def unchanged(self, value: Any, before: Any) -> bool:
        raise NotImplementedError

    def is_another(self, _value: Any, _before: Any) -> bool:
        """Whether a change is one that the other side cannot repeat.

        Then the value is a new one from here on, and the other side goes on with the old one. In
        this case ``keep`` has to give a copy of the value.
        """
        return False

    def refill(self, codec: Codec, value: Any, data: dict[str, Any]) -> None:
        """Make the value equal to the other side's copy, from what ``whole`` gave there."""
        raise NotImplementedError

    def has_objects(self, _value: Any) -> bool:
        """Whether something in it may be an object of the submission, or a list."""
        return False


KINDS: dict[type, Kind] = {}
PACKED: dict[type, Callable[[Codec, list[Any]], Any]] = {}  # numbers: many in a list go as one array
# Classes of plain data and functions of numbers. The submission may send only these by name: any
# other class or function would run in the judge's process.
NAMED: dict[str, Any] = {}
NAMES: dict[int, str] = {}  # their names by id()


def share_name(name: str, value: Any) -> None:
    NAMED[name] = value
    NAMES.setdefault(id(value), name)


def add_values(
    tag: str,
    classes: Iterable[type],
    write: Callable[[Codec, Any, int], Any],
    read: Callable[[Codec, Any, dict[str, Any], int], Any],
) -> None:
    """Plain data that cannot change. ``write`` gives ``{"t": tag, "v": ...}``."""
    global PLAIN_NAMES
    for cls in classes:
        _ENCODERS[cls] = write
        PLAIN_NAMES |= set(dir(cls))
    _DECODERS[tag] = _checked(read)


def add_kind(tag: str, classes: Iterable[type], kind: Kind) -> None:
    """Plain data that both sides share as they share a list, see ``KINDS``."""

    def read(codec: Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
        number = codec._reserve()  # as on the other side: before the numbers of what is inside
        value = kind.make(codec, v, data, depth)
        codec._share(value, number)
        return value

    KINDS.update(dict.fromkeys(classes := list(classes), kind))
    container_kind.cache_clear()
    add_values(tag, classes, kind.whole, read)


def is_data_of_library(cls: type) -> bool:
    """Whether this class is one of those that a library adds here, or is built on one."""
    own = sys.stdlib_module_names
    return any(base in _ENCODERS and base.__module__.partition(".")[0] not in own for base in cls.__mro__)


def _checked(read: Callable[..., Any]) -> Callable[..., Any]:
    """Whatever error a library finds in the data, the peer has sent something wrong."""

    def checked(*args: Any) -> Any:
        try:
            return read(*args)
        except (ProtocolError, RecursionError):
            raise
        except Exception as exc:  # noqa: BLE001 - a library has errors of its own, MemoryError among them
            raise ProtocolError(f"malformed data of a library: {type(exc).__name__}") from None

    return checked


# ---- types of the standard library --------------------------------------------------------------

JSON_SCALARS = frozenset({type(None), bool, int, float, str})
DICTS = frozenset({dict, collections.OrderedDict, collections.Counter, collections.defaultdict})
_MUTABLE = DICTS | {list, set, bytearray, collections.deque}


@functools.cache
def container_kind(cls: type) -> Any:
    """The container ``cls`` is built on, if any: its methods reach what is inside, whatever ``cls`` overrides."""
    return next((base for base in cls.__mro__ if base in _MUTABLE or base in KINDS), None)


def contents(part: Any) -> Any:
    """The items of a list or set, the pairs of a dict."""
    if type(part) is list:
        return part
    kind = container_kind(type(part))
    return kind.items(part) if kind in DICTS else kind.__iter__(part)


def _is_json_as_is(items: list[Any], kinds: set[type]) -> bool:
    """Whether JSON keeps every item exactly; written without a loop, for lists of numbers."""
    if kinds == {int}:
        return min(items) >= -_I64 and max(items) < _I64
    if kinds == {float}:
        return all(map(math.isfinite, items))
    return kinds <= {str, bool, type(None)}


def flat(part: Any) -> Iterable[Any]:
    """The items of a list or set; the keys and values of a dict by turns."""
    return itertools.chain.from_iterable(contents(part)) if isinstance(part, dict) else contents(part)


def unchanged(part: Any, before: Any) -> bool:
    kind = container_kind(type(part))
    if kind in KINDS:
        return KINDS[kind].unchanged(part, before)
    if kind is bytearray:
        return bytes(part) == before
    size = kind.__len__(part)
    return (2 * size if isinstance(part, dict) else size) == len(before) and all(
        map(operator.is_, flat(part), before)
    )


def _references(table: dict[int, Any], number: int) -> int:
    return sys.getrefcount(table[number])


_TABLE_ONLY = _references({0: []}, 0)


def _tagged(tag: str) -> Callable[[Codec, Any, int], dict[str, Any]]:
    return lambda codec, value, depth: {"t": tag, "v": codec.enc_all(value, depth)}


def _tagged_pairs(tag: str) -> Callable[[Codec, Any, int], dict[str, Any]]:
    return lambda codec, value, depth: {"t": tag, "v": codec.enc_pairs(value, depth)}


def _text(tag: str, to_text: Callable[[Any], str]) -> Callable[[Codec, Any, int], dict[str, Any]]:
    return lambda _codec, value, _depth: {"t": tag, "v": to_text(value)}


def _b64(value: Any) -> str:
    return base64.b64encode(value).decode("ascii")


_ENCODERS: dict[type, Callable[[Codec, Any, int], Any]] = {
    list: lambda codec, value, depth: codec.enc_all(contents(value), depth),
    tuple: _tagged("tuple"),
    set: lambda codec, value, depth: {"t": "set", "v": codec.enc_all(contents(value), depth)},
    frozenset: _tagged("frozenset"),
    dict: _tagged_pairs("dict"),
    collections.OrderedDict: _tagged_pairs("odict"),
    collections.Counter: _tagged_pairs("counter"),
    collections.defaultdict: lambda codec, value, depth: {
        "t": "ddict",
        "v": codec.enc_pairs(value, depth),
        "f": next((name for name, cls in _DEFAULTS.items() if cls is value.default_factory), None),
    },
    collections.deque: lambda codec, value, depth: {
        "t": "deque",
        "v": codec.enc_all(contents(value), depth),
        "m": value.maxlen,
    },
    type({}.keys()): _tagged("keys"),
    type({}.values()): _tagged("values"),
    type({}.items()): lambda codec, value, depth: {
        "t": "items",
        "v": [codec.enc_all(pair, depth) for pair in value],
    },
    bytes: _text("bytes", _b64),
    bytearray: _text("bytearray", _b64),
    complex: lambda codec, value, depth: {"t": "complex", "v": codec.enc_all((value.real, value.imag), depth)},
    range: lambda codec, value, depth: {
        "t": "range",
        "v": codec.enc_all((value.start, value.stop, value.step), depth),
    },
    slice: lambda codec, value, depth: {
        "t": "slice",
        "v": codec.enc_all((value.start, value.stop, value.step), depth),
    },
    type(Ellipsis): _text("const", lambda _value: "Ellipsis"),
    type(NotImplemented): _text("const", lambda _value: "NotImplemented"),
    decimal.Decimal: _text("decimal", str),
    fractions.Fraction: lambda codec, value, depth: {
        "t": "fraction",
        "v": codec.enc_all((value.numerator, value.denominator), depth),
    },
    datetime.date: _text("date", datetime.date.isoformat),
    datetime.time: _text("time", datetime.time.isoformat),
    datetime.datetime: _text("datetime", datetime.datetime.isoformat),
    datetime.timedelta: lambda codec, value, depth: {
        "t": "timedelta",
        "v": [value.days, value.seconds, value.microseconds],
    },
    pathlib.PosixPath: _text("path", str),
    pathlib.PurePosixPath: _text("path", str),
}


HOLDERS: set[type] = {slice}  # plain data that cannot change, but may have objects or lists in it


def is_plain(value: object) -> bool:
    return type(value) in JSON_SCALARS or type(value) in _ENCODERS


# ``startswith``, ``get``, ``index``, ...: what a test may ask of plain data.
PLAIN_NAMES = frozenset(name for kind in (*_ENCODERS, str, int, float) for name in dir(kind))

_ALL = slice(None)
_BASES: tuple[tuple[type | tuple[type, ...], Callable[[Any], Any]], ...] = (
    (int, int.__pos__),
    (float, float.__pos__),
    (str, str.__str__),
    (bytes, lambda value: bytes.__getitem__(value, _ALL)),
    (tuple, lambda value: tuple.__getitem__(value, _ALL)),
    (frozenset, lambda value: frozenset(set(value))),
    ((collections.UserDict, types.MappingProxyType, collections.ChainMap), dict),
    (collections.UserList, lambda value: list(value.data)),
    (collections.UserString, lambda value: str(value.data)),
)


def base_value(value: Any) -> Any:
    """A plain copy of an object whose class extends int, str, list, ..."""
    kind = container_kind(type(value))
    if kind in KINDS:
        alone = Codec()
        return alone._dec(alone.enc_base(value), 0)
    if kind is collections.deque:
        return kind(contents(value), value.maxlen)
    if kind is collections.defaultdict:
        return kind(value.default_factory, contents(value))
    if kind is not None:
        return kind(dict(contents(value)) if kind in DICTS else contents(value))
    for base, convert in _BASES:
        if isinstance(value, base):
            return convert(value)
    raise NotPlainError(f"cannot transfer an object of type {type(value).__name__}")


def encode_namedtuple(codec: Codec, value: Any, depth: int) -> dict[str, Any]:
    remember_namedtuple(type(value))
    return {
        "t": "nt",
        "n": type(value).__name__,
        "f": list(value._fields),
        "v": codec.enc_all(tuple(value), depth),
    }


def _filled(make: Callable[[dict[str, Any]], Any]) -> Callable[[Codec, Any, dict[str, Any], int], Any]:
    return lambda codec, v, data, depth: codec._read_into(make(data), v, depth)


_CONSTANTS = {"Ellipsis": Ellipsis, "NotImplemented": NotImplemented}

_DECODERS: dict[str, Callable[[Codec, Any, dict[str, Any], int], Any]] = {
    "int": lambda codec, v, data, depth: int(v, 16),
    "float": lambda codec, v, data, depth: float({"nan": "nan", "inf": "inf", "-inf": "-inf"}[v]),
    "tuple": lambda codec, v, data, depth: tuple(codec.dec_all(v, depth)),
    "same": lambda codec, v, data, depth: codec.shared(v),
    "set": _filled(lambda data: set()),
    "frozenset": lambda codec, v, data, depth: frozenset(codec.dec_all(v, depth)),
    "dict": _filled(lambda data: {}),
    "odict": _filled(lambda data: collections.OrderedDict()),
    "counter": _filled(lambda data: collections.Counter()),
    "ddict": _filled(lambda data: collections.defaultdict(data["f"] and _DEFAULTS[data["f"]])),
    "deque": _filled(lambda data: collections.deque(maxlen=data["m"])),
    "keys": lambda codec, v, data, depth: dict.fromkeys(codec.dec_all(v, depth)).keys(),
    "values": lambda codec, v, data, depth: dict(enumerate(codec.dec_all(v, depth))).values(),
    "items": lambda codec, v, data, depth: dict(codec.dec_pairs(v, depth)).items(),
    "bytes": lambda codec, v, data, depth: base64.b64decode(v, validate=True),
    "bytearray": _filled(lambda data: bytearray()),
    "complex": lambda codec, v, data, depth: complex(*codec.dec_all(v, depth)),
    "range": lambda codec, v, data, depth: range(*codec.dec_all(v, depth)),
    "slice": lambda codec, v, data, depth: slice(*codec.dec_all(v, depth)),
    "const": lambda codec, v, data, depth: _CONSTANTS[v],
    "decimal": lambda codec, v, data, depth: decimal.Decimal(v),
    "fraction": lambda codec, v, data, depth: fractions.Fraction(*codec.dec_all(v, depth)),
    "date": lambda codec, v, data, depth: datetime.date.fromisoformat(v),
    "time": lambda codec, v, data, depth: datetime.time.fromisoformat(v),
    "datetime": lambda codec, v, data, depth: datetime.datetime.fromisoformat(v),
    "timedelta": lambda codec, v, data, depth: datetime.timedelta(*v),
    "path": lambda codec, v, data, depth: pathlib.PosixPath(v),
    "nt": lambda codec, v, data, depth: codec.namedtuple(data["n"], tuple(data["f"]), codec.dec_fields(data, depth)),
}
