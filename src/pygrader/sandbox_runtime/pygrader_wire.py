"""Wire format between the judge and the student process: length-prefixed JSON, data only.

Both containers run this file, so it uses nothing but the standard library. There is no pickle:
whatever bytes the peer sends, a decoded value is built from the fixed list of types below.
"""

from __future__ import annotations

__builtins__ = dict(vars(__import__("builtins")))  # a test may forbid ``len`` to the submission, not to this file

import base64
import builtins
import collections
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
from time import monotonic  # by name: a test may replace ``time.monotonic``
from typing import Any

MAX_FRAME_BYTES = 16 * 1024 * 1024
MAX_CONTAINERS = 500_000
MAX_DEPTH = 64
MAX_NAMEDTUPLE_FIELDS = 64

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

_HEADER = struct.Struct(">I")
_I64 = 2**63


GONE: Any = object()  # in place of a function that a test has deleted


class Replacements:
    """What the running test has replaced in Python's own modules, such as ``math.sqrt``.

    It is there only while code of the tests or of the submission runs. The exchange between the two
    processes needs the real functions, so it puts the others aside for its time.
    """

    def __init__(self) -> None:
        self._names: dict[tuple[types.ModuleType, str], tuple[Any, Any]] = {}  # the real one, the new one
        self._shown = True

    def real(self, module: types.ModuleType, name: str) -> Any:
        known = self._names.get((module, name))
        return known[0] if known else getattr(module, name, GONE)

    def put(self, module: types.ModuleType, name: str, value: Any) -> None:
        real = self.real(module, name)
        if value is real:
            self._names.pop((module, name), None)
        else:
            self._names[module, name] = real, value
        if self._shown or value is real:
            _place(module, name, value)

    def show(self, shown: bool) -> bool:
        """Put the replacements in their places, or the real functions. The answer is how it was."""
        before, self._shown = self._shown, shown
        if before is not shown:
            for (module, name), (real, value) in tuple(self._names.items()):
                _place(module, name, value if shown else real)
        return before


def _place(module: types.ModuleType, name: str, value: Any) -> None:
    if value is GONE:
        vars(module).pop(name, None)
    else:
        vars(module)[name] = value


REPLACED = Replacements()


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


def dump(message: dict[str, Any]) -> bytes:
    raw = json.dumps(message, separators=(",", ":")).encode("ascii")
    if len(raw) > MAX_FRAME_BYTES:
        raise NotPlainError(f"value is too large to transfer ({len(raw)} bytes)")
    return _HEADER.pack(len(raw)) + raw


def send_frame(sock: socket.socket, raw: bytes, deadline: float | None = None) -> None:
    _arm(sock, deadline)
    try:
        sock.sendall(raw)
    except TimeoutError:
        raise DeadlineError from None
    except OSError:
        raise PeerClosedError from None


def _recv_exact(sock: socket.socket, size: int, deadline: float | None) -> bytes:
    chunks: list[bytes] = []
    while size:
        _arm(sock, deadline)
        try:
            chunk = sock.recv(min(size, 1 << 20))
        except TimeoutError:
            raise DeadlineError from None
        except OSError:
            raise PeerClosedError from None
        if not chunk:
            raise PeerClosedError
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def recv_frame(sock: socket.socket, deadline: float | None = None) -> dict[str, Any]:
    (size,) = _HEADER.unpack(_recv_exact(sock, _HEADER.size, deadline))
    if size > MAX_FRAME_BYTES:
        raise ProtocolError("frame is too large")
    raw = _recv_exact(sock, size, deadline)
    # Counting brackets first keeps a small hostile frame from inflating into gigabytes of objects.
    if raw.count(b"[") + raw.count(b"{") > 4 * MAX_CONTAINERS:
        raise ProtocolError("frame has too many containers")
    try:
        message = json.loads(raw)
    except (ValueError, RecursionError):
        raise ProtocolError("frame is not valid JSON") from None
    if type(message) is not dict:
        raise ProtocolError("frame is not an object")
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


class Codec:
    """Encode and decode plain values; subclasses handle everything that is not plain.

    Lists, dicts and sets keep their identity. Each one that crosses gets the next number in a
    table that both processes keep in step, and from then on it is sent as that number. Every
    message also carries what this side has changed in them, so ``[[0] * 3] * 3`` or a method
    that returns its internal list misbehaves in the tests as it would in one process.
    """

    def __init__(self) -> None:
        self._shared: dict[int, Any] = {}
        self._numbers: dict[int, int] = {}  # id(container) -> its number
        self._contents: dict[int, Any] = {}  # what the peer knows to be inside
        self._wrappers: dict[int, Any] = {}  # the ``UserDict`` whose ``data`` has this number
        self._next = 0
        self._budget = MAX_CONTAINERS

    # -- messages --

    def message(self, value: object = None, **header: Any) -> bytes:
        """One frame: ``value`` and every change made here since the previous message."""
        first, self._budget = self._next, MAX_CONTAINERS
        changed = [n for n, part in self._shared.items() if not _unchanged(part, self._contents[n])]
        try:
            if changed:
                header["m"] = [[n, self._enc_inside(self._shared[n])] for n in changed]
            header["v"] = self._enc(value, 0)
            raw = dump(header)
        except BaseException:
            self.release(range(first, self._next))
            self._next = first
            raise
        self._note(changed, first)
        return raw

    def unpack(self, message: dict[str, Any]) -> Any:
        """The value inside a peer's message, after applying the changes it carries."""
        first, changed = self._next, []
        try:
            for number, data in message.get("m") or ():
                part = self._shared[number]
                container_kind(type(part)).clear(part)
                self._refill(number, part, data)
                changed.append(number)
            value = self._dec(message["v"], 0)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise ProtocolError(f"malformed message: {type(exc).__name__}") from None
        except RecursionError:
            raise ProtocolError("value is nested too deeply") from None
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
            if _references(self._shared, number) <= _TABLE_ONLY and _unchanged(
                self._shared[number], self._contents[number]
            ):
                self.release((number,))
                dropped.append(number)
        return dropped

    def shared(self, number: int) -> Any:
        return self._wrappers.get(number, self._shared[number])

    def _share(self, part: Any) -> None:
        self._shared[self._next] = part
        self._numbers[id(part)] = self._next
        self._next += 1

    def _note(self, changed: list[int], first: int) -> None:
        for number in (*changed, *range(first, self._next)):
            part = self._shared[number]
            self._contents[number] = bytes(part) if isinstance(part, bytearray) else list(_items(part))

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
        if kind in _MUTABLE:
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
        if number is not None:
            return {"t": "same", "v": number}
        self._spend(depth)
        self._share(part)
        return _ENCODERS[container_kind(type(part))](self, part, depth + 1)

    def enc_all(self, values: Any, depth: int) -> list[Any]:
        if type(values) is list and _is_json_as_is(values):
            return values
        return [self._enc(item, depth) for item in values]

    def enc_pairs(self, mapping: Any, depth: int) -> list[Any]:
        return [[self._enc(k, depth), self._enc(v, depth)] for k, v in _inside(mapping)]

    def _enc_inside(self, part: Any) -> Any:
        if isinstance(part, dict):
            return self.enc_pairs(part, 1)
        return _b64(part) if isinstance(part, bytearray) else self.enc_all(_inside(part), 1)

    def _dec(self, data: Any, depth: int) -> Any:
        kind = type(data)
        if kind in JSON_SCALARS:
            return data
        if depth > 2 * MAX_DEPTH:
            raise ProtocolError("value is nested too deeply")
        if kind is list:
            result: list[Any] = []
            self._share(result)
            result.extend(self.dec_all(data, depth + 1))
            return result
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
        if type(data) is not list:
            raise ProtocolError("expected a list")
        if JSON_SCALARS.issuperset(map(type, data)):
            return data
        return [self._dec(item, depth) for item in data]

    def dec_fields(self, data: dict[str, Any], depth: int) -> list[Any]:
        return self.dec_all(data["v"], depth)

    def dec_pairs(self, data: Any, depth: int) -> list[tuple[Any, Any]]:
        if type(data) is not list:
            raise ProtocolError("expected a list of pairs")
        return [(self._dec(k, depth), self._dec(v, depth)) for k, v in data]

    def _refill(self, _number: int, part: Any, data: Any) -> None:
        self._fill(part, data, 1)

    def _fill(self, part: Any, data: Any, depth: int) -> None:
        kind = container_kind(type(part))
        if kind in _DICTS:
            for key, value in self.dec_pairs(data, depth):
                kind.__setitem__(part, key, value)
        elif kind is bytearray:
            kind.extend(part, base64.b64decode(data, validate=True))
        elif kind is set:
            kind.update(part, self.dec_all(data, depth))
        else:
            kind.extend(part, self.dec_all(data, depth))


JSON_SCALARS = frozenset({type(None), bool, int, float, str})
_DICTS = frozenset({dict, collections.OrderedDict, collections.Counter, collections.defaultdict})
_MUTABLE = _DICTS | {list, set, bytearray, collections.deque}


@functools.cache
def container_kind(cls: type) -> Any:
    """The container ``cls`` is built on, if any: its methods reach what is inside, whatever ``cls`` overrides."""
    return next((base for base in cls.__mro__ if base in _MUTABLE), None)


def _inside(part: Any) -> Any:
    """The items of a list or set, the pairs of a dict."""
    if type(part) is list:
        return part
    kind = container_kind(type(part))
    return kind.items(part) if kind in _DICTS else kind.__iter__(part)


def _is_json_as_is(items: list[Any]) -> bool:
    """Whether JSON keeps every item exactly; written without a loop, for lists of numbers."""
    kinds = set(map(type, items))
    if kinds == {int}:
        return min(items) >= -_I64 and max(items) < _I64
    if kinds == {float}:
        return all(map(math.isfinite, items))
    return kinds <= {str, bool, type(None)}


def _items(part: Any) -> Iterable[Any]:
    return itertools.chain.from_iterable(_inside(part)) if isinstance(part, dict) else _inside(part)


def _unchanged(part: Any, before: Any) -> bool:
    if isinstance(part, bytearray):
        return bytes(part) == before
    size = container_kind(type(part)).__len__(part)
    return (2 * size if isinstance(part, dict) else size) == len(before) and all(
        map(operator.is_, _items(part), before)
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
    list: lambda codec, value, depth: codec.enc_all(_inside(value), depth),
    tuple: _tagged("tuple"),
    set: lambda codec, value, depth: {"t": "set", "v": codec.enc_all(_inside(value), depth)},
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
        "v": codec.enc_all(_inside(value), depth),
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
    if kind is collections.deque:
        return kind(_inside(value), value.maxlen)
    if kind is collections.defaultdict:
        return kind(value.default_factory, _inside(value))
    if kind is not None:
        return kind(dict(_inside(value)) if kind in _DICTS else _inside(value))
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
    def decoder(codec: Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
        part = make(data)
        codec._share(part)
        codec._fill(part, v, depth)
        return part

    return decoder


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
