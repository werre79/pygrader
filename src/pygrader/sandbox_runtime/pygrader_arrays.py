"""Arrays, numbers and polynomials of numpy as plain data, for the format of ``pygrader_wire``.

Both programs load this file when the task allows numpy. What arrives from the submission is built
of raw bytes and a type from a fixed list, never by unpickling. Two rules hold for every value: the
reader checks it before it takes any memory, and the writer never writes what the reader refuses.
"""

from __future__ import annotations

__builtins__ = dict(vars(__import__("builtins")))  # a test may forbid ``len`` to the submission, not to this file

import base64
import contextlib
import json
import math
import re
from typing import Any

import numpy as np
import pygrader_wire as wire
from numpy import polynomial

# Types that are nothing but bytes. Arrays of the others go by their fields, objects or texts.
_BYTES = (
    r"[<>|](?:b1|[iu][1248]|f[248]|c(?:8|16)|[SU][1-9][0-9]{0,8}"
    r"|[mM]8(?:\[[0-9]{0,9}(?:Y|M|W|D|h|m|s|ms|us|ns|ps|fs|as)\])?)"
)
_OF_ARRAY = re.compile(_BYTES)
_OF_DTYPE = re.compile(rf"{_BYTES}|[<>](?:f16|c32)|[<>|][SU]0|\|O|\|V[0-9]{{1,9}}")
_LONG_NUMBER = re.compile(r"-?(?:nan|inf|[0-9]\.[0-9]{0,40}e[+-][0-9]{1,5})")
_LAST_LETTER = 0x10FFFF
_SMALL = 4096  # bytes that are compared quicker as ``bytes``
_PACKED = "biufc"  # kinds of numbers; times of one class may have different units
_BIT_GENERATORS = ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64")


# ---- what is inside an array --------------------------------------------------------------------


def write(codec: wire.Codec, a: Any, depth: int) -> dict[str, Any]:
    """The shape of an array and its bytes, or its fields, objects or texts one by one."""
    dtype, data = a.dtype, {"s": list(a.shape)}
    if a.nbytes > wire.MAX_RAW_BYTES:  # before any copy: ``np.broadcast_to`` makes terabytes of nothing
        raise wire.NotPlainError(f"value is too large to transfer ({a.nbytes} bytes)")
    if dtype.names is not None and dtype.itemsize:
        return data | {"f": [[name, write(codec, a[name], depth)] for name in dtype.names]}
    if dtype.kind == "O":
        return data | {"o": codec.enc_all(a.reshape(-1).tolist(), depth)}
    if dtype.kind == "T" and dtype == np.dtypes.StringDType():
        return data | {"x": a.reshape(-1).tolist()}
    if dtype.char in "gG":  # 80 bits, and what is in the other bytes nobody knows
        parts = (a.real, a.imag) if dtype.char == "G" else (a,)
        return data | {"g": [[np.format_float_scientific(x) for x in part.reshape(-1)] for part in parts]}
    if not _OF_ARRAY.fullmatch(dtype.str) or _has_wrong_letters(a):
        raise wire.NotPlainError(f"cannot transfer an array of type {dtype}")
    return data | {"d": dtype.str, "b": codec.put(_bytes_of(a).data if a.size else b"")}


def read(codec: wire.Codec, data: dict[str, Any], depth: int) -> Any:
    shape = tuple(data["s"])
    if not all(type(n) is int and n >= 0 for n in shape):
        raise wire.ProtocolError("malformed shape")
    if "f" in data:
        return _read_fields([(name, read(codec, part, depth)) for name, part in data["f"]], shape)
    if "o" in data:
        items = codec.dec_all(data["o"], depth)
        return np.fromiter(items, object, len(items)).reshape(shape)
    if "x" in data:
        if type(data["x"]) is not list or not all(type(text) is str for text in data["x"]):
            raise wire.ProtocolError("malformed texts")
        return np.array(data["x"], np.dtypes.StringDType()).reshape(shape)
    if "g" in data:
        parts = [np.array(list(map(_long_number, part)), np.longdouble).reshape(shape) for part in data["g"]]
        if len(parts) == 1:
            return parts[0]
        both = np.empty(shape, np.clongdouble)
        both.real, both.imag = parts
        return both
    dtype = _dtype(data["d"], _OF_ARRAY)
    raw = codec.take(data["b"])
    if len(raw) != math.prod(shape) * dtype.itemsize:
        raise wire.ProtocolError("array without its data")
    if not len(raw):
        return np.empty(shape, dtype)
    if dtype.kind == "b":  # a byte that is neither 0 nor 1 would be true and count as many
        return (np.frombuffer(raw, np.uint8) != 0).reshape(shape)
    a = np.frombuffer(raw, dtype).reshape(shape)
    if _has_wrong_letters(a):
        raise wire.ProtocolError("text with an impossible letter")
    return a


def _read_fields(fields: list[tuple[Any, Any]], shape: tuple[int, ...]) -> Any:
    if not all(type(name) is str and part.shape[: len(shape)] == shape for name, part in fields):
        raise wire.ProtocolError("malformed fields")
    dtype = np.dtype([(name, part.dtype, part.shape[len(shape) :]) for name, part in fields])
    if not dtype.itemsize:
        raise wire.ProtocolError("fields without data")
    a = np.empty(shape, dtype)
    for name, part in fields:
        a[name] = part
    return a


def _dtype(text: Any, known: re.Pattern[str]) -> Any:
    if not known.fullmatch(text):
        raise wire.ProtocolError("unknown array type")
    return np.dtype(text)


def _long_number(text: Any) -> Any:
    if not _LONG_NUMBER.fullmatch(text):
        raise wire.ProtocolError("malformed number")
    return np.longdouble(text)


def _bytes_of(a: Any) -> Any:
    """The array as bytes; it is a copy only when they do not lie one after another."""
    return np.ascontiguousarray(a).reshape(-1).view(np.uint8)


def _has_wrong_letters(a: Any) -> bool:
    if a.dtype.kind != "U" or not a.size:
        return False
    return bool(np.ascontiguousarray(a).reshape(-1).view(f"{a.dtype.byteorder}u4").max() > _LAST_LETTER)


def is_same(a: Any, b: Any) -> bool:
    """The same type, shape and bytes; in an array of objects, the same objects."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.names is not None:
        return all(is_same(a[name], b[name]) for name in a.dtype.names)
    if a.dtype.kind == "T":
        return a.tolist() == b.tolist()
    if a.nbytes <= _SMALL or a.dtype.kind == "O":
        return a.tobytes() == b.tobytes()
    return bool((_bytes_of(a) == _bytes_of(b)).all())


# ---- arrays -------------------------------------------------------------------------------------


class _Arrays(wire.Kind):
    """Shared like a list: a change on one side shows on the other."""

    def whole(self, codec: wire.Codec, value: Any, depth: int) -> dict[str, Any]:
        data = {"t": "nd", "v": write(codec, np.asarray(value), depth)}
        if isinstance(value, np.ma.MaskedArray):
            mask, fill = np.ma.getmask(value), np.array(value.fill_value, value.dtype)
            data |= {"c": "masked", "f": write(codec, fill, depth), "h": int(value.hardmask)}
            data["m"] = None if mask is np.ma.nomask else write(codec, mask, depth)
        elif isinstance(value, np.recarray):
            data["c"] = "recarray"
        elif isinstance(value, np.matrix) and value.ndim == 2:
            data["c"] = "matrix"
        if not value.flags.writeable:
            data["r"] = 1
        if not (value.flags.owndata or (_can_be_unlocked(value) and "r" in data)):
            data["w"] = 1
        return data

    def make(self, codec: wire.Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
        a = read(codec, v, depth)
        a = a if a.flags.owndata else a.copy()
        kind = data.get("c")
        if kind == "masked":
            fill = read(codec, data["f"], depth)
            mask = np.ma.nomask if data["m"] is None else read(codec, data["m"], depth).copy()
            a = np.ma.MaskedArray(a, mask, fill_value=fill[()], hard_mask=bool(data["h"]))
        elif kind == "recarray":
            a = a.view(np.recarray)
        elif kind == "matrix" and a.ndim == 2:
            a = a.view(np.matrix)
        elif kind is not None:
            raise wire.ProtocolError("unknown kind of array")
        if "r" in data:
            a.flags.writeable = False
        # A part of another array, such as ``x[1:]``, cannot get another size, or be made writable
        # when the other one is not. So does a view of the copy.
        return a.view() if "w" in data else a

    def keep(self, value: Any) -> Any:
        copy = wire.container_kind(type(value)).copy(value)
        copy.flags.writeable = value.flags.writeable
        return copy

    def unchanged(self, value: Any, before: Any) -> bool:
        if value.flags.writeable != before.flags.writeable or not is_same(np.asarray(value), np.asarray(before)):
            return False
        return not isinstance(value, np.ma.MaskedArray) or (
            value.hardmask == before.hardmask
            and is_same(np.ma.getmaskarray(value), np.ma.getmaskarray(before))
            and is_same(*(np.array(x.fill_value, x.dtype) for x in (value, before)))
        )

    def is_another(self, value: Any, before: Any) -> bool:
        """After ``a.resize(9)``. To do the same to the other array could free the memory of its slices."""
        return value.size != before.size or value.dtype != before.dtype

    def has_objects(self, value: Any) -> bool:
        return value.dtype.hasobject

    def refill(self, codec: wire.Codec, value: Any, data: dict[str, Any]) -> None:
        new = self.make(codec, data["v"], data, 1)
        masked = isinstance(value, np.ma.MaskedArray)
        if masked is not isinstance(new, np.ma.MaskedArray) or new.size != value.size:
            raise wire.ProtocolError("another array")
        if not value.flags.writeable:
            value.flags.writeable = True
        if new.shape != value.shape:
            with contextlib.suppress(AttributeError):  # ``x.T`` cannot become one row; its copy could
                value._set_shape(new.shape)
                if masked and np.ma.getmask(value) is not np.ma.nomask:
                    np.ma.getmask(value)._set_shape(new.shape)
        # Not ``value[...] = new``: a masked array has rules of its own for that.
        np.ndarray.view(value, np.ndarray)[...] = np.asarray(new).reshape(value.shape)
        if masked:
            value.soften_mask()
            if any(np.ma.getmask(x) is not np.ma.nomask for x in (value, new)):
                value.mask = np.ma.getmaskarray(new).reshape(value.shape)
            value.fill_value = new.fill_value
            if new.hardmask:
                value.harden_mask()
        value.flags.writeable = new.flags.writeable


def _can_be_unlocked(a: Any) -> bool:
    try:
        np.ndarray.view(a, np.ndarray).flags.writeable = True
    except ValueError:
        return False
    return True


# ---- numbers and types --------------------------------------------------------------------------


def _write_number(codec: wire.Codec, x: Any, depth: int) -> dict[str, Any]:
    if type(x) is np.int64 or (type(x) is np.float64 and math.isfinite(x)):
        return {"t": "ns", "v": x.item()}  # most of them, and five times quicker
    data = {"t": "ns", "v": write(codec, np.asarray(x), depth)}
    return data | {"c": "record"} if isinstance(x, np.record) else data


def _read_number(codec: wire.Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
    if type(v) is float:
        return np.float64(v)
    if type(v) is int:
        return np.int64(v)
    a = read(codec, v, depth)
    if a.ndim or a.dtype.kind == "O":  # an object would come here without a check of its place
        raise wire.ProtocolError("not a number")
    return a.view(np.recarray)[()] if "c" in data else a[()]


def _pack(codec: wire.Codec, values: list[Any]) -> dict[str, Any]:
    """``ys.append(ys[-1] + h * f(x))`` makes a list of thousands of these numbers."""
    return {"t": "many", "v": write(codec, np.array(values), 0)}


def _unpack(codec: wire.Codec, v: Any, _data: dict[str, Any], depth: int) -> list[Any]:
    a = read(codec, v, depth)
    if a.ndim != 1 or a.dtype.kind not in _PACKED:
        raise wire.ProtocolError("malformed list of numbers")
    return list(a)


def _write_dtype(_codec: wire.Codec, dtype: Any, _depth: int) -> dict[str, Any]:
    data = _parts_of_dtype(dtype)
    try:
        same = _read_dtype(data) == dtype
    except wire.ProtocolError:
        same = False
    if not same:  # it says more than a list of its fields, such as their places in memory
        raise wire.NotPlainError(f"cannot transfer the type {dtype}")
    return {"t": "dt", "v": data}


def _parts_of_dtype(dtype: Any) -> Any:
    if dtype.subdtype is not None:
        return {"of": _parts_of_dtype(dtype.base), "s": list(dtype.shape)}
    if dtype.names is not None:
        return {"f": [[name, _parts_of_dtype(dtype[name])] for name in dtype.names]}
    return "StringDType" if dtype == np.dtypes.StringDType() else dtype.str


def _read_dtype(data: Any, depth: int = 0) -> Any:
    if depth > 8:
        raise wire.ProtocolError("type is nested too deeply")
    if type(data) is str:
        return np.dtypes.StringDType() if data == "StringDType" else _dtype(data, _OF_DTYPE)
    if "of" in data:
        return np.dtype((_read_dtype(data["of"], depth + 1), tuple(data["s"])))
    return np.dtype([(str(name), _read_dtype(part, depth + 1)) for name, part in data["f"]])


# ---- random generators --------------------------------------------------------------------------


_MAX_POOL = 64  # numbers, usually 4; numpy mixes each of them with all the others


class _Random(wire.Kind):
    """Both sides go on from the same state, so they get the same numbers as in one process."""

    def whole(self, codec: wire.Codec, value: Any, depth: int) -> dict[str, Any]:
        state = self._state(value)
        if state["bit_generator"] not in _BIT_GENERATORS:
            raise wire.NotPlainError(f"cannot transfer a random generator of type {state['bit_generator']}")
        if state["seeds"] and state["seeds"][2] > _MAX_POOL:
            raise wire.NotPlainError("cannot transfer a random generator with so big a pool of its seeds")
        return {"t": "rng", "v": state, "c": "new" if isinstance(value, np.random.Generator) else "old"}

    def make(self, codec: wire.Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
        if v["bit_generator"] not in _BIT_GENERATORS:
            raise wire.ProtocolError("unknown random generator")
        entropy, key, size, children = v["seeds"] or (0, (), 4, 0)
        if size > _MAX_POOL:
            raise wire.ProtocolError("pool of seeds is too big")
        seeds = np.random.SeedSequence(
            entropy, spawn_key=tuple(key), pool_size=size, n_children_spawned=children
        )
        bits = getattr(np.random, v["bit_generator"])(seeds)
        value = (np.random.Generator if data["c"] == "new" else np.random.RandomState)(bits)
        self._set(value, v)
        return value

    def keep(self, value: Any) -> str:
        return json.dumps(self._state(value))

    def unchanged(self, value: Any, before: str) -> bool:
        return self.keep(value) == before

    def refill(self, codec: wire.Codec, value: Any, data: dict[str, Any]) -> None:
        self._set(value, data["v"])
        seeds = self._bits(value).seed_seq
        if data["v"]["seeds"] is not None and isinstance(seeds, np.random.SeedSequence):
            spawned = data["v"]["seeds"][3] - seeds.n_children_spawned
            if not 0 <= spawned <= 100_000:
                raise wire.ProtocolError("another random generator")
            seeds.spawn(spawned)  # they are of no use here, but the next ones have to be new

    @staticmethod
    def _bits(value: Any) -> Any:
        return value.bit_generator if isinstance(value, np.random.Generator) else value._bit_generator

    def _state(self, value: Any) -> dict[str, Any]:
        bits, seeds = self._bits(value), None
        if isinstance(bits.seed_seq, np.random.SeedSequence):
            s = bits.seed_seq
            seeds = [s.entropy, list(s.spawn_key), s.pool_size, s.n_children_spawned]
        state = bits.state if isinstance(value, np.random.Generator) else value.get_state(legacy=False)
        return _as_json(state | {"seeds": seeds})

    @staticmethod
    def _set(value: Any, state: dict[str, Any]) -> None:
        if isinstance(value, np.random.Generator):
            value.bit_generator.state = state
        else:
            value.set_state(state)


def _as_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _as_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return list(map(_as_json, value))
    return value.tolist() if isinstance(value, np.ndarray | np.generic) else value


# ---- polynomials --------------------------------------------------------------------------------

_POLYNOMIALS: dict[str, Any] = {
    cls.__name__: cls
    for cls in (
        np.poly1d, polynomial.Polynomial, polynomial.Chebyshev, polynomial.Legendre, polynomial.Laguerre,
        polynomial.Hermite, polynomial.HermiteE,
    )
}  # fmt: skip


class _Polynomials(wire.Kind):
    """A polynomial is its coefficients. Whoever has them counts with it alone."""

    @staticmethod
    def _parts(value: Any) -> tuple[list[Any], str]:
        if isinstance(value, np.poly1d):
            return [np.asarray(value.coeffs)], value.variable
        return [np.asarray(a) for a in (value.coef, value.domain, value.window)], value.symbol

    def whole(self, codec: wire.Codec, value: Any, depth: int) -> dict[str, Any]:
        name = wire.container_kind(type(value)).__name__
        arrays, letter = self._parts(value)
        return {"t": "poly", "c": name, "v": [write(codec, a, depth) for a in arrays], "x": letter}

    def make(self, codec: wire.Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
        value = object.__new__(_POLYNOMIALS[data["c"]])
        self.refill(codec, value, data)
        return value

    def keep(self, value: Any) -> Any:
        arrays, letter = self._parts(value)
        return [a.copy() for a in arrays], letter

    def unchanged(self, value: Any, before: Any) -> bool:
        arrays, letter = self._parts(value)
        return letter == before[1] and all(map(is_same, arrays, before[0]))

    def has_objects(self, value: Any) -> bool:
        return any(a.dtype.hasobject for a in self._parts(value)[0])

    def refill(self, codec: wire.Codec, value: Any, data: dict[str, Any]) -> None:
        cls = wire.container_kind(type(value))
        if _POLYNOMIALS[data["c"]] is not cls or type(data["x"]) is not str:
            raise wire.ProtocolError("another polynomial")
        arrays = [read(codec, a, 1).copy() for a in data["v"]]
        if cls is np.poly1d:
            cls.__init__(value, *arrays, variable=data["x"])
            vars(value)["coeffs"] = arrays[0]  # with the zeros at the start, which ``p[2] = 0`` leaves
        else:
            cls.__init__(value, *arrays, symbol=data["x"])


# ---- all together -------------------------------------------------------------------------------


def register() -> None:
    """Add these types to the format. Both programs do it before their first message."""
    numbers = {*np.sctypeDict.values(), np.record} - {np.object_, np.str_, np.bytes_}
    wire.add_kind("nd", [np.ndarray, np.matrix, np.recarray, np.ma.MaskedArray], _Arrays())
    wire.add_kind("rng", [np.random.Generator, np.random.RandomState], _Random())
    wire.add_kind("poly", _POLYNOMIALS.values(), _Polynomials())
    wire.add_values("ns", numbers, _write_number, _read_number)
    wire.add_values("many", (), _write_number, _unpack)
    wire.PACKED.update((cls, _pack) for cls in numbers if np.dtype(cls).kind in _PACKED)
    wire.add_values(
        "nstr", [np.str_], lambda codec, x, depth: {"t": "nstr", "v": str(x)}, lambda codec, v, data, depth: np.str_(v)
    )
    wire.add_values(
        "nbytes",
        [np.bytes_],
        lambda codec, x, depth: {"t": "nbytes", "v": base64.b64encode(x).decode("ascii")},
        lambda codec, v, data, depth: np.bytes_(base64.b64decode(v, validate=True)),
    )
    wire.add_values(
        "masked", [type(np.ma.masked)], lambda codec, x, depth: {"t": "masked", "v": 0},
        lambda codec, v, data, depth: np.ma.masked,
    )  # fmt: skip
    dtypes = [cls for name, cls in vars(np.dtypes).items() if name.endswith("DType")]
    wire.add_values("dt", dtypes, _write_dtype, lambda codec, v, data, depth: _read_dtype(v))
    # Never ``numpy.memmap``, which opens files, or ``numpy.load``.
    for name, value in vars(np).items():
        if isinstance(value, np.ufunc) or (isinstance(value, type) and issubclass(value, np.generic)):
            wire.share_name(f"numpy.{name}", value)
    for cls in (np.ndarray, np.matrix, np.recarray, np.ma.MaskedArray, np.random.Generator, np.random.RandomState,
                *_POLYNOMIALS.values()):  # fmt: skip
        wire.share_name(f"numpy.{cls.__name__}", cls)
