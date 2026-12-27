"""Tables, columns, indexes and dates of pandas as plain data, for the format of ``pygrader_wire``.

Both programs load this file when the task allows pandas. A column goes as the arrays that pandas
keeps for it, see ``pygrader_arrays``, and the rules are the same: the reader checks everything,
and the writer never writes what the reader refuses.
"""

from __future__ import annotations

__builtins__ = dict(vars(__import__("builtins")))  # a test may forbid ``len`` to the submission, not to this file

import datetime
import re
import zoneinfo
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd
import pygrader_arrays as arrays
import pygrader_wire as wire
from pandas.tseries.frequencies import to_offset

_MASKED = {"b": pd.arrays.BooleanArray, "f": pd.arrays.FloatingArray} | dict.fromkeys("iu", pd.arrays.IntegerArray)
_ARRAYS = (
    *(pd.arrays.BooleanArray, pd.arrays.FloatingArray, pd.arrays.IntegerArray, pd.arrays.StringArray),
    *(pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray, pd.arrays.PeriodArray, pd.arrays.IntervalArray),
    *(pd.arrays.Categorical, pd.arrays.SparseArray, pd.arrays.NumpyExtensionArray),
)
_INDEXES = (
    *(pd.Index, pd.RangeIndex, pd.MultiIndex, pd.CategoricalIndex, pd.IntervalIndex),
    *(pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex),
)
_ZONE = re.compile(r"[A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+)*")
_UNIT = re.compile(r"s|ms|us|ns")
_IN_A_TABLE = "biufcO"  # kinds of numpy's arrays that a column may be


# ---- one column ---------------------------------------------------------------------------------


def _write_column(codec: wire.Codec, a: Any, depth: int) -> dict[str, Any]:
    if isinstance(a, np.ndarray):
        return {"k": "numpy", "v": arrays.write(codec, a, depth)}
    if isinstance(a, tuple(_MASKED.values())):
        return {"k": "masked", "v": arrays.write(codec, a._data, depth), "m": arrays.write(codec, a._mask, depth)}
    if isinstance(a, pd.arrays.StringArray):
        texts = [str(x) if isinstance(x, str) else None for x in a._ndarray.tolist()]
        return {"k": "text", "v": texts, "n": int(a.dtype.na_value is pd.NA)}
    if isinstance(a, pd.arrays.NumpyExtensionArray):
        return {"k": "numpy", "v": arrays.write(codec, a._ndarray, depth)}
    if isinstance(a, pd.arrays.DatetimeArray | pd.arrays.TimedeltaArray):
        return {"k": "time", "v": arrays.write(codec, a._ndarray, depth), "z": _write_zone(getattr(a, "tz", None))}
    if isinstance(a, pd.arrays.PeriodArray) and pd.PeriodDtype(a.freqstr) == a.dtype:
        return {"k": "period", "v": arrays.write(codec, a.asi8, depth), "f": a.freqstr}
    if isinstance(a, pd.arrays.IntervalArray):
        ends = [_write_column(codec, end.array, depth) for end in (a.left, a.right)]
        return {"k": "interval", "v": ends, "c": a.closed}
    if isinstance(a, pd.Categorical):
        codes, names = arrays.write(codec, a.codes, depth), _write_index(codec, a.categories, depth, inside=True)
        return {"k": "category", "v": codes, "c": names, "o": int(a.ordered)}
    if isinstance(a, pd.arrays.SparseArray):
        if a.dtype.subtype.itemsize * len(a) > wire.MAX_RAW_BYTES:
            raise wire.NotPlainError(f"value is too large to transfer ({len(a)} numbers)")
        numbers = arrays.write(codec, a.to_dense(), depth)
        return {"k": "sparse", "v": numbers, "f": codec.enc_all([a.fill_value], depth), "c": a.kind}
    raise wire.NotPlainError(f"cannot transfer a column of type {a.dtype}")


def _read_column(codec: wire.Codec, data: dict[str, Any], depth: int) -> Any:
    kind, v = data["k"], data["v"]
    if kind == "text":
        if type(v) is not list or not all(x is None or type(x) is str for x in v):
            raise wire.ProtocolError("malformed texts")
        return pd.array(v, dtype=pd.StringDtype("python", na_value=pd.NA if data["n"] else np.nan))
    if kind == "interval":
        left, right = (_read_column(codec, end, depth) for end in v)
        return pd.arrays.IntervalArray.from_arrays(left, right, closed=data["c"])
    a = _own(codec, v, depth)
    if kind == "numpy":
        return a
    if kind == "masked" and a.dtype.isnative:
        return _MASKED[a.dtype.kind](a, _own(codec, data["m"], depth))
    if kind == "time" and a.dtype.kind == "m":
        return pd.TimedeltaIndex(a).array.copy()
    if kind == "time" and a.dtype.kind == "M":
        moments, zone = pd.DatetimeIndex(a), _read_zone(data["z"])
        return (moments if zone is None else moments.tz_localize("UTC").tz_convert(zone)).array.copy()
    if kind == "period" and a.dtype == np.int64:
        return pd.PeriodIndex.from_ordinals(a, freq=data["f"]).array.copy()
    if kind == "category" and a.dtype.kind == "i":
        names = _read_index(codec, data["c"], depth, inside=True)
        return pd.Categorical.from_codes(a, names, ordered=bool(data["o"]))
    if kind == "sparse":
        with codec.at(wire.KEY):
            (fill,) = codec.dec_all(data["f"], depth)
        return pd.arrays.SparseArray(a, fill_value=fill, kind=data["c"])
    raise wire.ProtocolError("unknown kind of column")


def _own(codec: wire.Codec, data: dict[str, Any], depth: int) -> Any:
    """A row of values that nobody else has."""
    a = arrays.read(codec, data, depth)
    if a.ndim != 1:
        raise wire.ProtocolError("malformed column")
    return a if a.flags.owndata else a.copy()


def _is_same_column(a: Any, b: Any) -> bool:
    """The same type and the same bytes; in a column of objects, the same objects."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return arrays.is_same(a, b)
    if a.dtype != b.dtype:
        return False
    if isinstance(a, pd.Categorical):
        return a.categories.identical(b.categories) and arrays.is_same(a.codes, b.codes)
    if isinstance(a, pd.arrays.IntervalArray):
        return a.left.identical(b.left) and a.right.identical(b.right)
    if isinstance(a, pd.arrays.SparseArray):
        return bool(a.sp_index.equals(b.sp_index)) and arrays.is_same(a.sp_values, b.sp_values)
    if isinstance(a, tuple(_MASKED.values())):
        return arrays.is_same(a._data, b._data) and arrays.is_same(a._mask, b._mask)
    return arrays.is_same(a._ndarray, b._ndarray)


def _write_zone(zone: Any) -> Any:
    if zone is None:
        return None
    if type(zone) is zoneinfo.ZoneInfo and zone.key and _ZONE.fullmatch(zone.key):
        return zone.key
    if type(zone) is datetime.timezone:
        shift, name = zone.utcoffset(None), zone.tzname(None)
        return [shift.days, shift.seconds, shift.microseconds, None if name == str(datetime.timezone(shift)) else name]
    raise wire.NotPlainError(f"cannot transfer the time zone {zone}")


def _read_zone(data: Any) -> Any:
    if data is None:
        return None
    if type(data) is str:
        if not _ZONE.fullmatch(data):
            raise wire.ProtocolError("unknown time zone")
        return zoneinfo.ZoneInfo(data)
    *shift, name = data
    return datetime.timezone(datetime.timedelta(*shift), *(() if name is None else (name,)))


# ---- names of rows and columns ------------------------------------------------------------------


def _write_index(codec: wire.Codec, index: Any, depth: int, *, inside: bool = False) -> dict[str, Any]:
    data = {"n": codec.enc_all(list(index.names), depth)}
    # The length first: it is an error to have more than Python can count, in the reader too.
    if isinstance(index, pd.RangeIndex) and not (len(index) > wire.MAX_CONTAINERS and inside):
        return data | {"r": [index.start, index.stop, index.step]}
    if isinstance(index, pd.MultiIndex):
        levels = [_write_index(codec, level, depth, inside=True) for level in index.levels]
        return data | {"l": levels, "c": [arrays.write(codec, np.asarray(codes), depth) for codes in index.codes]}
    data["v"] = _write_column(codec, index._values, depth)
    freq = index.freq if isinstance(index, pd.DatetimeIndex | pd.TimedeltaIndex) else None
    if freq is not None and _has_name(freq):
        data["f"] = freq.freqstr
    return data


def _has_name(freq: Any) -> bool:
    """``<DateOffset: months=1>`` has none; then the same dates go without the step between them."""
    try:
        return bool(to_offset(freq.freqstr) == freq)
    except ValueError:
        return False


def _read_index(codec: wire.Codec, data: dict[str, Any], depth: int, *, inside: bool = False) -> Any:
    with codec.at(wire.KEY):
        names = codec.dec_all(data["n"], depth)
    if "l" in data:
        levels = [_read_index(codec, level, depth, inside=True) for level in data["l"]]
        codes = [_own(codec, part, depth) for part in data["c"]]
        return pd.MultiIndex(levels=levels, codes=codes, names=names, verify_integrity=True)
    (name,) = names
    if "r" in data:
        index = pd.RangeIndex(*data["r"], name=name)
        if len(index) > wire.MAX_CONTAINERS and inside:  # a few bytes of a message, and gigabytes of names
            raise wire.ProtocolError("index is too long")
        return index
    values = _read_column(codec, data["v"], depth)
    index = pd.Index(values, dtype=values.dtype, name=name)
    return type(index)(index, freq=data["f"], name=name) if "f" in data else index


def _is_same_index(a: Any, b: Any) -> bool:
    """Whether ``b``, a view of ``a``, still tells how it is: only the names and the step can change."""
    return bool(a.is_(b)) and list(a.names) == list(b.names) and getattr(a, "freq", None) == getattr(b, "freq", None)


# ---- tables and columns -------------------------------------------------------------------------


def _has_objects(part: Any) -> bool:
    """Whether a column, an index or an array of pandas may have objects of the submission in it, or lists."""
    if isinstance(part, pd.Index):
        named = any(type(name) not in wire.JSON_SCALARS for name in part.names)
        return named or isinstance(part, pd.MultiIndex) or (type(part) is not pd.RangeIndex and _has_objects(part._values))
    if isinstance(part, np.ndarray):
        return part.dtype.hasobject
    inside = pd.Categorical | pd.arrays.IntervalArray | pd.arrays.SparseArray | pd.arrays.NumpyExtensionArray
    return isinstance(part, inside) and not isinstance(part, pd.arrays.StringArray)


def _in_words(write: Callable[..., Any]) -> Callable[..., Any]:
    """There is no end of what pandas may have in a table; what is not known here fails one test only."""

    def checked(*args: Any) -> Any:
        try:
            return write(*args)
        except (wire.NotPlainError, RecursionError):
            raise
        except Exception as exc:  # noqa: BLE001
            name = type(args[-2]).__name__
            raise wire.NotPlainError(f"cannot transfer an object of type {name} ({type(exc).__name__})") from None

    return checked


class _Tables(wire.Kind):
    """A table or one column of it. A change replaces what is inside, and the object stays the same.

    What is inside is ``_mgr``. A class of the submission may override everything else.
    """

    @_in_words
    def whole(self, codec: wire.Codec, value: Any, depth: int) -> dict[str, Any]:
        data = {"t": "table", "i": [_write_index(codec, axis, depth) for axis in value._mgr.axes]}
        if isinstance(value, pd.Series):
            data |= {"t": "series", "n": codec.enc_all([value._name], depth)}
        return data | {"v": [_write_column(codec, a, depth) for a in _columns_of(value._mgr)]}

    def make(self, codec: wire.Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
        with codec.at(wire.KEY):
            *names, index = (_read_index(codec, axis, depth) for axis in data["i"])
            names += codec.dec_all(data["n"], depth) if data["t"] == "series" else ()
        (name,) = names
        if data["t"] == "series":
            (part,) = v
            column = _checked_column(_read_column(codec, part, depth), index)
            return pd.Series(column, index, name=name, dtype=column.dtype, copy=False)
        columns = []
        for key, part in zip(name, v, strict=True):
            with codec.at(key, wire.ANY):
                columns.append(_checked_column(_read_column(codec, part, depth), index))
        return pd.DataFrame._from_arrays(columns, columns=name, index=index, verify_integrity=False)

    def keep(self, value: Any) -> Any:
        inside = value._mgr.apply("copy", deep=True)
        inside.axes = [axis.view() for axis in value._mgr.axes]
        return inside, value._name if isinstance(value, pd.Series) else None

    def unchanged(self, value: Any, before: Any) -> bool:
        now, (old, name) = value._mgr, before
        if isinstance(value, pd.Series) and value._name is not name and value._name != name:
            return False
        return all(map(_is_same_index, now.axes, old.axes)) and all(_is_same_column(*pair) for pair in _pairs(now, old))

    def has_objects(self, value: Any) -> bool:
        if isinstance(value, pd.Series) and type(value._name) not in wire.JSON_SCALARS:
            return True
        return any(map(_has_objects, (*value._mgr.axes, *(block.values for block in value._mgr.blocks))))

    def refill(self, codec: wire.Codec, value: Any, data: dict[str, Any]) -> None:
        series = isinstance(value, pd.Series)
        if (data["t"] == "series") is not series:
            raise wire.ProtocolError("another table")
        new = self.make(codec, data["v"], data, 1)
        object.__setattr__(value, "_mgr", new._mgr)  # so does pandas itself for ``inplace=True``
        if series:
            object.__setattr__(value, "_name", new._name)


def _columns_of(inside: Any) -> list[Any]:
    if inside.ndim == 1:
        return [inside.blocks[0].values]
    return [inside.iget_values(n) for n in range(len(inside.axes[0]))]


def _pairs(now: Any, old: Any) -> Iterable[tuple[Any, Any]]:
    """The arrays of both side by side; pandas keeps the columns of one type together in one array."""
    if now.ndim == 1 or (
        len(now.blocks) == len(old.blocks)
        and (now.blknos == old.blknos).all()
        and (now.blklocs == old.blklocs).all()
    ):
        return ((a.values, b.values) for a, b in zip(now.blocks, old.blocks, strict=True))
    return zip(_columns_of(now), _columns_of(old), strict=True)


def _checked_column(column: Any, index: Any) -> Any:
    wrong_type = isinstance(column, np.ndarray) and column.dtype.kind not in _IN_A_TABLE
    if wrong_type or len(column) != len(index):
        raise wire.ProtocolError("malformed column")
    return column


class _ArraysOfPandas(wire.Kind):
    """``column.unique()``, ``column.array`` or ``pd.array([1, None])``"""

    @_in_words
    def whole(self, codec: wire.Codec, value: Any, depth: int) -> dict[str, Any]:
        return {"t": "parray", "v": _write_column(codec, value, depth), "r": int(bool(value._readonly))}

    def make(self, codec: wire.Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
        a = _read_column(codec, v, depth)
        a = pd.arrays.NumpyExtensionArray(a) if isinstance(a, np.ndarray) else a
        a._readonly = bool(data["r"])
        return a

    def keep(self, value: Any) -> Any:
        return value.copy(), value._readonly

    def unchanged(self, value: Any, before: Any) -> bool:
        return value._readonly == before[1] and _is_same_column(value, before[0])

    def has_objects(self, value: Any) -> bool:
        return _has_objects(value)

    def refill(self, codec: wire.Codec, value: Any, data: dict[str, Any]) -> None:
        new = self.make(codec, data["v"], data, 1)
        if type(new) is not type(value) or new.dtype != value.dtype or len(new) != len(value):
            raise wire.ProtocolError("another array of pandas")
        value._readonly = False
        value[:] = new
        value._readonly = new._readonly


# ---- dates, missing values and types ------------------------------------------------------------

_GAPS = {"NaT": pd.NaT, "NA": pd.NA}


def _write_moment(tag: str) -> Callable[[wire.Codec, Any, int], dict[str, Any]]:
    return lambda codec, x, depth: {
        "t": tag, "v": x._value, "u": x.unit, "z": _write_zone(getattr(x, "tz", None))
    }  # fmt: skip


def _moment(v: Any, data: dict[str, Any]) -> tuple[int, str]:
    if type(v) is not int or not _UNIT.fullmatch(data["u"]):
        raise wire.ProtocolError("malformed date")
    return v, data["u"]


def _read_timestamp(_codec: wire.Codec, v: Any, data: dict[str, Any], _depth: int) -> Any:
    moment, zone = pd.Timestamp(np.datetime64(*_moment(v, data))), _read_zone(data["z"])
    return moment if zone is None else moment.tz_localize("UTC").tz_convert(zone)


def _read_interval(codec: wire.Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
    with codec.at(wire.KEY):
        left, right = codec.dec_all(v, depth)
    return pd.Interval(left, right, closed=data["c"])


def _write_dtype(_codec: wire.Codec, dtype: Any, _depth: int) -> dict[str, Any]:
    """An empty column of this type."""
    data = _write_column(wire.Codec(), pd.array([], dtype=dtype), 0)
    if _read_dtype(wire.Codec(), data, {}, 0) != dtype:
        raise wire.NotPlainError(f"cannot transfer the type {dtype}")
    return {"t": "pdtype", "v": data}


def _read_dtype(codec: wire.Codec, v: Any, _data: dict[str, Any], depth: int) -> Any:
    a = _read_column(codec, v, depth)
    return (pd.arrays.NumpyExtensionArray(a) if isinstance(a, np.ndarray) else a).dtype


# ---- all together -------------------------------------------------------------------------------


def register() -> None:
    """Add these types to the format, after those of ``pygrader_arrays``."""
    tables = _Tables()
    wire.add_kind("table", [pd.DataFrame], tables)
    wire.add_kind("series", [pd.Series], tables)
    wire.add_kind("parray", _ARRAYS, _ArraysOfPandas())
    wire.add_values(
        "index", _INDEXES, _in_words(lambda codec, x, depth: {"t": "index", "v": _write_index(codec, x, depth)}),
        lambda codec, v, data, depth: _read_index(codec, v, depth),
    )  # fmt: skip
    wire.add_values("stamp", [pd.Timestamp], _write_moment("stamp"), _read_timestamp)
    wire.add_values(
        "span", [pd.Timedelta], _write_moment("span"),
        lambda codec, v, data, depth: pd.Timedelta(np.timedelta64(*_moment(v, data))),
    )  # fmt: skip
    wire.add_values(
        "period", [pd.Period], lambda codec, x, depth: {"t": "period", "v": x.ordinal, "f": x.freqstr},
        lambda codec, v, data, depth: pd.Period(ordinal=v, freq=data["f"]),
    )  # fmt: skip
    wire.add_values(
        "interval", [pd.Interval],
        lambda codec, x, depth: {"t": "interval", "v": codec.enc_all([x.left, x.right], depth), "c": x.closed},
        _read_interval,
    )  # fmt: skip
    wire.add_values(
        "gap", map(type, _GAPS.values()), lambda codec, x, depth: {"t": "gap", "v": "NA" if x is pd.NA else "NaT"},
        lambda codec, v, data, depth: _GAPS[v],
    )  # fmt: skip
    dtypes = [
        value
        for value in vars(pd).values()
        if isinstance(value, type) and issubclass(value, pd.api.extensions.ExtensionDtype)
    ]
    of_numpy = type(pd.arrays.NumpyExtensionArray(np.zeros(0)).dtype)
    wire.add_values("pdtype", [*dtypes, of_numpy], _in_words(_write_dtype), _read_dtype)
    names = type(pd.Index([]).names)
    wire.add_values(
        "names", [names], lambda codec, x, depth: {"t": "names", "v": codec.enc_all(list(x), depth)},
        lambda codec, v, data, depth: names(codec.dec_all(v, depth)),
    )  # fmt: skip
    wire.HOLDERS.update([*_INDEXES, names])
    for cls in (pd.DataFrame, pd.Series, *_INDEXES, pd.Timestamp, pd.Timedelta, pd.Period, pd.Interval, *dtypes):
        wire.share_name(f"pandas.{cls.__name__}", cls)
    for cls in _ARRAYS:
        wire.share_name(f"pandas.arrays.{cls.__name__}", cls)
