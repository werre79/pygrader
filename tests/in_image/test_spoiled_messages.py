"""Whatever bytes the submission's process sends in place of an array or a table, the judge reads or refuses them.

Runs inside the image, see ``test_libraries_integration.py``.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import random
import resource
import signal
import struct
import time
import traceback
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pygrader_answers as answers
import pygrader_libraries as libraries
import pygrader_wire as wire
import pytest
from local_pair import passed, run_local, write_files

libraries.choose(("numpy", "pandas"), (), plots=False)  # as in the judge

ARRAYS: list[Any] = [
    np.arange(12.0).reshape(3, 4),
    np.array([1, 2, 3], "i4"),
    np.array([True, False]),
    np.array(["ab", "c", "ї"]),
    np.array([b"ab", b"c"]),
    np.array(["2020-01-01", "NaT"], "M8[D]"),
    np.array([1, 2], "m8[s]"),
    np.array([1, "a", None], object),
    np.zeros((0, 3)),
    np.array([1 + 2j]),
    np.array([1.5], "g"),
    np.array([(1, 2.0)], [("a", "i4"), ("b", "f8")]),
    np.array(["a", "bb"], np.dtypes.StringDType()),
    np.ma.masked_array([1, 2, 3], [0, 1, 0]),
    np.matrix([[1, 2]]),
    np.random.default_rng(3),
    np.random.Generator(np.random.MT19937(3)),
    np.random.RandomState(3),
    np.poly1d([1, 2.5]),
    np.polynomial.Polynomial([1, 2]),
    np.float32(1.5),
    np.str_("abc"),
    np.dtype([("a", "i4"), ("b", "f8")]),
    [np.float64(x) for x in range(20)],
]
DAYS = pd.date_range("2026-01-01", periods=3)
TABLES: list[Any] = [
    pd.DataFrame({"a": [1, 2, 3], "b": [0.5, None, 2.5], "s": ["x", None, "ї"], "o": [1, "a", None]}),
    pd.DataFrame({"d": DAYS, "z": DAYS.tz_localize("Europe/Kyiv"), "e": DAYS - DAYS[0]}, index=DAYS),
    pd.DataFrame({"i": pd.array([1, None, 3]), "f": pd.array([0.5, None, 1]), "b": pd.array([True, None, False])}),
    pd.DataFrame({"c": pd.Categorical(["b", None, "a"], ordered=True), "p": pd.period_range("2026", periods=3, freq="M")}),
    pd.DataFrame({"v": pd.interval_range(0, 3), "s": pd.arrays.SparseArray([0, 0, 1])}, index=["x", "y", "z"]),
    pd.DataFrame([[1, 2], [3, 4]], columns=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["p", None])),
    pd.Series([1.5, 2.5], index=pd.MultiIndex.from_tuples([("a", 1), (None, 2)]), name=("x", 1)),
    pd.Series(["a", None], dtype="string", name="s"),
    pd.Series([pd.Timestamp("2026", tz="UTC"), pd.NaT]),
    pd.Series([1, 2, 1]).astype("category"),
    pd.array(["a", None]),
    pd.array([1, None]),
    pd.interval_range(pd.Timestamp("2026"), periods=2).array,
    pd.arrays.SparseArray([0.5, np.nan]),
    DAYS,
    pd.date_range("2026", periods=4, freq="W-SUN", tz="Asia/Tokyo", name="d"),
    pd.period_range("2026", periods=2, freq="2h"),
    pd.CategoricalIndex(["a", "b"]),
    pd.RangeIndex(3, name="r"),
    pd.timedelta_range("1h", periods=3),
    pd.Timestamp("2026-01-01T00:00+03:00"),
    pd.Timestamp("2026-01-01", tz="Europe/Kyiv"),
    pd.Timedelta(5, "s"),
    pd.Period("2026Q1"),
    pd.Interval(0, 1.5, closed="both"),
    [pd.NaT, pd.NA],
    pd.CategoricalDtype([1, 2], ordered=True),
    pd.DatetimeTZDtype(tz="Europe/Kyiv"),
]
SAMPLES = {"arrays": ARRAYS, "tables": TABLES}
WORDS = """<f8 >f8 |O <U1 <U4 <U999999999 |S0 |S9 |b1 <M8[ns] <M8[Y] <M8[999999999Y] <m8 <f2 <c16 <f16 |V3 StringDType nd ns many
rng poly masked matrix recarray Generator RandomState PCG64 MT19937 Philox numpy.sin numpy.float64 numpy.memmap Polynomial x
named poly1d 1e999 nan D T O""".split() + ["", "x" * 50, "\ud800", "\0"]  # noqa: SIM905
WORDS += """table series parray index stamp span period interval gap pdtype names numpy masked text time category sparse
D ME W-SUN 2h B C ns 999999999D Q-DEC Y infer both left Europe/Kyiv UTC ../../etc/passwd Europe dateutil/UTC s us block
pandas.DataFrame pandas.read_pickle NA NaT""".split()  # noqa: SIM905
NUMBERS = [0, 1, -1, 2, 3, 7, 255, 2**31 - 1, 2**31, 2**32, 2**62, 2**63 - 1, -(2**63), 2**64, 1e308, -0.0, 0.5, float(2**60)]


def _spots(node: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    yield path
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for key, value in items:
        yield from _spots(value, (*path, key))


def _at(node: Any, path: tuple[Any, ...]) -> Any:
    for key in path:
        node = node[key]
    return node


def _spoil(r: random.Random, tree: Any) -> None:
    for _ in range(r.choice([1, 1, 1, 2, 3])):
        places = [path for path in _spots(tree) if path]
        if not places:
            return
        path = r.choice(places)
        parent, key = _at(tree, path[:-1]), path[-1]
        kind = r.randrange(9)
        if kind == 0 and isinstance(parent, dict):
            del parent[key]
        elif kind == 1:
            parent[key] = r.choice(WORDS)
        elif kind in (2, 3):
            parent[key] = r.choice(NUMBERS)
        elif kind == 4:
            parent[key] = copy.deepcopy(_at(tree, r.choice(places)))
        elif kind == 5:
            same = {"t": "same", "v": r.randrange(9)}
            parent[key] = r.choice([None, True, [], {}, [[]], [None], [0, 0], [-1], {"t": "nd"}, same])
        elif kind == 6 and isinstance(parent, list):
            parent.insert(key, copy.deepcopy(parent[key]))
        elif kind == 7 and isinstance(parent, list):
            del parent[key]
        elif isinstance(parent[key], int) and not isinstance(parent[key], bool):
            parent[key] += r.choice([-1, 1, 8, -8, 1000])


def _split(parts: list[Any]) -> tuple[dict[str, Any], bytearray]:
    size, _ = struct.unpack(">II", parts[0][:8])
    return json.loads(parts[0][8 : 8 + size]), bytearray(b"".join([parts[0][8 + size :], *parts[1:]]))


def _spoil_bytes(r: random.Random, raw: bytearray) -> bytearray:
    if raw and r.random() < 0.5:
        for _ in range(r.choice([1, 2, 20])):
            raw[r.randrange(len(raw))] = r.choice([0, 1, 2, 127, 128, 255, r.randrange(256)])
    if r.random() < 0.1:
        raw = raw[: r.randrange(len(raw) + 1)] if r.random() < 0.5 else raw + bytes(r.randrange(20))
    return raw


def _look(value: Any) -> None:
    """What the judge itself does with every answer. An error here would cost the submission the whole suite."""
    answers.outline(value)
    answers.outline(value, whole=False)
    answers.sketch(value)


def _is_inside_itself(value: Any, outer: tuple[Any, ...] = ()) -> bool:
    if not (isinstance(value, np.ndarray) and value.dtype == object):
        return False
    return any(value is one for one in outer) or any(_is_inside_itself(item, (*outer, value)) for item in value.flat)


def _use(value: Any, depth: int = 0) -> None:
    """What a test could do with it."""
    if isinstance(value, list):
        for item in value[:3] if depth < 3 else ():
            _use(item, depth + 1)
        return
    if max(getattr(value, "shape", ()), default=0) > 10**6:
        return
    if _is_inside_itself(value):  # adding to it ends the process, in plain Python too
        return
    uses: list[Callable[[Any], Any]] = [
        repr, str, hash, lambda x: x == x.copy(), lambda x: x + 1, lambda x: x.sum(), lambda x: x.max(), lambda x: x.mean(), lambda x: x[0],
        lambda x: x.copy(), lambda x: x.tolist(), lambda x: x.astype(str), lambda x: x.random(3), lambda x: x.normal(), lambda x: x(3),
        lambda x: np.asarray(x).astype(object), lambda x: np.sort(x), lambda x: wire.Codec().message(x),
    ]  # fmt: skip
    if type(value).__module__.startswith("pandas"):
        uses += [
            lambda x: x.equals(x), lambda x: x.to_dict(), lambda x: x.sort_index(), lambda x: x.reset_index(), lambda x: x.isna(),
            lambda x: x.unique(), lambda x: x.iloc[-1], lambda x: x.T, lambda x: x.to_string(), lambda x: x.start_time, lambda x: x.array,
        ]  # fmt: skip
    for use in uses:
        with contextlib.suppress(Exception):  # a wrong use of a value is an ordinary error of a test
            use(value)


def _memory_mb() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10


def _in_own_process(work: Callable[[], str], seconds: int) -> str:
    """What ``work`` returns, or how its process ended: only a process of its own has its own peak of memory."""
    here, there = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            signal.alarm(seconds)
            warnings.simplefilter("ignore")
            answer = work()
        except BaseException:  # noqa: BLE001 - for whoever reads the failed test
            answer = traceback.format_exc()
        os.write(there, answer.encode()[-4000:])
        os._exit(0)
    os.close(there)
    with os.fdopen(here, "rb") as pipe:
        answer = pipe.read().decode()
    status = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    return answer if status == 0 else f"its process ended with {status}"


def _spoiled_values(samples: list[Any], seeds: range) -> str:
    """Values are sent, spoiled on the way, and read."""
    before, read = _memory_mb(), 0
    for seed in seeds:
        r = random.Random(seed)
        value = r.choice(samples) if r.random() < 0.8 else [r.choice(samples), r.choice(samples)]
        tree, raw = _split(wire.Codec().message(value))
        if r.random() < 0.75:
            _spoil(r, tree)
        try:
            got = wire.Codec().unpack(json.loads(json.dumps(tree)) | {"raw": _spoil_bytes(r, raw)})
        except wire.ProtocolError:
            continue
        except BaseException as exc:  # noqa: BLE001
            return f"seed {seed}: {type(exc).__name__}: {exc} from {json.dumps(tree)[:500]}"
        read += 1
        _look(got)
        _use(got)
    return f"{read} read, {_memory_mb() - before} MB"


def _change(r: random.Random, value: Any) -> None:
    if isinstance(value, pd.DataFrame):
        value.iloc[0, r.randrange(value.shape[1])] = value.iloc[-1, 0]
        value.columns = [*value.columns[1:], "new"]
    elif isinstance(value, pd.Series):
        value.iloc[0], value.name = value.iloc[-1], "new"
    elif isinstance(value, pd.api.extensions.ExtensionArray):
        value[0] = value[-1]
    elif isinstance(value, np.ndarray) and value.size and value.flags.writeable:
        value[...] = np.roll(value, 1)
        value.flat[r.randrange(value.size)] = value.flat[0]
    elif isinstance(value, list):
        value.append(1)
    elif isinstance(value, np.random.Generator | np.random.RandomState):
        value.random()
    elif isinstance(value, np.poly1d):
        value[1] = 7


def _spoiled_changes(samples: list[Any], seeds: range) -> str:
    """Two values are shared, one side changes them, and the message about the changes is spoiled."""
    before, read = _memory_mb(), 0
    shared = [sample for sample in samples if wire.container_kind(type(sample))]
    for seed in seeds:
        r = random.Random(seed)
        here, there = wire.Codec(), wire.Codec()
        values = copy.deepcopy([r.choice(shared), r.choice(shared)])
        tree, raw = _split(here.message(values))
        held = there.unpack(tree | {"raw": raw})
        for value in values:
            with contextlib.suppress(TypeError, ValueError):  # not every column may have every value
                _change(r, value)
        tree, raw = _split(here.message(None))
        if "m" not in tree:
            continue
        changes = {"m": tree["m"]}
        _spoil(r, changes)
        try:
            there.unpack({"v": None, **json.loads(json.dumps(changes)), "raw": _spoil_bytes(r, raw)})
        except wire.ProtocolError:
            continue
        except BaseException as exc:  # noqa: BLE001
            return f"seed {seed}: {type(exc).__name__}: {exc} from {json.dumps(changes)[:500]}"
        read += 1
        _look(held)
        _use(held)
    return f"{read} read, {_memory_mb() - before} MB"


@pytest.mark.parametrize("samples", SAMPLES)
@pytest.mark.parametrize("spoiled", [_spoiled_values, _spoiled_changes])
def test_spoiled_messages(spoiled: Callable[[list[Any], range], str], samples: str) -> None:
    answer = _in_own_process(lambda: spoiled(SAMPLES[samples], range(1500)), 50)
    words = answer.split()
    assert words[1:2] == ["read,"] and int(words[0]) > 100 and int(words[2]) < 150, answer


# ---- a short message must not cost much ---------------------------------------------------------


def _array(shape: list[int], dtype: str, size: int = 0) -> dict[str, Any]:
    return {"s": shape, "d": dtype, "b": [0, size]}


def _names(size: int) -> dict[str, Any]:
    return {"n": [None], "r": [0, size, 1]}


def _table(column: dict[str, Any], rows: int) -> dict[str, Any]:
    return {"t": "table", "i": [_names(1), _names(rows)], "v": [column]}


def _pool(size: int) -> dict[str, Any]:
    return _GENERATOR | {"v": _GENERATOR["v"] | {"seeds": [3, [], size, 0]}}


_GENERATOR = _split(wire.Codec().message(np.random.Generator(np.random.MT19937(3))))[0]["v"]
_NUMBER = {"k": "numpy", "v": _array([], "<f8", 8)}
_CODES = {"k": "category", "v": _array([1], "|i1", 1), "o": 0}
SHORT: dict[str, tuple[Any, int]] = {  # the value of a message, and how many bytes come beside it
    "letters of no width": ({"t": "nd", "v": _array([10**9], "|S0")}, 0),
    "text of no width": ({"t": "nd", "v": _array([10**9], "<U0")}, 0),
    "rows of no width": ({"t": "nd", "v": _array([10**9, 0], "<f8")}, 0),
    "fields of no width": ({"t": "nd", "v": {"s": [10**9], "f": [["a", _array([10**9, 0], "<f8")]]}}, 0),
    "an array of nothing": ({"t": "nd", "v": {"s": [10**9, 0], "o": []}}, 0),
    "one long text": ({"t": "nd", "v": _array([1], "<U250000000")}, 0),
    "the same bytes again and again": ([{"t": "nd", "v": _array([10**6], "<f8", 8 * 10**6)}] * 1000, 8 * 10**6),
    "a million digits": ({"t": "ns", "v": {"s": [], "g": [["9" * 10**6]]}}, 0),
    "many generators": ([_GENERATOR] * 1500, 0),
    "a generator with a big pool": (_pool(2**31 - 1), 0),
    "a generator with a pool that takes long to mix": (_pool(100_000), 0),
    "a long range": ({"t": "index", "v": _names(2**31 - 1)}, 0),
    "a range longer than Python counts": ({"t": "index", "v": _names(2**70)}, 0),
    "a table with a long range and no columns": ({"t": "table", "i": [_names(0), _names(2**31 - 1)], "v": []}, 0),
    "one number for a long column": (_table(_NUMBER, 2**31 - 1), 8),
    "one item for a long column": (_table({"k": "numpy", "v": _array([1], "<f8", 8)}, 2**31 - 1), 8),
    "one number for a long row": ({"t": "series", "i": [_names(2**31 - 1)], "n": [None], "v": [_NUMBER]}, 8),
    "a table in a column": (_table({"k": "numpy", "v": _array([1, 1], "<f8", 8)}, 1), 8),
    "a day for each nanosecond": (
        {"t": "index", "v": {"n": [None], "v": {"k": "time", "v": _array([2], "<M8[ns]", 16), "z": None}, "f": "ns"}}, 16,
    ),
    "billions of categories": (_table(_CODES | {"c": _names(2**31 - 1)}, 1), 1),
    "many categories in many columns": ([_table(_CODES | {"v": _array([0], "|i1"), "c": _names(500_000)}, 0)] * 2000, 0),
    "billions of levels": ({"t": "index", "v": {"n": [None] * 2, "l": [_names(2**31 - 1)] * 2, "c": [_array([1], "|i1", 1)] * 2}}, 1),
}


@pytest.mark.parametrize("name", SHORT)
def test_short_message_costs_little(name: str) -> None:
    value, size = SHORT[name]

    def read() -> str:
        before, started = _memory_mb(), time.perf_counter()
        try:
            _look(wire.Codec().unpack({"v": value, "raw": bytes(size)}))
            how = "read"
        except wire.ProtocolError:
            how = "refused"
        return f"{how} {_memory_mb() - before} MB {time.perf_counter() - started:.1f} s"

    answer = _in_own_process(read, 5)
    assert answer.startswith(("read ", "refused ")) and int(answer.split()[1]) < 400, answer


# ---- only plain data has a name -----------------------------------------------------------------

PANDAS = ("numpy", "pandas")
BY_NAME = """
import gc, json, struct

def table():
    sock = next(o._sock for o in gc.get_objects() if type(o).__name__ == "StudentSide")
    text = json.dumps({"v": {"t": "dict", "v": [["kind", {"t": "named", "v": NAME}]]}}).encode()
    sock.sendall(struct.pack(">II", len(text), 0) + text)
"""


@pytest.mark.parametrize(
    ("name", "state"),
    [
        ("numpy.float64", "ok"),
        ("subprocess.Popen", "protocol"),
        ("pickle.Unpickler", "protocol"),
        ("unittest.mock._ANY", "protocol"),
        ("builtins.int", "protocol"),
        ("numpy.memmap", "protocol"),
        ("numpy.load", "protocol"),
        ("pandas.Timestamp", "ok"),
        ("pandas.read_pickle", "protocol"),
    ],
)
def test_names_of_other_classes(tmp_path: Path, name: str, state: str) -> None:
    """The submission may name the classes of numbers and functions such as ``numpy.sin``, nothing else."""
    suite = "import solution\ndef test_kind(): assert solution.table()['kind'](3) in (3, pd.Timestamp(3))\n"
    tests = write_files(tmp_path / "suite", f"import pandas as pd\n{suite}", "test_t.py")
    reference = "class Kind:\n    def __new__(cls, x): return x\ndef table(): return {'kind': Kind}\n"
    trial = run_local(write_files(tmp_path / "reference", reference), tests, libraries=PANDAS)
    assert passed(trial) == {"test_kind"}
    program = write_files(tmp_path / "program", f"NAME = {name!r}\n{BY_NAME}")
    report = run_local(program, tests, contract=trial["contract"], libraries=PANDAS)
    assert (report["state"], passed(report)) == (state, {"test_kind"} if state == "ok" else set())
