"""Whatever bytes the submission's process sends in place of an array, the judge reads or refuses them.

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
import pygrader_arrays
import pygrader_wire as wire
import pytest
from local_pair import passed, run_local, write_files

pygrader_arrays.register()

SAMPLES: list[Any] = [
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
WORDS = """<f8 >f8 |O <U1 <U4 <U999999999 |S0 |S9 |b1 <M8[ns] <M8[Y] <M8[999999999Y] <m8 <f2 <c16 <f16 |V3 StringDType nd ns many
rng poly masked matrix recarray Generator RandomState PCG64 MT19937 Philox numpy.sin numpy.float64 numpy.memmap Polynomial x
named poly1d 1e999 nan D T O""".split() + ["", "x" * 50, "\ud800", "\0"]  # noqa: SIM905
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


def _use(value: Any, depth: int = 0) -> None:
    """What a test could do with it."""
    if isinstance(value, list):
        for item in value[:3] if depth < 3 else ():
            _use(item, depth + 1)
        return
    if isinstance(value, np.ndarray) and max(value.shape, default=0) > 10**6:
        return
    uses: list[Callable[[Any], Any]] = [
        repr, str, hash, lambda x: x == x.copy(), lambda x: x + 1, lambda x: x.sum(), lambda x: x.max(), lambda x: x.mean(), lambda x: x[0],
        lambda x: x.copy(), lambda x: x.tolist(), lambda x: x.astype(str), lambda x: x.random(3), lambda x: x.normal(), lambda x: x(3),
        lambda x: np.asarray(x).astype(object), lambda x: np.sort(x), lambda x: wire.Codec().message(x),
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


def _spoiled_values(seeds: range) -> str:
    """Values are sent, spoiled on the way, and read."""
    before, read = _memory_mb(), 0
    for seed in seeds:
        r = random.Random(seed)
        value = r.choice(SAMPLES) if r.random() < 0.8 else [r.choice(SAMPLES), r.choice(SAMPLES)]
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
        _use(got)
    return f"{read} read, {_memory_mb() - before} MB"


def _change(r: random.Random, value: Any) -> None:
    if isinstance(value, np.ndarray) and value.size and value.flags.writeable:
        value[...] = np.roll(value, 1)
        value.flat[r.randrange(value.size)] = value.flat[0]
    elif isinstance(value, list):
        value.append(1)
    elif isinstance(value, np.random.Generator | np.random.RandomState):
        value.random()
    elif isinstance(value, np.poly1d):
        value[1] = 7


def _spoiled_changes(seeds: range) -> str:
    """Two values are shared, one side changes them, and the message about the changes is spoiled."""
    before, read = _memory_mb(), 0
    shared = [sample for sample in SAMPLES if wire.container_kind(type(sample))]
    for seed in seeds:
        r = random.Random(seed)
        here, there = wire.Codec(), wire.Codec()
        values = copy.deepcopy([r.choice(shared), r.choice(shared)])
        tree, raw = _split(here.message(values))
        held = there.unpack(tree | {"raw": raw})
        for value in values:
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
        _use(held)
    return f"{read} read, {_memory_mb() - before} MB"


@pytest.mark.parametrize("spoiled", [_spoiled_values, _spoiled_changes])
def test_spoiled_messages(spoiled: Callable[[range], str]) -> None:
    answer = _in_own_process(lambda: spoiled(range(1500)), 50)
    words = answer.split()
    assert words[1:2] == ["read,"] and int(words[0]) > 100 and int(words[2]) < 150, answer


# ---- a short message must not cost much ---------------------------------------------------------


def _array(shape: list[int], dtype: str, size: int = 0) -> dict[str, Any]:
    return {"s": shape, "d": dtype, "b": [0, size]}


_GENERATOR = _split(wire.Codec().message(np.random.Generator(np.random.MT19937(3))))[0]["v"]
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
}


@pytest.mark.parametrize("name", SHORT)
def test_short_message_costs_little(name: str) -> None:
    value, size = SHORT[name]

    def read() -> str:
        before, started = _memory_mb(), time.perf_counter()
        try:
            wire.Codec().unpack({"v": value, "raw": bytes(size)})
            how = "read"
        except wire.ProtocolError:
            how = "refused"
        return f"{how} {_memory_mb() - before} MB {time.perf_counter() - started:.1f} s"

    answer = _in_own_process(read, 5)
    assert answer.startswith(("read ", "refused ")) and int(answer.split()[1]) < 400, answer


# ---- only plain data has a name -----------------------------------------------------------------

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
    ],
)
def test_names_of_other_classes(tmp_path: Path, name: str, state: str) -> None:
    """The submission may name the classes of numbers and functions such as ``numpy.sin``, nothing else."""
    suite = "import solution\ndef test_kind(): assert solution.table()['kind'](3) == 3\n"
    tests = write_files(tmp_path / "suite", suite, "test_t.py")
    reference = "class Kind:\n    def __new__(cls, x): return x\ndef table(): return {'kind': Kind}\n"
    trial = run_local(write_files(tmp_path / "reference", reference), tests, libraries=("numpy",))
    assert passed(trial) == {"test_kind"}
    program = write_files(tmp_path / "program", f"NAME = {name!r}\n{BY_NAME}")
    report = run_local(program, tests, contract=trial["contract"], libraries=("numpy",))
    assert (report["state"], passed(report)) == (state, {"test_kind"} if state == "ok" else set())
