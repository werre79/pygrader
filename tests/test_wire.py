"""The wire format: values keep their type and identity, and hostile frames are refused."""

from __future__ import annotations

import array
import collections
import datetime
import decimal
import fractions
import json
import math
import pathlib
import socket
import struct
import time
from collections.abc import Iterator
from typing import Any

import pygrader_wire as wire
import pytest


class Ends:
    """Two codecs that exchange messages without a socket."""

    def __init__(self) -> None:
        self.a, self.b = wire.Codec(), wire.Codec()

    def send(self, value: Any, *, back: bool = False) -> Any:
        sender, receiver = (self.b, self.a) if back else (self.a, self.b)
        return receiver.unpack(_message(sender.message(value)))


def _message(parts: list[Any]) -> dict[str, Any]:
    """What ``recv_frame`` makes of a message that ``send_frame`` has sent."""
    frame = b"".join(parts)
    size, _ = struct.unpack(">II", frame[:8])
    return wire.parse(frame[8 : 8 + size], frame[8 + size :])


VALUES = [
    None,
    True,
    0,
    -(2**63),
    2**200,
    1.5,
    -0.0,
    math.inf,
    "текст \U0001f600 \ud800",
    b"\x00\xff",
    bytearray(b"ab"),
    3 + 4j,
    [1, [2.5, None], "x"],
    [True, 1, 1.0],
    (1, (2,), []),
    {1: "a", "b": [2], (3, 4): {5}, None: 0},
    {1, "a", (2, 3)},
    frozenset({1, 2}),
    range(1, 10, 3),
    slice(1, None, 2),
    ...,
    NotImplemented,
    decimal.Decimal("1.10"),
    fractions.Fraction(3, 7),
    datetime.date(2026, 12, 25),
    datetime.time(1, 2, 3),
    datetime.datetime(2026, 12, 25, 1, 2, 3, 4, tzinfo=datetime.UTC),
    datetime.timedelta(days=-1, microseconds=5),
    pathlib.PosixPath("/a/b"),
    collections.OrderedDict([("b", 1), ("a", 2)]),
    collections.Counter("abca"),
    collections.deque([1, 2], maxlen=2),
    collections.defaultdict(list, a=[1]),
    collections.defaultdict(None, a=1),
]


@pytest.mark.parametrize("value", VALUES, ids=repr)
def test_a_value_arrives_with_its_type(value: Any) -> None:
    copy = Ends().send(value)
    assert type(copy) is type(value)
    if type(value) is set:  # a string in it changes the order from run to run
        assert sorted(map(repr, copy)) == sorted(map(repr, value))
    else:
        assert repr(copy) == repr(value)


def test_only_a_plain_default_travels() -> None:
    """``defaultdict(object)`` would answer every key with something true."""
    for factory in (object, lambda: 1):
        copy = Ends().send(collections.defaultdict(factory, a=1))
        assert copy == {"a": 1} and copy.default_factory is None


def test_nan_and_views() -> None:
    ends = Ends()
    assert math.isnan(ends.send(math.nan))
    table = {"a": 1, "b": 2}
    assert ends.send(table.keys()) == table.keys()
    assert list(ends.send(table.values())) == [1, 2]
    assert ends.send(table.items()) == table.items()


def test_a_subclass_travels_as_its_base_without_running_its_code() -> None:
    class Loud(list):
        def __iter__(self) -> Iterator[Any]:
            raise AssertionError("overridden method was called")

    assert Ends().send(Loud([1, 2])) == [1, 2]


def test_containers_keep_their_identity() -> None:
    ends = Ends()
    row = [0, 0]
    grid = ends.send([row, row])
    assert grid[0] is grid[1]
    grid[0][0] = 7  # the receiver changes its copy ...
    assert ends.send(None, back=True) is None  # ... and the next message carries the change
    assert row == [7, 0]
    row.append(8)
    assert ends.send(row) is grid[0] and grid[0] == [7, 0, 8]


@pytest.mark.parametrize(
    ("make", "change"),
    [
        (lambda: {"a": 1}, lambda d: d.update(b=[2])),
        (lambda: {1, 2}, lambda s: s.discard(1)),
        (lambda: collections.deque([1, 2, 3]), lambda q: q.rotate(1)),
        (lambda: bytearray(b"abc"), lambda b: b.reverse()),
        (lambda: collections.Counter("aab"), lambda c: c.subtract("a")),
        (lambda: [3, 1, 2], lambda xs: xs.sort()),
        (lambda: [1, 2], lambda xs: xs.__setitem__(0, True)),
    ],
)
def test_changes_in_place_reach_the_other_side(make: Any, change: Any) -> None:
    ends, original = Ends(), make()
    copy = ends.send(original)
    change(original)
    ends.send(None)
    assert copy == original and repr(copy) == repr(original)


def test_a_dropped_container_is_released_only_after_its_last_change_was_sent() -> None:
    ends = Ends()
    held_by_peer = [1, 2]
    returned = ends.send(held_by_peer, back=True)
    returned.append(3)
    del returned
    assert ends.a.collect() == []  # changed and not sent yet
    ends.send(None)
    assert held_by_peer == [1, 2, 3]
    assert ends.a.collect() == [0]


@pytest.mark.parametrize(
    "message",
    [
        {"v": {"t": "no-such-tag"}},
        {"v": {"no": "tag"}},
        {"v": {"t": ["unhashable"]}},
        {"v": {"t": "int", "v": "zz"}},
        {"v": {"t": "float", "v": "1e999"}},
        {"v": {"t": "range", "v": [1, 2, 0]}},
        {"v": {"t": "dict", "v": [[1]]}},
        {"v": {"t": "set", "v": [[]]}},
        {"v": {"t": "same", "v": 99}},
        {"v": {"t": "same", "v": -1}},
        {"v": {"t": "bytes", "v": "?"}},
        {"v": {"t": "nt", "n": "X", "f": ["a,b=__import__('os')"], "v": [1]}},
        {"v": {"t": "nt", "n": "X", "f": [f"f{i}" for i in range(65)], "v": []}},
        {"v": {"t": "path", "v": 5}},
        {"v": None, "m": [[7777, [1]]]},
        {"v": None, "m": 5},
        {},
    ],
    ids=lambda message: json.dumps(message)[:50],
)
def test_malformed_messages_are_protocol_errors(message: dict[str, Any]) -> None:
    with pytest.raises(wire.ProtocolError):
        wire.Codec().unpack(message)


def test_depth_and_size_are_limited() -> None:
    nested: Any = []
    for _ in range(200):
        nested = [nested]
    with pytest.raises(wire.NotPlainError, match="nested too deeply"):
        wire.Codec().message(nested)
    with pytest.raises(wire.ProtocolError, match="nested too deeply"):
        wire.Codec().unpack({"v": nested})
    with pytest.raises(wire.NotPlainError, match="too many nested containers"):
        wire.Codec().message([[] for _ in range(wire.MAX_CONTAINERS + 1)])
    with pytest.raises(wire.NotPlainError, match="too large"):
        wire.Codec().message("x" * wire.MAX_FRAME_BYTES)
    with pytest.raises(wire.NotPlainError, match=r"too large to transfer \(33554435 bytes\)"):
        wire.dump({}, [bytes(wire.MAX_RAW_BYTES), b"x"])


def test_a_value_that_cannot_be_sent_leaves_the_table_as_it_was() -> None:
    ends = Ends()
    first = [1]
    copy = ends.send(first)
    with pytest.raises(wire.NotPlainError):
        ends.a.message([[2], object()])
    first.append(2)
    second = ends.send([first])
    assert second[0] is copy and copy == [1, 2]


@pytest.fixture
def sockets() -> Iterator[tuple[socket.socket, socket.socket]]:
    left, right = socket.socketpair()
    with left, right:
        yield left, right


def test_frames_travel_whole(sockets: tuple[socket.socket, socket.socket]) -> None:
    left, right = sockets
    wire.send_frame(left, wire.dump({"v": "x" * 1000}, [b"ab", b"c"]) + wire.dump({"v": 2}))
    assert wire.recv_frame(right) == {"v": "x" * 1000, "raw": b"abc"}
    assert wire.recv_frame(right) == {"v": 2, "raw": b""}


@pytest.mark.parametrize(
    ("size", "raw_size", "text"),
    [
        (2**32 - 1, 0, b""),
        (2, 2**32 - 1, b"{}"),
        (5, 0, b"hello"),
        (2, 0, b"[]"),
        (1, 0, b"\xff"),
    ],
    ids=["4-GB-frame", "4-GB-beside-it", "not-json", "not-an-object", "not-text"],
)
def test_hostile_frames(sockets: tuple[socket.socket, socket.socket], size: int, raw_size: int, text: bytes) -> None:
    sockets[0].sendall(struct.pack(">II", size, raw_size) + text)
    with pytest.raises(wire.ProtocolError):
        wire.recv_frame(sockets[1], time.monotonic() + 1)


def test_a_small_frame_cannot_inflate(sockets: tuple[socket.socket, socket.socket], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wire, "MAX_CONTAINERS", 100)
    raw = b'{"v":[' + b"[]," * 500 + b"[]]}"
    sockets[0].sendall(struct.pack(">II", len(raw), 0) + raw)
    with pytest.raises(wire.ProtocolError, match="too many containers"):
        wire.recv_frame(sockets[1])


def test_a_slow_drip_does_not_extend_the_deadline(sockets: tuple[socket.socket, socket.socket]) -> None:
    left, right = sockets
    left.sendall(struct.pack(">II", 100, 0) + b"{")
    started = time.monotonic()
    with pytest.raises(wire.DeadlineError):
        wire.recv_frame(right, started + 0.1)
    assert time.monotonic() - started < 1


def test_a_closed_connection(sockets: tuple[socket.socket, socket.socket]) -> None:
    sockets[0].close()
    with pytest.raises(wire.PeerClosedError):
        wire.recv_frame(sockets[1])


# ---- values of a library ------------------------------------------------------------------------


class Numbers(wire.Kind):
    """``array.array``, added to the format as ``pygrader_arrays`` adds the arrays of numpy."""

    def whole(self, codec: wire.Codec, value: Any, depth: int) -> dict[str, Any]:
        return {"t": "numbers", "v": codec.put(value.tobytes())}

    def make(self, codec: wire.Codec, v: Any, data: dict[str, Any], depth: int) -> Any:
        return array.array("d", bytes(codec.take(v)))

    def keep(self, value: Any) -> Any:
        return value[:]

    def unchanged(self, value: Any, before: Any) -> bool:
        return value == before

    def is_another(self, value: Any, before: Any) -> bool:
        return len(value) > 10

    def refill(self, codec: wire.Codec, value: Any, data: dict[str, Any]) -> None:
        value[:] = self.make(codec, data["v"], data, 1)


@pytest.fixture
def numbers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("KINDS", "_ENCODERS", "_DECODERS", "PLAIN_NAMES"):
        monkeypatch.setattr(wire, name, getattr(wire, name).copy())
    wire.container_kind.cache_clear()
    wire.add_kind("numbers", [array.array], Numbers())
    yield
    wire.container_kind.cache_clear()


@pytest.mark.usefixtures("numbers")
def test_a_kind_of_a_library_is_shared_like_a_list() -> None:
    ends, row = Ends(), array.array("d", [1, 2])
    pair = ends.send([row, row, [row]])
    assert pair[0] == row and pair[0] is pair[1] is pair[2][0] and pair[0] is not row
    pair[0].append(3)
    assert ends.send(None, back=True) is None and list(row) == [1, 2, 3]
    row[0] = 9
    assert ends.send((row, [])) == (row, []) and list(pair[0]) == [9, 2, 3]
    assert "buffer_info" in wire.PLAIN_NAMES


@pytest.mark.usefixtures("numbers")
def test_a_change_that_the_other_side_cannot_repeat_makes_a_new_value() -> None:
    """Each side goes on with a value of its own, and nothing else in the message is lost."""
    ends, row, other = Ends(), array.array("d", [1]), [1]
    copy, others = ends.send((row, other))
    row.extend([2] * 20)
    other.append(2)
    again = ends.send(row)
    assert again == row and again is not copy and list(copy) == [1] and others == [1, 2]
    copy.append(5)
    assert ends.send(again, back=True) is row and list(row) == [1] + [2] * 20
    assert list(ends.send(copy, back=True)) == [1, 5]


@pytest.mark.usefixtures("numbers")
def test_a_subclass_of_a_library_class_travels_as_its_base() -> None:
    class Mine(array.array):
        pass

    assert type(Ends().send(Mine("d", [1]))) is array.array
    assert type(wire.base_value(Mine("d", [1]))) is array.array


@pytest.mark.usefixtures("numbers")
def test_small_values_go_in_one_piece_and_big_ones_uncopied() -> None:
    parts = wire.Codec().message([array.array("d", [n]) for n in range(1000)] + [array.array("d", bytes(8 * 10**5))])
    assert len(parts) == 3 and [len(part) for part in parts[1:]] == [8000, 8 * 10**5]


@pytest.mark.usefixtures("numbers")
def test_a_value_outside_a_message_is_text() -> None:
    """Such as a default value of a function, or an argument of an exception."""
    data = json.loads(json.dumps(wire.Codec()._enc([array.array("d", [1.5])], 0)))
    assert wire.Codec().unpack({"v": data}) == [array.array("d", [1.5])]


@pytest.mark.usefixtures("numbers")
@pytest.mark.parametrize(
    "places",
    [
        [[0, 17]],
        [[9, 8]],
        [[-8, 8]],
        [[0, -1]],
        [["0", 8]],
        [[0.0, 8]],
        [[0]],
        [None],
        [5],
        ["?"],
        [[0, 7]],
        [[0, 16], [0, 8]],
    ],
    ids=repr,
)
def test_bytes_are_where_the_message_says(places: list[Any]) -> None:
    """The last one uses the same bytes twice: a short message could ask for gigabytes."""
    values = [{"t": "numbers", "v": place} for place in places]
    with pytest.raises(wire.ProtocolError):
        wire.Codec().unpack({"v": values, "raw": bytes(16)})


@pytest.mark.usefixtures("numbers")
@pytest.mark.parametrize("error", [MemoryError, RuntimeError, AssertionError, OSError])
def test_any_error_of_a_library_is_an_error_of_the_peer(error: type[Exception], monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: Any) -> None:
        raise error

    ends, row = Ends(), array.array("d", [1])
    ends.send(row)
    row.append(2)
    monkeypatch.setattr(Numbers, "make", fail)
    with pytest.raises(wire.ProtocolError):
        ends.send(None)  # a change in what is shared
    with pytest.raises(wire.ProtocolError):
        Ends().send(array.array("d", [1]))


def test_only_what_was_given_a_name_comes_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wire, "NAMED", {})
    monkeypatch.setattr(wire, "NAMES", {})
    wire.share_name("math.sqrt", math.sqrt)
    assert wire.Codec().unpack({"v": {"t": "named", "v": "math.sqrt"}}) is math.sqrt
    assert wire.NAMES == {id(math.sqrt): "math.sqrt"}
    for name in ("subprocess.Popen", "math.sin", "", None, ["math.sqrt"]):
        with pytest.raises(wire.ProtocolError):
            wire.Codec().unpack({"v": {"t": "named", "v": name}})
