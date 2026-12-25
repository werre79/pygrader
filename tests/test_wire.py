"""The wire format: values keep their type and identity, and hostile frames are refused."""

from __future__ import annotations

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
        return receiver.unpack(json.loads(sender.message(value)[4:]))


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
    assert type(copy) is type(value) and repr(copy) == repr(value)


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
    wire.send_frame(left, wire.dump({"v": "x" * 1000}) + wire.dump({"v": 2}))
    assert wire.recv_frame(right) == {"v": "x" * 1000}
    assert wire.recv_frame(right) == {"v": 2}


@pytest.mark.parametrize(
    "raw",
    [b"\xff\xff\xff\xff", b"\0\0\0\5hello", b"\0\0\0\2[]", b"\0\0\0\1\xff"],
    ids=["4-GB-frame", "not-json", "not-an-object", "not-text"],
)
def test_hostile_frames(sockets: tuple[socket.socket, socket.socket], raw: bytes) -> None:
    sockets[0].sendall(raw)
    with pytest.raises(wire.ProtocolError):
        wire.recv_frame(sockets[1], time.monotonic() + 1)


def test_a_small_frame_cannot_inflate(sockets: tuple[socket.socket, socket.socket], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wire, "MAX_CONTAINERS", 100)
    raw = b'{"v":[' + b"[]," * 500 + b"[]]}"
    sockets[0].sendall(struct.pack(">I", len(raw)) + raw)
    with pytest.raises(wire.ProtocolError, match="too many containers"):
        wire.recv_frame(sockets[1])


def test_a_slow_drip_does_not_extend_the_deadline(sockets: tuple[socket.socket, socket.socket]) -> None:
    left, right = sockets
    left.sendall(struct.pack(">I", 100) + b"{")
    started = time.monotonic()
    with pytest.raises(wire.DeadlineError):
        wire.recv_frame(right, started + 0.1)
    assert time.monotonic() - started < 1


def test_a_closed_connection(sockets: tuple[socket.socket, socket.socket]) -> None:
    sockets[0].close()
    with pytest.raises(wire.PeerClosedError):
        wire.recv_frame(sockets[1])
