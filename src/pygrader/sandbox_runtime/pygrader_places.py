"""Where each value comes to the tests, and what the reference solution has there. Only the judge uses it.

``StudentPeer`` of ``pygrader_judge.py`` reads every message through ``Places``: for each item of a
value it knows the place in the tests and the exact way to it. The contract of the reference
solution tells whether an object is trusted there, and ``pygrader_answers.py`` whether an answer may
be empty.

A list, a dict or an array is sent once and shared from then on. When it comes again, perhaps by
another way, the message has only its number, and what is inside is judged again for the new place:
the same list may be right in ``solution.items()`` and wrong in ``solution.prices()``.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import io
import itertools
import numbers
import re
import types
from collections.abc import Callable, Collection, Generator, Iterable, Iterator
from itertools import chain  # by name: a test may replace ``itertools.chain``
from typing import Any

import pygrader_libraries as libraries
import pygrader_wire as wire
from pygrader_proxies import (
    ModuleName,
    StudentIterator,
    Unexpected,
    is_remote,
    items_of,
    key_text,
)

MAX_ROUTES = 8  # ways to one object: ``best()[0]`` and ``best().student`` of a namedtuple, ...
MAX_ROUTE_CHARS = 200
MAX_RECORDED_ROUTES = 20_000
MAX_LOOKS = 200_000  # in one message; after so many a list is looked at once and not for every way to it
MAX_KEPT = 16  # numbers in one list or tuple whose way is remembered

_NOT_DATA = frozenset(  # tags of ``decode_other``
    ("ref", "mod", "own", "type", "exc", "err", "ntclass", "inherited", "named")
)
_INDEX = re.compile(r"\[[^]]*]")


class _Look:
    """What was found in a shared list for one place: the next time it is enough to see that nothing has changed.

    Tests write ``game.board[i][j]`` in a loop, and each time the whole board comes to them.
    """

    __slots__ = ("clock", "data", "everywhere", "inside", "lasting", "number", "rerouted", "ring", "stand_ins")

    def __init__(self, number: int) -> None:
        self.number = number
        self.inside: list[_Look] = []  # the lists in this one
        self.stand_ins: list[tuple[Any, tuple[str, ...], bool]] = []  # each with its way to the test
        self.data: Any = None  # what the submission had been given, when an answer depends on it
        self.everywhere = True  # by any other way to this place it would be the same
        self.lasting = True  # it is good for the next messages too
        self.ring = False  # the list is inside itself


class Places(wire.Codec):
    """``contract`` is what the trial run of the reference recorded. Without it the run is a trial.

    ``places`` is where the reference hands over a function, a class or an object. ``mixed`` are the
    places where it hands over plain data as well, and ``asked`` tells then by which way each object
    came to the test and what it was asked there: see ``may_ask``.
    """

    def __init__(self, contract: dict[str, Any] | None) -> None:
        super().__init__()
        self._record = contract is None
        contract = contract or {}
        self._contract = frozenset(contract.get("places", ()))
        self._mixed = frozenset(contract.get("mixed", ()))
        self._asked: dict[str, Any] = contract.get("asked") or {}
        self._answers: Any = None
        if libraries.is_library("numpy"):
            from pygrader_answers import Answers

            self._answers = Answers(None if self._record else contract.get("answers", {}))
        self.recorded: dict[str, Any] = {"modules": {}, "places": set()}
        self._plain_places: set[str] = set()
        self._plain_routes: set[str] = set()
        # Why the running test cannot pass, even if it catches every exception: see JudgePlugin.
        self.foul: str | None = None
        # Where the value being read comes from. ``places`` in general, so that other programs have the
        # same ones: ``solution.best()[]`` for the items of a result, ``.next`` for an attribute of any
        # object. The first is the value's own. ``way`` exactly, step by step: ``solution.best()``, then
        # ``[0]``. The field of a namedtuple has two names for one step, ``[0]`` and ``.student``.
        self._places: tuple[str, ...] = ()
        self._way: tuple[Any, tuple[str, ...]] = (None, ("",))
        self._careful = False
        self._ignored = False  # the test does not look at the value at all
        self._source = ""  # what has given it: "object" in place of plain data, a "plot" or something else
        self._messages = 0
        self._callbacks = 0  # that are running now, one inside another
        # Every place where a test got this very list, with the way: an object that the submission adds
        # to it later is an item in all of them.
        self._origins: dict[int, dict[tuple[str, ...], tuple[Any, ...]]] = {}
        self._changed: dict[int, bool] = {}  # lists and arrays, during one call: is what they have now judged
        self._right: set[int] = set()  # those of them that came as a right answer in the last message
        self._marks: dict[int, Any] = {}  # in lists that the submission has used up
        self._came: dict[int, tuple[str, Any]] = {}  # by id(): numbers from the submission, each after its way
        self._learned: dict[Any, int] = {}  # the shared lists that ``_learn`` has seen, each with the time
        self._filling = self._again_inside = False  # a shared list gets its new items
        self._later = False  # what is judged was put into a list that the test had already
        self._unjudged: list[int] = []
        self._unread: set[int] = set()  # lists that have a number, and their items are only being read
        # For ``_list_again``.
        self._looks: dict[int, dict[Any, _Look]] = {}
        self._look = _Look(0)
        self._looked = 0
        self._changed_at: dict[int, int] = {}
        self._last_change = 0
        self._clock = 0  # goes on with every message and every change of a shared list, and
        self._rerouted = 0  # this one when an object comes to a test by another way than before
        self._open: set[int] = set()  # the lists that are being looked through
        self._in_ring = False

    # -- the place of a value --

    def unpack(self, message: dict[str, Any]) -> Any:
        self._messages += 1
        self._clock += 1
        self._looked = 0
        self._right.clear()
        return super().unpack(message)

    def _start(
        self, place: str, routes: tuple[str, ...], careful: bool = False, ignored: bool = False, source: str = ""
    ) -> None:
        """The next value lies here."""
        self._places, self._way, self._careful, self._ignored = (place,), (None, routes), careful, ignored
        self._source = source

    def _places_inside(self) -> tuple[str, ...]:
        items = tuple(map(items_of, self._places[:4]))
        # A list or dict where the reference has an object: its items are the items of that object.
        return items if self._record or self._contract.isdisjoint(self._places) else (*items, "[]")

    def _read_item(self, data: Any, depth: int, *names: str) -> Any:
        way, self._way = self._way, (self._way, names)
        value = self._answer(self._dec(data, depth))
        self._saw((data,))
        self._way = way
        return value

    def _saw(self, items: Iterable[Any]) -> None:
        """Remember where the reference has plain data, also as the items of a generator."""
        if self._record and not all(
            item is None or (type(item) is dict and item.get("t") in _NOT_DATA and item.get("k") != "iter")
            for item in items
        ):
            self._saw_data()

    def _saw_data(self) -> None:
        if not self._ignored:
            self._plain_places.update(self._places)
            self._plain_routes.update(map(_any_item, self._routes()))

    def dec_all(self, data: Any, depth: int) -> list[Any]:
        plain = type(data) is not list or wire.JSON_SCALARS.issuperset(map(type, data))
        if plain and not self._record:
            return super().dec_all(data, depth)  # only an object or a list needs to know where it is
        places, self._places = self._places, self._places_inside()
        if plain:
            values = super().dec_all(data, depth)
            way, self._way = self._way, (self._way, ("[*]",))
            self._saw(values)
            self._way = way
        else:
            values = [self._read_item(item, depth, f"[{index}]") for index, item in enumerate(data)]
        self._places = places
        return values

    def _read_into(self, part: Any, data: Any, depth: int) -> Any:
        self._unread.add(number := self._next)
        super()._read_into(part, data, depth)
        self._unread.discard(number)
        return part

    @contextlib.contextmanager
    def at(self, *keys: object) -> Iterator[None]:
        way, self._way = self._way, (self._way, _names(keys))
        try:
            yield
        finally:
            self._way = way

    def dec_pairs(self, data: Any, depth: int) -> list[tuple[Any, Any]]:
        if type(data) is not list:
            raise wire.ProtocolError("expected a list of pairs")
        places, self._places, pairs = self._places, self._places_inside(), []
        for raw_key, raw_value in data:
            key = self._read_item(raw_key, depth, "[key]")
            name = "" if type(raw_value) in wire.JSON_SCALARS and not self._record else f"[{key_text(key)}]"
            pairs.append((key, self._read_item(raw_value, depth, name)))
        self._places = places
        return pairs

    def dec_fields(self, data: dict[str, Any], depth: int) -> list[Any]:
        """A test reaches a field by its position or by its name, as it does an object's attribute."""
        places, inside, values = self._places, self._places_inside(), []
        for index, (name, item) in enumerate(zip(data["f"], data["v"], strict=True)):
            self._places = (f"{places[0]}.{name}", f".{name}", *inside)
            values.append(self._read_item(item, depth, f"[{index}]", f".{name}"))
        self._places = places
        return values

    def _parts(self, value: Any) -> Iterator[tuple[tuple[str, ...], Any, Any]]:
        """Each item of ``value`` after its places and its way, the same ones as when the value is read."""
        place, inside, way = self._places[0], self._places_inside(), self._way
        if _has_fields(value):
            for index, name in enumerate(value._fields):
                yield (f"{place}.{name}", f".{name}", *inside), (way, (f"[{index}]", f".{name}")), value[index]
        elif isinstance(value, _WITH_KEYS):
            for key, item in wire.contents(value) if isinstance(value, dict) else value:
                yield inside, (way, ("[key]",)), key
                yield inside, (way, (f"[{key_text(key)}]",)), item
        else:
            for index, item in enumerate(_flat(value)):
                yield inside, (way, (f"[{index}]",)), item

    def _routes(self) -> tuple[str, ...]:
        """The names of the way to the value being read: ``solution.best()[0]``."""
        return tuple(map(short_route, _names_of(self._way)))

    # -- what the reference has there --

    def _reference_has(self, *places: str) -> bool:
        if self._record:
            self.recorded["places"].update(places)
        return self._record or not self._contract.isdisjoint(places)

    def _provenance(self) -> tuple[bool, bool, tuple[str, ...]]:
        """About something that is not plain data: is it trusted, what ``may_ask`` needs to know."""
        routes = self._routes()
        if self._record and self._ignored:
            return True, False, routes
        if self._record and len(self._asked) < MAX_RECORDED_ROUTES:
            for route in routes:
                self._asked.setdefault(route, set())
        trusted = self._reference_has(*self._places)
        return trusted, self._careful or self._contract.intersection(self._places) <= self._mixed, routes

    def _was_asked(self, routes: Iterable[str]) -> bool:
        """Whether an object of the reference came to the test by one of these ways."""
        return any(route in self._asked or _any_item(route) in self._asked for route in routes)

    def may_ask(self, owner: Any, question: str) -> bool:
        """Whether ``owner`` itself may answer ``x.startswith("A")``, ``x - 5`` or ``5 in x``.

        It hears the expected value and could agree to anything, so only where the reference has an
        object too. A place may be mixed: ``student, average = best()``. There the reference's object
        must have come to the test by the same way and must have been asked the same. Any index will
        do when no item is plain data: tests like ``board[random.randrange(8)]``.
        """
        if self._record:
            for route in chain.from_iterable(owner._pg_routes):
                self._asked.setdefault(route, set()).add(question)
            return True
        if not (owner._pg_trusted and owner._pg_careful):
            return owner._pg_trusted
        asked = [
            [self._asked.get(route, self._asked.get(_any_item(route))) for route in routes]
            for routes in owner._pg_routes
        ]
        # The submission may put one object in several places of a list: all of them must be right.
        return all(any(one is not None for one in ways) for ways in asked) and any(
            question in (one or ()) for ways in asked for one in ways
        )

    def spot(self, owner: Any) -> str:
        """Where the test got an object that must not answer for plain data."""
        return owner._pg_routes[-1][0] if owner._pg_trusted else owner._pg_path

    def _route(self, owner: Any, routes: tuple[str, ...], careful: bool) -> None:
        """A test gets ``owner``, perhaps not for the first time: by which way."""
        earlier: tuple[Any, ...] = ()
        if self._record or owner._pg_message == self._messages:
            earlier, careful = owner._pg_routes, careful or owner._pg_careful
        ways = (*(one for one in earlier if one != routes), routes)[-MAX_ROUTES:]
        self._rerouted += bool(owner._pg_routes) and owner._pg_routes != ways
        for slot, value in (("_pg_routes", ways), ("_pg_careful", careful), ("_pg_message", self._messages)):
            object.__setattr__(owner, slot, value)

    def new_contract(self) -> dict[str, Any]:
        places = self.recorded["places"]
        mixed = places & self._plain_places
        asked: dict[str, set[str]] = {}
        for route, questions in self._asked.items() if mixed else ():
            anywhere = _any_item(route)
            asked.setdefault(route if anywhere in self._plain_routes else anywhere, set()).update(questions)
        return {
            **self.recorded,
            "places": sorted(places),
            "mixed": sorted(mixed),
            "asked": {route: sorted(questions) for route, questions in asked.items()},
            "answers": {} if self._answers is None else self._answers.facts(),
        }

    def _answer(self, value: Any) -> Any:
        """``value``, or what fails a test in its place when numpy would call it equal to anything.

        A test may still ignore it, or see that it is false.
        """
        if self._answers is None or self._record or self._filling or not self._is_an_answer():
            return value
        wrong = self._answers.look(value, self._ways, alone=self._later, above=self._source == "object")
        if self._answers.matters:
            self._look.data = self._answers.data()
            self._look.everywhere = False
        if wrong is None or self._numbers.get(id(value)) in self._unread:  # a list inside itself is not empty
            return value
        return Unexpected(self, wrong[0], self._routes()[0], value, wrong[1])

    def _learn(self, value: Any) -> None:
        """The trial run remembers how the answers of the reference solution look."""
        if not self._record or self._answers is None or not self._is_an_answer():
            return
        ways = self._ways()
        key = self._numbers.get(id(_own_data(value))), ways, self._answers.data()
        if key[0] is None or self._learned.get(key, -1) < self._last_change:
            self._answers.learn(value, ways, loose=self._source == "plot")
            self._learned[key] = self._clock

    def _keep_ways(self, value: Any) -> None:
        """A number from the submission may come back to it, and has nothing else to say so."""
        if self._answers is None or is_remote(value) or not self._is_an_answer():
            return
        way = _names_of(self._way)[0]
        several = isinstance(value, list | tuple) and len(value) <= MAX_KEPT
        for index, item in enumerate(value if several else (value,)):
            if type(item) in wire.PACKED or type(item) in (float, complex):
                self._came[id(item)] = f"{way}[{index}]" if several else way, item

    def _is_an_answer(self) -> bool:
        return not self._ignored and bool(self._places[0]) and not self._places[0].startswith("callback")

    def _ways(self) -> tuple[str, ...]:
        """For the rule about answers: what the submission puts later into a list of a test is another thing."""
        ways = _names_of(self._way)
        return tuple(f"later {way}" for way in ways) if self._later else ways

    def _way_of(self, value: Any) -> str:
        """How a value came from the submission to the test, if it did."""
        if is_remote(value) or isinstance(value, Unexpected):
            return _any_item(value._pg_routes[-1][0]) if value._pg_routes else ""
        origins = self._origins.get(self._numbers.get(id(_own_data(value)), -1), {})
        for places, way, _careful in reversed(origins.values()):
            return "" if places == ("argument",) else _any_item(_names_of(way)[0])
        return self._came.get(id(value), ("",))[0]

    # -- what a test has already --

    def release(self, numbers: Iterable[int]) -> None:
        for number in (numbers := list(numbers)):
            del self._origins[number]
            for table in (self._looks, self._changed_at, self._marks):
                table.pop(number, None)
        super().release(numbers)

    def _share(self, part: Any, number: int | None = None) -> None:
        number = self._reserve() if number is None else number
        here = self._places, self._way, self._careful
        self._origins[number] = {} if self._ignored else {self._places: here}
        self._can_be_called(part)
        super()._share(part, number)

    def _can_be_called(self, part: Any) -> None:
        """A polynomial of numpy is plain data, but another program may give a function in place of it."""
        if self._record and callable(part):
            self.recorded["places"].update(f"{place} can be called" for place in self._places)

    def may_call(self, owner: Any) -> bool:
        """Whether a test may call ``owner``: it answers for itself or for a polynomial, and never compares."""
        return owner._pg_trusted or f"{owner._pg_path} can be called" in self._contract

    def _changes(self) -> list[int]:
        for number, mark in [*self._marks.items()]:
            part = self._shared[number]
            if not wire.unchanged(part, self._contents[number]):  # the test has put something into it
                _fill(part, [item for item in wire.flat(part) if item is not mark])
                del self._marks[number]
        changed = super()._changes()
        self._was_changed(changed)
        return changed

    def _was_changed(self, numbers: Collection[int]) -> None:
        self._clock += 1
        if numbers:
            self._last_change = self._clock
        self._changed_at.update(dict.fromkeys(numbers, self._clock))

    @contextlib.contextmanager
    def _aside(self, *, later: bool) -> Iterator[None]:
        """While it lasts, a list is judged that the test has already."""
        names = "_places", "_way", "_careful", "_ignored", "_source", "_later", "_filling"
        here = [getattr(self, name) for name in names]
        self._ignored, self._source, self._later = False, "", later
        try:
            yield
        finally:
            for name, value in zip(names, here, strict=True):
                setattr(self, name, value)

    def _each_place(self, number: int) -> Iterator[None]:
        """Go from one place to another where a test got this very list."""
        for origin in [*self._origins[number].values()]:
            self._places, self._way, self._careful = origin
            yield

    def _refill(self, number: int, part: Any, data: Any) -> None:
        """The new items are read for the last place of the list. The rest is for ``_settle``.

        Another list among them may be the next one of the message, and still have its old items.
        """
        with self._aside(later=False):
            self._filling, self._again_inside = True, False
            if origins := [*self._origins[number].values()]:
                self._places, self._way, self._careful = origins[-1]
            else:
                self._ignored = True
            super()._refill(number, part, data)
        self._marks.pop(number, None)
        self._was_changed((number,))
        if self._answers is not None or self._again_inside or len(origins) > 1:
            self._unjudged.append(number)

    def _settle(self, changed: list[int]) -> None:
        """All the shared lists are now as the submission has them."""
        for number in self._unjudged:
            self._judge_inside(number)
        self._unjudged.clear()
        self._changed.update(dict.fromkeys(changed, not self._callbacks))

    def _judge_inside(self, number: int) -> None:
        """A shared list has changed: mark in the list itself what is wrong in one of its places."""
        part = self._shared[number]
        with self._aside(later=True):
            # While a callback runs, only what is an object is judged: a list may be empty for a moment.
            self._filling = self._callbacks > 0
            for _place in self._each_place(number):
                self._look, self._open = _Look(number), {number}
                again = _run(self._again(part))
                if again is not part and not self._put_inside(number, again):
                    self.foul = str(again._pg_error)

    def _put_inside(self, number: int, other: Any) -> bool:
        """What is in ``other`` comes into a shared list or array, and only this side knows about it."""
        if isinstance(other, Unexpected):
            return False
        part = self._shared[number]
        kind = wire.KINDS.get(wire.container_kind(type(part)))
        if kind is None:
            _fill(part, [*wire.flat(other)])
        else:
            alone = _Alone(lambda items: items)
            kind.refill(alone, part, kind.whole(alone, other, 1))
        super()._note([number], self._next)
        self._was_changed((number,))
        return True

    def _finish_call(self) -> None:
        """The submission has done its work. Now a list that a test has must not be empty."""
        if self._record and self._answers is not None and self._shared:
            self._answers.learn_data()
        for number, judged in self._changed.items() if self._answers is not None else ():
            if number in self._origins:
                if not judged:
                    self._judge_inside(number)
                if self._record:
                    self._learn_later(number)
                elif number not in self._right:
                    self._judge_used_up(number)
        self._changed.clear()

    def _learn_later(self, number: int) -> None:
        with self._aside(later=True):
            for _place in self._each_place(number):
                self._learn(self._shared[number])

    def _judge_used_up(self, number: int) -> None:
        """``while items: result.append(items.pop())`` may be right, but not for a test that looks at ``items`` after it.

        So a mark comes into the empty list, and only a test that looks there fails.
        """
        part, found = self._shared[number], []
        array = wire.container_kind(type(part)) in wire.KINDS  # it can have no mark
        with self._aside(later=True):
            for _place in self._each_place(number):
                if self._is_an_answer() and (wrong := self._answers.look(part, self._ways, alone=not array)):
                    found.append(Unexpected(self, wrong[0], self._routes()[0], None, wrong[1]))
        if not found or len(found) < len(self._origins[number]):  # it is right in one of its places
            return
        if array:
            self.foul = str(found[0]._pg_error)
        else:
            self._put_mark(number, found[0])

    def _put_mark(self, number: int, mark: Unexpected) -> None:
        part = self._shared[number]
        self._put_inside(number, _copy(part, [mark] * (2 if isinstance(part, dict) else 1)))
        self._marks[number] = mark

    # -- what comes again --

    def shared(self, number: int) -> Any:
        """A list, a dict or an array that has come before, as if it were sent for the first time.

        Where something in it is wrong, the test gets a copy with marks: it may have the list itself
        from another place, where all is right.
        """
        value, part = super().shared(number), self._shared[number]
        self._again_inside = True
        if self._ignored or self._filling:
            return value
        if (mark := self._marks.pop(number, None)) is not None:
            self._put_inside(number, _copy(part, []))  # as the submission has it
            wrong = self._answer(value)
            if wrong is not value:
                self._put_mark(number, mark)
                return wrong
        self._look, self._open, self._in_ring = _Look(number), set(), False
        again = _run(self._list_again(number, part))
        if again is not part:
            # A copy of a list that contains itself would contain the list and not the copy.
            return Unexpected(self, "a wrong list", self._routes()[0], value, "another") if self._in_ring else again
        if number in self._changed and self._answer(value) is value:
            self._right.add(number)
        return value

    def _list_again(self, number: int, part: Any) -> Generator[Any, Any, Any]:
        """``part`` itself, or a copy with marks. ``_run`` does the work: lists may be deep in one another."""
        if number in self._unread:
            return part
        if number in self._open:
            self._in_ring = True
            return part
        here = self._places, self._way, self._careful
        general = self._later, self._places, tuple(map(_any_item, self._routes())) if self._record else ()
        look = self._known_look(number, general, (self._later, *here))
        if look is None:
            outer, self._look = self._look, _Look(number)
            in_ring, self._in_ring = self._in_ring, False
            self._open.add(number)
            again = yield self._again(part)
            self._open.discard(number)
            look, self._look = self._look, outer
            look.ring, self._in_ring = self._in_ring, self._in_ring or in_ring
            if again is not part and (self._origins[number] or not self._put_inside(number, again)):
                return again
            look.clock, look.rerouted = self._clock, self._rerouted
            # The ways to a list that is inside itself have no end, and others have too many.
            exact = not look.everywhere and not look.ring and self._looked <= MAX_LOOKS
            look.lasting = (
                (exact or look.everywhere) and not look.ring and again is part
                and number in self._contents and all(one.lasting for one in look.inside)
            )  # fmt: skip
            looks = self._looks.setdefault(number, {})
            if len(looks) >= MAX_ROUTES:
                del looks[next(iter(looks))]
            looks[(self._later, *here) if exact else general] = look
        self._can_be_called(part)
        self._in_ring |= look.ring
        self._look.inside.append(look)
        self._look.everywhere &= look.everywhere
        self._origins[number].pop(self._places, None)
        self._origins[number][self._places] = here  # the last one
        return part

    def _known_look(self, number: int, *keys: Any) -> _Look | None:
        looks = self._looks.get(number, {})
        for key in keys:
            if key in looks:
                if self._still_holds(looks[key]):
                    return looks[key]
                del looks[key]
        return None

    def _still_holds(self, look: _Look) -> bool:
        """Whether nothing has changed since then, neither in the list nor in what its answers depend on."""
        if look.clock == self._clock:
            return True
        data, looks, known = self._answers and self._answers.data(), [look], {look}
        for one in looks:  # and it grows
            if one.clock == self._clock:
                continue
            if not one.lasting or self._changed_at.get(one.number, 0) > one.clock or one.data not in (None, data):
                return False
            new = [inner for inner in one.inside if inner not in known]
            known.update(new)
            looks += new
        for one in looks:
            for owner, routes, careful in one.stand_ins if one.rerouted != self._rerouted else ():
                if owner._pg_routes != (routes,):
                    self._route(owner, routes, careful)
            one.clock, one.rerouted = self._clock, self._rerouted
        return True

    def _again(self, value: Any) -> Generator[Any, Any, Any]:
        """``value`` itself when all in it is right for this place, or a copy with marks."""
        kind = wire.container_kind(type(value))
        if kind in wire.KINDS or type(value) in wire.HOLDERS:
            return self._made_again(value) if type(value) in wire.HOLDERS or wire.KINDS[kind].has_objects(value) else value
        here = self._places, self._way
        if not self._record or not (_has_fields(value) or isinstance(value, _WITH_KEYS)):
            kinds = set(map(type, _flat(value)))
            if all(map(_is_simple, kinds)) or (len(value) >= wire.MIN_PACKED and kinds <= wire.PACKED.keys()):
                if self._record and kinds - {type(None)}:
                    self._places, self._way = self._places_inside(), (self._way, ("[*]",))
                    self._saw_data()
                    self._places, self._way = here
                return value
        items, different = [], False
        for places, way, item in self._parts(value):
            self._places, self._way, new = places, way, item
            if (self._record or not _is_simple(type(item))) and not (self._later and _is_wrong(item)):
                self._looked += 1
                new = item._pg_value if isinstance(item, Unexpected) else item
                if is_remote(new):
                    new = self._stand_in_again(new)
                elif _has_items(new):
                    part = _own_data(new)
                    number = self._numbers.get(id(part))
                    again = yield self._again(part) if number is None else self._list_again(number, part)
                    new = self._answer(new if again is part else again)
                    if number in self._changed and again is part and not isinstance(new, Unexpected):
                        self._right.add(number)
                else:
                    new = self._answer(self._alone_again(new))
                if self._record and new is not None and not _what(new):
                    self._saw_data()
                if isinstance(item, Unexpected) and isinstance(new, Unexpected):
                    new = item
            items.append(new)
            different |= new is not item
        self._places, self._way = here
        return _copy(value, items) if different else value

    def _made_again(self, value: Any) -> Any:
        """An array, a table, an index or a slice with objects in it: they are written and read once more."""
        different = False

        def judge(items: list[Any]) -> list[Any]:
            nonlocal different
            again = _run(self._again(items))
            different |= again is not items
            return again

        alone = _Alone(judge, self.at)
        try:
            again = alone._dec(alone._enc(value, 0), 0)
        except (wire.NotPlainError, wire.ProtocolError):
            return Unexpected(self, f"a wrong {type(value).__name__}", self._routes()[0], value, "another")
        return again if different else value

    def _alone_again(self, value: Any) -> Any:
        if what := _what(value):
            self._look.everywhere = False
            trusted, careful, routes = self._provenance()
            if not trusted:
                return Unexpected(self, what, self._places[0], value)
            if isinstance(value, BaseException):
                vars(value).update(_pg_routes=(routes,), _pg_careful=careful)
        return value

    def _stand_in_again(self, value: Any) -> Any:
        new = self._put({**value._pg_data, "id": value._pg_id, "h": value._pg_hash}, None, "")
        if new is not value:
            if type(new) is not type(value) or (new._pg_path, new._pg_trusted) != (value._pg_path, value._pg_trusted):
                return new
            self._route(value, new._pg_routes[-1], new._pg_careful)
        self._look.everywhere = False
        self._look.stand_ins.append((value, value._pg_routes[-1], value._pg_careful))
        return value

    def _put(self, data: dict[str, Any], base: Any, attribute: str) -> Any:
        """What stands in the tests for this function, class, object or iterator of the submission."""
        raise NotImplementedError


class _Alone(wire.Codec):
    """Writes a value and makes it again in this same process. ``judge`` may put other objects into it."""

    def __init__(self, judge: Callable[[list[Any]], list[Any]], at: Callable[..., Any] | None = None) -> None:
        super().__init__()
        self._judge = judge
        self._at = at or super().at

    def put(self, data: Any) -> Any:
        return data

    def take(self, place: Any) -> Any:
        return place

    def at(self, *keys: object) -> contextlib.AbstractContextManager[Any]:
        return self._at(*keys)

    def enc_all(self, values: Any, _depth: int) -> Any:
        return list(values)

    def dec_all(self, data: Any, _depth: int) -> list[Any]:
        return self._judge(data)


def _run(work: Generator[Any, Any, Any]) -> Any:
    """Calls that a generator makes with ``yield``: each may make others, thousands one inside another."""
    calls, result = [work], None
    while calls:
        try:
            inner = calls[-1].send(result)
        except StopIteration as done:
            calls.pop()
            result = done.value
        else:
            calls.append(inner)
            result = None
    return result


# ---- what is in a value -------------------------------------------------------------------------

_PAIRS = type({}.items())
_VIEWS_OF: dict[type, Callable[[list[Any]], Any]] = {
    frozenset: frozenset,
    type({}.keys()): lambda items: dict.fromkeys(items).keys(),
    type({}.values()): lambda items: dict(enumerate(items)).values(),
    _PAIRS: lambda items: dict(itertools.batched(items, 2, strict=True)).items(),
}
_GROUPS = (tuple, *_VIEWS_OF)
_WITH_KEYS = (dict, _PAIRS)


def _copy(value: Any, items: list[Any]) -> Any:
    """The same kind of container, tuple or view with other items; for a dict they are keys and values by turns."""
    kind = wire.container_kind(type(value))
    if kind is None:
        if isinstance(value, tuple):
            return value._make(items) if _has_fields(value) else tuple(items)
        return _VIEWS_OF[type(value)](items)
    copy = kind(maxlen=value.maxlen) if kind is collections.deque else kind()
    if kind is collections.defaultdict:
        copy.default_factory = value.default_factory
    _fill(copy, items)
    return copy


def _own_data(value: Any) -> Any:
    is_wrapper = not is_remote(value) and isinstance(value, collections.UserDict | collections.UserList)
    return value.data if is_wrapper else value


def _has_fields(value: Any) -> bool:
    return isinstance(value, tuple) and hasattr(value, "_fields")


def _has_items(value: Any) -> bool:
    """Whether there may be an object or a list inside."""
    part = _own_data(value)
    return wire.container_kind(type(part)) is not None or isinstance(value, _GROUPS) or type(value) in wire.HOLDERS


def _flat(value: Any) -> Iterable[Any]:
    """All that is in a container or a tuple; the keys and values of a dict by turns."""
    kind = wire.container_kind(type(value))
    if kind is None:
        return chain.from_iterable(value) if isinstance(value, _PAIRS) else value
    return () if kind is bytearray else wire.flat(value)


def _fill(part: Any, items: Iterable[Any]) -> None:
    """Other items for a container; a dict takes its keys and values by turns."""
    kind = wire.container_kind(type(part))
    kind.clear(part)
    if kind in wire.DICTS:
        for key, item in itertools.batched(items, 2, strict=True):
            kind.__setitem__(part, key, item)
    elif kind is set:
        kind.update(part, items)
    elif kind is not bytearray:
        kind.extend(part, items)


@functools.cache
def _is_simple(kind: type) -> bool:
    """Texts and real numbers: they are the same in every place."""
    is_complex = issubclass(kind, numbers.Complex) and not issubclass(kind, numbers.Real)
    return kind in wire.JSON_SCALARS or (kind in wire.PACKED and not is_complex)


def _is_wrong(item: Any) -> bool:
    """Whether this item of a list was found to be wrong already."""
    return isinstance(item, Unexpected) or (
        is_remote(item) and not item._pg_trusted and not isinstance(item, StudentIterator)
    )


def _what(value: Any) -> str:
    """The word for something that is not plain data, and "" for plain data and for iterators."""
    if wire.is_plain(value) or isinstance(value, StudentIterator):
        return ""
    if isinstance(value, type):
        return "a class"
    if isinstance(value, BaseException):
        return "an exception"
    if isinstance(value, ModuleName | types.ModuleType):
        return "a module"
    if is_remote(value) or id(value) in wire.NAMES or id(value) in wire.INHERITED_NAMES:
        return "a function"
    if callable(value) or isinstance(value, io.TextIOBase) or hasattr(type(value), "__next__") or type(value) is object:
        return "an object of the tests"
    return ""


# ---- texts --------------------------------------------------------------------------------------


def _names(keys: Iterable[Any]) -> tuple[str, ...]:
    """The names of one step to an item: ``x[key]`` for each of the keys."""
    return tuple("[*]" if key is wire.ANY else "[key]" if key is wire.KEY else f"[{key_text(key)}]" for key in keys)


def _names_of(way: Any) -> tuple[str, ...]:
    """``solution.best()[0]`` and ``solution.best().student``: all the names of the way, step by step."""
    steps = []
    while way is not None:
        way, names = way
        steps.append(names)
    routes = ("",)
    for names in reversed(steps):
        routes = tuple(route + name for route in routes for name in names)[:MAX_ROUTES]
    return routes


def short_route(route: str) -> str:
    return route if len(route) <= MAX_ROUTE_CHARS else "*" + route[-MAX_ROUTE_CHARS:]


def _any_item(route: str) -> str:
    """``f()[*].x`` of ``f()[3].x``."""
    return _INDEX.sub("[*]", route)
