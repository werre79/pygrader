"""Compares programs of students: the same code is found whatever its names, comments and order are.

Nothing here knows about the database or the pages. A program is parsed, never compiled and never run.
"""

from __future__ import annotations

import ast
import builtins
import itertools
import re
import sys
import threading
import warnings
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from time import monotonic
from typing import NamedTuple

# A larger work is not compared.
MAX_BYTES = 256 * 1024
MAX_SYMBOLS = 10_000

RUN = 8  # symbols; a shorter equal piece is a coincidence
MOST_PLACES = 40  # where equal code is looked for in a program: a guard against long repetitions
MOST_TRIES = 50_000  # and in two programs together: large ones get fewer places
MOST_ROWS = 100
MOST_KEPT = 500_000  # symbols of programs whose places are remembered while pairs are counted, about 120 MB

# A pair is marked when all of this is true; the numbers were chosen on programs of real students.
FLOOR = 70  # percent
GAP = 30  # points above the usual similarity of one of the two to the others
LEAST_SIZE = 100  # symbols in each of the two works
LEAST_PEOPLE = 5  # with works of this size

ALMOST_ALL = 80  # percent of a piece; who has that much of it has the same code

_PROGRAM = "<program of a student>"  # its file name for the parser
_END = "end"  # of a block: a symbol of its own that the reader does not see
_BUILTINS = frozenset(dir(builtins))


class Unreadable(ValueError):
    """The work cannot be compared; the text says why, in the words of the page."""


# --- a program as a chain of symbols ----------------------------------------------------------


class Symbol(NamedTuple):
    """The smallest part of a program: a name, a number, an action, the beginning of a loop."""

    text: str
    file: str
    line: int


def symbols(files: Mapping[str, bytes], *, names: bool = False) -> list[Symbol | None]:
    """The ``.py`` files of a work as one chain; ``None`` is the border between two files.

    Own names, numbers and texts are all alike, unless ``names`` asks to write them out; the chain has the same
    length either way.
    """
    programs = {name: files[name] for name in sorted(files) if name.endswith(".py")}
    if sum(map(len, programs.values())) > MAX_BYTES:
        raise Unreadable("завеликий код")
    # The parser would write lines of the program into the log because of such things as "\d".
    warnings.filterwarnings("ignore", category=SyntaxWarning, module=re.escape(_PROGRAM))
    try:
        trees = {name: ast.parse(code, _PROGRAM) for name, code in programs.items()}
        reader = _Reader(trees.values())
        found = {name: reader.block(tree.body) for name, tree in trees.items()}
    except Unreadable:
        raise
    except (SyntaxError, ValueError):
        raise Unreadable("синтаксична помилка") from None
    except (RecursionError, MemoryError):
        raise Unreadable("надто глибоко вкладений код") from None
    if sum(map(len, found.values())) > MAX_SYMBOLS:
        raise Unreadable("завеликий код")
    result: list[Symbol | None] = []
    for name, parts in found.items():
        if result:
            result.append(None)
        result += [
            Symbol(f"{kind} {own}" if names and own else kind, name, line) for kind, own, line in parts
        ]
    return result


type _Part = tuple[str, str, int]  # a symbol, what a student may change in it, the line

_MIRRORED = {ast.Gt: ast.Lt, ast.GtE: ast.LtE}
_SYMMETRIC = (ast.Add, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor)
_ACTIONS = (ast.Call, ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)
_SILENT = (ast.expr_context, ast.arguments, ast.Expr)
_TYPES = ("annotation", "returns", "type_comment", "type_params")


def _kinds(parts: list[_Part]) -> list[str]:
    return [part[0] for part in parts]


def _line_of(node: ast.AST, default: int) -> int:
    """Where a node stands; ``case``, ``with`` and such do not know it, but their first part does."""
    if hasattr(node, "lineno"):
        return node.lineno
    return next((part.lineno for part in ast.iter_child_nodes(node) if hasattr(part, "lineno")), default)


def _constant(value: object) -> tuple[str, str]:
    if value is None or value is ... or isinstance(value, bool):
        return repr(value), ""
    if isinstance(value, (str, bytes)):
        return "text", repr(value)
    return "number", f"{value:x}" if isinstance(value, int) else repr(value)  # repr() of a huge int is an error


def _tidy(statement: ast.stmt) -> ast.stmt:
    """One way of writing for statements that have several."""
    match statement:
        case ast.AnnAssign(target=target, value=ast.expr() as value):
            plain: ast.stmt = ast.Assign([target], value)
        case ast.AugAssign(target=target, op=op, value=value):
            plain = ast.Assign([target], ast.copy_location(ast.BinOp(target, op, value), statement))
        case ast.If(test=ast.UnaryOp(op=ast.Not(), operand=test), body=body, orelse=[_, *_] as orelse):
            plain = ast.If(test, orelse, body)
        case _:
            return statement
    return ast.copy_location(plain, statement)


def _never_runs(node: ast.AST) -> bool:
    """``if False``: neither its code nor the names in it mean anything."""
    match node:
        case ast.If(test=ast.Constant(value=value), orelse=[]):
            return not value
    return False


class _Reader:
    """Turns the trees of one work into symbols."""

    def __init__(self, trees: Collection[ast.Module]) -> None:
        # Names that the work gives to its own things. What stands after a dot is apart: a variable
        # ``count`` says nothing about ``text.count()``.
        self._own: set[str] = set()
        self._own_after_dot: set[str] = set()
        self._used: set[str] = set()  # variables whose value is read somewhere
        if len(trees) > 1:  # the files use each other: ``tools.total()``
            for tree in trees:
                self._note_members(tree)
        waiting: list[ast.AST] = list(trees)
        while waiting:
            node = waiting.pop()
            if not _never_runs(node):
                self._note_names(node)
                waiting += ast.iter_child_nodes(node)

    def _note_members(self, home: ast.Module | ast.ClassDef) -> None:
        """What a file or a class defines, but not what its functions keep to themselves."""
        waiting: list[ast.AST] = list(home.body)
        while waiting:
            match waiting.pop():
                case (
                    ast.FunctionDef(name=name)
                    | ast.AsyncFunctionDef(name=name)
                    | ast.ClassDef(name=name)
                    | ast.Name(id=name, ctx=ast.Store())
                ):
                    self._own_after_dot.add(name)
                case node if not _never_runs(node):
                    waiting += ast.iter_child_nodes(node)

    def _note_names(self, node: ast.AST) -> None:
        match node:
            case ast.Name(id=name, ctx=ast.Load()) | ast.AugAssign(target=ast.Name(id=name)):
                self._used.add(name)
            case ast.alias(name=module, asname=alias):
                self._own.add((alias or module).split(".")[0])
            case ast.Attribute(attr=name, ctx=ast.Store() | ast.Del()):
                self._own_after_dot.add(name)
            case ast.ClassDef(name=name):
                self._own.add(name)
                self._note_members(node)
            case (
                ast.Name(id=name)
                | ast.arg(arg=name)
                | ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ExceptHandler(name=str(name))
                | ast.MatchAs(name=str(name))
                | ast.MatchStar(name=str(name))
                | ast.MatchMapping(rest=str(name))
            ):
                self._own.add(name)

    def _useless(self, statement: ast.stmt) -> bool:
        """Descriptions, types, ``pass``, ``if False`` and values that nobody reads."""
        match statement:
            case ast.Pass() | ast.Expr(value=ast.Constant()) | ast.AnnAssign() | ast.TypeAlias():
                return True
            case ast.Assign(targets=targets, value=value):
                return all(
                    isinstance(target, ast.Name) and target.id not in self._used for target in targets
                ) and not any(isinstance(node, _ACTIONS) for node in ast.walk(value))
        return _never_runs(statement)

    def block(self, statements: Iterable[ast.stmt]) -> list[_Part]:
        """Statements that follow one another, without the useless ones."""
        kept: list[ast.stmt] = []
        for statement in map(_tidy, statements):
            if self._useless(statement):
                continue
            match kept[-1:], statement:
                case (
                    [ast.Assign(targets=[ast.Name(id=name)], value=value)],
                    ast.Return(value=ast.Name(id=returned)),
                ) if name == returned:
                    kept[-1] = ast.copy_location(ast.Return(value), statement)
                case _:
                    kept.append(statement)
        parts: list[_Part] = []
        for statement in kept:
            parts += self._walk(statement, statement.lineno)
            if len(parts) > MAX_SYMBOLS:  # the rest would only take time
                raise Unreadable("завеликий код")
        return parts

    def _walk(self, node: ast.AST, line: int) -> list[_Part]:
        """The symbols of a node; ``line`` is for nodes that do not know their own."""
        line = _line_of(node, line)
        match node:
            case ast.Name(id=name):
                known = name in _BUILTINS and name not in self._own
                return [(name, "", line) if known else ("name", name, line)]
            case ast.Constant(value=value):
                return [(*_constant(value), line)]
            case ast.Attribute(value=value, attr=attr):
                last = (".name", attr) if attr in self._own_after_dot else (f".{attr}", "")
                return [*self._walk(value, line), (*last, node.end_lineno or line)]
            case ast.arg(arg=name):
                return [("arg", name, line)]
            case ast.keyword(arg=name, value=value):
                return [("keyword", name or "", line), *self._walk(value, line)]
            case ast.JoinedStr(values=values) | ast.TemplateStr(values=values):
                texts = [value.value for value in values if isinstance(value, ast.Constant)]
                parts = [("text", repr(texts), line)]
                for value in values:
                    if isinstance(value, (ast.FormattedValue, ast.Interpolation)):
                        parts += self._walk(value.value, line)
                return parts
            case ast.BinOp(left=left, op=op, right=right):
                sides = [self._walk(left, line), self._walk(right, line)]
                if isinstance(op, _SYMMETRIC):
                    sides.sort(key=_kinds)
                return [(type(op).__name__, "", line), *sides[0], *sides[1]]
            case ast.BoolOp(op=op, values=values):
                sides = sorted((self._walk(value, line) for value in values), key=_kinds)
                return [(type(op).__name__, "", line), *itertools.chain.from_iterable(sides)]
            case ast.Compare(left=left, ops=[op], comparators=[right]):
                sides, sign = [self._walk(left, line), self._walk(right, line)], type(op)
                if sign in _MIRRORED:
                    sides.reverse()
                    sign = _MIRRORED[sign]
                elif sign in (ast.Eq, ast.NotEq):
                    sides.sort(key=_kinds)
                return [*sides[0], (sign.__name__, "", line), *sides[1]]
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                source = node.module or "." if isinstance(node, ast.ImportFrom) else None
                return [
                    (f"import {source or alias.name}", f"{alias.name} {alias.asname}", line) for alias in aliases
                ]
            case ast.List() | ast.Tuple() | ast.Set() | ast.Dict():
                parts = [(type(node).__name__, "", line)]
                inside = itertools.chain.from_iterable(self._walk(item, line) for item in ast.iter_child_nodes(node))
                for kind, run in itertools.groupby(inside, key=lambda part: part[0]):
                    if kind in ("number", "text"):  # in a row they are one symbol, however long the table is
                        values = list(run)
                        parts.append((kind, " ".join(own for _, own, _ in values), values[0][2]))
                    else:
                        parts += run
                return parts
        return self._walk_fields(node, line)

    def _walk_fields(self, node: ast.AST, line: int) -> list[_Part]:
        """The name of the node, all that it holds and, after blocks of statements, their end."""
        parts: list[_Part] = []
        names: list[str] = []
        end = None
        for field, value in ast.iter_fields(node):
            if field in _TYPES:
                continue
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                if field in ("orelse", "finalbody"):
                    parts.append((field, "", value[0].lineno))
                parts += self.block(value)
                end = parts[-1][2] if parts else line
                continue
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, ast.AST):
                    parts += self._walk(item, line)
                elif isinstance(item, str):
                    names.append(item)
        if not isinstance(node, _SILENT):
            parts.insert(0, (type(node).__name__, " ".join(names), line))
        if end is not None:
            parts.append((_END, "", end))
        return parts


# --- equal pieces of two programs -------------------------------------------------------------

# A program is compared as a string where every symbol is one character.
WALL = "\0"  # no piece goes through it: the code of the teacher, a border between files
_OTHER_WALL = "\1"
_FIRST_LETTER, _LAST_LETTER = 2, sys.maxunicode

_FREE = re.compile(rb"\x01{%d,}" % RUN)

type _Piece = tuple[int, int, int]  # where it begins in the one and in the other program, its length


class _Alphabet:
    """Gives every symbol its own character."""

    def __init__(self) -> None:
        self._letters: dict[str, str] = {}
        self._numbers = itertools.count(_FIRST_LETTER)

    def write(self, symbols: Iterable[Symbol | None]) -> str:
        return "".join(self._letter(symbol.text) if symbol else WALL for symbol in symbols)

    def _letter(self, text: str) -> str:
        # Two threads may meet a new symbol at once: both draw a number, both get the letter that came first.
        letter = self._letters.get(text)
        return letter or self._letters.setdefault(text, chr(min(next(self._numbers), _LAST_LETTER)))


def _places(text: str) -> dict[str, list[int]]:
    """Where every ``RUN`` symbols in a row begin."""
    places: defaultdict[str, list[int]] = defaultdict(list)
    for at in range(len(text) - RUN + 1):
        run = text[at : at + RUN]
        if WALL not in run:
            places[run].append(at)
    return dict(places)


def _pieces(
    one: str, other: str, places: Mapping[str, list[int]], places_in_other: Mapping[str, list[int]]
) -> list[_Piece]:
    """Equal pieces of two programs, the longest first; every symbol is taken once."""
    other = other.replace(WALL, _OTHER_WALL)  # two walls are never equal
    back, back_in_other = one[::-1], other[::-1]
    runs = places.keys() & places_in_other.keys()
    most = min(MOST_PLACES, MOST_TRIES // len(one)) if runs else 0
    not_tried = {place for run in runs for place in places_in_other[run][most:]}
    whole: set[_Piece] = set()  # the length comes first, with a minus: the heap gives the longest
    for run in runs:
        for start, place in itertools.product(places[run], places_in_other[run][:most]):
            before = 0
            if start and place and one[start - 1] == other[place - 1]:  # the piece begins earlier
                if place - 1 not in not_tried:
                    continue  # and is found from there
                before = _equal(back, back_in_other, len(one) - start - RUN, len(other) - place - RUN) - RUN
            whole.add((-_equal(one, other, start, place) - before, start - before, place - before))
    found = list(whole)
    heapify(found)
    free, free_in_other = bytearray(b"\1") * len(one), bytearray(b"\1") * len(other)
    pieces: list[_Piece] = []
    while found:
        length, start, place = heappop(found)
        length = -length
        left = int.from_bytes(free[start : start + length]) & int.from_bytes(free_in_other[place : place + length])
        for part in _FREE.finditer(left.to_bytes(length)) if left else ():
            begin, end = part.span()
            if end - begin < length:  # shorter pieces may be longer than what is left of this one
                heappush(found, (begin - end, start + begin, place + begin))
            else:
                free[start : start + length] = free_in_other[place : place + length] = bytes(length)
                pieces.append((start, place, length))
    return pieces


def _equal(one: str, other: str, start: int, place: int) -> int:
    """How many symbols are equal from these places on; the first ``RUN`` are."""
    length, step, grow = RUN, RUN, True
    most = min(len(one) - start, len(other) - place)
    while step and length < most:  # one symbol at a time would take seconds on thousands of equal lines
        at, there = start + length, place + length
        if one[at : at + step] == other[there : there + step]:
            length = min(length + step, most)
        else:
            grow = False
        step = step * 2 if grow else step // 2
    return length


def _has_almost_all(text: str, pieces: Sequence[str]) -> list[bool]:
    """Which pieces a program has: the parts may stand in any order, as in the percentage."""
    runs = {text[at : at + RUN] for at in range(len(text) - RUN + 1)}
    answers = []
    for piece in pieces:
        found = bytearray(len(piece))
        for at in range(len(piece) - RUN + 1):
            if piece[at : at + RUN] in runs:
                found[at : at + RUN] = b"\1" * RUN
        answers.append(_percent(found.count(1), len(piece)) >= ALMOST_ALL)
    return answers


def _match(one: str, other: str) -> list[_Piece]:
    """The pieces of any two programs, the same ones whichever comes first."""
    if _order(other) < _order(one):
        return [(start, place, length) for place, start, length in _match(other, one)]
    return _pieces(one, other, _places(one), _places(other))


def _order(text: str) -> tuple[int, str]:
    return len(text), text


def _size(text: str) -> int:
    return len(text) - text.count(WALL)


def _percent(common: int, size: int) -> int:
    return 100 * common // max(1, size)


# --- which pairs are unusual ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Entry:
    """A work and its author; works of one person are not compared with each other."""

    id: str
    person: str


class Verdict(NamedTuple):
    usual: int | None  # how similar to the others the less similar of the two is; None: not enough code to say
    marked: bool
    crowd: bool  # most of the others are similar to both, so nothing can be said


_NO_VERDICT = Verdict(None, marked=False, crowd=False)


class Group:
    """The rule of the mark: a similarity is unusual against the similarity of one of the two to everybody else.

    The other one may have a common solution that is like many.
    ``percents`` holds every pair of works of different people.
    """

    def __init__(
        self, entries: Sequence[Entry], sizes: Mapping[str, int], percents: Mapping[tuple[str, str], int]
    ) -> None:
        self._percents = percents
        self._people: dict[str, int] = {}
        self._author: dict[str, int] = {}  # of works that are large enough
        for entry in entries:
            if sizes[entry.id] >= LEAST_SIZE:
                self._author[entry.id] = self._people.setdefault(entry.person, len(self._people))
        closest: dict[str, dict[int, int]] = {work: {} for work in self._author}  # one work of every person
        for pair, percent in percents.items():
            for work, other in (pair, pair[::-1]):
                if work in closest and other in closest:
                    person = self._author[other]
                    closest[work][person] = max(percent, closest[work].get(person, 0))
        # Rows are sorted once and people are bits of a number: a class where everyone is alike has many pairs.
        self._rows = {
            work: sorted(((percent, person) for person, percent in row.items()), reverse=True)
            for work, row in closest.items()
        }
        self._similar = {
            work: sum(1 << person for person, percent in row.items() if percent >= FLOOR)
            for work, row in closest.items()
        }

    def verdict(self, a: str, b: str) -> Verdict:
        others = len(self._people) - 2
        if a not in self._author or b not in self._author or others < 1:
            return _NO_VERDICT
        pair = 1 << self._author[a] | 1 << self._author[b]
        companions = self._similar[a] & self._similar[b] & ~pair
        crowd = 2 * companions.bit_count() > others
        if crowd:
            companions = 0
        rest = others - companions.bit_count()
        usual = min(self._usual(work, pair | companions, rest) for work in (a, b))
        percent = self._percents[(a, b) if (a, b) in self._percents else (b, a)]
        unusual = percent >= FLOOR and percent - usual >= GAP
        return Verdict(usual, marked=unusual and not crowd and len(self._people) >= LEAST_PEOPLE, crowd=crowd)

    def _usual(self, work: str, left_out: int, rest: int) -> int:
        """The line that nine of ten people do not pass."""
        above = rest - 1 - min(rest - 1, 9 * rest // 10)
        for percent, person in self._rows[work]:
            if not left_out >> person & 1:
                if not above:
                    return percent
                above -= 1
        return 0


# --- the works of a task ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Pair:
    """A row of the list."""

    a: str
    b: str
    percent: int
    usual: int | None
    longest: int  # symbols of the longest equal piece
    lines: int  # and its lines in the work ``a``
    marked: bool


@dataclass(frozen=True, slots=True)
class Board:
    """All that the page about similarity shows. Works are named by their ids."""

    pairs: list[Pair]  # one for every two people
    more: int  # rows that were left out
    groups: list[list[str]]  # three or more people linked by marks, a work of each
    crowd: bool
    small: list[str]
    unread: dict[str, str]  # and why
    own: int  # pairs of works of one person
    done: int  # pairs compared so far
    total: int


class Place(NamedTuple):
    file: str
    first: int
    last: int


@dataclass(frozen=True, slots=True)
class Fragment:
    """An equal piece of two works; 1 is the longest."""

    number: int
    places: tuple[Place, Place]
    symbols: int
    others: int  # works of other people that have almost all of it, if only in parts


type Marks = dict[tuple[str, int], int]  # file and line -> number of the fragment, 0 for the code of the teacher


@dataclass(frozen=True, slots=True)
class PairView:
    percents: tuple[int, int]  # how much of each work is in the other
    with_names: int  # the same when names, numbers and texts have to be equal too
    fragments: list[Fragment]
    marks: tuple[Marks, Marks]
    unread: int  # works of other people that cannot be compared, so nobody knows what they have
    complete: bool  # ``False``: some works were not read in time, so more people may have the same pieces


type Reader = Callable[[str], Mapping[str, bytes]]  # the id of a work -> its files


class _Program(NamedTuple):
    text: str
    size: int
    lines: array[int]


class _Likeness(NamedTuple):
    common: int  # symbols
    longest: int  # symbols of the longest piece and its beginning in both programs
    start: int
    place: int


class Comparison:
    """The works of one task. What was counted stays in memory; several threads may ask at once."""

    def __init__(self, shared: Mapping[str, bytes] | None = None) -> None:
        self._alphabet = _Alphabet()
        self._shared: set[str] = set()  # runs of the code that the teacher gave to everybody
        self._programs: dict[str, _Program | str] = {}  # or why the work cannot be compared
        self._likeness: dict[tuple[str, str], _Likeness] = {}  # of two texts: many works have the same one
        self._counting = threading.Lock()
        self._last: tuple[object, Board] | None = None
        readable = {}
        for name, code in (shared or {}).items():
            with suppress(Unreadable):
                self._share({name: code})
                readable[name] = code
        with suppress(Unreadable):  # files that use each other's classes look different together
            self._share(readable)

    def _share(self, files: Mapping[str, bytes]) -> None:
        self._shared.update(_places(self._alphabet.write(symbols(files))))

    def _write(self, chain: Sequence[Symbol | None]) -> str:
        text = self._alphabet.write(chain)
        shared = bytearray(len(text))
        for run, places in _places(text).items() if self._shared else ():
            if run in self._shared:
                for at in places:
                    shared[at : at + RUN] = b"\1" * RUN
        return "".join(WALL if hidden else letter for letter, hidden in zip(text, shared, strict=True))

    def board(
        self,
        entries: Sequence[Entry],
        read: Reader,
        *,
        longest_first: bool = False,
        fresh: frozenset[str] | None = None,
        budget_s: float = 20.0,
    ) -> Board:
        """The list of pairs; with ``fresh``, only pairs that have one of these works.

        Counts no longer than ``budget_s`` and goes on at the next call. Until everything is counted there are
        neither marks nor usual similarities.
        """
        question = (tuple(entries), longest_first, fresh)
        if self._last and self._last[0] == question:
            return self._last[1]
        deadline = monotonic() + budget_s
        if self._counting.acquire(timeout=budget_s):
            try:
                self._forget_all_but({entry.id for entry in entries})
                self._load(entries, read, deadline)
                self._count(entries, deadline)
            finally:
                self._counting.release()
        board, finished = self._sum_up(entries, longest_first=longest_first, fresh=fresh)
        if finished:
            self._last = question, board
        return board

    def _forget_all_but(self, works: set[str]) -> None:
        gone = self._programs.keys() - works
        for work in gone:
            del self._programs[work]
        if gone:
            left = list(self._programs.values())  # a copy: the page of a pair may be adding works
            texts = {program.text for program in left if isinstance(program, _Program)}
            for pair in [pair for pair in self._likeness if not texts.issuperset(pair)]:
                del self._likeness[pair]

    def _load(self, entries: Iterable[Entry], read: Reader, deadline: float) -> None:
        for entry in entries:
            if entry.id in self._programs:
                continue
            if monotonic() > deadline:
                return
            try:
                chain = symbols(read(entry.id))
            except Unreadable as error:
                self._programs[entry.id] = str(error)
                continue
            text = self._write(chain)
            lines = array("I", [symbol.line if symbol and symbol.text != _END else 0 for symbol in chain])
            self._programs[entry.id] = _Program(text, _size(text), lines)

    def _count(self, entries: Iterable[Entry], deadline: float) -> None:
        """Compares what has not been compared; small works go first, so that a huge one holds up nobody."""
        authors: defaultdict[str, set[str]] = defaultdict(set)
        for entry in entries:
            if isinstance(program := self._programs.get(entry.id), _Program):
                authors[program.text].add(entry.person)
        texts = sorted(authors, key=_order)
        kept: dict[str, dict[str, list[int]]] = {}
        room = MOST_KEPT

        def places(text: str) -> dict[str, list[int]]:
            nonlocal room
            if text in kept:
                return kept[text]
            found = _places(text)
            if len(text) <= room:
                kept[text] = found
                room -= len(text)
            return found

        for number, other in enumerate(texts):
            places_in_other = None
            for one in texts[: number + 1]:
                if (one, other) in self._likeness or len(authors[one] | authors[other]) < 2:
                    continue
                if monotonic() > deadline:
                    return
                if places_in_other is None:
                    places_in_other = places(other)
                pieces = _pieces(one, other, places(one), places_in_other)
                start, place, longest = pieces[0] if pieces else (0, 0, 0)
                common = sum(length for *_, length in pieces)
                self._likeness[one, other] = _Likeness(common, longest, start, place)

    def _likeness_of(self, a: _Program, b: _Program) -> _Likeness | None:
        """What is counted about the two, seen from the first one."""
        likeness = self._likeness.get((a.text, b.text))
        if likeness is None and (turned := self._likeness.get((b.text, a.text))):
            likeness = turned._replace(start=turned.place, place=turned.start)
        return likeness

    def _sum_up(
        self, entries: Sequence[Entry], *, longest_first: bool, fresh: frozenset[str] | None
    ) -> tuple[Board, bool]:
        """The list out of what is counted so far, and whether that is everything."""
        programs = {entry.id: self._programs.get(entry.id) for entry in entries}
        unread = {work: program for work, program in programs.items() if isinstance(program, str)}
        sizes = {work: program.size for work, program in programs.items() if isinstance(program, _Program)}
        works = [entry for entry in entries if entry.id not in unread]
        found: list[tuple[Entry, Entry, int, _Likeness]] = []
        own = total = 0
        for a, b in itertools.combinations(works, 2):
            if a.person == b.person:
                own += 1
                continue
            total += 1
            if a.id in sizes and b.id in sizes and (likeness := self._likeness_of(programs[a.id], programs[b.id])):
                found.append((a, b, _percent(likeness.common, min(sizes[a.id], sizes[b.id])), likeness))
        finished = len(found) == total and len(sizes) == len(works)

        group = Group(works, sizes, {(a.id, b.id): percent for a, b, percent, _ in found}) if finished else None
        crowd = False
        best: dict[frozenset[str], _Row] = {}
        for a, b, percent, likeness in found:
            verdict = group.verdict(a.id, b.id) if group and percent >= FLOOR else _NO_VERDICT
            crowd = crowd or verdict.crowd
            if fresh is not None and fresh.isdisjoint((a.id, b.id)):
                continue
            full = min(sizes[a.id], sizes[b.id]) >= LEAST_SIZE
            order = (likeness.longest, percent) if longest_first else (percent, likeness.longest)
            row = _Row(verdict.marked, full, order, a, b, percent, likeness)
            people = frozenset((a.person, b.person))
            if people not in best or row[:3] > best[people][:3]:
                best[people] = row
        rows = sorted(best.values(), key=lambda row: (row.marked, row.order), reverse=True)

        pairs = []
        for marked, _, _, a, b, percent, (_, longest, start, _) in rows[:MOST_ROWS]:
            usual = group.verdict(a.id, b.id).usual if group else None
            lines = programs[a.id].lines[start : start + longest]
            pairs.append(Pair(a.id, b.id, percent, usual, longest, _height(lines), marked))
        board = Board(
            pairs=pairs,
            more=len(rows) - len(pairs),
            groups=_groups([(row.a, row.b) for row in rows if row.marked]),
            crowd=crowd,
            small=[work for work, size in sizes.items() if size < LEAST_SIZE],
            unread=unread,
            own=own,
            done=len(found),
            total=total,
        )
        return board, finished

    def pair(
        self, a: str, b: str, entries: Sequence[Entry], read: Reader, *, budget_s: float = 20.0
    ) -> PairView:
        """Two works side by side. ``Unreadable`` when one of them cannot be compared."""
        works = read(a), read(b)
        chains = [symbols(files) for files in works]
        texts = [self._write(chain) for chain in chains]
        sizes = [_size(text) for text in texts]
        pieces = _match(*texts)
        common = sum(length for *_, length in pieces)

        names = _Alphabet()
        named = [  # the same symbols with their names, and the same walls
            "".join(WALL if plain == WALL else letter for letter, plain in zip(letters, text, strict=True))
            for letters, text in zip([names.write(symbols(files, names=True)) for files in works], texts, strict=True)
        ]
        self._load(entries, read, monotonic() + budget_s)
        authors = {entry.person for entry in entries if entry.id in (a, b)}
        others = [self._programs.get(entry.id) for entry in entries if entry.person not in authors]
        parts = [texts[0][start : start + length] for start, _, length in pieces]
        having = [_has_almost_all(program.text, parts) for program in others if isinstance(program, _Program)]
        return PairView(
            percents=(_percent(common, sizes[0]), _percent(common, sizes[1])),
            with_names=_percent(sum(length for *_, length in _match(*named)), min(sizes)),
            fragments=[
                Fragment(
                    number,
                    (_place(chains[0][start : start + length]), _place(chains[1][place : place + length])),
                    length,
                    others=sum(answers[number - 1] for answers in having),
                )
                for number, (start, place, length) in enumerate(pieces, 1)
            ],
            marks=(
                _marks(chains[0], texts[0], [(start, length) for start, _, length in pieces]),
                _marks(chains[1], texts[1], [(place, length) for _, place, length in pieces]),
            ),
            unread=sum(isinstance(program, str) for program in others),
            complete=all(entry.id in self._programs for entry in entries),
        )


class _Row(NamedTuple):
    """A pair of works. Of all the works of two people the pair with the largest first three fields is shown."""

    marked: bool
    full: bool  # both have enough code for conclusions
    order: tuple[int, int]
    a: Entry
    b: Entry
    percent: int
    likeness: _Likeness


def _height(lines: Sequence[int]) -> int:
    """How many lines a piece takes; 0 stands for the end of a block."""
    seen = [line for line in lines if line]
    return max(seen) - min(seen) + 1 if seen else min(1, len(lines))


def _groups(marked: Sequence[tuple[Entry, Entry]]) -> list[list[str]]:
    """Three or more people linked by marked pairs: a work of each, the largest group first."""
    groups: list[set[str]] = []
    for a, b in marked:
        touched = [group for group in groups if a.person in group or b.person in group]
        groups = [group for group in groups if group not in touched]
        groups.append({a.person, b.person}.union(*touched))
    works: dict[str, str] = {}
    for entry in itertools.chain.from_iterable(marked):
        works.setdefault(entry.person, entry.id)
    groups = sorted((group for group in groups if len(group) > 2), key=len, reverse=True)
    return [[work for person, work in works.items() if person in group] for group in groups]


def _place(piece: Sequence[Symbol]) -> Place:
    """The lines of a piece; an end of a block would add the last line of the code before it."""
    lines = [symbol.line for symbol in piece if symbol.text != _END] or [piece[0].line]
    return Place(piece[0].file, min(lines), max(lines))


def _marks(chain: Sequence[Symbol | None], text: str, pieces: Iterable[tuple[int, int]]) -> Marks:
    """The fragment of every line: the one that has most symbols in it."""
    votes: defaultdict[tuple[str, int], Counter[int]] = defaultdict(Counter)
    for symbol, letter in zip(chain, text, strict=True):
        if symbol:
            votes[symbol.file, symbol.line].update([0] if letter == WALL else [])
    for number, (start, length) in enumerate(pieces, 1):
        for symbol in chain[start : start + length]:
            if symbol:
                votes[symbol.file, symbol.line][number] += 1
    marks = {line: counts.most_common(1)[0][0] for line, counts in votes.items() if counts}
    for (file, line), (next_file, next_line) in itertools.pairwise(sorted(votes)):
        number = marks.get((file, line))
        if file == next_file and number is not None and number == marks.get((file, next_line)):
            marks.update({(file, blank): number for blank in range(line + 1, next_line)})  # and comments
    return marks
