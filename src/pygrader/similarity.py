"""Compares programs of students: the same code is found whatever its names, comments and order are.

Nothing here knows about the database or the pages. A program is parsed, never compiled and never run.
"""

from __future__ import annotations

import ast
import builtins
import re
import warnings
from collections.abc import Iterable, Mapping
from itertools import chain
from typing import NamedTuple

MAX_BYTES = 256 * 1024
MAX_SYMBOLS = 10_000

_PROGRAM = "<program of a student>"  # its file name for the parser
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

    Own names, numbers and texts are all alike, unless ``names`` asks to keep them.
    """
    programs = {name: files[name] for name in sorted(files) if name.endswith(".py")}
    if sum(map(len, programs.values())) > MAX_BYTES:
        raise Unreadable("завеликий код")
    # The parser would write lines of the program into the log because of such things as "\d".
    warnings.filterwarnings("ignore", category=SyntaxWarning, module=re.escape(_PROGRAM))
    try:
        trees = {name: ast.parse(code, _PROGRAM) for name, code in programs.items()}
        reader = _Reader(trees.values(), keep_names=names)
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
        result += [Symbol(text, name, line) for text, line in parts]
    return result


type _Part = tuple[str, int]  # a symbol and its line

_MIRRORED = {ast.Gt: ast.Lt, ast.GtE: ast.LtE}
_SYMMETRIC = (ast.Add, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor)
_ACTIONS = (ast.Call, ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)
_SILENT = (ast.expr_context, ast.arguments, ast.Expr)
_TYPES = ("annotation", "returns", "type_comment", "type_params")


def _texts(parts: list[_Part]) -> list[str]:
    return [text for text, _line in parts]


def _line_of(node: ast.AST, default: int) -> int:
    """Where a node stands; ``case``, ``with`` and such do not know it, but their first part does."""
    if hasattr(node, "lineno"):
        return node.lineno
    return next((part.lineno for part in ast.iter_child_nodes(node) if hasattr(part, "lineno")), default)


def _names_of(node: ast.AST) -> list[str]:
    """The names written in the node itself, not in its parts."""
    values = (value if isinstance(value, list) else [value] for _field, value in ast.iter_fields(node))
    return [value for value in chain.from_iterable(values) if isinstance(value, str)]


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


class _Reader:
    """Turns the trees of one work into symbols."""

    def __init__(self, trees: Iterable[ast.Module], *, keep_names: bool) -> None:
        self._keep = keep_names
        self._own: set[str] = set()  # names that the work gives to its own things
        self._used: set[str] = set()  # variables whose value is read somewhere
        for node in chain.from_iterable(map(ast.walk, trees)):
            self._note_names(node)

    def _note_names(self, node: ast.AST) -> None:
        match node:
            case ast.Name(id=name, ctx=ast.Load()) | ast.AugAssign(target=ast.Name(id=name)):
                self._used.add(name)
            case ast.alias(name=module, asname=alias):
                self._own.add((alias or module).split(".")[0])
            case (
                ast.Name(id=name)
                | ast.Attribute(attr=name, ctx=ast.Store() | ast.Del())
                | ast.arg(arg=name)
                | ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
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
            case ast.If(test=ast.Constant(value=value), orelse=[]):
                return not value
            case ast.Assign(targets=targets, value=value):
                return all(
                    isinstance(target, ast.Name) and target.id not in self._used for target in targets
                ) and not any(isinstance(node, _ACTIONS) for node in ast.walk(value))
        return False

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

    def _constant(self, value: object) -> str:
        if value is None or value is ... or isinstance(value, bool):
            return repr(value)
        if self._keep:
            return f"{value:x}" if isinstance(value, int) else repr(value)  # any length of a number
        return "text" if isinstance(value, (str, bytes)) else "number"

    def _walk(self, node: ast.AST, line: int) -> list[_Part]:
        """The symbols of a node; ``line`` is for nodes that do not know their own."""
        line = _line_of(node, line)
        keep = self._keep
        match node:
            case ast.Name(id=name):
                known = keep or (name in _BUILTINS and name not in self._own)
                return [(name if known else "name", line)]
            case ast.Constant(value=value):
                return [(self._constant(value), line)]
            case ast.Attribute(value=value, attr=attr):
                known = keep or attr not in self._own
                return [*self._walk(value, line), (f".{attr}" if known else ".name", node.end_lineno or line)]
            case ast.arg(arg=name):
                return [(f"arg {name}" if keep else "arg", line)]
            case ast.keyword(arg=name, value=value):
                return [(f"keyword {name}" if keep else "keyword", line), *self._walk(value, line)]
            case ast.JoinedStr(values=values) | ast.TemplateStr(values=values):
                parts = [("text", line)]
                for value in values:
                    if isinstance(value, (ast.FormattedValue, ast.Interpolation)):
                        parts += self._walk(value.value, line)
                    elif keep:
                        parts += self._walk(value, line)
                return parts
            case ast.BinOp(left=left, op=op, right=right):
                sides = [self._walk(left, line), self._walk(right, line)]
                if isinstance(op, _SYMMETRIC):
                    sides.sort(key=_texts)
                return [(type(op).__name__, line), *sides[0], *sides[1]]
            case ast.BoolOp(op=op, values=values):
                sides = sorted((self._walk(value, line) for value in values), key=_texts)
                return [(type(op).__name__, line), *chain.from_iterable(sides)]
            case ast.Compare(left=left, ops=[op], comparators=[right]):
                sides, sign = [self._walk(left, line), self._walk(right, line)], type(op)
                if sign in _MIRRORED:
                    sides.reverse()
                    sign = _MIRRORED[sign]
                elif sign in (ast.Eq, ast.NotEq):
                    sides.sort(key=_texts)
                return [*sides[0], (sign.__name__, line), *sides[1]]
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                source = node.module or "." if isinstance(node, ast.ImportFrom) else None
                return [
                    (f"import {source or alias.name}" + (f" {alias.name} {alias.asname}" if keep else ""), line)
                    for alias in aliases
                ]
            case ast.List() | ast.Tuple() | ast.Set() | ast.Dict():
                parts = [(type(node).__name__, line)]
                for part in chain.from_iterable(self._walk(item, line) for item in ast.iter_child_nodes(node)):
                    if part[0] not in ("number", "text") or part[0] != parts[-1][0]:
                        parts.append(part)  # numbers in a row are one symbol, however long the table is
                return parts
        return self._walk_fields(node, line)

    def _walk_fields(self, node: ast.AST, line: int) -> list[_Part]:
        """The name of the node, all that it holds and, after blocks of statements, their end."""
        parts: list[_Part] = []
        if not isinstance(node, _SILENT):
            parts.append((" ".join([type(node).__name__, *(_names_of(node) if self._keep else ())]), line))
        end = None
        for field, value in ast.iter_fields(node):
            if field in _TYPES:
                continue
            if isinstance(value, ast.AST):
                parts += self._walk(value, line)
            elif isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                if field in ("orelse", "finalbody"):
                    parts.append((field, value[0].lineno))
                parts += self.block(value)
                end = parts[-1][1]
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        parts += self._walk(item, line)
        if end is not None:
            parts.append(("end", end))
        return parts
