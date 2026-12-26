"""What the tests hold in place of the submission's modules, functions and objects.

Every stand-in passes the work on to the student process through ``_pg_peer``, the ``StudentPeer``
of ``pygrader_judge.py``. Plain data never needs one: it is copied and belongs to the tests.

A stand-in is *trusted* when the reference solution has a function, a class or an object in the same
place too. Where the reference has plain data, an object must not answer the test's question itself:
its ``startswith()`` or ``__contains__`` could agree with anything.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import opcode
import operator
import sys
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pygrader_wire as wire

if TYPE_CHECKING:
    from pygrader_judge import StudentPeer

_SET = object.__setattr__
_ABSENT = object()
_FORWARDED_DUNDERS = frozenset({"__name__", "__qualname__", "__annotations__", "__defaults__", "__wrapped__"})


class StudentGoneError(Exception):
    """The student process stopped answering; every later call fails the same way."""


class UnexpectedObjectError(Exception):
    """A test let a function or an object of the submission answer for plain data."""


def unexpected(what: str, place: str) -> UnexpectedObjectError:
    place = place.lstrip(".") or "the submission"
    return UnexpectedObjectError(f"{place} gives {what}, but in the reference solution it gives plain data")


def describe(error: BaseException) -> str:
    """``ValueError: negative``, the way pytest writes it."""
    return f"{type(error).__name__}: {error}".removesuffix(": ")


def _is_dunder(name: str) -> bool:
    return name[:2] == "__" and name[-2:] == "__"


_USES = {opcode.opmap[name] for name in ("LOAD_ATTR", "LOAD_METHOD", "IMPORT_FROM") if name in opcode.opmap}


def _is_used(frame: types.FrameType) -> bool:
    """Whether the code says ``solution.f`` and does not ask ``hasattr(solution, "f")``."""
    return frame.f_code.co_code[frame.f_lasti] in _USES


class Kept:
    """Plain data made of an object of the submission, which gets the object back and not the data."""

    _pg_id: int


_KEEPERS = {
    kind: type(kind.__name__, (kind, Kept), {}) for kind in (int, float, str, bytes, tuple, frozenset)
}


def keep_origin(value: Any, ref: int) -> Any:
    """``value`` for a test to work with. A list or a dict needs no mark: it is shared by its number."""
    if type(value) not in _KEEPERS:
        return value
    kept = _KEEPERS[type(value)](value)
    kept._pg_id = ref
    return kept


# ---- functions, classes, iterators --------------------------------------------------------------


class Remote:
    """Something that lives in the student process.

    ``_pg_path`` is how the test reached it, or "" when it has no name of its own there.
    """

    __slots__ = ("__weakref__", "_pg_hash", "_pg_id", "_pg_path", "_pg_peer", "_pg_trusted")

    def __init__(self, peer: StudentPeer, ref: int, path: str, trusted: bool) -> None:
        _SET(self, "_pg_peer", peer)
        _SET(self, "_pg_id", ref)
        _SET(self, "_pg_path", path)
        _SET(self, "_pg_trusted", trusted)
        _SET(self, "_pg_hash", ref)

    def __getattr__(self, name: str) -> Any:
        __tracebackhide__ = True
        if _is_dunder(name) and name not in _FORWARDED_DUNDERS:
            raise AttributeError(name)
        try:
            return self._pg_peer.get(self, name)
        except AttributeError as error:
            if _is_used(sys._getframe(1)):
                self._pg_peer.lacks(f".{name}", error)
            raise

    def __repr__(self) -> str:
        if self._pg_path and not isinstance(self, StudentObject):
            return f"<{self._pg_path}>"
        try:
            return self._pg_peer.op("repr", (self,), ".__repr__()")
        except Exception:  # noqa: BLE001 - only used to describe a failure that already happened
            return f"<{type(self).__name__} object>"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Remote) and other._pg_id == self._pg_id

    def __hash__(self) -> int:
        return hash(self._pg_hash)

    def __copy__(self) -> Any:
        return self

    def __deepcopy__(self, _memo: object) -> Any:
        return self


class StudentFunction(Remote):
    """A function or method. It can be called; its results are checked like any others."""

    __slots__ = ()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        return self._pg_peer.call(self, args, kwargs, f"{self._pg_path}()")

    def __instancecheck__(self, obj: object) -> bool:
        __tracebackhide__ = True
        # A namedtuple may have come as plain data. Other plain data is never of a student class.
        return isinstance(obj, Remote | tuple) and bool(self._pg_peer.op("isinstance", (obj, self), ""))

    def __subclasscheck__(self, cls: object) -> bool:
        __tracebackhide__ = True
        return isinstance(cls, Remote) and bool(self._pg_peer.op("issubclass", (cls, self), ""))


class StudentClass(StudentFunction):
    """A class of the submission, where the reference solution has a class too."""

    __slots__ = ()

    @property
    def __bases__(self) -> tuple[type, ...]:
        """Python asks for them in ``issubclass(solution.Stack, list)``."""
        return (wire.BUILTIN_CLASSES[self._pg_peer.op("base", (self,), "")],)

    def __bool__(self) -> bool:
        return True

    def __mro_entries__(self, _bases: tuple[Any, ...]) -> tuple[type, ...]:
        __tracebackhide__ = True
        self._pg_peer.refuse("a test cannot define a subclass of the student's class")

    def __setattr__(self, name: str, value: object) -> None:
        __tracebackhide__ = True
        self._pg_peer.set(self, name, value)

    def __delattr__(self, name: str) -> None:
        __tracebackhide__ = True
        self._pg_peer.delete(self, name)


class StudentIterator(Remote):
    """A generator or iterator. It may come in place of a list: each item is checked on its own."""

    __slots__ = ()

    def __iter__(self) -> Any:
        __tracebackhide__ = True
        items = self._pg_peer.op("iter", (self,), self._pg_path)
        return self if isinstance(items, StudentIterator) and items._pg_id == self._pg_id else items

    def __next__(self) -> Any:
        __tracebackhide__ = True
        return self._pg_peer.op("next", (self,), items_of(self._pg_path))


def items_of(place: str) -> str:
    """One place for the items, whether they come from a list, a generator or an object."""
    return place if place.endswith("[]") else f"{place}[]"


# ---- objects ------------------------------------------------------------------------------------

_ITEM_OPERATORS = frozenset({"iter", "next", "reversed", "getitem"})


def _forward(op: str, dunder: str, *, reflected: bool = False) -> Callable[..., Any]:
    def method(self: Remote, *args: Any) -> Any:
        __tracebackhide__ = True
        operands = (args[0], self) if reflected else (self, *args)
        start = "" if self._pg_trusted else self._pg_path
        place = items_of(start) if op in _ITEM_OPERATORS else f"{start}.{dunder}()"
        return self._pg_peer.op(op, operands, place)

    return method


def _compare(op: str, dunder: str) -> Callable[..., Any]:
    def method(self: StudentObject, other: object) -> Any:
        __tracebackhide__ = True
        if isinstance(other, Remote):
            if self._pg_peer.decoding:
                return NotImplemented  # two items of a set that has just arrived are not equal
            return self._pg_peer.op(op, (self, other), f".{dunder}()")
        # The expected value stays here: forwarding it would let the student's ``__eq__`` agree to
        # anything. A class built on list, int, ... still compares by the data it holds now.
        base = self._pg_peer.base(self)
        return NotImplemented if base is None else getattr(operator, op)(base[0], other)

    return method


class StudentObject(Remote):
    """An instance of a student class, where the reference has an object too.

    ``__len__``, ``__add__``, ... are added per class, only those the student's class has.
    """

    __slots__ = ()

    def __setattr__(self, name: str, value: object) -> None:
        __tracebackhide__ = True
        self._pg_peer.set(self, name, value)

    def __delattr__(self, name: str) -> None:
        __tracebackhide__ = True
        self._pg_peer.delete(self, name)

    def __hash__(self) -> int:
        if self._pg_hash is None:
            raise TypeError(f"unhashable type: {type(self).__name__!r}")
        return self._pg_hash

    def __copy__(self) -> Any:
        return self._pg_peer.op("copy", (self,), self._pg_path or ".__copy__()")

    def __deepcopy__(self, _memo: object) -> Any:
        return self._pg_peer.op("deepcopy", (self,), self._pg_path or ".__copy__()")

    __str__ = _forward("str", "__str__")
    __format__ = _forward("format", "__format__")
    __eq__ = _compare("eq", "__eq__")
    __ne__ = _compare("ne", "__ne__")
    __lt__ = _compare("lt", "__lt__")
    __le__ = _compare("le", "__le__")
    __gt__ = _compare("gt", "__gt__")
    __ge__ = _compare("ge", "__ge__")


class UnexpectedObject(StudentObject):
    """An object where the reference has plain data.

    A test may ignore it, give it back, read its fields, loop over it, call the methods that plain
    data does not have. What it answers is then checked. But ``obj.startswith("Hello")`` and
    ``obj - 3.14`` would tell it the expected value and leave the verdict to it: such a test fails,
    unless the class is built on str, list, dict, ... and a plain copy can answer here.
    """

    __slots__ = ()


def _on_copy(dunder: str) -> Callable[..., Any]:
    def method(self: UnexpectedObject, *args: Any) -> Any:
        __tracebackhide__ = True
        copy = self._pg_peer.base(self)
        if copy is None:
            error = unexpected(f"an object of class {type(self).__name__}", self._pg_path)
            self._pg_peer.foul = str(error)
            raise error
        return getattr(copy[0], dunder)(*args) if hasattr(copy[0], dunder) else NotImplemented

    return method


def _call(self: StudentObject, *args: Any, **kwargs: Any) -> Any:
    __tracebackhide__ = True
    return self._pg_peer.call(self, args, kwargs, f"{self._pg_path}()")


def _exit(self: StudentObject, cls: type | None, exc: BaseException | None, _tb: object) -> Any:
    __tracebackhide__ = True
    return self._pg_peer.leave(self, cls, exc)


_METHODS = {"call": _call, "exit": _exit}
for _name in wire.UNARY:
    _METHODS[_name] = _forward(_name, f"__{_name}__")
for _name in wire.BINARY:
    _METHODS[_name] = _forward(_name, f"__{_name}__")
    _METHODS["r" + _name] = _forward(_name, f"__r{_name}__", reflected=True)
    _METHODS["i" + _name] = _forward("i" + _name, f"__i{_name}__")
for _name in ("len", "iter", "contains", "getitem"):  # iterating an Enum, Color["RED"]
    setattr(StudentClass, f"__{_name}__", _forward(_name, f"__{_name}__"))

# Set after the classes exist: a docstring of the proxy must not stand in for the student's.
_DOC = property(lambda self: self._pg_peer.get(self, "__doc__"))
for _cls in (StudentFunction, StudentClass, StudentObject):
    _cls.__doc__ = _DOC  # type: ignore[assignment]


def object_class(name: str, operators: tuple[str, ...], plain: type, trusted: bool) -> type[StudentObject]:
    """A class for the stand-ins of one student class: it has the operators that class has.

    ``plain`` is the builtin type which that class extends, or ``object``.
    """
    methods: dict[str, Any] = {f"__{op}__": _METHODS[op] for op in operators}
    if plain is not object:
        methods["__class__"] = property(lambda self: plain)  # ``isinstance(stack, list)`` looks here too
    if not trusted:
        for op in {*operators} - {*wire.UNARY, "call", "exit"}:
            methods[f"__{op}__"] = _on_copy(f"__{op}__")
        methods.pop("__contains__", None)  # ``in`` then loops over the items and compares them here
    base = StudentObject if trusted else UnexpectedObject
    return type(name, (base,), {"__slots__": (), "__doc__": _DOC, **methods})


# ---- things a test must not use -----------------------------------------------------------------


class Missing:
    """Stands for a name the submission lacks: a test that uses it fails, the others still run."""

    def __init__(self, peer: StudentPeer, error: BaseException) -> None:
        _SET(self, "_pg_peer", peer)
        _SET(self, "_pg_error", error)

    def __getattr__(self, name: str) -> Any:
        __tracebackhide__ = True
        if _is_dunder(name):
            raise AttributeError(name)
        self._pg_fail()

    def _pg_fail(self, *_args: object, **_kwargs: object) -> Any:
        __tracebackhide__ = True
        self._pg_peer.foul = describe(self._pg_error)
        raise self._pg_error.with_traceback(None)

    __call__ = __iter__ = __len__ = __bool__ = __getitem__ = __contains__ = __setattr__ = _pg_fail
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __add__ = __sub__ = __mul__ = _pg_fail  # type: ignore[assignment]
    __radd__ = __rsub__ = __rmul__ = __str__ = __enter__ = __instancecheck__ = _pg_fail
    __hash__ = object.__hash__


class Unexpected(Missing):
    """A function, a class, ... where the reference has plain data: to be ignored or given back."""

    def __init__(self, peer: StudentPeer, what: str, place: str, value: object) -> None:
        super().__init__(peer, unexpected(what, place))
        _SET(self, "_pg_value", value)

    def __bool__(self) -> bool:
        return bool(self._pg_value)


# ---- modules ------------------------------------------------------------------------------------


class ModuleName(str):
    """Name of a module found as an attribute of a module: ``stats.core``, ``solution.random``."""


class StudentModule(types.ModuleType):
    """What ``import solution`` gives to a test."""

    def __getattr__(self, name: str) -> Any:
        __tracebackhide__ = True
        peer = self.__dict__.get("_pg_peer")
        if peer is None or (_is_dunder(name) and name != "__all__"):
            raise AttributeError(name)
        try:
            return peer.module_attribute(self, name)
        except AttributeError as error:
            if _is_used(sys._getframe(1)):
                peer.lacks(f"{self.__name__}.{name}", error)
            raise

    def __setattr__(self, name: str, value: object) -> None:
        __tracebackhide__ = True
        if _is_dunder(name) or isinstance(value, StudentModule):
            super().__setattr__(name, value)
            return
        peer, originals = self.__dict__["_pg_peer"], self.__dict__.setdefault("_pg_originals", {})
        if name not in originals:
            originals[name] = getattr(self, name, _ABSENT)
        peer.set(self, name, value)

    def __delattr__(self, name: str) -> None:
        __tracebackhide__ = True
        # ``monkeypatch.undo()`` deletes the replacement and expects the original to show again.
        peer, original = self.__dict__["_pg_peer"], self.__dict__.get("_pg_originals", {}).pop(name, _ABSENT)
        if original is _ABSENT:
            peer.delete(self, name)
        else:
            peer.set(self, name, original)


class StudentFinder(importlib.abc.MetaPathFinder, importlib.abc.InspectLoader):
    """Serves the submission's modules, and only those the tests import from the reference.

    It is the last finder, so a file of the submission can never replace a library or a helper
    module of the tests.
    """

    def __init__(self, peer: StudentPeer) -> None:
        self._peer = peer

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if not self._peer.serves(fullname):
            return None
        return importlib.machinery.ModuleSpec(fullname, self, is_package=self.is_package(fullname))

    def create_module(self, spec: Any) -> StudentModule:
        return StudentModule(spec.name)

    def exec_module(self, module: types.ModuleType) -> None:
        self._peer.load(module)

    def is_package(self, fullname: str) -> bool:
        return self._peer.modules[fullname]

    def get_source(self, fullname: str) -> None:
        return None

    def get_code(self, fullname: str) -> types.CodeType:
        """``runpy.run_module("solution", run_name="__main__")`` runs the script over there."""
        code = "__import__('sys').modules['__main__'].PEER.run_script(__spec__.name)"
        return compile(code, "<submission>", "exec")


# ---- exceptions ---------------------------------------------------------------------------------


def _new_error(cls: Any, *args: Any, **kwargs: Any) -> Any:
    """``solution.NegativeError(-5)`` in a test: the constructor of the submission makes it."""
    __tracebackhide__ = True
    return cls._pg_peer.call(cls, args, kwargs, "new error()")


def _error_attribute(self: Any, name: str) -> Any:
    """What did not come along with the exception: its methods, properties, objects."""
    __tracebackhide__ = True
    if name.startswith("_") or "_pg_id" not in vars(self):
        raise AttributeError(name)
    return self._pg_peer.get(self, name)


def error_class(
    peer: StudentPeer, ref: int, module: str, name: str, bases: tuple[type[BaseException], ...]
) -> type[BaseException]:
    """A real exception class of the tests' process for an exception class of the submission."""
    namespace = {
        "__module__": module[:80],
        "_pg_id": ref,
        "_pg_path": "",
        "_pg_peer": peer,
        "_pg_trusted": True,
        "__new__": _new_error,
        "__init__": lambda self, *args, **kwargs: None,
        "__getattr__": _error_attribute,
        "__str__": lambda self: str(vars(self).get("_pg_text", "")),
    }
    try:
        return type(name, bases, namespace)
    except TypeError:  # bases that do not fit together
        return type(name, (Exception,), namespace)
