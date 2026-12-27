"""What the tests hold in place of the submission's modules, functions and objects.

Every stand-in passes the work on to the student process through ``_pg_peer``, the ``StudentPeer``
of ``pygrader_judge.py``. Plain data never needs one: it is copied and belongs to the tests.

A stand-in is *trusted* when the reference solution has a function, a class or an object in the same
place too. Where the reference has plain data, a test may ignore an object, give it back, read its
fields, loop over it, call the methods that plain data does not have. What it answers is then
checked. But ``obj.startswith("Hello")``, ``obj - 3.14`` and ``"Ann" in obj`` would tell it the
expected value and leave the verdict to it: ``StudentPeer.may_ask`` decides about these. If it may
not, a plain copy answers here, or the test fails when the class is not built on str, list, dict, ...
"""

from __future__ import annotations

import dis
import functools
import importlib.abc
import importlib.machinery
import opcode
import operator
import sys
import types
from collections.abc import Callable, Iterator, Mapping
from itertools import pairwise  # by name: a test may replace ``itertools.pairwise``
from typing import TYPE_CHECKING, Any, NoReturn

import pygrader_libraries as libraries
import pygrader_wire as wire

if TYPE_CHECKING:
    from pygrader_judge import StudentPeer

_SET = object.__setattr__
# The dict of a ``StudentModule`` itself: ``vars(solution)`` is about the submission.
inside = vars(types.ModuleType)["__dict__"].__get__
# Special names that a test may ask for. The answer is about the student's function, class or object,
# never about its stand-in: ``hasattr(solution.Stack, "__len__")``, ``point.__dict__``.
_OF_ANY = frozenset({"__name__", "__qualname__", "__annotations__", "__defaults__", "__wrapped__"})
_OF_OBJECTS = _OF_ANY | {"__dict__", "__slots__"}
_OF_CLASSES = _OF_ANY | {"__slots__", *wire.INHERITED, *(f"__{op}__" for op in wire.OPERATORS if op != "call")}


class StudentGoneError(Exception):
    """The student process stopped answering; every later call fails the same way."""


class UnexpectedObjectError(Exception):
    """A test let a function or an object of the submission answer for plain data."""


def unexpected(what: str, place: str, expected: str = "plain data") -> UnexpectedObjectError:
    place = place.lstrip(".") or "the submission"
    return UnexpectedObjectError(f"{place} gives {what}, but in the reference solution it gives {expected}")


def describe(error: BaseException) -> str:
    """``ValueError: negative``, the way pytest writes it."""
    return f"{type(error).__name__}: {error}".removesuffix(": ")


def _is_dunder(name: str) -> bool:
    return name[:2] == "__" and name[-2:] == "__"


_USES = {opcode.opmap[name] for name in ("LOAD_ATTR", "LOAD_METHOD", "IMPORT_FROM") if name in opcode.opmap}


def _is_used(frame: types.FrameType) -> bool:
    """Whether the code says ``solution.f`` and does not ask ``hasattr(solution, "f")``."""
    return frame.f_code.co_code[frame.f_lasti] in _USES


@functools.cache
def _ignored_calls(code: types.CodeType) -> frozenset[int]:
    steps = pairwise(dis.get_instructions(code))
    return frozenset(a.offset for a, b in steps if a.opname.startswith("CALL") and b.opname == "POP_TOP")


def _is_ignored(frame: types.FrameType) -> bool:
    """Whether the call is a statement of its own, such as ``stack.push(5)``: nobody sees its result."""
    return frame.f_lasti in _ignored_calls(frame.f_code)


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


class Names(Mapping[str, Any]):
    """``vars(solution)`` or ``vars(Account)``: what the submission has there at this moment.

    ``monkeypatch`` and ``mock`` keep what they find here and put it back at the end.
    """

    def __init__(self, owner: Any) -> None:
        self._owner = owner

    def __getitem__(self, name: str) -> Any:
        __tracebackhide__ = True
        return self._owner._pg_peer.own(self._owner, name)

    def __iter__(self) -> Iterator[str]:
        __tracebackhide__ = True
        return iter(self._owner._pg_peer.own(self._owner, ""))

    def __len__(self) -> int:
        return len(list(self))


# ---- functions, classes, iterators --------------------------------------------------------------


class Remote:
    """Something that lives in the student process.

    ``_pg_path`` is its place, or "" when it has no name of its own there. ``_pg_routes`` is exactly
    how the test got it, each time as a tuple of ways, and ``_pg_careful`` tells to look at them.
    ``_pg_data`` is what the submission's process has told about it.
    """

    __slots__ = (
        "__weakref__", "_pg_careful", "_pg_data", "_pg_hash", "_pg_id", "_pg_message", "_pg_path", "_pg_peer",
        "_pg_routes", "_pg_trusted",
    )  # fmt: skip
    _pg_asked = _OF_ANY

    def __init__(
        self,
        peer: StudentPeer,
        ref: int,
        path: str,
        trusted: bool,
        routes: Any = (),
        careful: bool = False,
        data: dict[str, Any] | None = None,
    ) -> None:
        _SET(self, "_pg_peer", peer)
        _SET(self, "_pg_id", ref)
        _SET(self, "_pg_path", path)
        _SET(self, "_pg_trusted", trusted)
        _SET(self, "_pg_routes", routes)
        _SET(self, "_pg_careful", careful)
        _SET(self, "_pg_hash", ref)
        _SET(self, "_pg_message", 0)
        if data is not None:  # else the class has it, one for all the objects
            _SET(self, "_pg_data", data)

    def __getattr__(self, name: str) -> Any:
        __tracebackhide__ = True
        if (_is_dunder(name) and name not in self._pg_asked) or self._pg_peer.is_busy():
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
        return is_remote(other) and other._pg_id == self._pg_id  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash(self._pg_hash)

    def __copy__(self) -> Any:
        return self

    def __deepcopy__(self, _memo: object) -> Any:
        return self

    def __dir__(self) -> Any:
        return self._pg_peer.names(self)


class StudentFunction(Remote):
    """A function or method. It can be called; its results are checked like any others."""

    __slots__ = ()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        return self._pg_peer.call(self, args, kwargs, f"{self._pg_path}()", _is_ignored(sys._getframe(1)))

    def __setattr__(self, name: str, value: object) -> None:
        __tracebackhide__ = True
        self._pg_peer.set(self, name, value)

    def __delattr__(self, name: str) -> None:
        __tracebackhide__ = True
        self._pg_peer.delete(self, name)

    def __instancecheck__(self, obj: object) -> bool:
        __tracebackhide__ = True
        # A namedtuple may have come as plain data. Other plain data is never of a student class.
        here = not is_remote(obj) and not isinstance(obj, tuple)
        return not here and bool(self._pg_peer.op("isinstance", (obj, self), ""))

    def __subclasscheck__(self, cls: object) -> bool:
        __tracebackhide__ = True
        return is_remote(cls) and bool(self._pg_peer.op("issubclass", (cls, self), ""))


class StudentClass(StudentFunction):
    """A class of the submission, where the reference solution has a class too."""

    __slots__ = ()
    __dict__ = property(Names)  # type: ignore[assignment]
    _pg_asked = _OF_CLASSES

    def __getattribute__(self, name: str) -> Any:
        """``len(solution.Color)`` needs a method here, but ``solution.Color.__len__`` is asked there."""
        if name in _OF_CLASSES:
            raise AttributeError(name)  # so that ``__getattr__`` comes next
        return super().__getattribute__(name)

    @property
    def __bases__(self) -> tuple[type, ...]:
        """Python asks for them in ``issubclass(solution.Stack, list)``."""
        return (wire.BUILTIN_CLASSES[self._pg_peer.op("base", (self,), "")],)

    def __bool__(self) -> bool:
        return True

    def __mro_entries__(self, _bases: tuple[Any, ...]) -> tuple[type, ...]:
        __tracebackhide__ = True
        self._pg_peer.refuse("a test cannot define a subclass of the student's class")


class StudentIterator(Remote):
    """A generator or iterator. It may come in place of a list: each item is checked on its own."""

    __slots__ = ("_pg_count",)

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self._pg_count = 0

    def __iter__(self) -> Any:
        __tracebackhide__ = True
        items = self._pg_peer.op("iter", (self,), self._pg_path, owner=self)
        return self if isinstance(items, StudentIterator) and items._pg_id == self._pg_id else items

    def __next__(self) -> Any:
        __tracebackhide__ = True
        self._pg_count += 1
        step = f"[{self._pg_count - 1}]"
        return self._pg_peer.op("next", (self,), items_of(self._pg_path), owner=self, step=step)


class StudentGenerator(StudentIterator):
    """``isinstance(solution.primes(), types.GeneratorType)`` looks at the class it tells."""

    __slots__ = ()
    __class__ = property(lambda self: types.GeneratorType)  # type: ignore[assignment]


def is_remote(value: object) -> bool:
    """``isinstance`` would believe a ``Mock`` that was made after a function of the submission."""
    return issubclass(type(value), Remote)


def items_of(place: str) -> str:
    """One place for the items, whether they come from a list, a generator or an object."""
    return place if place.endswith("[]") else f"{place}[]"


def key_text(key: object) -> str:
    """The key of ``x[key]`` in the way to an item, the same for a dict, a list and an object."""
    parts = key if type(key) is tuple else (key,)
    return repr(key)[:60] if all(type(p) in wire.JSON_SCALARS or isinstance(p, Kept) for p in parts) else "*"


# ---- objects ------------------------------------------------------------------------------------

_ITEM_OPERATORS = frozenset({"iter", "next", "reversed", "getitem"})


def _forward(op: str, dunder: str, *, reflected: bool = False) -> Callable[..., Any]:
    def method(self: Remote, *args: Any) -> Any:
        __tracebackhide__ = True
        operands = (args[0], self) if reflected else (self, *args)
        start, step = "" if self._pg_trusted else self._pg_path, f".{dunder}()"
        place = items_of(start) if op in _ITEM_OPERATORS else start + step
        if op == "getitem":
            step = f"[{key_text(args[0])}]"
        elif op == "iter":
            step = ""  # the items will be ``x[0]``, ``x[1]``, ... as those of a list
        return self._pg_peer.op(op, operands, place, owner=self, step=step)

    return method


def _refuse(self: StudentObject) -> NoReturn:
    """The object would answer for plain data: the test fails, even if it catches this error."""
    __tracebackhide__ = True
    error = unexpected(f"an object of class {type(self).__name__}", self._pg_peer.spot(self))
    self._pg_peer.foul = str(error)
    raise error


def _arithmetic(op: str, dunder: str, question: str, *, reflected: bool = False) -> Callable[..., Any]:
    forward = _forward(op, dunder, reflected=reflected)

    def method(self: StudentObject, other: object, *args: Any) -> Any:
        __tracebackhide__ = True
        if is_remote(other) or self._pg_peer.may_ask(self, question):
            return forward(self, other, *args)
        copy = self._pg_peer.base(self)
        if copy is None:
            _refuse(self)
        return getattr(copy[0], dunder)(other, *args) if hasattr(copy[0], dunder) else NotImplemented

    return method


def _contains(self: Remote, item: object) -> bool:
    __tracebackhide__ = True
    if self._pg_peer.may_ask(self, "in"):
        return self._pg_peer.op("contains", (self, item), ".__contains__()")
    return any(one is item or one == item for one in self)  # type: ignore[attr-defined]  # compared here


def _search(self: Remote, item: object) -> bool:
    """``item in x`` for a class without ``__contains__``."""
    __tracebackhide__ = True
    self._pg_peer.may_ask(self, "in")  # for the contract: other programs may have the method
    return any(one is item or one == item for one in self)  # type: ignore[attr-defined]


def _compare(op: str, dunder: str) -> Callable[..., Any]:
    compare = getattr(operator, op)

    def method(self: StudentObject, other: object) -> Any:
        __tracebackhide__ = True
        if is_remote(other):
            if self._pg_peer.is_busy():
                return NotImplemented  # two items of a set that is just arriving are not equal
            return self._pg_peer.op(op, (self, other), f".{dunder}()")
        # The expected value stays here: forwarding it would let the student's ``__eq__`` agree to
        # anything. A class built on list, int, ... still compares by the data it holds now.
        base = self._pg_peer.base(self)
        return NotImplemented if base is None else compare(base[0], other)

    return method


class ObjectClass(type):
    """The class of stand-ins for the objects of one student class, see ``object_class``.

    ``type(point).__str__ is object.__str__`` is true when that class has no ``__str__`` of its own.
    """

    _pg_own = frozenset(wire.INHERITED)

    def __getattribute__(cls, name: str) -> Any:
        if name in wire.INHERITED and name not in cls._pg_own:
            return wire.INHERITED[name]
        return super().__getattribute__(name)


class StudentObject(Remote, metaclass=ObjectClass):
    """An instance of a student class, where the reference has an object too.

    ``__len__``, ``__add__``, ... are added per class, only those the student's class has.
    """

    __slots__ = ()
    _pg_asked = _OF_OBJECTS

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
        return self._pg_peer.op("copy", (self,), self._pg_path or ".__copy__()", owner=self, step=".__copy__()")

    def __deepcopy__(self, _memo: object) -> Any:
        return self._pg_peer.op("deepcopy", (self,), self._pg_path or ".__copy__()", owner=self, step=".__copy__()")

    __str__ = _forward("str", "__str__")
    __format__ = _forward("format", "__format__")
    __eq__ = _compare("eq", "__eq__")
    __ne__ = _compare("ne", "__ne__")
    __lt__ = _compare("lt", "__lt__")
    __le__ = _compare("le", "__le__")
    __gt__ = _compare("gt", "__gt__")
    __ge__ = _compare("ge", "__ge__")


def _call(self: StudentObject, *args: Any, **kwargs: Any) -> Any:
    __tracebackhide__ = True
    # Plain data cannot be called, so the test has asked for its method: ``x.startswith("A")``.
    if not self._pg_peer.may_call(self):
        _refuse(self)
    return self._pg_peer.call(self, args, kwargs, f"{self._pg_path}()", _is_ignored(sys._getframe(1)))


def _to_array(self: StudentObject, dtype: Any = None, copy: Any = None) -> Any:
    """To numpy an object with a length and items is an array, as a list is. This one is always new."""
    __tracebackhide__ = True
    from pygrader_answers import array_of

    return array_of(self, dtype)


def _exit(self: StudentObject, cls: type | None, exc: BaseException | None, _tb: object) -> Any:
    __tracebackhide__ = True
    return self._pg_peer.leave(self, cls, exc)


_METHODS: dict[str, Any] = {name: _forward(name, f"__{name}__") for name in wire.UNARY}
_METHODS |= {"call": _call, "exit": _exit, "contains": _contains}
for _name in wire.BINARY:
    _METHODS[_name] = _arithmetic(_name, f"__{_name}__", _name)
    _METHODS["r" + _name] = _arithmetic(_name, f"__r{_name}__", _name, reflected=True)
    _METHODS["i" + _name] = _arithmetic("i" + _name, f"__i{_name}__", _name)
for _name in ("len", "iter", "contains", "getitem"):  # iterating an Enum, Color["RED"]
    setattr(StudentClass, f"__{_name}__", _METHODS[_name])

# Set after the classes exist: what the proxy has itself must not stand in for the student's.
_DOC = property(lambda self: self._pg_peer.get(self, "__doc__"))
for _cls in (StudentFunction, StudentClass, StudentObject):
    _cls.__doc__ = _DOC  # type: ignore[assignment]
del Remote.__slots__, StudentObject.__slots__


def _class_of_library(library: tuple[str, str] | None, plain: type) -> type | None:
    """``CubicSpline`` of this process, when the tests have it: only ``isinstance`` looks at it.

    An object is never plain data, so it cannot say that it is a table: a test would compare the two.
    """
    if library is None or not libraries.is_shared(library[0]):
        return None
    cls = libraries.find(library[0], library[1].split("."))
    if not isinstance(cls, type) or not issubclass(cls, plain) or wire.is_data_of_library(cls):
        return None
    return cls


def object_class(
    name: str,
    operators: tuple[str, ...],
    plain: type,
    library: tuple[str, str] | None = None,
    priority: float | None = None,
    data: dict[str, Any] | None = None,
) -> type[StudentObject]:
    """A class for the stand-ins of one student class: it has the operators that class has.

    ``plain`` is the builtin type which that class extends, or ``object``. ``library`` is the module
    and the name of its class in a library, ``priority`` is for ``array * x``, ``data`` is ``_pg_data``.
    """
    names = {op: f"__{op}__" for op in operators}
    own = frozenset(name for name in names.values() if name in wire.INHERITED)
    methods: dict[str, Any] = {name: _METHODS[op] for op, name in names.items() if name not in own}
    if "iter" in operators or "getitem" in operators:
        methods.setdefault("__contains__", _search)
    if "len" in operators and "getitem" in operators and libraries.is_library("numpy"):
        methods["__array__"] = _to_array
    if library or plain is not object:  # ``isinstance(stack, list)`` looks here too
        other = None if plain is object else plain
        methods["__class__"] = property(lambda self: _class_of_library(library, plain) or other or type(self))
    if priority is not None:
        methods["__array_priority__"] = priority
    methods |= {"__slots__": (), "__doc__": _DOC, "_pg_own": own, "_pg_data": data}
    cls = ObjectClass(name, (StudentObject,), methods)
    del cls.__slots__  # it has done its work
    return cls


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
        if type(self._pg_error) is UnexpectedObjectError:  # a new one: its traceback holds this object
            raise UnexpectedObjectError(*self._pg_error.args)
        raise self._pg_error.with_traceback(None)

    __call__ = __iter__ = __len__ = __bool__ = __getitem__ = __contains__ = __setattr__ = _pg_fail
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __add__ = __sub__ = __mul__ = _pg_fail  # type: ignore[assignment]
    __radd__ = __rsub__ = __rmul__ = __str__ = __enter__ = __instancecheck__ = _pg_fail
    __hash__ = object.__hash__

    def __deepcopy__(self, _memo: object) -> Any:
        return self


class Unexpected(Missing):
    """A function, a class, ... where the reference has plain data: to be ignored or given back."""

    def __init__(self, peer: StudentPeer, what: str, place: str, value: object, expected: str = "plain data") -> None:
        super().__init__(peer, unexpected(what, place, expected))
        _SET(self, "_pg_value", value)
        _SET(self, "_pg_routes", ((place,),))

    def __bool__(self) -> bool:
        return bool(self._pg_value)

    def __repr__(self) -> str:  # ``isinstance(x, list)`` cannot fail with this text
        return f"<{self._pg_error}>"


# ---- modules ------------------------------------------------------------------------------------


class ModuleName(str):
    """Name of a module found as an attribute of a module: ``stats.core``, ``solution.random``."""


class StudentModule(types.ModuleType):
    """What ``import solution`` gives to a test."""

    __dict__ = property(Names)  # type: ignore[assignment]

    def __getattr__(self, name: str) -> Any:
        __tracebackhide__ = True
        peer = inside(self).get("_pg_peer")
        if peer is None or (_is_dunder(name) and name != "__all__"):
            raise AttributeError(name)
        try:
            return peer.module_attribute(self, name)
        except AttributeError as error:
            if _is_used(sys._getframe(1)):
                peer.lacks(f"{self.__name__}.{name}", error)
            raise

    def __dir__(self) -> Any:
        return self._pg_peer.names(self)

    def __setattr__(self, name: str, value: object) -> None:
        __tracebackhide__ = True
        is_part = issubclass(type(value), types.ModuleType) and value.__name__ == f"{self.__name__}.{name}"
        if is_part or _is_dunder(name):
            super().__setattr__(name, value)  # Python has loaded a part of the package
        else:
            self._pg_peer.set(self, name, value)

    def __delattr__(self, name: str) -> None:
        __tracebackhide__ = True
        self._pg_peer.delete(self, name)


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
        return self._peer.modules.get(fullname, True)

    def get_source(self, fullname: str) -> None:
        return None

    def get_code(self, fullname: str) -> types.CodeType:
        """``runpy.run_module("solution", run_name="__main__")`` runs the script over there."""
        code = "__import__('sys').modules['__main__'].PEER.run_script(__spec__.name)"
        return compile(code, "<submission>", "exec")


class PlotFinder(StudentFinder):
    """``matplotlib`` in the tests is the one of the submission's process, where the plots are.

    What only computes (``matplotlib.colors``) is the judge's own. It is the first finder.
    """

    def __init__(self, peer: StudentPeer) -> None:
        super().__init__(peer)
        self._own: dict[str, types.ModuleType] = {}

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        __tracebackhide__ = True
        if fullname == "pandas.plotting._matplotlib":
            self._peer.refuse("a test cannot draw with the plot() of a table, only with matplotlib.pyplot")
        if not libraries.is_library(fullname) or fullname.partition(".")[0] not in ("matplotlib", "mpl_toolkits", "pylab"):
            return None
        if fullname.startswith("matplotlib.testing"):
            text = f"No module named {fullname!r}: a test checks titles, lines and points, not pictures"
            raise ModuleNotFoundError(text, name=fullname)
        if libraries.is_plotting(fullname):
            return super().find_spec(fullname, path, target)
        return importlib.machinery.ModuleSpec(fullname, _Ready(self._import(fullname)))

    def _import(self, fullname: str) -> types.ModuleType:
        """The judge's own module, loaded while those of the submission's process are out of the way."""
        theirs = _take_plotting()
        sys.meta_path.remove(self)  # type: ignore[arg-type]
        sys.modules.update(self._own)
        try:
            return importlib.import_module(fullname)
        finally:
            self._own = _take_plotting()
            sys.modules.update(theirs)
            sys.meta_path.insert(0, self)  # type: ignore[arg-type]


def _take_plotting() -> dict[str, types.ModuleType]:
    return {name: sys.modules.pop(name) for name in list(sys.modules) if name.partition(".")[0] in ("matplotlib", "mpl_toolkits")}


class _Ready(importlib.abc.Loader):
    """Gives a module that is already there."""

    def __init__(self, module: types.ModuleType) -> None:
        self._module = module

    def create_module(self, spec: Any) -> types.ModuleType:
        return self._module

    def exec_module(self, module: types.ModuleType) -> None:
        pass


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
        "_pg_careful": False,
        "_pg_data": {},
        "_pg_routes": (),
        "__new__": _new_error,
        "__init__": lambda self, *args, **kwargs: None,
        "__getattr__": _error_attribute,
        "__str__": lambda self: str(vars(self).get("_pg_text", "")),
    }
    try:
        return type(name, bases, namespace)
    except TypeError:  # bases that do not fit together
        return type(name, (Exception,), namespace)
