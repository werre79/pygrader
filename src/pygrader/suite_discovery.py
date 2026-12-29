"""Static (host AST) discovery of the tests pytest will run, and of what tests must not do."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TypeGuard

# A test function: its file relative to the suite, and ``name`` or ``Class.name``.
TestId = tuple[str, str]

# These would run whatever the submission returned or wrote, inside the judge.
_FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile"})
_FORBIDDEN_MODULES = frozenset({"pickle", "marshal", "shelve"})
# And these run a file, or what is in it, when they read it. ``numpy.load`` does so only if it is allowed to.
_READERS = {"numpy": "load", "pandas": "read_pickle", "runpy": "run_path"}


def imported_names(tree: ast.AST) -> dict[str, str]:
    """What the names in a test file stand for: ``{"np": "numpy", "load": "solution.load"}``.

    ``truck.load(sand, 5, 2)`` is no reader of files. It is a method of the submission, which is
    called in another process and may do there what it likes.
    """
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        match node:
            case ast.Import():
                names |= {one.asname or one.name.partition(".")[0]: one.name for one in node.names}
            case ast.ImportFrom(module=str(module), level=0):
                names |= {one.asname or one.name: f"{module}.{one.name}" for one in node.names}
                if node.names[0].name == "*" and (reader := _READERS.get(module.partition(".")[0])):
                    names[reader] = f"{module}.{reader}"
            case ast.Assign(targets=[ast.Name(id=name)], value=ast.Call(func=how, args=[ast.Constant(value=str(module)), *_])):
                if _base_name(how) in ("importorskip", "import_module"):
                    names[name] = module
    return names


def _reader(node: ast.AST, names: dict[str, str]) -> str | None:
    """What reads a file by running it, if this node does."""
    if isinstance(node, ast.keyword) and node.arg == "allow_pickle":
        return None if _is_false(node.value) else "allow_pickle"
    for library in ("pandas", "runpy"):
        if _is_reader_of(library, node, names):
            return _READERS[library]
    if isinstance(node, ast.Call) and _is_reader_of("numpy", node.func, names):
        # numpy.load(file, mmap_mode, allow_pickle, ...)
        unknown = any(isinstance(arg, ast.Starred) for arg in node.args[:3]) or any(k.arg is None for k in node.keywords)
        if unknown or not all(map(_is_false, node.args[2:3])):
            return "numpy.load() that may unpickle"
    return None


def _is_reader_of(library: str, node: ast.AST, names: dict[str, str]) -> bool:
    name = full_name(node, names)
    return name.partition(".")[0] == library and name.rpartition(".")[2] == _READERS[library]


def full_name(node: ast.AST, names: dict[str, str]) -> str:
    """``numpy.load`` for ``np.load``; "" for what the file did not import."""
    if isinstance(node, ast.Attribute):
        owner = full_name(node.value, names)
        return f"{owner}.{node.attr}" if owner else ""
    return names.get(node.id, "") if isinstance(node, ast.Name) else ""


def _is_false(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def unsafe_construct(tree: ast.AST, known: Mapping[str, str] = MappingProxyType({})) -> tuple[str, str, int] | None:
    """What in the teacher's code would execute data of a submission: ``("eval()", "returns", line)``.

    The second part says where the data come from, what the submission ``returns`` or ``writes``.
    ``known`` are names that the code has without an import: ``{"np": "numpy"}``.
    """
    names = {**known, **imported_names(tree)}
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
            return f"{node.func.id}()", "returns", line
        if reader := _reader(node, names):
            return reader, "writes", line
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        for module in modules:
            if module.partition(".")[0] in _FORBIDDEN_MODULES:
                return module, "writes", line
    return None


# pytest defaults (python_functions = "test", python_classes = "Test"; unittest's
# testMethodPrefix is also "test"): host discovery must collect exactly what pytest runs.
_TEST_FUNCTION_PREFIX = "test"
_TEST_CLASS_PREFIX = "Test"


def _base_name(base: ast.expr) -> str | None:
    if isinstance(base, ast.Name):
        return base.id
    if isinstance(base, ast.Attribute):
        return base.attr
    return None


def _is_testcase_base(base: ast.expr) -> bool:
    return _base_name(base) == "TestCase"


def _is_allowed_test_class_base(base: ast.expr) -> bool:
    """Bases that add no test methods: ``object`` and ``unittest.TestCase``."""
    return _base_name(base) in ("object", "TestCase")


def _is_fixture(decorator: ast.expr) -> bool:
    return _base_name(decorator.func if isinstance(decorator, ast.Call) else decorator) == "fixture"


def _is_test_function(node: ast.stmt) -> TypeGuard[ast.FunctionDef | ast.AsyncFunctionDef]:
    return (
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith(_TEST_FUNCTION_PREFIX)
        and not any(map(_is_fixture, node.decorator_list))  # ``@pytest.fixture def test_data()``
    )


def _defines_init(cls: ast.ClassDef) -> bool:
    return any(
        isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == "__init__"
        for member in cls.body
    )


def _unsupported_test_class(cls: ast.ClassDef) -> str | None:
    """Tests that pytest would collect but host AST cannot enumerate from ``cls.body`` alone."""
    if any(not _is_allowed_test_class_base(base) for base in cls.bases):
        return f"Test class {cls.name} must not inherit tests from another class"
    for member in cls.body:
        if isinstance(member, ast.ClassDef) and member.name.startswith(_TEST_CLASS_PREFIX):
            return f"Nested test class {cls.name}.{member.name} is unsupported"
    return None


def _class_test_names(cls: ast.ClassDef, test_case_names: set[str]) -> list[str]:
    """Names pytest collects from one module-level class, or ``ValueError`` if unknowable."""
    is_unittest = any(_is_testcase_base(base) for base in cls.bases)
    if not is_unittest and not cls.name.startswith(_TEST_CLASS_PREFIX):
        # pytest still collects a subclass of a TestCase, whatever its name.
        if any(
            _base_name(base) in test_case_names or (_base_name(base) or "").endswith("TestCase")
            for base in cls.bases
        ):
            raise ValueError(f"Test class {cls.name} must not inherit tests from another class")
        return []
    reason = _unsupported_test_class(cls)
    if reason is not None:
        raise ValueError(reason)
    if not is_unittest and _defines_init(cls):
        return []  # pytest refuses to collect a Test* class with __init__ (collection warning)
    return [f"{cls.name}.{member.name}" for member in cls.body if _is_test_function(member)]


def _module_test_names(tree: ast.Module) -> list[str]:
    test_case_names = {
        stmt.name
        for stmt in tree.body
        if isinstance(stmt, ast.ClassDef) and any(_is_testcase_base(b) for b in stmt.bases)
    }
    names: list[str] = []
    for stmt in tree.body:
        if _is_test_function(stmt):
            names.append(stmt.name)
        elif isinstance(stmt, ast.ClassDef):
            names.extend(_class_test_names(stmt, test_case_names))
    return names


def _is_test_module(path: Path) -> bool:
    return path.name.startswith("test_") or path.name.endswith("_test.py")


def discover_tests(tests_dir: Path) -> list[TestId]:
    """List the test functions of a suite via host AST, without running anything.

    A parametrized test is one entry: it passes only when all its cases do. Tests that are not
    visible as plain ``def test_*`` in a module or a ``Test*`` class body (inherited or nested
    test classes) are rejected as a task configuration error, and so is code that would execute
    data coming from the submission.
    """
    if not tests_dir.is_dir():
        raise ValueError(f"Tests directory not found: {tests_dir}")

    discovered: list[TestId] = []
    for py_file in sorted(tests_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts or not py_file.is_file():
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=py_file.name)
        if unsafe := unsafe_construct(tree):
            what, does, line = unsafe
            raise ValueError(f"{py_file.name}, line {line}: {what} in tests would run what the submission {does}")
        try:
            names = _module_test_names(tree) if _is_test_module(py_file) else []
            repeated = [name for name, count in Counter(names).items() if count > 1]
            if repeated:
                raise ValueError(f"Two tests are called {repeated[0]}, pytest runs only the last one")
        except ValueError as exc:
            raise ValueError(f"{exc} in {py_file.name}") from exc
        discovered += [(py_file.relative_to(tests_dir).as_posix(), name) for name in names]

    if not discovered:
        raise ValueError(f"No static tests found in {tests_dir}")
    return discovered
