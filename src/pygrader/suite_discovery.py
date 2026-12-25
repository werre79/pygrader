"""Static (host AST) discovery of the tests pytest will run, and canary test staging."""

from __future__ import annotations

import ast
import os
import secrets
import shutil
from collections import Counter
from pathlib import Path
from typing import TypeGuard

# A test function: its file relative to the suite, and ``name`` or ``Class.name``.
TestId = tuple[str, str]

# These would run whatever the submission returned or wrote, inside the judge.
_FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile"})
_FORBIDDEN_MODULES = frozenset({"pickle", "marshal", "shelve"})


def _has_forbidden_dynamic_tests(tree: ast.AST) -> str | None:
    """Detect pytest parametrize decorators or subtests usage via AST."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Attribute) and dec.attr == "parametrize") or (
                    isinstance(dec, ast.Call)
                    and (
                        (isinstance(dec.func, ast.Attribute) and dec.func.attr == "parametrize")
                        or (isinstance(dec.func, ast.Name) and dec.func.id == "parametrize")
                    )
                ):
                    return "Dynamic @pytest.mark.parametrize tests are unsupported"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "pytest_generate_tests":
                return "pytest_generate_tests hook is unsupported"
            for dec in node.decorator_list:
                if _is_fixture_call(dec) and any(kw.arg == "params" for kw in dec.keywords):
                    return "Parametrized fixtures (@pytest.fixture(params=...)) are unsupported"
            all_args = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            if any(arg.arg == "subtests" for arg in all_args):
                return "pytest subtests fixture is unsupported"
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "subtests"
        ):
            return "pytest subtests usage is unsupported"
    return None


def _is_fixture_call(dec: ast.expr) -> bool:
    if not isinstance(dec, ast.Call):
        return False
    func = dec.func
    return (isinstance(func, ast.Attribute) and func.attr == "fixture") or (
        isinstance(func, ast.Name) and func.id == "fixture"
    )


def _unsafe_construct(tree: ast.AST) -> str | None:
    """What in a test file would execute data that came from the submission."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
            return f"{node.func.id}() in tests would run what the submission returns"
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        for module in modules:
            if module.partition(".")[0] in _FORBIDDEN_MODULES:
                return f"{module} in tests would run what the submission writes"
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


def _is_test_function(node: ast.stmt) -> TypeGuard[ast.FunctionDef | ast.AsyncFunctionDef]:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
        _TEST_FUNCTION_PREFIX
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


def discover_expected_test_names(tests_dir: Path) -> list[str]:
    """Discover static pytest function/method names via host AST without running tests.

    Anything that would make pytest collect tests not visible as plain ``def test_*`` in a
    module or ``Test*`` class body (parametrize, parametrized fixtures, generate hooks,
    inherited or nested test classes, subtests) is rejected as a task configuration error.
    """
    if not tests_dir.is_dir():
        raise ValueError(f"Tests directory not found: {tests_dir}")

    discovered: list[str] = []
    for py_file in sorted(tests_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts or not py_file.is_file():
            continue
        source = py_file.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=py_file.name)
        reason = _has_forbidden_dynamic_tests(tree)
        if reason is not None:
            raise ValueError(f"{reason} in {py_file.name}")

        if not _is_test_module(py_file):
            continue
        try:
            discovered.extend(_module_test_names(tree))
        except ValueError as exc:
            raise ValueError(f"{exc} in {py_file.name}") from exc

    if not discovered:
        raise ValueError(f"No static tests found in {tests_dir}")
    return discovered


def _chmod_tree(root: Path) -> None:
    os.chmod(root, 0o755)
    for dirpath, dirnames, filenames in os.walk(root):
        for dname in dirnames:
            os.chmod(Path(dirpath) / dname, 0o755)
        for fname in filenames:
            os.chmod(Path(dirpath) / fname, 0o644)


def stage_tests_with_canary(tests_dir: Path, staging_dir: Path) -> tuple[list[str], str]:
    """Copy task tests into staging_dir and append a unique per-run canary test module."""
    expected = discover_expected_test_names(tests_dir)
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    shutil.copytree(
        tests_dir,
        staging_dir,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"),
    )
    _chmod_tree(staging_dir)

    token = secrets.token_hex(4)
    canary_name = f"test_canary_{token}"
    canary_file = staging_dir / f"test_z_canary_{token}.py"
    canary_file.write_text(f"def {canary_name}():\n    assert True\n", encoding="utf-8")
    os.chmod(canary_file, 0o644)
    return expected, canary_name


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
        try:
            unsafe = _unsafe_construct(tree)
            if unsafe is not None:
                raise ValueError(unsafe)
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
