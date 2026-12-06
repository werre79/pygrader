"""Hardened Docker sandbox runner, canary test staging, and safe JUnit verification."""

from __future__ import annotations

import ast
import math
import os
import secrets
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TypeGuard

from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException

from pygrader.models import (
    HiddenSuiteResult,
    SuiteVerdict,
    TaskLimits,
    TestCaseResult,
    VisibleSuiteResult,
)
from pygrader.utils import cleanup_tree, sanitize_utf8_text

MAX_STREAM_BYTES = 64 * 1024
MAX_JUNIT_BYTES = 1024 * 1024
MAX_REPORT_DIR_BYTES = 4 * 1024 * 1024
MAX_REPORT_FILES = 100
# The task wall-clock limit starts when Docker reports the container as started,
# so a cold Docker daemon is never charged to the student as a TIMEOUT.
TIMEOUT_MARGIN_S = 2.0  # JUnit write / interpreter teardown slack after timeout_s
CONTAINER_START_GRACE_S = 30.0  # budget for `docker run` to start the container (infra)

# Dedicated sandbox identity: must not match the host user (typically UID 1000) or root,
# so a container escape does not inherit ownership of the operator's files.
SANDBOX_UID = 10001
SANDBOX_USER = f"{SANDBOX_UID}:{SANDBOX_UID}"


@dataclass(slots=True)
class DockerHealth:
    """Host Docker daemon and student runtime image readiness status."""

    available: bool
    image_present: bool
    cgroup_version: str | None = None
    error: str | None = None


def check_docker_health(docker_bin: str, image: str) -> DockerHealth:
    """Verify Docker daemon responsiveness, cgroup version, and presence of the runtime image."""
    try:
        info = subprocess.run(
            [docker_bin, "info", "--format", "{{.CgroupVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return DockerHealth(available=False, image_present=False, error=str(exc))

    if info.returncode != 0:
        err = (info.stderr or info.stdout).strip() or f"docker info exited with {info.returncode}"
        return DockerHealth(available=False, image_present=False, error=err)

    cgroup_version = info.stdout.strip() or None
    try:
        inspect = subprocess.run(
            [docker_bin, "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return DockerHealth(
            available=True,
            image_present=False,
            cgroup_version=cgroup_version,
            error=str(exc),
        )

    if inspect.returncode != 0:
        err = (inspect.stderr or inspect.stdout).strip() or f"Missing Docker image {image}"
        return DockerHealth(
            available=True,
            image_present=False,
            cgroup_version=cgroup_version,
            error=err,
        )

    return DockerHealth(
        available=True,
        image_present=True,
        cgroup_version=cgroup_version,
        error=None,
    )


def cleanup_orphan_containers(docker_bin: str = "docker", owner: str = "web") -> int:
    """Force-remove leftover pygrader-managed containers for a given owner label."""
    try:
        ps = subprocess.run(
            [
                docker_bin,
                "ps",
                "-aq",
                "--filter",
                "label=pygrader.managed=1",
                "--filter",
                f"label=pygrader.owner={owner}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0

    if ps.returncode != 0:
        return 0
    ids = [line.strip() for line in ps.stdout.splitlines() if line.strip()]
    if not ids:
        return 0
    try:
        subprocess.run(
            [docker_bin, "rm", "-f", *ids],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0
    return len(ids)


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


def _read_regular_file_bounded(path: Path, max_bytes: int) -> bytes:
    """Safely open and read a regular non-symlink file without blocking on FIFOs."""
    lstat = os.lstat(path)
    if stat.S_ISLNK(lstat.st_mode) or not stat.S_ISREG(lstat.st_mode):
        raise OSError("Report path is not a regular file")
    if lstat.st_size <= 0 or lstat.st_size > max_bytes:
        raise OSError("Report file is empty or exceeds size limit")

    # O_NOFOLLOW blocks symlink swap races; O_NONBLOCK prevents hanging if a student replaces junit.xml with a FIFO.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        fstat = os.fstat(fd)  # Re-verify via fd after open to eliminate lstat-to-open TOCTOU races.
        if not stat.S_ISREG(fstat.st_mode) or fstat.st_size <= 0 or fstat.st_size > max_bytes:
            raise OSError("Opened report descriptor failed regular-file bounds check")
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            while True:
                chunk = handle.read(16 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise OSError("Report file exceeded byte limit during read")
                chunks.append(chunk)
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)


def _check_report_dir_limits(report_dir: Path) -> str | None:
    """Verify report directory stays free of symlinks/FIFOs and within entry/byte caps."""
    total_entries = 0
    total_bytes = 0
    walk_errors: list[str] = []

    def _on_walk_error(exc: OSError) -> None:
        # os.walk silently skips PermissionError by default, which would let
        # student code hide oversized files or symlinks inside chmod-000 dirs.
        target = exc.filename or str(report_dir)
        walk_errors.append(f"Unreadable report directory entry: {target}")

    for dirpath, dirnames, filenames in os.walk(
        report_dir, followlinks=False, onerror=_on_walk_error
    ):
        if walk_errors:
            return walk_errors[0]
        cur_dir = Path(dirpath)
        for dname in dirnames:
            total_entries += 1
            if total_entries > MAX_REPORT_FILES:
                return f"Report directory exceeded maximum of {MAX_REPORT_FILES} entries"
            try:
                dst = os.lstat(cur_dir / dname)
            except OSError:
                return f"Unreadable report directory entry: {dname}"
            if stat.S_ISLNK(dst.st_mode) or not stat.S_ISDIR(dst.st_mode):
                return "Unsafe directory or symlink in report output"
        for fname in filenames:
            total_entries += 1
            if total_entries > MAX_REPORT_FILES:
                return f"Report directory exceeded maximum of {MAX_REPORT_FILES} entries"
            try:
                fst = os.lstat(cur_dir / fname)
            except OSError:
                return f"Unreadable report directory entry: {fname}"
            if stat.S_ISLNK(fst.st_mode) or not stat.S_ISREG(fst.st_mode):
                return f"Unsafe non-regular file in report output: {fname}"
            total_bytes += fst.st_size
            if total_bytes > MAX_REPORT_DIR_BYTES:
                return f"Report directory exceeded {MAX_REPORT_DIR_BYTES} byte limit"
    if walk_errors:
        return walk_errors[0]
    return None


def _extract_case_outcome(tc: ET.Element) -> tuple[str, str | None]:
    failure = tc.find("failure")
    if failure is not None:
        msg = sanitize_utf8_text((failure.attrib.get("message") or (failure.text or "")).strip())
        return "failed", msg[:500] if msg else "Assertion failed"
    error = tc.find("error")
    if error is not None:
        msg = sanitize_utf8_text((error.attrib.get("message") or (error.text or "")).strip())
        return "error", msg[:500] if msg else "Test execution error"
    skipped = tc.find("skipped")
    if skipped is not None:
        msg = sanitize_utf8_text((skipped.attrib.get("message") or (skipped.text or "")).strip())
        return "skipped", msg[:500] if msg else "Skipped"
    return "passed", None


def parse_and_verify_junit(
    xml_path: Path,
    expected_names: list[str],
    canary_name: str,
    *,
    include_cases: bool,
) -> tuple[SuiteVerdict, int, int, list[TestCaseResult], str | None]:
    """Parse JUnit XML using defusedxml and verify canary plus expected test completeness."""
    total_expected = len(expected_names)
    try:
        raw_xml = _read_regular_file_bounded(xml_path, MAX_JUNIT_BYTES)
        root = ET.fromstring(raw_xml)
    except (OSError, DefusedXmlException, ET.ParseError, ValueError) as exc:
        return "SANDBOX_ERROR", 0, total_expected, [], f"Invalid or unsafe JUnit XML: {exc}"

    expected_counts = Counter(expected_names)
    seen_counts: Counter[str] = Counter()
    cases: list[TestCaseResult] = []
    collection_errors: list[TestCaseResult] = []
    canary_count = 0
    canary_ok = False
    passed = 0

    for tc in root.iter("testcase"):
        tc_name = tc.attrib.get("name", "")
        tc_cls = tc.attrib.get("classname", "")
        try:
            raw_time = float(tc.attrib.get("time", "0") or 0.0)
            if not math.isfinite(raw_time) or raw_time < 0:
                dur_ms = 0
            else:
                dur_ms = min(86_400_000, round(raw_time * 1000))
        except (ValueError, OverflowError):
            dur_ms = 0

        err_el = tc.find("error")
        if err_el is not None and "collection failure" in (
            err_el.attrib.get("message", "").lower()
        ):
            detail = sanitize_utf8_text(
                (err_el.text or err_el.attrib.get("message") or "Collection error").strip()
            )
            label = sanitize_utf8_text(
                f"{tc_name} (collection error)" if tc_name else "collection error"
            )
            collection_errors.append(
                TestCaseResult(
                    name=label,
                    status="error",
                    duration_ms=dur_ms,
                    message=detail[:500],
                )
            )
            continue

        if tc_name == canary_name:
            canary_count += 1
            canary_ok = (
                tc.find("failure") is None
                and tc.find("error") is None
                and tc.find("skipped") is None
            )
            continue

        cls_tail = tc_cls.split(".")[-1] if tc_cls else ""
        if cls_tail and f"{cls_tail}.{tc_name}" in expected_counts:
            matched_key = f"{cls_tail}.{tc_name}"
        elif tc_name in expected_counts:
            matched_key = tc_name
        else:
            reason = (
                f"Unexpected test case in JUnit report: {tc_cls}::{tc_name}"
                if include_cases
                else "Unexpected test case in hidden JUnit report"
            )
            return (
                "SANDBOX_ERROR",
                0,
                total_expected,
                [],
                reason,
            )

        seen_counts[matched_key] += 1
        status, msg = _extract_case_outcome(tc)
        if status == "passed":
            passed += 1
        if include_cases:
            cases.append(
                TestCaseResult(
                    name=matched_key,
                    status=status,
                    duration_ms=dur_ms,
                    message=msg,
                )
            )

    if canary_count != 1 or not canary_ok:
        return (
            "SANDBOX_ERROR",
            0,
            total_expected,
            [],
            "Canary test missing or failed in JUnit report",
        )

    if not collection_errors:
        if seen_counts != expected_counts:
            return (
                "SANDBOX_ERROR",
                0,
                total_expected,
                [],
                "Executed test set does not match expected test cases",
            )
    else:
        if seen_counts - expected_counts:
            return (
                "SANDBOX_ERROR",
                0,
                total_expected,
                [],
                "Duplicate or unexpected test cases alongside collection failure",
            )
        if include_cases:
            cases.extend(collection_errors)

    return "OK", passed, total_expected, cases if include_cases else [], None


def _build_suite_result(
    verdict: SuiteVerdict,
    duration_ms: int,
    passed: int,
    total: int,
    cases: list[TestCaseResult],
    *,
    include_cases: bool,
) -> VisibleSuiteResult | HiddenSuiteResult:
    if include_cases:
        return VisibleSuiteResult(
            verdict=verdict,
            duration_ms=duration_ms,
            passed=passed,
            total=total,
            cases=cases,
        )
    return HiddenSuiteResult(
        verdict=verdict,
        duration_ms=duration_ms,
        passed=passed,
        total=total,
    )


def _drain_stream_bounded(stream: IO[bytes] | None, out: bytearray, limit: int) -> None:
    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            if len(out) < limit:
                take = limit - len(out)
                out.extend(chunk[:take])
    finally:
        stream.close()


def _build_docker_cmd(
    docker_bin: str,
    image: str,
    container_name: str,
    owner: str,
    limits: TaskLimits,
    submission_dir: Path,
    staging_dir: Path,
    report_dir: Path,
) -> list[str]:
    return [
        docker_bin,
        "run",
        "--init",
        "--pull=never",
        "--log-driver=none",
        "--label",
        "pygrader.managed=1",
        "--label",
        f"pygrader.owner={owner}",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--user",
        SANDBOX_USER,
        f"--memory={limits.memory_mb}m",
        f"--memory-swap={limits.memory_mb}m",
        f"--cpus={limits.cpus}",
        f"--pids-limit={limits.pids_limit}",
        "--ulimit",
        "fsize=10485760",
        "--ulimit",
        "nofile=256:256",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONPATH=/workspace/submission",
        "-w",
        "/workspace",
        "-v",
        f"{submission_dir}:/workspace/submission:ro",
        "-v",
        f"{staging_dir}:/workspace/tests:ro",
        "-v",
        f"{report_dir}:/workspace/report:rw",
        image,
        "pytest",
        "/workspace/tests",
        "--junit-xml=/workspace/report/junit.xml",
        "--continue-on-collection-errors",
        "-p",
        "no:cacheprovider",
    ]


def _kill_container(docker_bin: str, container_name: str) -> None:
    try:
        subprocess.run(
            [docker_bin, "kill", container_name],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _run_helper_container(
    docker_bin: str,
    image: str,
    owner: str,
    command: list[str],
    *,
    mounts: tuple[str, ...] = (),
    timeout_s: int,
) -> subprocess.CompletedProcess[str] | None:
    """Run a short-lived labeled, resource-limited helper container; force-remove it on timeout."""
    name = f"pygrader_helper_{uuid.uuid4().hex}"
    cmd = [
        docker_bin,
        "run",
        "--rm",
        "--name",
        name,
        "--label",
        "pygrader.managed=1",
        "--label",
        f"pygrader.owner={owner}",
        "--pull=never",
        "--log-driver=none",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--memory=64m",
        "--pids-limit=16",
        "--user",
        SANDBOX_USER,
    ]
    for mount in mounts:
        cmd.extend(["-v", mount])
    cmd.extend([image, *command])
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        # Killing the docker CLI does not stop the container; remove it by name.
        _force_remove_container(docker_bin, name)
        return None
    except OSError:
        return None


def _cleanup_temp_dir(path: Path, docker_bin: str, image: str, *, owner: str = "cli") -> None:
    """Remove temporary sandbox directory, recovering chmod 000 entries via helper container if needed."""
    cleanup_tree(path, fallback_ignore_errors=False)
    if path.exists():
        report_dir = path / "report"
        if report_dir.exists():
            _run_helper_container(
                docker_bin,
                image,
                owner,
                [
                    "sh",
                    "-c",
                    # Files created by the sandbox UID can only be unlocked and removed by it.
                    "chmod -R u+rwx /workspace/report; find /workspace/report -mindepth 1 -delete",
                ],
                mounts=(f"{report_dir}:/workspace/report:rw",),
                timeout_s=10,
            )
        cleanup_tree(path, fallback_ignore_errors=True, retries=1)


@dataclass(slots=True)
class _ContainerState:
    oom_killed: bool = False
    inspect_ok: bool = False
    has_state_details: bool = False
    status: str = ""
    error: str = ""
    started_at: str = ""


def _inspect_container_state(docker_bin: str, container_name: str) -> _ContainerState:
    try:
        proc = subprocess.run(
            [
                docker_bin,
                "inspect",
                "-f",
                "{{.State.OOMKilled}}|{{.State.Status}}|{{.State.Error}}|{{.State.StartedAt}}",
                container_name,
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return _ContainerState()
    if proc.returncode != 0:
        return _ContainerState()
    raw = proc.stdout.strip()
    parts = raw.split("|", 3)
    if len(parts) == 4:
        oom_raw, status, err, started_at = parts
        return _ContainerState(
            oom_killed=oom_raw.strip().lower() == "true",
            inspect_ok=True,
            has_state_details=True,
            status=status.strip().lower(),
            error=err.strip(),
            started_at=started_at.strip(),
        )
    return _ContainerState(
        oom_killed=raw.lower() == "true",
        inspect_ok=True,
        has_state_details=False,
    )


def _force_remove_container(docker_bin: str, container_name: str) -> None:
    try:
        subprocess.run(
            [docker_bin, "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _container_has_started(docker_bin: str, container_name: str) -> bool:
    """Whether Docker has moved the container past ``created`` (running or already exited)."""
    state = _inspect_container_state(docker_bin, container_name)
    return state.has_state_details and state.status not in ("", "created")


@dataclass(slots=True)
class _ContainerExecution:
    returncode: int | None
    timed_out: bool
    watchdog_err: str | None
    container_state: _ContainerState
    stdout_bytes: bytes
    stderr_bytes: bytes


def _run_container_with_watchdog(
    cmd: list[str],
    *,
    docker_bin: str,
    container_name: str,
    report_dir: Path,
    timeout_s: int,
) -> _ContainerExecution | str:
    """Spawn Docker container, stream-drain outputs, and enforce wall/report-dir limits."""
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    timed_out = False
    watchdog_err: str | None = None
    container_state = _ContainerState()
    returncode: int | None = None
    start_err: str | None = None

    try:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            return f"Failed to invoke Docker: {exc}"

        t_out = threading.Thread(
            target=_drain_stream_bounded,
            args=(proc.stdout, stdout_buf, MAX_STREAM_BYTES),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_drain_stream_bounded,
            args=(proc.stderr, stderr_buf, MAX_STREAM_BYTES),
            daemon=True,
        )
        t_out.start()
        t_err.start()

        spawned = time.monotonic()
        deadline: float | None = None  # set once the container has actually started
        while proc.poll() is None:
            watchdog_err = _check_report_dir_limits(report_dir)
            if watchdog_err is not None:
                _kill_container(docker_bin, container_name)
                break
            now = time.monotonic()
            if deadline is None:
                if _container_has_started(docker_bin, container_name):
                    deadline = now + timeout_s + TIMEOUT_MARGIN_S
                elif now - spawned >= CONTAINER_START_GRACE_S:
                    start_err = (
                        f"Docker container did not start within {CONTAINER_START_GRACE_S:.0f}s"
                    )
                    _kill_container(docker_bin, container_name)
                    break
            elif now >= deadline:
                timed_out = True
                _kill_container(docker_bin, container_name)
                break
            time.sleep(0.2)

        try:
            returncode = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            returncode = proc.wait(timeout=5)

        t_out.join(timeout=2)
        t_err.join(timeout=2)

        if watchdog_err is None and not timed_out and start_err is None:
            # Inspect cgroup/runtime state before rm -f deletes container metadata (hence no --rm).
            container_state = _inspect_container_state(docker_bin, container_name)
    finally:
        _force_remove_container(docker_bin, container_name)

    if start_err is not None:
        return start_err
    return _ContainerExecution(
        returncode=returncode,
        timed_out=timed_out,
        watchdog_err=watchdog_err,
        container_state=container_state,
        stdout_bytes=bytes(stdout_buf),
        stderr_bytes=bytes(stderr_buf),
    )


def _probe_image_pytest(docker_bin: str, image: str, *, owner: str = "cli") -> bool:
    """Verify whether the runtime image itself can execute pytest without student mounts."""
    proc = _run_helper_container(docker_bin, image, owner, ["pytest", "--version"], timeout_s=5)
    return proc is not None and proc.returncode == 0


def _is_runtime_infra_failure(
    execution: _ContainerExecution,
    stderr_text: str,
    *,
    docker_bin: str,
    image: str,
    owner: str = "cli",
) -> bool:
    """Distinguish container startup/exec failure from student os._exit(125/126/127)."""
    state = execution.container_state
    if not state.inspect_ok:
        return True
    if state.has_state_details and (
        state.status != "exited"
        or bool(state.error)
        or state.started_at.startswith("0001-01-01")
    ):
        return True
    if (
        execution.returncode in (126, 127)
        and not execution.stdout_bytes
        and stderr_text.lstrip().startswith("[FATAL tini (")
    ):
        # Confirm via clean unmounted image probe so student sitecustomize.py/pytest.py
        # cannot spoof tini's startup error into an unearned INFRA_ERROR.
        return not _probe_image_pytest(docker_bin, image, owner=owner)
    return False


def run_sandboxed_pytest(
    submission_dir: Path,
    tests_dir: Path,
    limits: TaskLimits,
    image: str,
    *,
    include_cases: bool,
    owner: str = "cli",
    docker_bin: str = "docker",
) -> tuple[VisibleSuiteResult | HiddenSuiteResult, str | None]:
    """Execute one pytest suite inside a hardened non-networked Docker container."""
    started = time.monotonic()

    def elapsed_ms() -> int:
        return max(0, round((time.monotonic() - started) * 1000))

    tmp_path = Path(tempfile.mkdtemp(prefix="pygrader_run_"))
    try:
        staging_dir = tmp_path / "tests"
        report_dir = tmp_path / "report"
        report_dir.mkdir(parents=True, exist_ok=True)
        # mkdtemp leaves tmp_path at 0o700: Docker bind-mounts the subdirectories directly, so
        # the container never traverses it, while other host users cannot read staged hidden
        # tests or plant a junit.xml. Only the mounted report_dir must be writable by SANDBOX_UID.
        os.chmod(report_dir, 0o777)

        try:
            expected_names, canary_name = stage_tests_with_canary(tests_dir, staging_dir)
        except (ValueError, OSError, UnicodeDecodeError, SyntaxError) as exc:
            return (
                _build_suite_result(
                    "INFRA_ERROR", elapsed_ms(), 0, 0, [], include_cases=include_cases
                ),
                f"Test suite validation failed: {exc}",
            )

        total_expected = len(expected_names)
        container_name = f"pygrader_{uuid.uuid4().hex}"
        cmd = _build_docker_cmd(
            docker_bin,
            image,
            container_name,
            owner,
            limits,
            submission_dir.resolve(),
            staging_dir,
            report_dir,
        )

        outcome = _run_container_with_watchdog(
            cmd,
            docker_bin=docker_bin,
            container_name=container_name,
            report_dir=report_dir,
            timeout_s=limits.timeout_s,
        )
        if isinstance(outcome, str):
            return (
                _build_suite_result(
                    "INFRA_ERROR", elapsed_ms(), 0, total_expected, [], include_cases=include_cases
                ),
                outcome,
            )

        if outcome.watchdog_err is not None:
            return (
                _build_suite_result(
                    "SANDBOX_ERROR",
                    elapsed_ms(),
                    0,
                    total_expected,
                    [],
                    include_cases=include_cases,
                ),
                outcome.watchdog_err,
            )

        if outcome.timed_out:
            return (
                _build_suite_result(
                    "TIMEOUT", elapsed_ms(), 0, total_expected, [], include_cases=include_cases
                ),
                f"Execution timed out after {limits.timeout_s}s",
            )

        dir_err = _check_report_dir_limits(report_dir)
        if dir_err is not None:
            return (
                _build_suite_result(
                    "SANDBOX_ERROR",
                    elapsed_ms(),
                    0,
                    total_expected,
                    [],
                    include_cases=include_cases,
                ),
                dir_err,
            )

        if outcome.container_state.oom_killed:
            return (
                _build_suite_result(
                    "OOM_KILLED",
                    elapsed_ms(),
                    0,
                    total_expected,
                    [],
                    include_cases=include_cases,
                ),
                f"Execution exceeded memory limit ({limits.memory_mb} MiB)",
            )

        junit_path = report_dir / "junit.xml"
        if not junit_path.exists() and outcome.returncode in (125, 126, 127):
            stderr_text = outcome.stderr_bytes.decode("utf-8", errors="replace").strip()[:400]
            if _is_runtime_infra_failure(
                outcome,
                stderr_text,
                docker_bin=docker_bin,
                image=image,
                owner=owner,
            ):
                infra_msg = (
                    stderr_text
                    if (
                        include_cases
                        or not outcome.container_state.inspect_ok
                        or stderr_text.lstrip().startswith(("docker:", "[FATAL tini ("))
                    )
                    else ""
                )
                return (
                    _build_suite_result(
                        "INFRA_ERROR",
                        elapsed_ms(),
                        0,
                        total_expected,
                        [],
                        include_cases=include_cases,
                    ),
                    infra_msg
                    or f"Docker runtime failed to execute container (exit {outcome.returncode})",
                )
            return (
                _build_suite_result(
                    "SANDBOX_ERROR",
                    elapsed_ms(),
                    0,
                    total_expected,
                    [],
                    include_cases=include_cases,
                ),
                f"Execution aborted abnormally without JUnit report (exit {outcome.returncode})",
            )

        verdict, passed, total, cases, reason = parse_and_verify_junit(
            junit_path,
            expected_names,
            canary_name,
            include_cases=include_cases,
        )
        return (
            _build_suite_result(
                verdict, elapsed_ms(), passed, total, cases, include_cases=include_cases
            ),
            reason,
        )
    finally:
        _cleanup_temp_dir(tmp_path, docker_bin, image, owner=owner)
