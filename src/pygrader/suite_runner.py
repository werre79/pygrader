"""Runs one test suite against one submission and turns the judge's report into a verdict."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pygrader.container_pair import PairResult, run_pair
from pygrader.models import (
    HiddenSuiteResult,
    SuiteVerdict,
    TaskLimits,
    TestCaseResult,
    VisibleSuiteResult,
)
from pygrader.sandbox_runtime import Contract, judge_config
from pygrader.suite_discovery import TestId, discover_tests
from pygrader.utils import sanitize_utf8_text, start_stopwatch

MAX_CASE_MESSAGE_CHARS = 500
# 128 + SIGILL, SIGABRT, SIGBUS, SIGFPE or SIGSEGV of Linux: Docker itself never sends these.
_CRASHES = frozenset({132, 134, 135, 136, 139})


@dataclass(frozen=True, slots=True)
class _Outcome:
    verdict: SuiteVerdict
    error: str | None = None
    cases: list[TestCaseResult] = field(default_factory=list)


def _cases(report: dict[str, Any], expected: list[TestId]) -> list[TestCaseResult]:
    """One result per expected test, in the order of the files; a test that never ran is an error."""
    ran = {(test["file"], test["name"]): test for test in report["tests"]}
    broken = {error["where"]: error["message"] for error in report["errors"]}
    cases = []
    for file, name in expected:
        test = ran.get((file, name))
        message = broken.get(file, "The test did not run") if test is None else test["message"]
        cases.append(
            TestCaseResult(
                name=name,
                status="error" if test is None else test["outcome"],
                duration_ms=0 if test is None else round(test["ms"]),
                message=sanitize_utf8_text(message)[:MAX_CASE_MESSAGE_CHARS] if message else None,
            )
        )
    return cases


def _judge_outcome(pair: PairResult, expected: list[TestId], limits: TaskLimits) -> _Outcome:
    if pair.error is not None:
        return _Outcome("INFRA_ERROR", pair.error)
    if pair.timed_out:
        if pair.judge.status in ("", "created"):
            return _Outcome("INFRA_ERROR", "Docker did not start the judge")
        return _Outcome("TIMEOUT", f"Execution timed out after {limits.timeout_s}s")
    if pair.report is None:
        if pair.judge.oom_killed:
            return _Outcome("SANDBOX_ERROR", "The submission's data exhausted the memory of the tests")
        if pair.judge.exit_code in _CRASHES:
            return _Outcome("SANDBOX_ERROR", "The submission's data crashed the tests")
        return _Outcome("INFRA_ERROR", "The judge stopped without a report")
    state, detail = pair.report["state"], pair.report["detail"]
    if state == "timeout":
        return _Outcome("TIMEOUT", detail)
    if state == "lost" and pair.student.oom_killed:
        return _Outcome("OOM_KILLED", f"Execution exceeded memory limit ({limits.memory_mb} MiB)")
    if state in ("lost", "protocol", "broken"):
        return _Outcome("SANDBOX_ERROR", detail)
    if state != "ok":
        return _Outcome("INFRA_ERROR", detail)
    unknown = {(test["file"], test["name"]) for test in pair.report["tests"]} - set(expected)
    if unknown:
        return _Outcome("INFRA_ERROR", "pytest ran tests that the grader did not find in the test files")
    return _Outcome("OK", cases=_cases(pair.report, expected))


def _run(
    submission_dir: Path,
    tests_dir: Path,
    limits: TaskLimits,
    image: str,
    contract: Contract | None,
    *,
    libraries: Sequence[str],
    owner: str,
    docker_bin: str,
) -> tuple[VisibleSuiteResult, str | None, Contract | None]:
    elapsed_ms = start_stopwatch(clock=time.monotonic)
    expected: list[TestId] = []
    pair = PairResult()
    try:
        expected = discover_tests(tests_dir)
        config = judge_config(submission_dir, tests_dir, contract, libraries)
    except (ValueError, OSError, SyntaxError) as exc:
        outcome = _Outcome("INFRA_ERROR", f"Test suite validation failed: {exc}")
    else:
        pair = run_pair(
            submission_dir, config, limits, image, libraries=libraries, owner=owner, docker_bin=docker_bin
        )
        outcome = _judge_outcome(pair, expected, limits)
    result = VisibleSuiteResult(
        verdict=outcome.verdict,
        duration_ms=elapsed_ms(),
        passed=sum(case.status == "passed" for case in outcome.cases),
        total=len(expected),
        cases=outcome.cases,
    )
    return result, outcome.error, pair.report["contract"] if outcome.verdict == "OK" and pair.report else None


def hide_cases(result: VisibleSuiteResult) -> HiddenSuiteResult:
    """The same suite result without test names and messages: a hidden suite shows only counts."""
    return HiddenSuiteResult(
        verdict=result.verdict, duration_ms=result.duration_ms, passed=result.passed, total=result.total
    )


def run_sandboxed_pytest(
    submission_dir: Path,
    tests_dir: Path,
    limits: TaskLimits,
    image: str,
    *,
    contract: Contract,
    include_cases: bool,
    libraries: Sequence[str] = (),
    owner: str = "cli",
    docker_bin: str = "docker",
) -> tuple[VisibleSuiteResult | HiddenSuiteResult, str | None]:
    """Grade a submission on one suite; ``contract`` is what the reference may hand to the tests."""
    result, error, _recorded = _run(
        submission_dir,
        tests_dir,
        limits,
        image,
        contract,
        libraries=libraries,
        owner=owner,
        docker_bin=docker_bin,
    )
    return (result if include_cases else hide_cases(result)), error


def record_contract(
    reference_dir: Path,
    tests_dir: Path,
    limits: TaskLimits,
    image: str,
    *,
    libraries: Sequence[str] = (),
    owner: str = "cli",
    docker_bin: str = "docker",
) -> tuple[VisibleSuiteResult, str | None, Contract | None]:
    """Run the teacher's reference and record which functions and objects it hands to the tests.

    Never call this with a student's submission: nothing it returns to the tests is refused.
    """
    return _run(
        reference_dir, tests_dir, limits, image, None, libraries=libraries, owner=owner, docker_bin=docker_bin
    )
