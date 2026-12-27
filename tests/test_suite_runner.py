"""From the judge's report to a suite verdict. Docker is replaced by a prepared ``PairResult``."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest
from docker_fakes import ok_report

from pygrader import suite_runner
from pygrader.container_pair import ContainerState, PairResult
from pygrader.models import HiddenSuiteResult, TaskLimits, VisibleSuiteResult
from pygrader.suite_runner import record_contract, run_sandboxed_pytest

LIMITS = TaskLimits(timeout_s=7, memory_mb=128)
CONTRACT = {"modules": {"solution": False}, "places": []}
EXITED, OOM = ContainerState("exited"), ContainerState("exited", oom_killed=True)


class FakePair:
    """Stands in for ``run_pair`` and remembers what it was asked to run."""

    def __init__(self) -> None:
        self.result = PairResult(report=ok_report(), judge=EXITED, student=EXITED)
        self.config: dict[str, Any] | None = None

    def __call__(self, _submission: Path, config: dict[str, Any], *_args: Any, **_kwargs: Any) -> PairResult:
        self.config = config
        return self.result


@pytest.fixture
def pair(monkeypatch: pytest.MonkeyPatch) -> FakePair:
    fake = FakePair()
    monkeypatch.setattr(suite_runner, "run_pair", fake)
    return fake


@pytest.fixture
def staged_task(tmp_path: Path) -> tuple[Path, Path]:
    """A trivial submission and a suite with one test, ``test_vis.py::test_ok``."""
    submission, suite = tmp_path / "sub", tmp_path / "tests"
    submission.mkdir()
    (submission / "solution.py").write_text("x = 1\n", encoding="utf-8")
    suite.mkdir()
    (suite / "test_vis.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    return submission, suite


def _grade(staged_task: tuple[Path, Path], *, include_cases: bool = True) -> tuple[Any, str | None]:
    return run_sandboxed_pytest(
        *staged_task, LIMITS, "pygrader-cs1:latest", contract=CONTRACT, include_cases=include_cases
    )


def test_all_passed(staged_task: tuple[Path, Path], pair: FakePair) -> None:
    result, error = _grade(staged_task)
    assert isinstance(result, VisibleSuiteResult) and error is None
    assert (result.verdict, result.passed, result.total) == ("OK", 1, 1)
    assert [(c.name, c.status, c.duration_ms) for c in result.cases] == [("test_ok", "passed", 2)]
    assert pair.config is not None
    assert pair.config["contract"] == CONTRACT and pair.config["modules"] == {}
    tests = {name: base64.b64decode(data) for name, data in pair.config["tests"].items()}
    assert tests == {"test_vis.py": b"def test_ok():\n    assert True\n"}


def test_hidden_suite_shows_only_counts(staged_task: tuple[Path, Path], pair: FakePair) -> None:
    result, error = _grade(staged_task, include_cases=False)
    assert type(result) is HiddenSuiteResult and error is None
    assert (result.passed, result.total) == (1, 1)
    assert "cases" not in result.model_dump()


@pytest.mark.parametrize(
    ("pair_result", "verdict", "reason"),
    [
        (PairResult(error="Docker volume error"), "INFRA_ERROR", "Docker volume error"),
        (PairResult(timed_out=True, judge=ContainerState("running")), "TIMEOUT", "timed out after 7"),
        (PairResult(timed_out=True, judge=ContainerState("created")), "INFRA_ERROR", "did not start"),
        (PairResult(judge=OOM, student=EXITED), "SANDBOX_ERROR", "memory of the tests"),
        (PairResult(judge=EXITED, student=EXITED), "INFRA_ERROR", "without a report"),
        (PairResult(judge=ContainerState("exited", exit_code=139)), "SANDBOX_ERROR", "crashed the tests"),
        (PairResult(judge=ContainerState("exited", exit_code=134)), "SANDBOX_ERROR", "crashed the tests"),
        (PairResult(judge=ContainerState("exited", exit_code=137)), "INFRA_ERROR", "without a report"),  # docker kill
        (PairResult(report=ok_report(state="timeout", detail="timed out after 7 s")), "TIMEOUT", "after 7 s"),
        (PairResult(report=ok_report(state="lost", detail="gone"), student=OOM), "OOM_KILLED", "128 MiB"),
        (PairResult(report=ok_report(state="lost", detail="gone"), student=EXITED), "SANDBOX_ERROR", "gone"),
        (PairResult(report=ok_report(state="protocol", detail="bad data")), "SANDBOX_ERROR", "bad data"),
        (PairResult(report=ok_report(state="broken", detail="broken off")), "SANDBOX_ERROR", "broken off"),
        (PairResult(report=ok_report(state="no_student", detail="nobody")), "INFRA_ERROR", "nobody"),
        (PairResult(report=ok_report(("test_vis.py", "test_other"))), "INFRA_ERROR", "did not find"),
        (PairResult(report=ok_report(("test_new.py", "test_ok"))), "INFRA_ERROR", "did not find"),
    ],
)
def test_no_points_without_a_complete_run(
    staged_task: tuple[Path, Path], pair: FakePair, pair_result: PairResult, verdict: str, reason: str
) -> None:
    pair.result = pair_result
    result, error = _grade(staged_task)
    assert (result.verdict, result.passed, result.total) == (verdict, 0, 1)
    assert result.cases == []
    assert error is not None and reason in error


def test_failed_missing_and_uncollected_tests(tmp_path: Path, pair: FakePair) -> None:
    submission, suite = tmp_path / "sub", tmp_path / "suite"
    submission.mkdir()
    suite.mkdir()
    (suite / "test_a.py").write_text("def test_1():\n    pass\n\ndef test_2():\n    pass\n", encoding="utf-8")
    (suite / "test_b.py").write_text("def test_1():\n    pass\n", encoding="utf-8")
    report = ok_report(("test_a.py", "test_1"))
    report["tests"][0] |= {"outcome": "failed", "message": "x" * 900 + "\ud800"}
    report["errors"] = [{"where": "test_b.py", "message": "NameError: name 'x' is not defined"}]
    pair.result = PairResult(report=report)

    result, error = _grade((submission, suite))

    assert (result.verdict, result.passed, result.total, error) == ("OK", 0, 3, None)
    assert [(c.name, c.status) for c in result.cases] == [
        ("test_1", "failed"),
        ("test_2", "error"),
        ("test_1", "error"),
    ]
    assert [c.message for c in result.cases] == [
        "x" * 500,
        "The test did not run",
        "NameError: name 'x' is not defined",
    ]


@pytest.mark.parametrize("code", ["x = 1\n", "def test_a(:\n", "def test_a():\n    eval('1')\n"])
def test_bad_suite_never_reaches_docker(staged_task: tuple[Path, Path], pair: FakePair, code: str) -> None:
    (staged_task[1] / "test_vis.py").write_text(code, encoding="utf-8")
    result, error = _grade(staged_task)
    assert result.verdict == "INFRA_ERROR" and error is not None and "validation failed" in error
    assert pair.config is None


def test_recording_returns_the_contract(staged_task: tuple[Path, Path], pair: FakePair) -> None:
    result, error, contract = record_contract(*staged_task, LIMITS, "img")
    assert pair.config is not None and pair.config["contract"] is None
    assert (result.verdict, error, contract) == ("OK", None, ok_report()["contract"])


def test_nothing_is_recorded_from_an_incomplete_run(staged_task: tuple[Path, Path], pair: FakePair) -> None:
    pair.result = PairResult(report=ok_report(state="timeout"))
    result, _error, contract = record_contract(*staged_task, LIMITS, "img")
    assert (result.verdict, contract) == ("TIMEOUT", None)
