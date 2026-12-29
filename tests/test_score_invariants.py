"""Score formula invariants over a grid of pass counts and Ruff issue counts (no Docker).

The sandbox and static analysis are replaced by fakes, so each grid point runs the real
orchestrator, storage and scoring code with chosen ``passed/total`` and issue counts.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import pytest

from pygrader import grader
from pygrader.config import Settings, resolve_ruff_bin
from pygrader.models import (
    GradingResult,
    HiddenSuiteResult,
    RandomCheckResult,
    RandomSuiteResult,
    RuffIssue,
    ScoreBreakdown,
    StaticAnalysisResult,
    TaskSpec,
    TaskWeights,
    VisibleSuiteResult,
)
from pygrader.models import TestCaseResult as CaseResult

PYGRADER_ROOT = Path(__file__).resolve().parents[1]
TOTALS = (1, 3, 5)
ISSUE_COUNTS = (0, 1, 5, 20)
PENALTY = 2.0

Point = tuple[int, int, int, int, int]  # (pv, tv, ph, th, issues)
GRID: list[Point] = [
    (pv, tv, ph, th, issues)
    for tv, th in product(TOTALS, TOTALS)
    for pv in range(tv + 1)
    for ph in range(th + 1)
    for issues in ISSUE_COUNTS
]


def _visible(passed: int, total: int) -> VisibleSuiteResult:
    cases = [
        CaseResult(
            name=f"test_v_{i}",
            status="passed" if i < passed else "failed",
            duration_ms=1,
            message=None if i < passed else "assertion failed",
        )
        for i in range(total)
    ]
    return VisibleSuiteResult(verdict="OK", duration_ms=5, passed=passed, total=total, cases=cases)


def _hidden(passed: int, total: int) -> HiddenSuiteResult:
    return HiddenSuiteResult(verdict="OK", duration_ms=5, passed=passed, total=total)


def _static(issues: int) -> StaticAnalysisResult:
    return StaticAnalysisResult(
        syntax_valid=True,
        syntax_error=None,
        ruff_issues=[
            RuffIssue(
                code="E501",
                message="Line too long",
                filename="solution.py",
                location=None,
                end_location=None,
                penalty=PENALTY,
            )
            for _ in range(issues)
        ],
    )


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[Point, GradingResult]:
    """Grade every grid point once through ``grade_submission`` with faked sandbox/Ruff."""
    data_dir = tmp_path_factory.mktemp("invariants") / "data"
    settings = Settings(
        base_dir=PYGRADER_ROOT,
        tasks_dir=PYGRADER_ROOT / "tasks",
        data_dir=data_dir,
        db_path=data_dir / "pygrader.db",
        runs_dir=data_dir / "runs",
        ruff_bin=resolve_ruff_bin(),
    )
    current: dict[str, int] = {}

    def fake_sandbox(*args: object, include_cases: bool, **kwargs: object):
        if include_cases:
            return _visible(current["pv"], current["tv"]), None
        return _hidden(current["ph"], current["th"]), None

    def fake_analyze(*args: object, **kwargs: object) -> StaticAnalysisResult:
        return _static(current["issues"])

    out: dict[Point, GradingResult] = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(grader, "run_sandboxed_pytest", fake_sandbox)
        mp.setattr(grader, "analyze_submission", fake_analyze)
        # The fixtures of conftest.py that do the same come too late for a module.
        mp.setattr(grader, "sandbox_image", lambda *_: "no image")
        mp.setattr(grader, "ensure_contracts", lambda *_, **__: {"tests_visible": {}, "tests_hidden": {}})
        for point in GRID:
            pv, tv, ph, th, issues = point
            current.update(pv=pv, tv=tv, ph=ph, th=th, issues=issues)
            out[point] = grader.grade_submission(
                "task_01_grade_stats",
                grader.SubmissionInput(student_name="Inv", code_text="x = 1\n"),
                settings,
            )
    return out


def _score(result: GradingResult) -> float:
    assert result.score is not None
    return result.score


def test_grid_covers_every_combination(results: dict[Point, GradingResult]) -> None:
    # (2 + 4 + 6) visible pairs x (2 + 4 + 6) hidden pairs x 4 issue counts.
    assert len(results) == 12 * 12 * 4
    assert {r.status for r in results.values()} == {"PASSED", "PARTIAL", "FAILED"}


def test_score_always_within_bounds(results: dict[Point, GradingResult]) -> None:
    for point, result in results.items():
        assert 0.0 <= _score(result) <= result.max_score, point


def test_score_monotonic_in_passed_tests(results: dict[Point, GradingResult]) -> None:
    for (pv, tv, ph, th, issues), result in results.items():
        if pv < tv:
            assert _score(results[(pv + 1, tv, ph, th, issues)]) >= _score(result)
        if ph < th:
            assert _score(results[(pv, tv, ph + 1, th, issues)]) >= _score(result)


def test_score_non_increasing_in_issues(results: dict[Point, GradingResult]) -> None:
    for (pv, tv, ph, th, issues), result in results.items():
        for more in ISSUE_COUNTS:
            if more > issues:
                assert _score(results[(pv, tv, ph, th, more)]) <= _score(result)


def test_no_static_points_without_a_passing_test(results: dict[Point, GradingResult]) -> None:
    for (pv, _tv, ph, _th, _issues), result in results.items():
        if pv == ph == 0:
            assert result.breakdown is not None
            assert result.breakdown.static_score == 0.0
            assert result.status == "FAILED"
            assert _score(result) == 0.0


def test_status_matches_pass_counts(results: dict[Point, GradingResult]) -> None:
    for (pv, tv, ph, th, _issues), result in results.items():
        if pv + ph == tv + th:
            expected = "PASSED"
        elif pv + ph > 0:
            expected = "PARTIAL"
        else:
            expected = "FAILED"
        assert result.status == expected, (pv, tv, ph, th)


# ---- checks with random data ----


def _random(passed: int, total: int) -> RandomSuiteResult:
    checks = [
        RandomCheckResult(title=f"check {i}", status="passed" if i < passed else "failed", examples=100)
        for i in range(total)
    ]
    return RandomSuiteResult(verdict="OK", duration_ms=5, passed=passed, total=total, checks=checks)


def _task(**weights: float) -> TaskSpec:
    return TaskSpec(
        id="t",
        title="T",
        description="D",
        entry_file="solution.py",
        random_data="f(integers(0, 9))" if weights else "",
        weights=TaskWeights(**weights),
    )


FOUR = {"visible_tests": 30.0, "hidden_tests": 30.0, "static_analysis": 20.0, "random_data": 20.0}


def test_part_of_the_checks() -> None:
    assert grader._scored(_task(**FOUR), _visible(3, 3), _hidden(2, 2), _random(1, 2), _static(0), 100.0) == (
        "PARTIAL",
        90.0,
        ScoreBreakdown(visible_score=30, hidden_score=30, static_score=20, random_score=10),
    )


def test_all_of_the_checks() -> None:
    status, score, _ = grader._scored(
        _task(**FOUR), _visible(3, 3), _hidden(2, 2), _random(2, 2), _static(0), 100.0
    )
    assert (status, score) == ("PASSED", 100.0)


def test_only_random_data_passed() -> None:
    status, score, parts = grader._scored(
        _task(**FOUR), _visible(0, 3), _hidden(0, 2), _random(2, 2), _static(1), 100.0
    )
    assert (status, score) == ("PARTIAL", 38.0)
    assert (parts.random_score, parts.static_score) == (20, 18)


def test_nothing_passed() -> None:
    status, score, parts = grader._scored(
        _task(**FOUR), _visible(0, 3), _hidden(0, 2), _random(0, 2), _static(0), 100.0
    )
    assert (status, score, parts.static_score) == ("FAILED", 0.0, 0.0)


def _score_before(pv: int, tv: int, ph: int, th: int, issues: int) -> float:
    """The rule of the tasks without random data, as it was before them."""
    style = max(0.0, 20.0 - PENALTY * issues) if pv + ph else 0.0
    return round(round(40.0 * (pv / tv), 2) + round(40.0 * (ph / th), 2) + style, 2)


def test_scores_of_old_tasks_stay(results: dict[Point, GradingResult]) -> None:
    for point, result in results.items():
        pv, tv, ph, th, issues = point
        assert _score(result) == _score_before(*point), point
        assert result.random_suite is None and result.breakdown is not None, point
        assert result.breakdown.random_score == 0, point
        assert grader._scored(_task(), _visible(pv, tv), _hidden(ph, th), None, _static(issues), 100.0) == (
            result.status,
            result.score,
            result.breakdown,
        )
