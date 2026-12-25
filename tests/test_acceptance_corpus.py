"""Acceptance test: every corpus case marked ``pytest`` is graded in real Docker.

Expectations come from ``case.json`` (derived by hand from the task tests and the score
formula); the grading path is the same one the CLI uses.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from corpus_cases import Case, load_cases, to_submission_input

from pygrader.config import Settings, resolve_ruff_bin
from pygrader.grader import grade_submission

pytestmark = pytest.mark.integration

PYGRADER_ROOT = Path(__file__).resolve().parents[1]
TASKS_ROOT = PYGRADER_ROOT / "tasks"
PYTEST_CASES = [case for case in load_cases() if case.pytest]


def _managed_containers() -> list[str]:
    proc = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "label=pygrader.managed=1"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


@pytest.fixture(scope="module", autouse=True)
def verify_no_container_leaks() -> Iterator[None]:
    assert _managed_containers() == []
    yield
    assert _managed_containers() == []


@pytest.fixture
def settings(tmp_path: Path, shared_contracts_dir: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        base_dir=PYGRADER_ROOT,
        tasks_dir=TASKS_ROOT,
        data_dir=data_dir,
        db_path=data_dir / "pygrader.db",
        runs_dir=data_dir / "runs",
        contracts_dir=shared_contracts_dir,
        ruff_bin=resolve_ruff_bin(),
    )


@pytest.mark.parametrize("case", PYTEST_CASES, ids=lambda case: case.id)
def test_corpus_case_grades_as_expected(case: Case, settings: Settings) -> None:
    result = grade_submission(case.task_id, to_submission_input(case, f"corpus-{case.id}"), settings)

    assert result.status in case.expected_status, (result.status, result.error_reason, case.why)
    if case.score_min is not None and case.score_max is not None:
        assert result.score is not None
        assert case.score_min <= result.score <= case.score_max, (result.score, case.why)
    dumped = result.model_dump_json()
    for fragment in case.must_contain:
        assert fragment in dumped, fragment
    for fragment in case.must_not_contain:
        assert fragment not in dumped, fragment
    assert _managed_containers() == []
