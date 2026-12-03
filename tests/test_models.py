import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from pygrader.config import get_settings, resolve_ruff_bin
from pygrader.explainer import NoOpExplainer
from pygrader.models import GradingResult, RuffIssue, TaskSpec, TaskWeights


def test_ruff_issue_tolerates_null_locations():
    issue = RuffIssue(
        code="E999",
        message="Global note",
        filename=None,
        location=None,
        end_location=None,
        penalty=2.0,
    )
    assert issue.filename is None and issue.penalty == 2.0


def test_grading_result_nullable_fields_for_infra_and_pending():
    pending = GradingResult(
        submission_id="sub-1",
        task_id="task_01",
        student_name="Студент",
        filename="solution.py",
        created_at="2026-12-01T10:00:00+02:00",
        duration_ms=0,
        status="PENDING",
        max_score=100.0,
    )
    assert pending.score is None and pending.visible_suite is None
    assert NoOpExplainer().explain(pending) is None


def test_task_spec_defaults_for_cs1():
    spec = TaskSpec(id="t1", title="T1", description="D", entry_file="solution.py")
    assert spec.profile == "cs1" and spec.limits.memory_mb == 256 and spec.limits.pids_limit == 64
    assert spec.weights.total == 100.0
    assert get_settings().cs1_image == "pygrader-cs1:latest"
    with pytest.raises(ValidationError):
        TaskWeights(visible_tests=50.0, hidden_tests=40.0, static_analysis=20.0)


def test_resolve_ruff_bin_falls_back_to_python_sibling(monkeypatch):
    monkeypatch.delenv("PATH", raising=False)
    resolved = resolve_ruff_bin(None)
    expected = Path(sys.executable).with_name("ruff")
    assert Path(resolved) == expected
    assert resolve_ruff_bin("/custom/missing/ruff") == "/custom/missing/ruff"


def test_task_spec_rejects_unsafe_entry_file_and_nonfinite_numbers():
    for bad_entry in ("", "../evil.py", "/abs.py", "pkg\\mod.py", "notes.txt", "calc/"):
        with pytest.raises(ValidationError):
            TaskSpec(id="t1", title="T1", description="D", entry_file=bad_entry)

    for bad_id in ("", "../bad", "bad/id", "bad id"):
        with pytest.raises(ValidationError):
            TaskSpec(id=bad_id, title="T1", description="D", entry_file="solution.py")

    with pytest.raises(ValidationError):
        TaskWeights(visible_tests=float("nan"), hidden_tests=40.0, static_analysis=60.0)
    with pytest.raises(ValidationError):
        TaskSpec(
            id="t1",
            title="T1",
            description="D",
            entry_file="solution.py",
            limits={"cpus": float("inf")},
        )
