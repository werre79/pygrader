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
    assert spec.libraries == () and spec.limits.memory_mb == 256 and spec.limits.pids_limit == 64
    assert spec.weights.total == 100.0
    assert get_settings().cs1_image == "pygrader-cs1:latest"
    with pytest.raises(ValidationError):
        TaskWeights(visible_tests=50.0, hidden_tests=40.0, static_analysis=20.0)


def _spec(**fields):
    return TaskSpec(**{"id": "t1", "title": "T1", "description": "D", "entry_file": "solution.py"} | fields)


def test_libraries_are_sorted_without_repeats_and_with_numpy():
    assert _spec(libraries=["matplotlib", "numpy", "numpy"]).libraries == ("numpy", "matplotlib")
    assert _spec(libraries=["pandas"]).libraries == ("numpy", "pandas")
    saved = _spec(libraries=["scipy"]).model_dump_json()
    assert TaskSpec.model_validate_json(saved).libraries == ("numpy", "scipy")
    with pytest.raises(ValidationError, match="torch"):
        _spec(libraries=["torch"])


@pytest.mark.parametrize("limits", [{"memory_mb": 127}, {"cpus": 0.2}])
def test_libraries_need_memory_and_a_cpu(limits):
    with pytest.raises(ValidationError, match=r"128 MB.*0\.25"):
        _spec(libraries=["numpy"], limits=limits)
    assert _spec(limits=limits).libraries == ()  # without libraries any limits are possible, as before
    assert _spec(libraries=["numpy"], limits={"memory_mb": 128, "cpus": 0.25}).libraries == ("numpy",)


def test_old_file_with_a_profile_is_read():
    old = '{"id": "t1", "title": "T1", "description": "D", "profile": "cs1", "entry_file": "solution.py"}'
    assert "profile" not in TaskSpec.model_validate_json(old).model_dump()


@pytest.mark.parametrize(
    "name", ["numpy", "pandas", "scipy", "matplotlib", "mpl_toolkits", "pylab", "PIL", "hypothesis", "sortedcontainers"]
)
def test_entry_file_must_not_be_named_like_a_library(name):
    for entry_file in (f"{name}.py", f"{name}/core.py"):
        with pytest.raises(ValidationError, match="named like a module"):
            _spec(entry_file=entry_file)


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


def test_pyproject_declares_pygrader_console_script():
    import tomllib

    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert pyproject["project"]["scripts"] == {"pygrader": "pygrader.cli:main"}


def test_default_base_dir_uses_source_checkout_when_it_has_tasks(tmp_path):
    from pygrader.config import default_base_dir

    checkout = tmp_path / "checkout"
    (checkout / "tasks").mkdir(parents=True)
    module_file = checkout / "src" / "pygrader" / "config.py"
    assert default_base_dir(module_file, cwd=tmp_path / "elsewhere") == checkout


def test_default_base_dir_falls_back_to_cwd_for_installed_package(tmp_path):
    from pygrader.config import default_base_dir

    # Non-editable install: config.py lives in site-packages, two levels up has no tasks/.
    module_file = tmp_path / "venv" / "lib" / "python3.14" / "site-packages" / "pygrader" / "config.py"
    module_file.parent.mkdir(parents=True)
    workdir = tmp_path / "course"
    workdir.mkdir()
    assert default_base_dir(module_file, cwd=workdir) == workdir


def test_get_settings_reads_worker_and_queue_limits_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PYGRADER_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PYGRADER_MAX_WORKERS", "4")
    monkeypatch.setenv("PYGRADER_MAX_QUEUED", "50")
    settings = get_settings()
    assert settings.base_dir == tmp_path.resolve()
    assert (settings.max_workers, settings.max_queued_submissions) == (4, 50)

    monkeypatch.delenv("PYGRADER_MAX_WORKERS")
    monkeypatch.delenv("PYGRADER_MAX_QUEUED")
    assert (get_settings().max_workers, get_settings().max_queued_submissions) == (2, 20)


@pytest.mark.parametrize("raw", ["0", "-1", "two", ""])
def test_get_settings_rejects_invalid_max_workers(monkeypatch, raw):
    monkeypatch.setenv("PYGRADER_MAX_WORKERS", raw)
    with pytest.raises(ValueError, match="PYGRADER_MAX_WORKERS"):
        get_settings()


def test_grading_result_without_snapshot_fields_still_parses():
    legacy = (
        '{"submission_id": "s", "task_id": "t", "student_name": "n", "filename": "f.py",'
        ' "created_at": "2026-12-01T00:00:00+00:00", "duration_ms": 0, "status": "PASSED"}'
    )
    result = GradingResult.model_validate_json(legacy)
    assert result.task_version is None
    assert result.task_title is None
    assert result.weights is None


# ``task.json`` and a report as the version before random data has saved them.
OLD_TASK = (
    '{"id": "top_numbers", "title": "Найбільші числа", "description": "Поверніть k найбільших чисел.",'
    ' "libraries": ["numpy"], "entry_file": "solution.py",'
    ' "limits": {"timeout_s": 10, "memory_mb": 256, "cpus": 1.0, "pids_limit": 64},'
    ' "weights": {"visible_tests": 40.0, "hidden_tests": 40.0, "static_analysis": 20.0},'
    ' "ruff_rules": {"select": ["E", "F"], "max_complexity": 10, "banned_apis": ["socket"],'
    ' "penalty_per_issue": 2.0, "block_codes": ["TID251"], "block_on_violation": false}}'
)
OLD_REPORT = (
    '{"submission_id": "s1", "task_id": "top_numbers", "student_name": "Олена Зразкова",'
    ' "filename": "solution.py", "created_at": "2026-12-28T10:00:00+00:00", "graded_at": null,'
    ' "duration_ms": 900, "status": "PARTIAL", "error_reason": null, "score": 80.0, "max_score": 100.0,'
    ' "breakdown": {"visible_score": 20.0, "hidden_score": 40.0, "static_score": 20.0},'
    ' "visible_suite": {"verdict": "OK", "duration_ms": 400, "passed": 1, "total": 2, "cases": []},'
    ' "hidden_suite": {"verdict": "OK", "duration_ms": 400, "passed": 3, "total": 3},'
    ' "static_analysis": {"syntax_valid": true, "syntax_error": null, "ruff_issues": []},'
    ' "ai_feedback": null, "task_version": 2, "task_title": "Найбільші числа",'
    ' "weights": {"visible_tests": 40.0, "hidden_tests": 40.0, "static_analysis": 20.0}}'
)


def test_old_files_read_as_before():
    spec = TaskSpec.model_validate_json(OLD_TASK)
    assert (spec.random_data, spec.weights.random_data, spec.weights.total) == ("", 0, 100)
    report = GradingResult.model_validate_json(OLD_REPORT)
    assert report.random_suite is None and report.breakdown.random_score == 0
    assert (report.score, report.weights.total, report.weights.random_data) == (80, 100, 0)


def test_description_and_weight_go_together():
    lines, four = "f(integers(0, 9))", {"visible_tests": 30, "hidden_tests": 30, "static_analysis": 20, "random_data": 20}
    spec = _spec(random_data=lines, weights=four)
    assert TaskSpec.model_validate_json(spec.model_dump_json()) == spec and spec.weights.total == 100
    for fields in ({"random_data": lines}, {"weights": four}, {"random_data": " \n", "weights": four}):
        with pytest.raises(ValidationError, match="random data"):
            _spec(**fields)


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf")])
def test_weight_of_random_data_is_a_part_of_the_sum(weight):
    with pytest.raises(ValidationError):
        TaskWeights(visible_tests=40, hidden_tests=40, static_analysis=20, random_data=weight)
    with pytest.raises(ValidationError, match="sum to 100"):
        TaskWeights(visible_tests=40, hidden_tests=40, static_analysis=20, random_data=20)
