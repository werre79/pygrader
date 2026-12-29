from __future__ import annotations

import json
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

import pytest

from pygrader import tasks as tasks_mod
from pygrader.config import Settings, resolve_ruff_bin
from pygrader.models import (
    GradingResult,
    HiddenSuiteResult,
    RandomCheckResult,
    RandomSuiteResult,
    ScoreBreakdown,
    TaskSpec,
    TaskWeights,
    VisibleSuiteResult,
)
from pygrader.models import TestCaseResult as CaseResult
from pygrader.storage import SubmissionStorage

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_TASKS_DIR = REPO_ROOT / "tasks"


def _make_settings(tmp_path: Path, *, copy_tasks: bool = True) -> Settings:
    tasks_dir = tmp_path / "tasks"
    if copy_tasks:
        shutil.copytree(REPO_TASKS_DIR, tasks_dir)
    else:
        tasks_dir.mkdir(parents=True, exist_ok=True)
    data_dir = tmp_path / "data"
    return Settings(
        base_dir=tmp_path,
        tasks_dir=tasks_dir,
        data_dir=data_dir,
        db_path=data_dir / "pygrader.db",
        runs_dir=data_dir / "runs",
        ruff_bin=resolve_ruff_bin(),
    )


def _ok_visible(passed: int = 3, total: int = 3) -> tuple[VisibleSuiteResult, None]:
    cases = [
        CaseResult(
            name=f"test_v_{i}",
            status="passed" if i < passed else "failed",
            duration_ms=2,
            message=None if i < passed else "assertion failed",
        )
        for i in range(total)
    ]
    return (
        VisibleSuiteResult(
            verdict="OK",
            duration_ms=25,
            passed=passed,
            total=total,
            cases=cases,
        ),
        None,
    )


def _ok_hidden(passed: int = 3, total: int = 3) -> tuple[HiddenSuiteResult, None]:
    return (
        HiddenSuiteResult(
            verdict="OK",
            duration_ms=30,
            passed=passed,
            total=total,
        ),
        None,
    )


def _valid_solution_code() -> str:
    return (
        "def summarize_grades(grades: list[int | float]) -> dict[str, float | int]:\n"
        "    if not grades:\n"
        '        raise ValueError("empty grades")\n'
        "    for grade in grades:\n"
        "        if grade < 0 or grade > 100:\n"
        '            raise ValueError("out of bounds")\n'
        "    return {\n"
        '        "count": len(grades),\n'
        '        "average": sum(grades) / len(grades),\n'
        '        "min": min(grades),\n'
        '        "max": max(grades),\n'
        '        "passed": sum(1 for g in grades if g >= 60),\n'
        "    }\n"
    )


def test_demo_task_blocks_atexit_import_before_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The report-integrity deterrent (spec §5.2): `import atexit` (and signal/_pytest/pluggy/
    # importlib) is a banned API on the demo tasks with block_on_violation, so the forge
    # toolkit is rejected by static analysis before any container runs.
    from pygrader import grader

    settings = _make_settings(tmp_path)

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("sandbox must not run for a blocked policy violation")

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fail_if_called)
    result = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(
            student_name="Cheater",
            code_text="import atexit\n\n" + _valid_solution_code(),
        ),
        settings,
    )
    assert result.status == "POLICY_VIOLATION"
    assert result.score == 0.0
    assert result.error_reason is not None and "TID251" in result.error_reason


def test_visible_timeout_zeros_score_and_hides_hidden_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader

    settings = _make_settings(tmp_path)
    calls: list[bool] = []

    def fake_sandbox(*args, include_cases: bool, **kwargs):
        calls.append(include_cases)
        return (
            VisibleSuiteResult(verdict="TIMEOUT", duration_ms=10050, passed=0, total=3, cases=[]),
            "Execution timed out after 10s",
        )

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fake_sandbox)
    result = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
        settings,
    )

    assert sorted(calls) == [False, True]
    assert result.status == "TIMEOUT"
    assert result.score == 0.0
    assert result.breakdown is None
    assert result.hidden_suite is None


def test_visible_ok_then_hidden_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pygrader import grader

    settings = _make_settings(tmp_path)

    def fake_sandbox(*args, include_cases: bool, **kwargs):
        if include_cases:
            return _ok_visible(3, 3)
        return (
            HiddenSuiteResult(verdict="TIMEOUT", duration_ms=10010, passed=0, total=3),
            "Execution timed out after 10s",
        )

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fake_sandbox)
    result = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
        settings,
    )

    assert result.status == "TIMEOUT"
    assert result.score == 0.0
    assert result.breakdown is None
    assert result.visible_suite is not None and result.visible_suite.verdict == "OK"
    assert result.hidden_suite is not None and result.hidden_suite.verdict == "TIMEOUT"


def test_visible_zero_passed_ok_still_runs_hidden_and_scores_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader

    settings = _make_settings(tmp_path)
    calls: list[bool] = []

    def fake_sandbox(*args, include_cases: bool, **kwargs):
        calls.append(include_cases)
        return _ok_visible(0, 3) if include_cases else _ok_hidden(0, 3)

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fake_sandbox)
    result = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
        settings,
    )

    assert calls == [True, False]
    assert result.status == "FAILED"
    # Static points are not awarded when no dynamic test passes (no free 20 points).
    assert result.score == 0.0
    assert result.breakdown == ScoreBreakdown(visible_score=0.0, hidden_score=0.0, static_score=0.0)


def test_visible_and_hidden_suites_run_at_the_same_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader

    both_running = threading.Barrier(2, timeout=10)

    def fake_sandbox(*args, include_cases: bool, **kwargs):
        both_running.wait()
        return _ok_visible(3, 3) if include_cases else _ok_hidden(3, 3)

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fake_sandbox)
    result = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
        _make_settings(tmp_path),
    )
    assert (result.status, result.score) == ("PASSED", 100.0)


@pytest.mark.parametrize("trial", [True, False])
def test_reference_that_fails_its_own_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trial: bool
) -> None:
    """The teacher's trial names the failing tests; a student is not graded and sees no names."""
    from pygrader import grader
    from pygrader.tasks import load_task

    settings = _make_settings(tmp_path)
    visible = VisibleSuiteResult(
        verdict="OK",
        duration_ms=5,
        passed=0,
        total=1,
        cases=[CaseResult(name="test_x", status="failed", duration_ms=1, message="assert 1 == 2")],
    )
    hidden = visible.model_copy(update={"passed": 1, "cases": []})

    def failing_reference(*_args, **_kwargs):
        raise grader.ReferenceFailsError({"tests_visible": (visible, None), "tests_hidden": (hidden, None)})

    monkeypatch.setattr(grader, "ensure_contracts", failing_reference)
    monkeypatch.setattr(grader, "run_sandboxed_pytest", lambda *_a, **_kw: pytest.fail("must not run"))
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "solution.py").write_text(_valid_solution_code(), encoding="utf-8")
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()
    task = load_task("task_01_grade_stats", settings.tasks_dir)
    submission_id = str(uuid.uuid4())
    storage.save_result(
        GradingResult(
            submission_id=submission_id,
            task_id=task.id,
            student_name="Trial",
            filename="solution.py",
            created_at="2026-12-25T12:00:00+02:00",
            duration_ms=0,
            status="PENDING",
            max_score=100.0,
        )
    )

    result = grader.execute_grading(
        submission_id,
        task,
        staged,
        settings,
        storage,
        tests_root=settings.tasks_dir / task.id,
        trial=trial,
    )

    if trial:
        assert result.status == "PARTIAL" and result.visible_suite == visible
        assert result.hidden_suite is not None and (result.hidden_suite.passed, result.hidden_suite.total) == (1, 1)
        assert result.error_reason == "tests_visible: test_x: assert 1 == 2"
    else:
        assert (result.status, result.score, result.visible_suite) == ("INFRA_ERROR", None, None)
        assert result.error_reason == "The reference solution does not pass the tests of this task"


def test_passed_with_two_ruff_issues_scores_96(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader

    settings = _make_settings(tmp_path)
    # Two issues: unused import (F401) + unused variable (F841).
    code_with_two_issues = (
        "import sys\n\n\n"
        "def summarize_grades(grades: list[int | float]) -> dict[str, float | int]:\n"
        "    unused = 1\n"
        "    return {\n"
        '        "count": len(grades),\n'
        '        "average": sum(grades) / len(grades),\n'
        '        "min": min(grades),\n'
        '        "max": max(grades),\n'
        '        "passed": sum(1 for g in grades if g >= 60),\n'
        "    }\n"
    )

    monkeypatch.setattr(
        grader,
        "run_sandboxed_pytest",
        lambda *a, include_cases, **kw: _ok_visible(3, 3) if include_cases else _ok_hidden(3, 3),
    )
    result = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="Student", code_text=code_with_two_issues),
        settings,
    )

    assert result.static_analysis is not None
    assert len(result.static_analysis.ruff_issues) == 2
    assert result.status == "PASSED"
    assert result.score == 96.0
    assert result.breakdown == ScoreBreakdown(visible_score=40.0, hidden_score=40.0, static_score=16.0)


def test_partial_scoring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pygrader import grader

    settings = _make_settings(tmp_path)
    monkeypatch.setattr(
        grader,
        "run_sandboxed_pytest",
        lambda *a, include_cases, **kw: _ok_visible(3, 3) if include_cases else _ok_hidden(1, 3),
    )
    result = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
        settings,
    )

    assert result.status == "PARTIAL"
    assert result.score == 73.33
    assert result.breakdown == ScoreBreakdown(
        visible_score=40.0, hidden_score=13.33, static_score=20.0
    )


def test_block_on_violation_blocks_s307_but_not_c901(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader

    settings = _make_settings(tmp_path)
    task_json_path = settings.tasks_dir / "task_01_grade_stats" / "task.json"
    task_data = json.loads(task_json_path.read_text(encoding="utf-8"))
    task_data["ruff_rules"]["block_on_violation"] = True
    task_data["ruff_rules"]["max_complexity"] = 2
    task_json_path.write_text(json.dumps(task_data), encoding="utf-8")

    sandbox_calls = 0

    def fake_sandbox(*args, include_cases: bool, **kwargs):
        nonlocal sandbox_calls
        sandbox_calls += 1
        return _ok_visible(3, 3) if include_cases else _ok_hidden(3, 3)

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fake_sandbox)

    s307_code = (
        "def summarize_grades(grades: list[int | float]) -> dict[str, float | int]:\n"
        '    return eval("grades")\n'
    )
    blocked = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="S1", code_text=s307_code),
        settings,
    )
    assert blocked.status == "POLICY_VIOLATION"
    assert blocked.score == 0.0
    assert sandbox_calls == 0

    complex_code = (
        "def summarize_grades(grades: list[int | float]) -> dict[str, float | int]:\n"
        "    if not grades:\n"
        '        raise ValueError("empty")\n'
        "    passed = 0\n"
        "    for item in grades:\n"
        "        if item < 0 or item > 100:\n"
        '            raise ValueError("bounds")\n'
        "        if item >= 60:\n"
        "            passed += 1\n"
        "    return {\n"
        '        "count": len(grades),\n'
        '        "average": sum(grades) / len(grades),\n'
        '        "min": min(grades),\n'
        '        "max": max(grades),\n'
        '        "passed": passed,\n'
        "    }\n"
    )
    allowed = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="S2", code_text=complex_code),
        settings,
    )
    assert allowed.status == "PASSED"
    assert sandbox_calls == 2


def test_infra_error_from_sandbox_and_ruff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader
    from pygrader.static_analysis import InfraToolError

    settings = _make_settings(tmp_path)
    monkeypatch.setattr(
        grader,
        "run_sandboxed_pytest",
        lambda *a, include_cases, **kw: (
            VisibleSuiteResult(verdict="INFRA_ERROR", duration_ms=5, passed=0, total=3, cases=[]),
            "Docker unavailable",
        ),
    )
    res1 = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="S1", code_text=_valid_solution_code()),
        settings,
    )
    assert res1.status == "INFRA_ERROR"
    assert res1.score is None
    assert res1.breakdown is None

    def boom(*args, **kwargs):
        raise InfraToolError("ruff binary missing")

    monkeypatch.setattr(grader, "analyze_submission", boom)
    res2 = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="S2", code_text=_valid_solution_code()),
        settings,
    )
    assert res2.status == "INFRA_ERROR"
    assert res2.score is None
    assert "ruff binary missing" in (res2.error_reason or "")


def _library_task(settings: Settings, *libraries: str) -> str:
    """The first built-in task under another id, which allows these libraries."""
    root = settings.tasks_dir / "task_libs"
    shutil.copytree(settings.tasks_dir / "task_01_grade_stats", root)
    spec = json.loads((root / "task.json").read_text(encoding="utf-8"))
    (root / "task.json").write_text(json.dumps(spec | {"id": root.name, "libraries": libraries}), encoding="utf-8")
    return root.name


def test_task_with_libraries_runs_in_their_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pygrader import grader

    settings = _make_settings(tmp_path)
    task_id = _library_task(settings, "pandas")
    ran: list[tuple[str, tuple[str, ...]]] = []

    def fake_suite(_submission, _suite, _limits, image, *, libraries, include_cases, **_kwargs):
        ran.append((image, libraries))
        return _ok_visible() if include_cases else _ok_hidden()

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fake_suite)
    for task in (task_id, "task_01_grade_stats"):
        submission = grader.SubmissionInput(student_name="S", code_text=_valid_solution_code())
        assert grader.grade_submission(task, submission, settings).status == "PASSED"
    assert ran == [(settings.libs_image, ("numpy", "pandas"))] * 2 + [(settings.cs1_image, ())] * 2


def test_missing_library_image_gives_no_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pygrader import grader
    from pygrader.tasks import InfraConfigError

    settings = _make_settings(tmp_path)
    task_id = _library_task(settings, "numpy")

    def no_image(_libraries: object, _settings: Settings) -> str:
        raise InfraConfigError("Образ з бібліотеками не зібрано. Виконайте `pygrader build-images`")

    monkeypatch.setattr(grader, "sandbox_image", no_image)
    submission = grader.SubmissionInput(student_name="S", code_text=_valid_solution_code())
    result = grader.grade_submission(task_id, submission, settings)
    assert (result.status, result.score) == ("INFRA_ERROR", None)
    assert "pygrader build-images" in (result.error_reason or "")

    # What needs no container is found without the image.
    submission = grader.SubmissionInput(student_name="S", code_text="def broken(:\n")
    assert grader.grade_submission(task_id, submission, settings).status == "SYNTAX_ERROR"


def test_execute_grading_recovers_unexpected_exception_to_infra_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader
    from pygrader.tasks import load_task

    settings = _make_settings(tmp_path)
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()
    task = load_task("task_01_grade_stats", settings.tasks_dir)

    pending, submission_dir = grader.prepare_submission(
        task,
        grader.SubmissionInput(student_name="Crash Test", code_text=_valid_solution_code()),
        settings,
        storage,
    )
    assert submission_dir is not None and submission_dir.exists()

    def crash(*args, **kwargs):
        raise RuntimeError("unexpected boom")

    monkeypatch.setattr(grader, "analyze_submission", crash)
    result = grader.execute_grading(
        pending.submission_id,
        task,
        submission_dir,
        settings,
        storage,
        owner="web",
        tests_root=settings.tasks_dir / task.id,
    )

    assert result.status == "INFRA_ERROR"
    assert result.score is None
    assert "unexpected boom" in (result.error_reason or "")
    assert (submission_dir / "solution.py").is_file()  # the teacher can have the work graded again

    stored = storage.get_submission(pending.submission_id)
    assert stored is not None
    assert stored.status == "INFRA_ERROR"
    assert stored.score is None


def test_results_json_matches_sqlite_and_sanitizes_hidden_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader

    settings = _make_settings(tmp_path)
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()

    monkeypatch.setattr(
        grader,
        "run_sandboxed_pytest",
        lambda *a, include_cases, **kw: _ok_visible(3, 3) if include_cases else _ok_hidden(3, 3),
    )
    res = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
        settings,
        storage=storage,
    )

    results_path = settings.runs_dir / res.submission_id / "results.json"
    assert results_path.is_file()
    assert (settings.runs_dir / res.submission_id / "submission" / "solution.py").is_file()

    stored = storage.get_submission(res.submission_id)
    assert stored is not None
    assert json.loads(results_path.read_text(encoding="utf-8")) == json.loads(
        stored.model_dump_json()
    )

    def leak_hidden_path(*args, include_cases: bool, **kwargs):
        if include_cases:
            return _ok_visible(3, 3)
        return (
            HiddenSuiteResult(verdict="SANDBOX_ERROR", duration_ms=10, passed=0, total=3),
            "Invalid or unsafe JUnit XML: [Errno 2] No such file or directory: '/tmp/pygrader_run_abc123/report/junit.xml'",
        )

    monkeypatch.setattr(grader, "run_sandboxed_pytest", leak_hidden_path)
    err_res = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
        settings,
        storage=storage,
    )
    assert err_res.status == "SANDBOX_ERROR"
    assert err_res.score == 0.0
    assert "/tmp/pygrader_run_abc123" not in (err_res.error_reason or "")


def test_cli_list_tasks_and_check_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from pygrader import cli

    _make_settings(tmp_path)
    monkeypatch.setenv("PYGRADER_BASE_DIR", str(tmp_path))

    rc_list = cli.main(["list-tasks"])
    assert rc_list == 0
    out_list = capsys.readouterr().out
    assert "task_01_grade_stats" in out_list
    assert "task_02_mini_package" in out_list

    bad_syntax = tmp_path / "bad_syntax.py"
    bad_syntax.write_text("def broken(:\n", encoding="utf-8")
    syntax_json = tmp_path / "syntax.json"
    rc_syntax = cli.main(
        ["check", "task_01_grade_stats", str(bad_syntax), "--json-out", str(syntax_json)]
    )
    assert rc_syntax == 0
    syntax_payload = json.loads(syntax_json.read_text(encoding="utf-8"))
    assert syntax_payload["status"] == "SYNTAX_ERROR"
    assert syntax_payload["score"] == 0.0

    bad_zip = tmp_path / "broken.zip"
    bad_zip.write_bytes(b"not-a-zip")
    zip_json = tmp_path / "bad_zip.json"
    rc_zip = cli.main(
        ["check", "task_02_mini_package", str(bad_zip), "--json-out", str(zip_json)]
    )
    assert rc_zip == 1
    zip_payload = json.loads(zip_json.read_text(encoding="utf-8"))
    assert zip_payload["status"] == "INVALID_SUBMISSION"
    assert zip_payload["score"] == 0.0

    huge_file = tmp_path / "huge.py"
    with huge_file.open("wb") as handle:
        handle.truncate(2 * 1024 * 1024 + 1)
    huge_json = tmp_path / "huge.json"

    def fail_read_bytes(self: Path) -> bytes:
        raise AssertionError(f"read_bytes must not be called on oversized file {self}")

    monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)
    rc_huge = cli.main(
        ["check", "task_01_grade_stats", str(huge_file), "--json-out", str(huge_json)]
    )
    assert rc_huge == 1
    huge_payload = json.loads(huge_json.read_text(encoding="utf-8"))
    assert huge_payload["status"] == "INVALID_SUBMISSION"
    assert huge_payload["score"] == 0.0


def test_cli_benchmark_single_and_multi_run_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from pygrader import cli, grader

    settings = _make_settings(tmp_path)
    monkeypatch.setenv("PYGRADER_BASE_DIR", str(tmp_path))

    sol = tmp_path / "solution.py"
    sol.write_text(_valid_solution_code(), encoding="utf-8")

    monkeypatch.setattr(
        grader,
        "run_sandboxed_pytest",
        lambda *a, include_cases, **kw: _ok_visible(3, 3) if include_cases else _ok_hidden(3, 3),
    )

    images: list[str] = []

    def fake_subprocess_run(cmd, *args, **kwargs):
        if len(cmd) >= 2 and cmd[1] == "version":
            return subprocess.CompletedProcess(cmd, 0, stdout="29.1.3\n", stderr="")
        if len(cmd) >= 3 and cmd[1] == "image" and cmd[2] == "inspect":
            images.append(cmd[-1])
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout='sha256:abc123|["pygrader-cs1@sha256:def456"]\n',
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_subprocess_run)

    bench1_json = tmp_path / "bench1.json"
    rc1 = cli.main(
        [
            "benchmark",
            "task_01_grade_stats",
            str(sol),
            "--warmup",
            "0",
            "--runs",
            "1",
            "--json-out",
            str(bench1_json),
        ]
    )
    assert rc1 == 0
    b1 = json.loads(bench1_json.read_text(encoding="utf-8"))
    assert b1["runs"] == 1
    assert b1["warmup"] == 0
    assert b1["cold_ms"] is None
    assert b1["stdev_ms"] == 0.0
    assert b1["p95_ms"] >= 0.0

    bench3_json = tmp_path / "bench3.json"
    rc3 = cli.main(
        [
            "benchmark",
            "task_01_grade_stats",
            str(sol),
            "--warmup",
            "1",
            "--runs",
            "3",
            "--json-out",
            str(bench3_json),
        ]
    )
    assert rc3 == 0
    _ = capsys.readouterr()
    b3 = json.loads(bench3_json.read_text(encoding="utf-8"))
    assert b3["runs"] == 3
    assert b3["warmup"] == 1
    assert isinstance(b3["cold_ms"], (int, float))
    assert b3["min_ms"] <= b3["mean_ms"] <= b3["max_ms"]
    assert b3["p95_ms"] >= b3["min_ms"]
    assert b3["docker_version"] == "29.1.3"
    assert "sha256:abc123" in b3["image_id"]

    # The numbers belong to the image that the task needs.
    assert (b3["image"], b3["image_id"]) == ("pygrader-cs1:latest", b1["image_id"])
    task_id = _library_task(settings, "numpy")
    assert cli.main(["benchmark", task_id, str(sol), "--runs", "1", "--json-out", str(bench1_json)]) == 0
    assert json.loads(bench1_json.read_text(encoding="utf-8"))["image"] == "pygrader-libs:latest"
    assert images[-1] == settings.libs_image

    # Benchmark MUST leave main demo DB clean for Step 6 web screenshots.
    assert not settings.db_path.exists()


def test_visible_and_hidden_sandbox_errors_strip_host_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile

    from pygrader import grader

    settings = _make_settings(tmp_path)
    tmp_root = tempfile.gettempdir()

    def fake_visible_err(*args, include_cases: bool, **kwargs):
        return (
            VisibleSuiteResult(verdict="SANDBOX_ERROR", duration_ms=50, passed=0, total=3, cases=[]),
            f"Invalid JUnit XML: '{tmp_root}/pygrader_run_abcd1234/report/junit.xml' under {settings.runs_dir}",
        )

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fake_visible_err)
    res_vis = grader.grade_submission(
        "task_01_grade_stats",
        grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
        settings,
    )
    assert res_vis.status == "SANDBOX_ERROR"
    assert res_vis.error_reason is not None
    assert "pygrader_run_" not in res_vis.error_reason
    assert str(settings.runs_dir) not in res_vis.error_reason
    assert tmp_root not in res_vis.error_reason


def test_bad_task_entry_file_raises_infra_config_error_not_invalid_submission(
    tmp_path: Path,
) -> None:
    from pygrader import grader
    from pygrader.tasks import InfraConfigError

    settings = _make_settings(tmp_path)
    task_json_path = settings.tasks_dir / "task_01_grade_stats" / "task.json"
    task_data = json.loads(task_json_path.read_text(encoding="utf-8"))
    task_data["entry_file"] = "../evil.py"
    task_json_path.write_text(json.dumps(task_data), encoding="utf-8")

    with pytest.raises(InfraConfigError):
        grader.grade_submission(
            "task_01_grade_stats",
            grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
            settings,
        )



def test_infra_error_reasons_strip_host_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader
    from pygrader.static_analysis import InfraToolError

    settings = _make_settings(tmp_path)
    host_markers = (str(tmp_path), str(settings.tasks_dir), str(settings.runs_dir))

    def assert_clean(res) -> None:
        assert res.status == "INFRA_ERROR"
        assert res.error_reason is not None and "<host>" in res.error_reason
        for marker in host_markers:
            assert marker not in res.error_reason
        stored = (settings.runs_dir / res.submission_id / "results.json").read_text(encoding="utf-8")
        assert str(tmp_path) not in stored

    hidden_dir = settings.tasks_dir / "task_01_grade_stats" / "tests_hidden"
    monkeypatch.setattr(
        grader,
        "run_sandboxed_pytest",
        lambda *a, include_cases, **kw: (
            VisibleSuiteResult(verdict="INFRA_ERROR", duration_ms=5, passed=0, total=0, cases=[]),
            f"Test suite validation failed: Tests directory not found: {hidden_dir}",
        ),
    )
    submit = grader.SubmissionInput(student_name="S", code_text=_valid_solution_code())
    assert_clean(grader.grade_submission("task_01_grade_stats", submit, settings))

    def ruff_missing(*args, **kwargs):
        raise InfraToolError(f"Ruff execution failed: No such file: '{settings.base_dir}/.venv/bin/ruff'")

    monkeypatch.setattr(grader, "analyze_submission", ruff_missing)
    assert_clean(grader.grade_submission("task_01_grade_stats", submit, settings))

    def unexpected(*args, **kwargs):
        raise RuntimeError(f"disk error under {settings.runs_dir}/abc")

    monkeypatch.setattr(grader, "analyze_submission", unexpected)
    assert_clean(grader.grade_submission("task_01_grade_stats", submit, settings))

    def staging_fails(*args, **kwargs):
        raise PermissionError(13, "Permission denied", f"{settings.runs_dir}/x/submission")

    monkeypatch.setattr(grader, "ingest_submission", staging_fails)
    assert_clean(grader.grade_submission("task_01_grade_stats", submit, settings))


def test_record_infra_error_updates_pending_row_and_results_json(tmp_path: Path) -> None:
    from pygrader import grader

    settings = _make_settings(tmp_path)
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()
    task = tasks_mod.load_task("task_01_grade_stats", settings.tasks_dir)
    pending, sub_dir = grader.prepare_submission(
        task,
        grader.SubmissionInput(student_name="Q", code_text=_valid_solution_code()),
        settings,
        storage,
    )
    assert pending.status == "PENDING" and sub_dir is not None

    failed = grader.record_infra_error(
        pending, f"Failed to enqueue grading task: queue at {settings.runs_dir}", settings, storage
    )
    assert failed.status == "INFRA_ERROR"
    assert failed.score is None and failed.breakdown is None
    assert (failed.student_name, failed.created_at) == (pending.student_name, pending.created_at)
    assert str(settings.runs_dir) not in (failed.error_reason or "")
    stored = storage.get_submission(pending.submission_id)
    assert stored is not None and stored.status == "INFRA_ERROR"
    on_disk = json.loads(
        (settings.runs_dir / pending.submission_id / "results.json").read_text(encoding="utf-8")
    )
    assert on_disk["status"] == "INFRA_ERROR"


def test_cli_missing_submission_file_exits_2_without_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from pygrader import cli

    _make_settings(tmp_path)
    monkeypatch.setenv("PYGRADER_BASE_DIR", str(tmp_path))
    missing = tmp_path / "nope.py"

    assert cli.main(["check", "task_01_grade_stats", str(missing)]) == 2
    assert cli.main(["benchmark", "task_01_grade_stats", str(missing), "--runs", "1"]) == 2
    err = capsys.readouterr().err
    assert err.count("Submission file not found") == 2
    assert not (tmp_path / "data" / "pygrader.db").exists()


def test_terminal_result_of_a_deleted_row_goes_nowhere(tmp_path: Path) -> None:
    import sqlite3

    from pygrader import grader

    settings = _make_settings(tmp_path)
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()
    task = tasks_mod.load_task("task_01_grade_stats", settings.tasks_dir)
    pending, sub_dir = grader.prepare_submission(
        task,
        grader.SubmissionInput(student_name="Gone", code_text=_valid_solution_code()),
        settings,
        storage,
    )
    assert sub_dir is not None
    with sqlite3.connect(settings.db_path) as conn:
        conn.execute("DELETE FROM submissions WHERE id = ?", (pending.submission_id,))

    failed = grader.record_infra_error(pending, "queue down", settings, storage)

    assert failed.status == "INFRA_ERROR"
    assert storage.get_submission(pending.submission_id) is None
    assert not (settings.runs_dir / pending.submission_id).exists()


def test_cli_serve_workers_flag_reaches_web_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    import uvicorn

    from pygrader import cli
    from pygrader.config import get_settings

    seen: dict[str, object] = {}

    def fake_run(app_path: str, **kwargs: object) -> None:
        seen.update(kwargs, app=app_path, max_workers=get_settings().max_workers)

    monkeypatch.delenv("PYGRADER_MAX_WORKERS", raising=False)
    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setattr(os, "environ", dict(os.environ))  # keep the flag's env write local
    assert cli.main(["serve", "--port", "8123", "--workers", "3"]) == 0
    assert (seen["app"], seen["factory"]) == ("pygrader.web.app:create_app", True)
    assert (seen["port"], seen["max_workers"]) == (8123, 3)


def test_importing_web_app_builds_no_application_or_settings() -> None:
    import subprocess
    import sys

    probe = (
        "import pygrader.config as c\n"
        "c.get_settings = lambda: (_ for _ in ()).throw(SystemExit('settings read on import'))\n"
        "import pygrader.web.app as m\n"
        "assert not hasattr(m, 'app'), 'module-level app built on import'\n"
        "from pygrader.web.middleware import MaxBodySizeMiddleware\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_prepared_and_final_results_carry_task_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader
    from pygrader.tasks import load_task

    settings = _make_settings(tmp_path)
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()
    task = load_task("task_01_grade_stats", settings.tasks_dir)

    def fake_sandbox(*args, include_cases: bool, **kwargs):
        if include_cases:
            return VisibleSuiteResult(verdict="OK", duration_ms=1, passed=1, total=1, cases=[]), None
        return HiddenSuiteResult(verdict="OK", duration_ms=1, passed=1, total=1), None

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fake_sandbox)
    pending, sub_dir = grader.prepare_submission(
        task,
        grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
        settings,
        storage,
        task_version=3,
    )
    assert sub_dir is not None
    assert pending.task_version == 3
    final = grader.execute_grading(
        pending.submission_id, task, sub_dir, settings, storage, tests_root=settings.tasks_dir / task.id
    )

    assert final.task_version == 3
    assert final.task_title == task.title
    assert final.weights == task.weights
    stored = storage.get_submission(pending.submission_id)
    assert stored is not None and stored.task_version == 3 and stored.weights == task.weights


def test_execute_grading_uses_given_tests_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pygrader import grader
    from pygrader.tasks import load_task

    settings = _make_settings(tmp_path)
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()
    task = load_task("task_01_grade_stats", settings.tasks_dir)
    version_root = tmp_path / "v7"
    shutil.copytree(settings.tasks_dir / "task_01_grade_stats", version_root)
    seen: list[Path] = []

    def fake_sandbox(submission_dir, suite_dir, *args, include_cases: bool, **kwargs):
        seen.append(Path(suite_dir))
        if include_cases:
            return VisibleSuiteResult(verdict="OK", duration_ms=1, passed=1, total=1, cases=[]), None
        return HiddenSuiteResult(verdict="OK", duration_ms=1, passed=1, total=1), None

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fake_sandbox)
    pending, sub_dir = grader.prepare_submission(
        task,
        grader.SubmissionInput(student_name="Student", code_text=_valid_solution_code()),
        settings,
        storage,
    )
    assert sub_dir is not None
    grader.execute_grading(
        pending.submission_id, task, sub_dir, settings, storage, tests_root=version_root
    )

    assert seen == [version_root / "tests_visible", version_root / "tests_hidden"]


def test_cli_list_tasks_includes_published_web_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from pygrader import cli
    from pygrader.task_store import TaskStore

    settings = _make_settings(tmp_path)
    store = TaskStore.from_settings(settings)
    store.create_version(
        "demo_sum",
        TaskSpec(
            id="demo_sum", title="Сума", description="d", entry_file="solution.py", libraries=["matplotlib"]
        ),
        visible={"test_v.py": b"def test_a():\n    assert True\n"},
        hidden={"test_h.py": b"def test_b():\n    assert True\n"},
        reference=("solution.py", b"x = 1\n"),
        base_version=None,
    )
    store.publish("demo_sum", 1)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    assert cli.main(["list-tasks"]) == 0
    out = capsys.readouterr().out
    assert "demo_sum\t[numpy, matplotlib]\tsolution.py" in out
    assert "task_01_grade_stats\t[-]\tsolution.py" in out


def test_check_prints_random_data() -> None:
    from pygrader.cli import _format_check_report

    wrong = RandomCheckResult(
        title="найбільші числа", status="failed", examples=100, wrong=41,
        example="xs = [7, 7]\ntop_k(xs, 1)", got="[7, 7]", expected="[7]",
    )  # fmt: skip
    hung = {"title": "сума", "wrong": 0, "typed": True, "example": "2\n\n5", "got": None, "note": "не відповіла за 7 с"}
    right = RandomCheckResult(title="корені рівняння", status="passed", examples=64)
    gone = RandomCheckResult(title="стек", status="failed", examples=9, note="завершилася посеред перевірки")
    suite = RandomSuiteResult(
        verdict="OK", duration_ms=900, passed=1, total=4, checks=[wrong, wrong.model_copy(update=hung), right, gone]
    )
    result = GradingResult(
        submission_id="s", task_id="t", student_name="Student", filename="solution.py", duration_ms=1, status="PARTIAL",
        created_at="2026-12-03T12:00:00+00:00", score=85.0, random_suite=suite,
        weights=TaskWeights(visible_tests=40, hidden_tests=20, static_analysis=20, random_data=20),
        breakdown=ScoreBreakdown(visible_score=40, hidden_score=20, static_score=20, random_score=5),
    )  # fmt: skip
    printed = _format_check_report(result)
    assert "Breakdown     : visible=40.00, hidden=20.00, static=20.00, random=5.00\n" in printed
    assert printed.split("Random Suite  : ")[1].splitlines() == [
        "OK (1/4, 900 ms)",
        "  [failed] найбільші числа (41 of 100 examples wrong)",
        "    example  : xs = [7, 7]",
        "               top_k(xs, 1)",
        "    got      : [7, 7]",
        "    expected : [7]",
        "  [failed] сума (100 examples) - не відповіла за 7 с",
        "    typed in : 2",
        "",
        "               5",
        "    expected : [7]",
        "  [passed] корені рівняння (64 examples)",
        "  [failed] стек (9 examples) - завершилася посеред перевірки",
    ]
    stopped = result.model_copy(update={"random_suite": None, "status": "TIMEOUT"})  # by the ordinary tests
    assert "random=5.00" in _format_check_report(stopped) and "Random Suite" not in _format_check_report(stopped)
    usual = TaskWeights(visible_tests=40, hidden_tests=40, static_analysis=20)  # a task without random data
    assert "andom" not in _format_check_report(result.model_copy(update={"random_suite": None, "weights": usual}))
