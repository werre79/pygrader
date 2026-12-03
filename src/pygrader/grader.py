from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast

from pygrader.config import Settings
from pygrader.explainer import FeedbackExplainer, NoOpExplainer
from pygrader.ingest import InvalidSubmissionError, ingest_submission
from pygrader.models import (
    GradingResult,
    HiddenSuiteResult,
    ScoreBreakdown,
    StaticAnalysisResult,
    SubmissionStatus,
    TaskSpec,
    VisibleSuiteResult,
)
from pygrader.sandbox import run_sandboxed_pytest
from pygrader.static_analysis import InfraToolError, analyze_submission
from pygrader.storage import SubmissionStorage
from pygrader.tasks import InfraConfigError, load_task

MAX_STUDENT_NAME_LENGTH = 120
MAX_ERROR_REASON_LENGTH = 500
MAX_SUBMISSION_BYTES = 2 * 1024 * 1024

_TMP_SANDBOX_PATH_RE = re.compile(
    rf"(?:{re.escape(tempfile.gettempdir())}|/tmp)/pygrader_run_[^/\s'\"]+(?:/[^\s'\"]*)?"
)


@dataclass(slots=True)
class SubmissionInput:
    """Normalized submission payload passed into the grading orchestrator."""

    student_name: str
    code_text: str | None = None
    file_name: str | None = None
    file_bytes: bytes | None = None


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sanitize_display_filename(raw_name: str | None, fallback: str) -> str:
    if not raw_name:
        return fallback
    candidate = Path(raw_name).name
    if candidate in {"", ".", ".."}:
        return fallback
    return candidate


def _cleanup_dir(path: Path) -> None:
    """Remove unpacked submission staging files, recovering from read-only modes."""
    if not path.exists():
        return

    def _on_exc(func: object, target: str, exc: BaseException) -> None:
        if isinstance(exc, PermissionError):
            try:
                os.chmod(target, 0o700)
            except OSError:
                pass

    for _ in range(4):
        try:
            shutil.rmtree(path, onexc=_on_exc)
        except OSError:
            pass
        if not path.exists():
            return
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _write_results_json(run_dir: Path, result: GradingResult) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.json"
    results_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")


def _sanitize_sandbox_error(
    message: str | None,
    settings: Settings,
    fallback: str = "Test suite failed sandbox verification",
) -> str:
    """Strip host filesystem paths from sandbox diagnostics shown to students."""
    if not message:
        return fallback
    cleaned = _TMP_SANDBOX_PATH_RE.sub("<sandbox>", message)
    for root in (settings.runs_dir, settings.tasks_dir, settings.base_dir):
        cleaned = cleaned.replace(str(root), "<host>")
    return cleaned[:MAX_ERROR_REASON_LENGTH]


def _format_syntax_error(static_result: StaticAnalysisResult) -> str:
    err = static_result.syntax_error
    if err is None:
        return "Syntax error detected"
    location = []
    if err.line is not None:
        location.append(f"line {err.line}")
    if err.offset is not None:
        location.append(f"col {err.offset}")
    loc_text = f" ({', '.join(location)})" if location else ""
    return f"SyntaxError in {err.filename}{loc_text}: {err.message}"[:MAX_ERROR_REASON_LENGTH]


def _persist_terminal_result(
    result: GradingResult,
    settings: Settings,
    storage: SubmissionStorage,
    explainer: FeedbackExplainer,
    *,
    update_existing: bool,
) -> GradingResult:
    ai_feedback = explainer.explain(result)
    if ai_feedback is not None:
        result = result.model_copy(update={"ai_feedback": ai_feedback})
    if update_existing:
        storage.update_result(result)
    else:
        storage.save_result(result)
    _write_results_json(settings.runs_dir / result.submission_id, result)
    return result


def record_invalid_submission(
    task: TaskSpec,
    student_name: str,
    filename: str | None,
    reason: str,
    settings: Settings,
    storage: SubmissionStorage,
    *,
    submission_id: str | None = None,
    duration_ms: int = 0,
    update_existing: bool = False,
) -> GradingResult:
    """Persist an ``INVALID_SUBMISSION`` report to both SQLite and ``results.json``."""
    sub_id = submission_id or str(uuid.uuid4())
    clean_student = student_name.strip()[:MAX_STUDENT_NAME_LENGTH] or "anonymous"
    safe_filename = _sanitize_display_filename(filename, task.entry_file)
    result = GradingResult(
        submission_id=sub_id,
        task_id=task.id,
        student_name=clean_student,
        filename=safe_filename,
        created_at=_now_iso(),
        duration_ms=max(0, duration_ms),
        status="INVALID_SUBMISSION",
        error_reason=reason[:MAX_ERROR_REASON_LENGTH],
        score=0.0,
        max_score=round(task.weights.total, 2),
        breakdown=None,
        visible_suite=None,
        hidden_suite=None,
        static_analysis=None,
        ai_feedback=None,
    )
    return _persist_terminal_result(
        result,
        settings,
        storage,
        NoOpExplainer(),
        update_existing=update_existing,
    )


def prepare_submission(
    task: TaskSpec,
    submission: SubmissionInput,
    settings: Settings,
    storage: SubmissionStorage,
) -> tuple[GradingResult, Path | None]:
    """Run Phase 1 ingestion and persist either ``PENDING`` or ``INVALID_SUBMISSION``."""
    started = time.monotonic()

    def elapsed_ms() -> int:
        return max(0, round((time.monotonic() - started) * 1000))

    clean_student = submission.student_name.strip()
    if not clean_student:
        result = record_invalid_submission(
            task,
            "anonymous",
            submission.file_name,
            "Student name must not be empty",
            settings,
            storage,
            duration_ms=elapsed_ms(),
        )
        return result, None
    if len(clean_student) > MAX_STUDENT_NAME_LENGTH:
        result = record_invalid_submission(
            task,
            clean_student,
            submission.file_name,
            f"Student name exceeds {MAX_STUDENT_NAME_LENGTH} characters",
            settings,
            storage,
            duration_ms=elapsed_ms(),
        )
        return result, None

    submission_id = str(uuid.uuid4())
    run_dir = settings.runs_dir / submission_id
    submission_dir = run_dir / "submission"
    max_score = round(task.weights.total, 2)

    try:
        ingested = ingest_submission(
            submission_dir,
            task.entry_file,
            code_text=submission.code_text,
            file_name=submission.file_name,
            file_bytes=submission.file_bytes,
        )
    except InvalidSubmissionError as exc:
        _cleanup_dir(submission_dir)
        result = record_invalid_submission(
            task,
            clean_student,
            submission.file_name,
            str(exc),
            settings,
            storage,
            submission_id=submission_id,
            duration_ms=elapsed_ms(),
        )
        return result, None
    except OSError as exc:
        _cleanup_dir(submission_dir)
        infra_result = GradingResult(
            submission_id=submission_id,
            task_id=task.id,
            student_name=clean_student,
            filename=_sanitize_display_filename(submission.file_name, task.entry_file),
            created_at=_now_iso(),
            duration_ms=elapsed_ms(),
            status="INFRA_ERROR",
            error_reason=f"Failed to stage submission: {exc}"[:MAX_ERROR_REASON_LENGTH],
            score=None,
            max_score=max_score,
        )
        return (
            _persist_terminal_result(
                infra_result,
                settings,
                storage,
                NoOpExplainer(),
                update_existing=False,
            ),
            None,
        )

    pending = GradingResult(
        submission_id=submission_id,
        task_id=task.id,
        student_name=clean_student,
        filename=ingested.filename,
        created_at=_now_iso(),
        duration_ms=0,
        status="PENDING",
        error_reason=None,
        score=None,
        max_score=max_score,
    )
    storage.save_result(pending)
    return pending, ingested.submission_dir


def _run_phases(
    *,
    submission_id: str,
    task: TaskSpec,
    submission_dir: Path,
    settings: Settings,
    owner: str,
    student_name: str,
    filename: str,
    created_at: str,
    max_score: float,
    elapsed_ms: object,
) -> GradingResult:
    def make_result(
        status: SubmissionStatus,
        *,
        score: float | None,
        error_reason: str | None = None,
        breakdown: ScoreBreakdown | None = None,
        visible_suite: VisibleSuiteResult | None = None,
        hidden_suite: HiddenSuiteResult | None = None,
        static_analysis: StaticAnalysisResult | None = None,
    ) -> GradingResult:
        dur = elapsed_ms() if callable(elapsed_ms) else 0
        return GradingResult(
            submission_id=submission_id,
            task_id=task.id,
            student_name=student_name,
            filename=filename,
            created_at=created_at,
            duration_ms=cast(int, dur),
            status=status,
            error_reason=error_reason,
            score=score,
            max_score=max_score,
            breakdown=breakdown,
            visible_suite=visible_suite,
            hidden_suite=hidden_suite,
            static_analysis=static_analysis,
            ai_feedback=None,
        )

    # Stage 1 provisions only the cs1 image; ds tasks fail fast without invoking Docker.
    if task.profile != "cs1":
        return make_result(
            "INFRA_ERROR",
            score=None,
            error_reason=f"Unsupported task profile for Stage 1 runtime: {task.profile!r}",
        )

    static_res = analyze_submission(submission_dir, task.ruff_rules, ruff_bin=settings.ruff_bin)
    if not static_res.syntax_valid:
        return make_result(
            "SYNTAX_ERROR",
            score=0.0,
            error_reason=_format_syntax_error(static_res),
            static_analysis=static_res,
        )

    if task.ruff_rules.block_on_violation:
        blocked = [
            issue for issue in static_res.ruff_issues if issue.code in task.ruff_rules.block_codes
        ]
        if blocked:
            codes = ", ".join(sorted({issue.code for issue in blocked}))
            return make_result(
                "POLICY_VIOLATION",
                score=0.0,
                error_reason=f"Blocked static analysis rule(s): {codes}",
                static_analysis=static_res,
            )

    task_dir = settings.tasks_dir / task.id
    vis_raw, vis_err = run_sandboxed_pytest(
        submission_dir,
        task_dir / "tests_visible",
        task.limits,
        settings.cs1_image,
        include_cases=True,
        owner=owner,
        docker_bin=settings.docker_bin,
    )
    visible_suite = cast(VisibleSuiteResult, vis_raw)
    if visible_suite.verdict == "OK" and visible_suite.total <= 0:
        visible_suite = visible_suite.model_copy(update={"verdict": "SANDBOX_ERROR"})
        vis_err = vis_err or "Visible test suite returned zero test cases"

    if visible_suite.verdict != "OK":
        is_infra = visible_suite.verdict == "INFRA_ERROR"
        reason = (
            (vis_err or "Visible suite infrastructure error")[:MAX_ERROR_REASON_LENGTH]
            if is_infra
            else _sanitize_sandbox_error(
                vis_err, settings, fallback=f"Visible suite verdict: {visible_suite.verdict}"
            )
        )
        return make_result(
            visible_suite.verdict,
            score=None if is_infra else 0.0,
            error_reason=reason,
            visible_suite=visible_suite,
            static_analysis=static_res,
        )

    hid_raw, hid_err = run_sandboxed_pytest(
        submission_dir,
        task_dir / "tests_hidden",
        task.limits,
        settings.cs1_image,
        include_cases=False,
        owner=owner,
        docker_bin=settings.docker_bin,
    )
    hidden_suite = cast(HiddenSuiteResult, hid_raw)
    if hidden_suite.verdict == "OK" and hidden_suite.total <= 0:
        hidden_suite = hidden_suite.model_copy(update={"verdict": "SANDBOX_ERROR"})
        hid_err = hid_err or "Hidden test suite returned zero test cases"

    if hidden_suite.verdict != "OK":
        is_infra = hidden_suite.verdict == "INFRA_ERROR"
        reason = (
            (hid_err or "Hidden suite infrastructure error")[:MAX_ERROR_REASON_LENGTH]
            if is_infra
            else _sanitize_sandbox_error(
                hid_err, settings, fallback="Hidden test suite failed sandbox verification"
            )
        )
        return make_result(
            hidden_suite.verdict,
            score=None if is_infra else 0.0,
            error_reason=reason,
            visible_suite=visible_suite,
            hidden_suite=hidden_suite,
            static_analysis=static_res,
        )

    visible_score = round(task.weights.visible_tests * (visible_suite.passed / visible_suite.total), 2)
    hidden_score = round(task.weights.hidden_tests * (hidden_suite.passed / hidden_suite.total), 2)
    penalty_sum = sum(issue.penalty for issue in static_res.ruff_issues)
    static_score = round(max(0.0, task.weights.static_analysis - penalty_sum), 2)
    total_score = round(visible_score + hidden_score + static_score, 2)

    dynamic_passed = visible_suite.passed + hidden_suite.passed
    dynamic_total = visible_suite.total + hidden_suite.total
    if dynamic_passed == dynamic_total:
        final_status: SubmissionStatus = "PASSED"
    elif dynamic_passed > 0:
        final_status = "PARTIAL"
    else:
        final_status = "FAILED"

    return make_result(
        final_status,
        score=total_score,
        breakdown=ScoreBreakdown(
            visible_score=visible_score,
            hidden_score=hidden_score,
            static_score=static_score,
        ),
        visible_suite=visible_suite,
        hidden_suite=hidden_suite,
        static_analysis=static_res,
    )


def execute_grading(
    submission_id: str,
    task: TaskSpec,
    submission_dir: Path,
    settings: Settings,
    storage: SubmissionStorage,
    explainer: FeedbackExplainer | None = None,
    *,
    owner: str = "cli",
) -> GradingResult:
    """Execute Phases 2–4 for a staged submission and guarantee terminal DB state."""
    started = time.monotonic()

    def elapsed_ms() -> int:
        return max(0, round((time.monotonic() - started) * 1000))

    existing = storage.get_submission(submission_id)
    row_existed = existing is not None
    student_name = existing.student_name if existing is not None else "unknown"
    filename = existing.filename if existing is not None else task.entry_file
    created_at = existing.created_at if existing is not None else _now_iso()
    max_score = round(task.weights.total, 2)
    active_explainer = explainer if explainer is not None else NoOpExplainer()

    running = GradingResult(
        submission_id=submission_id,
        task_id=task.id,
        student_name=student_name,
        filename=filename,
        created_at=created_at,
        duration_ms=0,
        status="RUNNING",
        score=None,
        max_score=max_score,
    )
    if row_existed:
        storage.update_result(running)
    else:
        storage.save_result(running)
        row_existed = True

    try:
        final_result = _run_phases(
            submission_id=submission_id,
            task=task,
            submission_dir=submission_dir,
            settings=settings,
            owner=owner,
            student_name=student_name,
            filename=filename,
            created_at=created_at,
            max_score=max_score,
            elapsed_ms=elapsed_ms,
        )
    except InvalidSubmissionError as exc:
        final_result = GradingResult(
            submission_id=submission_id,
            task_id=task.id,
            student_name=student_name,
            filename=filename,
            created_at=created_at,
            duration_ms=elapsed_ms(),
            status="INVALID_SUBMISSION",
            error_reason=str(exc)[:MAX_ERROR_REASON_LENGTH],
            score=0.0,
            max_score=max_score,
        )
    except (InfraToolError, InfraConfigError) as exc:
        final_result = GradingResult(
            submission_id=submission_id,
            task_id=task.id,
            student_name=student_name,
            filename=filename,
            created_at=created_at,
            duration_ms=elapsed_ms(),
            status="INFRA_ERROR",
            error_reason=str(exc)[:MAX_ERROR_REASON_LENGTH],
            score=None,
            max_score=max_score,
        )
    except Exception as exc:  # noqa: BLE001 — prevents worker crashes from leaving rows stuck in RUNNING
        final_result = GradingResult(
            submission_id=submission_id,
            task_id=task.id,
            student_name=student_name,
            filename=filename,
            created_at=created_at,
            duration_ms=elapsed_ms(),
            status="INFRA_ERROR",
            error_reason=f"Unexpected grading error: {type(exc).__name__}: {exc}"[
                :MAX_ERROR_REASON_LENGTH
            ],
            score=None,
            max_score=max_score,
        )
    finally:
        _cleanup_dir(submission_dir)

    return _persist_terminal_result(
        final_result,
        settings,
        storage,
        active_explainer,
        update_existing=row_existed,
    )


def grade_submission(
    task_id: str,
    submission: SubmissionInput,
    settings: Settings,
    storage: SubmissionStorage | None = None,
) -> GradingResult:
    """Synchronously ingest, analyze, test, and persist a single submission."""
    active_storage = storage if storage is not None else SubmissionStorage(settings.db_path)
    active_storage.init_db()
    task = load_task(task_id, settings.tasks_dir)
    pending, submission_dir = prepare_submission(task, submission, settings, active_storage)
    if submission_dir is None:
        return pending
    return execute_grading(
        pending.submission_id,
        task,
        submission_dir,
        settings,
        active_storage,
        owner="cli",
    )
