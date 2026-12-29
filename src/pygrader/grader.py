from __future__ import annotations

import os
import re
import tempfile
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from pygrader.config import Settings
from pygrader.contracts import (
    RandomDataError,
    ReferenceFailsError,
    ensure_contracts,
    ensure_random,
)
from pygrader.explainer import FeedbackExplainer, NoOpExplainer
from pygrader.ingest import InvalidSubmissionError, ingest_files, ingest_submission
from pygrader.models import (
    GradingResult,
    HiddenSuiteResult,
    RandomSuiteResult,
    ScoreBreakdown,
    StaticAnalysisResult,
    SubmissionStatus,
    TaskSpec,
    VisibleSuiteResult,
)
from pygrader.random_suite import run_checks
from pygrader.sandbox import RUN_DIR_PREFIX, sandbox_image
from pygrader.sandbox_runtime import Contract
from pygrader.static_analysis import InfraToolError, analyze_submission
from pygrader.storage import SubmissionNotFoundError, SubmissionStorage
from pygrader.suite_runner import hide_cases, run_sandboxed_pytest
from pygrader.task_store import ResolvedTask, TaskStore
from pygrader.tasks import InfraConfigError
from pygrader.utils import (
    cleanup_tree,
    sanitize_display_filename,
    sanitize_utf8_text,
    start_stopwatch,
)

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
    # Stored in UTC so DST/timezone changes never reorder or duplicate wall-clock times.
    return datetime.now(UTC).isoformat(timespec="seconds")


def _new_result(
    task: TaskSpec,
    submission_id: str,
    student_name: str,
    filename: str,
    status: SubmissionStatus,
    *,
    created_at: str | None = None,
    duration_ms: int = 0,
    score: float | None = None,
    error_reason: str | None = None,
    task_version: int | None = None,
) -> GradingResult:
    """Build a report carrying the task identity fields shared by every grading state."""
    return GradingResult(
        submission_id=submission_id,
        task_id=task.id,
        student_name=student_name,
        filename=filename,
        created_at=created_at or _now_iso(),
        duration_ms=max(0, duration_ms),
        status=status,
        error_reason=error_reason,
        score=score,
        max_score=round(task.weights.total, 2),
        task_version=task_version,
        task_title=task.title,
        weights=task.weights,
    )


def _derive_result(
    base: GradingResult,
    status: SubmissionStatus,
    *,
    duration_ms: int,
    score: float | None = None,
    error_reason: str | None = None,
    breakdown: ScoreBreakdown | None = None,
    visible_suite: VisibleSuiteResult | None = None,
    hidden_suite: HiddenSuiteResult | None = None,
    random_suite: RandomSuiteResult | None = None,
    static_analysis: StaticAnalysisResult | None = None,
) -> GradingResult:
    """Return a new state of ``base`` keeping its identity fields and replacing the outcome."""
    return GradingResult(
        submission_id=base.submission_id,
        task_id=base.task_id,
        student_name=base.student_name,
        filename=base.filename,
        created_at=base.created_at,
        max_score=base.max_score,
        task_version=base.task_version,
        task_title=base.task_title,
        weights=base.weights,
        duration_ms=max(0, duration_ms),
        status=status,
        error_reason=error_reason,
        score=score,
        breakdown=breakdown,
        visible_suite=visible_suite,
        hidden_suite=hidden_suite,
        random_suite=random_suite,
        static_analysis=static_analysis,
    )


def validate_student_name(raw_name: str) -> tuple[str, str | None]:
    """Trim and validate student identifier against emptiness, control bytes, surrogates, and length."""
    clean = raw_name.strip()
    if not clean:
        return "anonymous", "Student name must not be empty"
    if "\x00" in clean:
        return "anonymous", "Student name contains invalid null byte"
    try:
        clean.encode("utf-8")
    except UnicodeEncodeError:
        return "anonymous", "Student name must be valid UTF-8"
    if len(clean) > MAX_STUDENT_NAME_LENGTH:
        return clean, f"Student name exceeds {MAX_STUDENT_NAME_LENGTH} characters"
    return clean, None


def write_results_json(run_dir: Path, result: GradingResult) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.json"
    results_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")


def _sanitize_error_reason(
    message: str | None,
    settings: Settings,
    fallback: str = "Test suite failed sandbox verification",
) -> str:
    """Strip host filesystem paths from any diagnostic stored in reports shown to students."""
    if not message:
        return fallback
    cleaned = _TMP_SANDBOX_PATH_RE.sub("<sandbox>", sanitize_utf8_text(message))
    for root in (settings.runs_dir, settings.tasks_dir, settings.data_dir, settings.base_dir):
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
    return sanitize_utf8_text(f"SyntaxError in {err.filename}{loc_text}: {err.message}")[
        :MAX_ERROR_REASON_LENGTH
    ]


def _persist_terminal_result(
    result: GradingResult,
    settings: Settings,
    storage: SubmissionStorage,
    explainer: FeedbackExplainer,
    *,
    update_existing: bool,
) -> GradingResult:
    """Write the outcome to ``results.json`` and to the database, in this order.

    Once the row says that the work is finished, the teacher may delete it at any moment: a file
    written after that would bring a part of it back.
    """
    result = result.model_copy(update={"ai_feedback": explainer.explain(result), "graded_at": _now_iso()})
    run_dir = settings.runs_dir / result.submission_id
    try:
        write_results_json(run_dir, result)
    finally:  # no row may stay RUNNING because of the file
        if update_existing:
            try:
                storage.update_result(result)
            except SubmissionNotFoundError:
                cleanup_tree(run_dir)  # deleted meanwhile, and it stays deleted
        else:
            _save_new_row(result, settings, storage)
    return result


def _save_new_row(result: GradingResult, settings: Settings, storage: SubmissionStorage) -> None:
    """Insert the row; without it nobody could find the folder again, so then the folder goes too."""
    try:
        storage.save_result(result)
    except BaseException:
        cleanup_tree(settings.runs_dir / result.submission_id)
        raise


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
    clean_student = (
        sanitize_utf8_text(student_name).replace("\x00", "").strip()[:MAX_STUDENT_NAME_LENGTH]
        or "anonymous"
    )
    safe_filename = sanitize_display_filename(filename, task.entry_file)
    result = _new_result(
        task,
        sub_id,
        clean_student,
        safe_filename,
        "INVALID_SUBMISSION",
        duration_ms=duration_ms,
        score=0.0,
        error_reason=sanitize_utf8_text(reason)[:MAX_ERROR_REASON_LENGTH],
    )
    return _persist_terminal_result(
        result,
        settings,
        storage,
        NoOpExplainer(),
        update_existing=update_existing,
    )


def record_infra_error(
    pending: GradingResult,
    reason: str,
    settings: Settings,
    storage: SubmissionStorage,
) -> GradingResult:
    """Move an already persisted submission to ``INFRA_ERROR`` in SQLite and ``results.json``."""
    failed = _derive_result(
        pending,
        "INFRA_ERROR",
        duration_ms=pending.duration_ms,
        error_reason=_sanitize_error_reason(reason, settings),
    )
    return _persist_terminal_result(
        failed, settings, storage, NoOpExplainer(), update_existing=True
    )


def prepare_submission(
    task: TaskSpec,
    submission: SubmissionInput,
    settings: Settings,
    storage: SubmissionStorage,
    *,
    task_version: int | None = None,
) -> tuple[GradingResult, Path | None]:
    """Run Phase 1 ingestion and persist either ``PENDING`` or ``INVALID_SUBMISSION``."""
    elapsed_ms = start_stopwatch()

    clean_student, name_error = validate_student_name(submission.student_name)
    if name_error is not None:
        result = record_invalid_submission(
            task,
            clean_student,
            submission.file_name,
            name_error,
            settings,
            storage,
            duration_ms=elapsed_ms(),
        )
        return result, None

    submission_id = str(uuid.uuid4())
    run_dir = settings.runs_dir / submission_id
    submission_dir = run_dir / "submission"

    try:
        ingested = ingest_submission(
            submission_dir,
            task.entry_file,
            code_text=submission.code_text,
            file_name=submission.file_name,
            file_bytes=submission.file_bytes,
        )
    except InvalidSubmissionError as exc:
        cleanup_tree(submission_dir)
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
        cleanup_tree(submission_dir)
        infra_result = _new_result(
            task,
            submission_id,
            clean_student,
            sanitize_display_filename(submission.file_name, task.entry_file),
            "INFRA_ERROR",
            duration_ms=elapsed_ms(),
            error_reason=_sanitize_error_reason(f"Failed to stage submission: {exc}", settings),
            task_version=task_version,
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

    pending = _new_result(
        task, submission_id, clean_student, ingested.filename, "PENDING", task_version=task_version
    )
    _save_new_row(pending, settings, storage)
    return pending, ingested.submission_dir


def _scored(
    task: TaskSpec,
    visible: VisibleSuiteResult,
    hidden: HiddenSuiteResult,
    random_suite: RandomSuiteResult | None,
    static: StaticAnalysisResult,
    max_score: float,
) -> tuple[SubmissionStatus, float, ScoreBreakdown]:
    """The status and the score of a submission whose suites have all run to the end."""
    weights = task.weights
    suites = [visible, hidden, *([random_suite] if random_suite is not None else [])]
    dynamic_passed = sum(suite.passed for suite in suites)
    dynamic_total = sum(suite.total for suite in suites)

    visible_score = round(weights.visible_tests * (visible.passed / visible.total), 2)
    hidden_score = round(weights.hidden_tests * (hidden.passed / hidden.total), 2)
    random_score = 0.0
    if random_suite is not None:
        random_score = round(weights.random_data * (random_suite.passed / random_suite.total), 2)
    penalty_sum = sum(issue.penalty for issue in static.ruff_issues)
    # Style points are earned only by working code: no passing test means no static score.
    static_score = round(max(0.0, weights.static_analysis - penalty_sum), 2) if dynamic_passed > 0 else 0.0
    total_score = min(max_score, round(visible_score + hidden_score + static_score + random_score, 2))

    status: SubmissionStatus = "FAILED"
    if dynamic_passed == dynamic_total:
        status = "PASSED"
    elif dynamic_passed > 0:
        status = "PARTIAL"
    return status, total_score, ScoreBreakdown(
        visible_score=visible_score,
        hidden_score=hidden_score,
        static_score=static_score,
        random_score=random_score,
    )


def _run_random_suite(
    task: TaskSpec, submission_dir: Path, settings: Settings, image: str, owner: str, tests_root: Path, trial: bool
) -> tuple[RandomSuiteResult, str | None]:
    """The checks with random data. A trial makes their examples and shows what is wrong with the reference."""
    try:
        checks, contract = ensure_random(task, tests_root, settings, image, owner=owner, make=trial)
    except RandomDataError as exc:
        if not trial:
            raise
        return exc.result, None
    return run_checks(
        submission_dir, task, checks, image, contract=contract, owner=owner, docker_bin=settings.docker_bin
    )


def _run_phases(
    *,
    base: GradingResult,
    task: TaskSpec,
    submission_dir: Path,
    settings: Settings,
    owner: str,
    elapsed_ms: Callable[[], int],
    tests_root: Path,
    trial: bool,
) -> GradingResult:
    max_score = base.max_score

    def make_result(
        status: SubmissionStatus,
        *,
        score: float | None,
        error_reason: str | None = None,
        breakdown: ScoreBreakdown | None = None,
        visible_suite: VisibleSuiteResult | None = None,
        hidden_suite: HiddenSuiteResult | None = None,
        random_suite: RandomSuiteResult | None = None,
        static_analysis: StaticAnalysisResult | None = None,
    ) -> GradingResult:
        return _derive_result(
            base,
            status,
            duration_ms=elapsed_ms(),
            score=score,
            error_reason=error_reason,
            breakdown=breakdown,
            visible_suite=visible_suite,
            hidden_suite=hidden_suite,
            random_suite=random_suite,
            static_analysis=static_analysis,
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

    failed_trial: dict[str, tuple[VisibleSuiteResult, str | None]] = {}
    trial_details: str | None = None
    contracts: dict[str, Contract] = {}
    image = sandbox_image(task.libraries, settings)
    try:
        contracts = ensure_contracts(task, tests_root, settings, image, owner=owner)
    except ReferenceFailsError as exc:
        if not trial:
            raise
        failed_trial, trial_details = exc.results, exc.details  # the teacher needs to see what fails

    def run_suite(suite: str) -> tuple[VisibleSuiteResult | HiddenSuiteResult, str | None]:
        visible = suite == "tests_visible"
        if failed_trial:
            result, error = failed_trial[suite]
            return (result if visible else hide_cases(result)), error
        return run_sandboxed_pytest(
            submission_dir,
            tests_root / suite,
            task.limits,
            image,
            contract=contracts[suite],
            include_cases=visible,
            libraries=task.libraries,
            owner=owner,
            docker_bin=settings.docker_bin,
        )

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pygrader-suite") as pool:
        (vis_raw, vis_error), (hid_raw, hid_error) = pool.map(run_suite, ("tests_visible", "tests_hidden"))
    visible_suite = cast(VisibleSuiteResult, vis_raw)
    hidden_suite = cast(HiddenSuiteResult, hid_raw)

    for label, suite, error in (
        ("Visible", visible_suite, vis_error),
        ("Hidden", hidden_suite, hid_error),
    ):
        if suite.verdict == "OK":
            continue
        return make_result(
            suite.verdict,
            score=None if suite.verdict == "INFRA_ERROR" else 0.0,
            error_reason=_sanitize_error_reason(
                error, settings, fallback=f"{label} suite verdict: {suite.verdict}"
            ),
            visible_suite=visible_suite,
            hidden_suite=None if suite is visible_suite else hidden_suite,
            static_analysis=static_res,
        )

    random_suite: RandomSuiteResult | None = None
    if task.random_data and not failed_trial:
        random_suite, random_error = _run_random_suite(
            task, submission_dir, settings, image, owner, tests_root, trial
        )
        if random_suite.verdict != "OK":
            return make_result(
                random_suite.verdict,
                score=None,
                error_reason=_sanitize_error_reason(random_error, settings),
                visible_suite=visible_suite,
                hidden_suite=hidden_suite,
                random_suite=random_suite,
                static_analysis=static_res,
            )

    final_status, total_score, breakdown = _scored(
        task, visible_suite, hidden_suite, random_suite, static_res, max_score
    )
    return make_result(
        final_status,
        score=total_score,
        error_reason=trial_details,
        breakdown=breakdown,
        visible_suite=visible_suite,
        hidden_suite=hidden_suite,
        random_suite=random_suite,
        static_analysis=static_res,
    )


def _graded(
    base: GradingResult, settings: Settings, elapsed_ms: Callable[[], int], run: Callable[[], GradingResult]
) -> GradingResult:
    """What ``run`` returns; whatever goes wrong in it becomes an outcome of the submission too."""
    try:
        return run()
    except InvalidSubmissionError as exc:
        return _derive_result(
            base,
            "INVALID_SUBMISSION",
            duration_ms=elapsed_ms(),
            score=0.0,
            error_reason=sanitize_utf8_text(str(exc))[:MAX_ERROR_REASON_LENGTH],
        )
    except (InfraToolError, InfraConfigError) as exc:
        reason = str(exc)
    except Exception as exc:  # noqa: BLE001 — prevents worker crashes from leaving rows stuck in RUNNING
        reason = f"Unexpected grading error: {type(exc).__name__}: {exc}"
    return _derive_result(
        base, "INFRA_ERROR", duration_ms=elapsed_ms(), error_reason=_sanitize_error_reason(reason, settings)
    )


def execute_grading(
    submission_id: str,
    task: TaskSpec,
    submission_dir: Path,
    settings: Settings,
    storage: SubmissionStorage,
    explainer: FeedbackExplainer | None = None,
    *,
    tests_root: Path,
    owner: str = "cli",
    trial: bool = False,
) -> GradingResult:
    """Execute Phases 2–4 for a staged submission and guarantee terminal DB state.

    ``tests_root`` holds ``tests_visible/``, ``tests_hidden/`` and ``reference/``; it is fixed at
    submit time so queued jobs never see a task edited after submission. ``trial`` marks the
    teacher's check of the reference itself: if it fails, the report shows on which tests, and
    its copy is removed afterwards. The code of a submission stays. Without a row the submission
    was deleted: nothing is graded and nothing comes back.
    """
    elapsed_ms = start_stopwatch()

    existing = storage.get_submission(submission_id)
    active_explainer = explainer if explainer is not None else NoOpExplainer()
    running = _new_result(
        task,
        submission_id,
        existing.student_name if existing is not None else "unknown",
        existing.filename if existing is not None else task.entry_file,
        "RUNNING",
        created_at=existing.created_at if existing is not None else None,
        task_version=existing.task_version if existing is not None else None,
    )
    try:
        storage.update_result(running)
    except SubmissionNotFoundError:
        cleanup_tree(settings.runs_dir / submission_id)
        return _derive_result(
            running, "INFRA_ERROR", duration_ms=elapsed_ms(), error_reason="The submission was deleted"
        )

    def run() -> GradingResult:
        return _run_phases(
            base=running,
            task=task,
            submission_dir=submission_dir,
            settings=settings,
            owner=owner,
            elapsed_ms=elapsed_ms,
            tests_root=tests_root,
            trial=trial,
        )

    try:
        final_result = _graded(running, settings, elapsed_ms, run)
    finally:
        if trial:
            cleanup_tree(submission_dir)

    return _persist_terminal_result(
        final_result,
        settings,
        storage,
        active_explainer,
        update_existing=True,
    )


def grade_again(
    current: GradingResult, files: Mapping[str, bytes], resolved: ResolvedTask, settings: Settings
) -> GradingResult:
    """Grade the stored files of ``current`` by ``resolved``; nothing is written to the database.

    The files go the way of a new submission, but as a copy, which is removed afterwards.
    """
    elapsed_ms = start_stopwatch()
    task = resolved.spec
    base = _new_result(
        task,
        current.submission_id,
        current.student_name,
        current.filename,
        "RUNNING",
        created_at=current.created_at,
        task_version=resolved.version,
    )

    def run() -> GradingResult:
        staged = Path(tempfile.mkdtemp(prefix=f"{RUN_DIR_PREFIX}{os.getpid()}_again_"))
        try:
            ingested = ingest_files(staged / "submission", task.entry_file, files, file_name=current.filename)
            return _run_phases(
                base=base,
                task=task,
                submission_dir=ingested.submission_dir,
                settings=settings,
                owner="web",
                elapsed_ms=elapsed_ms,
                tests_root=resolved.root,
                trial=False,
            )
        finally:
            cleanup_tree(staged)

    result = _graded(base, settings, elapsed_ms, run)
    if result.status == "SANDBOX_ERROR":
        # A container that was stopped from outside looks the same, and a good score would become 0.
        result = _graded(base, settings, elapsed_ms, run)
    return result.model_copy(update={"graded_at": _now_iso()})


def grade_submission(
    task_id: str,
    submission: SubmissionInput,
    settings: Settings,
    storage: SubmissionStorage | None = None,
) -> GradingResult:
    """Synchronously ingest, analyze, test, and persist a single submission."""
    active_storage = storage if storage is not None else SubmissionStorage(settings.db_path)
    active_storage.init_db()
    resolved = TaskStore.from_settings(settings).resolve_published(task_id)
    task = resolved.spec
    pending, submission_dir = prepare_submission(
        task, submission, settings, active_storage, task_version=resolved.version
    )
    if submission_dir is None:
        return pending
    return execute_grading(
        pending.submission_id,
        task,
        submission_dir,
        settings,
        active_storage,
        owner="cli",
        tests_root=resolved.root,
    )
