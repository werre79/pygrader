"""FastAPI web interface, background grading queue, and JSON API for PyGrader."""

from __future__ import annotations

import base64
import binascii
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, cast, get_args
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.middleware.sessions import SessionMiddleware

from pygrader.config import Settings, close_data_dir, get_settings
from pygrader.grader import (
    MAX_STUDENT_NAME_LENGTH,
    MAX_SUBMISSION_BYTES,
    SubmissionInput,
    execute_grading,
    prepare_submission,
    record_infra_error,
    record_invalid_submission,
    validate_student_name,
)
from pygrader.libraries import LIBRARIES, read_lock
from pygrader.models import GradingResult, SubmissionStatus, TaskSpec
from pygrader.random_data import EXAMPLES
from pygrader.random_suite import why_dropped
from pygrader.regrading import Regrader
from pygrader.sandbox import (
    check_docker_health,
    cleanup_orphan_containers,
    cleanup_orphan_run_dirs,
    sandbox_image,
)
from pygrader.storage import SubmissionStorage
from pygrader.task_store import ResolvedTask, TaskStore, read_random
from pygrader.tasks import InfraConfigError, TaskNotFoundError
from pygrader.utils import cleanup_tree
from pygrader.web.admin import (
    SESSION_COOKIE,
    AdminDisabled,
    CsrfFailed,
    LoginRequired,
    build_admin_router,
    check_csrf,
    load_or_create_secret,
    require_admin,
)
from pygrader.web.middleware import MAX_HTTP_BODY_BYTES, MaxBodySizeMiddleware
from pygrader.web.works import build_works_router, outdated
from pygrader.works import Works, disk_is_full

MAX_CODE_TEXT_BYTES = 512 * 1024
TRIALS_DB_NAME = "trials.db"
TRIAL_STUDENT_NAME = "Пробний запуск"
PUBLISH_REQUIRES_TRIAL_MESSAGE = (
    "Опублікувати можна лише після пробного запуску з результатом PASSED 100."
)
_UPLOAD_CHUNK_BYTES = 64 * 1024
# HTML pages show Docker readiness only as a hint; two docker CLI calls per page view are wasteful.
DOCKER_HEALTH_TTL_S = 15.0
_monotonic = time.monotonic

_WEB_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _WEB_DIR / "templates"
_STATIC_DIR = _WEB_DIR / "static"

ALL_STATUSES: tuple[SubmissionStatus, ...] = get_args(SubmissionStatus)


def _local_time(raw: str) -> str:
    """Render a stored ISO-8601 timestamp in the server's local timezone as ``YYYY-MM-DD HH:MM``."""
    try:
        parsed = datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        return raw
    if parsed.tzinfo is None:
        return parsed.strftime("%Y-%m-%d %H:%M")
    return parsed.astimezone().strftime("%Y-%m-%d %H:%M")


class _Cached[T]:
    """An answer of Docker, kept for a while; safe to ask from several threads."""

    def __init__(self, ask: Callable[[], T], ttl_s: float = DOCKER_HEALTH_TTL_S) -> None:
        self._ask = ask
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._kept: tuple[T, float] | None = None  # until when

    def get(self) -> T:
        with self._lock:
            now = _monotonic()
            if self._kept is None or now >= self._kept[1]:
                self._kept = (self._ask(), now + self._ttl_s)
            return self._kept[0]


def _library_image_problem(settings: Settings) -> str | None:
    """Why tasks with libraries cannot be graded; the words are those of the grading itself."""
    try:
        sandbox_image(LIBRARIES, settings)
    except InfraConfigError as exc:
        return str(exc)
    return None


QUEUE_FULL_RETRY_AFTER_S = 30
QUEUE_FULL_MESSAGE = "Черга перевірок переповнена. Спробуйте надіслати розв’язок за хвилину."
DISK_FULL_MESSAGE = (
    "На комп’ютері викладача закінчується місце, тому роботу не прийнято. Скажіть про це викладачеві."
)


class _GradingSlots:
    """Counts submissions queued or running in the worker pool and caps them."""

    def __init__(self, limit: int) -> None:
        self._limit = max(1, limit)
        self._in_use = 0
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            if self._in_use >= self._limit:
                return False
            self._in_use += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._in_use = max(0, self._in_use - 1)


class _RefusedError(Exception):
    """Raised when a submission cannot be taken now; nothing has been staged or recorded."""

    def __init__(self, status: int, title: str, message: str, retry_after_s: int | None = None) -> None:
        super().__init__(message)
        self.status, self.title, self.message = status, title, message
        self.headers = {"Retry-After": str(retry_after_s)} if retry_after_s else None

    def page(self, back: str, link: str) -> HTMLResponse:
        return HTMLResponse(
            f"<!doctype html><html lang=\"uk\"><meta charset=\"utf-8\"><title>{self.title} — PyGrader</title>"
            f"<p>{self.message}</p><p><a href=\"{back}\">{link}</a></p></html>",
            status_code=self.status,
            headers=self.headers,
        )


class ApiSubmissionRequest(BaseModel):
    """JSON payload accepted by ``POST /api/v1/tasks/{task_id}/submissions``."""

    student_name: str
    code_text: str | None = None
    file_name: str | None = None
    file_base64: str | None = None


def _trial_passed(trial: GradingResult | None) -> bool:
    """Publishing needs the reference solution to score full marks."""
    return (
        trial is not None
        and trial.status == "PASSED"
        and trial.score is not None
        and abs(trial.score - trial.max_score) < 1e-6
    )


def _examples(version_root: Path) -> tuple[dict[str, Any] | None, str | None]:
    """The recorded examples with random data, or ``None`` and what is wrong with the record."""
    try:
        return read_random(version_root), None
    except InfraConfigError as exc:
        return None, str(exc)


def _validate_uuid(submission_id: str) -> str:
    try:
        parsed = uuid.UUID(submission_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Submission not found") from exc
    return str(parsed)


def _load_task_or_404(task_id: str, settings: Settings) -> ResolvedTask:
    """The published, non-hidden version students may see and submit to."""
    try:
        return TaskStore.from_settings(settings).resolve_published(task_id)
    except TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InfraConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


async def _read_upload_bounded(upload: StarletteUploadFile, max_bytes: int) -> bytes | None:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_submission_fields(
    student_name: str, code_text: str, *, has_file: bool
) -> tuple[str, str | None]:
    """Shared HTML/API checks: student name, pasted-code encoding and size, code-vs-file choice."""
    clean_student, name_error = validate_student_name(student_name)
    if name_error is not None:
        return clean_student, name_error
    try:
        raw_code = code_text.encode("utf-8")
    except UnicodeEncodeError:
        return clean_student, "Submitted code text must be valid UTF-8"
    if len(raw_code) > MAX_CODE_TEXT_BYTES:
        return clean_student, f"Submitted code text exceeds {MAX_CODE_TEXT_BYTES} bytes limit"
    if has_file and code_text.lstrip("\ufeff").strip():
        return clean_student, "Provide either pasted code or an uploaded file, not both"
    return clean_student, None


def _enqueue_grading(
    executor: Executor,
    pending: GradingResult,
    task: TaskSpec,
    submission_dir: Path,
    settings: Settings,
    storage: SubmissionStorage,
    on_done: Callable[[], None] = lambda: None,
    *,
    tests_root: Path,
    trial: bool = False,
) -> GradingResult | None:
    """Queue grading; on dispatch failure mark the persisted row ``INFRA_ERROR`` and return it."""
    try:
        future = executor.submit(
            execute_grading,
            pending.submission_id,
            task,
            submission_dir,
            settings,
            storage,
            owner="web",
            tests_root=tests_root,
            trial=trial,
        )
    except Exception as exc:  # noqa: BLE001 — guarantee failed queue dispatch leaves no orphan PENDING row
        on_done()
        if trial:
            cleanup_tree(submission_dir)
        return record_infra_error(pending, f"Failed to enqueue grading task: {exc}", settings, storage)
    future.add_done_callback(lambda _f: on_done())
    return None


def create_app(
    settings: Settings | None = None,
    executor: Executor | None = None,
) -> FastAPI:
    """Create the configured FastAPI application for PyGrader."""
    active_settings = settings if settings is not None else get_settings()
    close_data_dir(active_settings.data_dir)
    storage = SubmissionStorage(active_settings.db_path)
    works = Works(active_settings, storage)
    regrader = Regrader(
        active_settings, storage, works, lambda job: fastapi_app.state.executor.submit(job)
    )
    # Teacher trial runs live in their own DB so they never show up in student history.
    trial_storage = SubmissionStorage(active_settings.data_dir / TRIALS_DB_NAME)
    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    templates.env.filters.update(local_time=_local_time, why_dropped=why_dropped)
    lock = read_lock(active_settings.base_dir)
    versions = lock.versions if lock else {}
    templates.env.filters["with_version"] = lambda name: " ".join(filter(None, (name, versions.get(name))))
    health_cache = _Cached(lambda: check_docker_health(active_settings.docker_bin, active_settings.cs1_image))
    library_problem_cache = _Cached(lambda: _library_image_problem(active_settings))
    grading_slots = _GradingSlots(active_settings.max_queued_submissions)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        storage.init_db()
        # Without this folder nobody knows whether the code of a work is gone.
        active_settings.runs_dir.mkdir(parents=True, exist_ok=True)
        # Runs owned by another live process (a concurrent CLI check) stay as they are.
        storage.recover_interrupted_runs(runs_dir=active_settings.runs_dir)
        works.finish_deleting()
        trial_storage.init_db()
        trial_storage.recover_interrupted_runs(runs_dir=active_settings.runs_dir, trials=True)
        cleanup_orphan_containers(active_settings.docker_bin, owner="web")
        # Temp run dirs of processes killed mid-run.
        cleanup_orphan_run_dirs()

        owns_executor = executor is None
        active_executor = (
            executor
            if executor is not None
            else ThreadPoolExecutor(
                max_workers=active_settings.max_workers,
                thread_name_prefix="pygrader-web",
            )
        )
        fastapi_app.state.executor = active_executor
        try:
            yield
        finally:
            if owns_executor:
                active_executor.shutdown(wait=True, cancel_futures=False)

    fastapi_app = FastAPI(
        title="PyGrader",
        version="0.1.0",
        description="Self-hosted Python coursework autograder with Docker cgroup v2 isolation",
        lifespan=lifespan,
    )
    fastapi_app.add_middleware(MaxBodySizeMiddleware, max_bytes=MAX_HTTP_BODY_BYTES)
    if active_settings.admin_password is not None:
        fastapi_app.add_middleware(
            SessionMiddleware,
            secret_key=load_or_create_secret(active_settings),
            session_cookie=SESSION_COOKIE,
            same_site="lax",
            https_only=False,
            max_age=None,  # browser-session cookie
        )
    def _trial_context(_request: Request, task_id: str, version: int) -> dict[str, object]:
        """Trial-run state for the admin version page (status is read from ``trials.db``)."""
        trial_id = TaskStore.from_settings(active_settings).read_trial(task_id, version)
        trial = trial_storage.get_submission(trial_id) if trial_id else None
        return {
            "trial": trial,
            "trial_in_progress": trial is not None and trial.status in ("PENDING", "RUNNING"),
            "can_publish": _trial_passed(trial),
        }

    def _version_context(request: Request, task_id: str, version: int) -> dict[str, object]:
        """The trial and, on the page of the published version, how many works wait for its tests."""
        store = TaskStore.from_settings(active_settings)
        published = store.read_meta(task_id).published_version
        works_of_task = storage.all_submissions(task_id) if version == published else []
        examples, problem = _examples(store.resolve_version(task_id, version).root)
        return {
            **_trial_context(request, task_id, version),
            "examples": examples,
            "examples_problem": problem,
            "outdated": len(outdated(active_settings, works_of_task, published)),
        }

    fastapi_app.include_router(build_admin_router(templates, version_context=_version_context))
    fastapi_app.include_router(build_works_router(templates, works, regrader))

    def _resolve_version_or_404(task_id: str, version: int) -> ResolvedTask:
        try:
            return TaskStore.from_settings(active_settings).resolve_version(task_id, version)
        except (TaskNotFoundError, InfraConfigError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.post("/admin/tasks/{task_id}/versions/{version}/trial")
    async def start_trial(request: Request, task_id: str, version: int) -> Response:
        require_admin(request)
        async with request.form() as form:
            check_csrf(request, form)
        _active_executor()
        resolved = _resolve_version_or_404(task_id, version)
        store = TaskStore.from_settings(active_settings)
        reference = store.reference_file(resolved)
        if reference is None:
            raise HTTPException(status_code=409, detail="Version has no reference solution")
        sub_input = SubmissionInput(
            student_name=TRIAL_STUDENT_NAME, file_name=reference[0], file_bytes=reference[1]
        )
        try:
            result = await run_in_threadpool(_stage_and_enqueue, resolved, sub_input, trial_storage)
        except _RefusedError as refused:
            return refused.page(f"/admin/tasks/{task_id}/versions/{version}", "Повернутися")
        await run_in_threadpool(store.write_trial, task_id, version, result.submission_id)
        return RedirectResponse(f"/admin/tasks/{task_id}/versions/{version}", status_code=303)

    @fastapi_app.post("/admin/tasks/{task_id}/versions/{version}/publish")
    async def publish_version(request: Request, task_id: str, version: int) -> Response:
        require_admin(request)
        async with request.form() as form:
            check_csrf(request, form)
        _resolve_version_or_404(task_id, version)
        if not _trial_context(request, task_id, version)["can_publish"]:
            return HTMLResponse(
                "<!doctype html><html lang=\"uk\"><meta charset=\"utf-8\"><title>409</title>"
                f"<p>{PUBLISH_REQUIRES_TRIAL_MESSAGE}</p>"
                f"<p><a href=\"/admin/tasks/{task_id}/versions/{version}\">Повернутися</a></p></html>",
                status_code=409,
            )
        await run_in_threadpool(TaskStore.from_settings(active_settings).publish, task_id, version)
        return RedirectResponse(f"/admin/tasks/{task_id}/versions/{version}", status_code=303)

    @fastapi_app.exception_handler(AdminDisabled)
    def _admin_disabled(request: Request, _exc: AdminDisabled) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request, name="admin/disabled.html", context={"active_nav": "admin"}, status_code=404
        )

    @fastapi_app.exception_handler(LoginRequired)
    def _login_required(_request: Request, exc: LoginRequired) -> RedirectResponse:
        return RedirectResponse(f"/admin/login?next={quote(exc.next_path)}", status_code=303)

    @fastapi_app.exception_handler(CsrfFailed)
    def _csrf_failed(_request: Request, _exc: CsrfFailed) -> HTMLResponse:
        return HTMLResponse(
            "<!doctype html><html lang=\"uk\"><meta charset=\"utf-8\"><title>403</title>"
            "<p>Форму відхилено: застарілий або відсутній токен безпеки. "
            "Оновіть сторінку й спробуйте ще раз.</p></html>",
            status_code=403,
        )

    fastapi_app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
    fastapi_app.state.settings = active_settings
    fastapi_app.state.storage = storage
    fastapi_app.state.executor = executor

    def _active_executor() -> Executor:
        pool = cast(Executor | None, getattr(fastapi_app.state, "executor", None))
        if pool is None:
            raise HTTPException(status_code=503, detail="Grading worker pool is not initialized")
        return pool

    def _published_specs() -> list[TaskSpec]:
        # Broken tasks are skipped here and reported only on the admin page.
        resolved, _errors = TaskStore.from_settings(active_settings).list_published()
        return [r.spec for r in resolved]

    def _stage_and_enqueue(
        resolved: ResolvedTask,
        sub_input: SubmissionInput,
        target_storage: SubmissionStorage | None = None,
    ) -> GradingResult:
        """Stage a valid submission and queue it, holding a grading slot until the job ends.

        Returns ``PENDING`` when queued, ``INVALID_SUBMISSION`` or ``INFRA_ERROR`` otherwise.
        """
        pool = _active_executor()
        task = resolved.spec
        storage_ = target_storage if target_storage is not None else storage
        if target_storage is None and disk_is_full(active_settings):
            raise _RefusedError(507, "Немає місця", DISK_FULL_MESSAGE)
        if not grading_slots.try_acquire():
            raise _RefusedError(503, "Черга переповнена", QUEUE_FULL_MESSAGE, QUEUE_FULL_RETRY_AFTER_S)
        try:
            staged, sub_dir = prepare_submission(
                task, sub_input, active_settings, storage_, task_version=resolved.version
            )
        except BaseException:
            grading_slots.release()
            raise
        if sub_dir is None:
            grading_slots.release()
            return staged
        failed = _enqueue_grading(
            pool,
            staged,
            task,
            sub_dir,
            active_settings,
            storage_,
            on_done=grading_slots.release,
            tests_root=resolved.root,
            trial=target_storage is not None,
        )
        return failed or staged

    @fastapi_app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        tasks = _published_specs()
        health = health_cache.get()
        ready = health.available and health.image_present
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "tasks": tasks,
                "docker_health": health,
                "library_problem": (
                    library_problem_cache.get() if ready and any(task.libraries for task in tasks) else None
                ),
                "active_nav": "tasks",
            },
        )

    @fastapi_app.get("/tasks/{task_id}", response_class=HTMLResponse)
    def task_detail(request: Request, task_id: str) -> HTMLResponse:
        resolved = _load_task_or_404(task_id, active_settings)
        examples, _problem = _examples(resolved.root)
        health = health_cache.get()
        return templates.TemplateResponse(
            request=request,
            name="task.html",
            context={
                "task": resolved.spec,
                "checks": [check["title"] for check in examples["checks"]] if examples else [],
                "max_examples": EXAMPLES,
                "docker_health": health,
                "max_student_name_length": MAX_STUDENT_NAME_LENGTH,
                "max_code_kb": MAX_CODE_TEXT_BYTES // 1024,
                "max_file_mb": MAX_SUBMISSION_BYTES // (1024 * 1024),
                "active_nav": "tasks",
            },
        )

    @fastapi_app.post("/tasks/{task_id}/submit")
    async def submit_html(request: Request, task_id: str) -> Response:
        _active_executor()
        resolved = _load_task_or_404(task_id, active_settings)
        task = resolved.spec
        invalid_reason: str | None = None
        sub_input: SubmissionInput | None = None
        async with request.form(max_part_size=MAX_HTTP_BODY_BYTES) as form:
            raw_student = form.get("student_name")
            raw_code = form.get("code_text")
            raw_file = form.get("file")

            student_name = raw_student if isinstance(raw_student, str) else ""
            code_text = raw_code if isinstance(raw_code, str) else ""
            upload = raw_file if isinstance(raw_file, StarletteUploadFile) else None

            has_file = upload is not None and bool(upload.filename)
            upload_name = upload.filename if has_file and upload is not None else None
            clean_student, invalid_reason = _validate_submission_fields(
                student_name, code_text, has_file=has_file
            )
            if invalid_reason is None and has_file and upload is not None:
                file_bytes = await _read_upload_bounded(upload, MAX_SUBMISSION_BYTES)
                if file_bytes is None:
                    invalid_reason = (
                        f"Uploaded submission exceeds maximum size of {MAX_SUBMISSION_BYTES} bytes"
                    )
                else:
                    sub_input = SubmissionInput(
                        student_name=clean_student,
                        file_name=upload.filename,
                        file_bytes=file_bytes,
                    )
            elif invalid_reason is None:
                sub_input = SubmissionInput(student_name=clean_student, code_text=code_text)

        # Disk I/O, zip extraction and SQLite (busy_timeout up to 5 s) must not block the event loop.
        result: GradingResult
        if invalid_reason is not None or sub_input is None:
            result = await run_in_threadpool(
                record_invalid_submission,
                task,
                clean_student,
                upload_name,
                invalid_reason or "Invalid submission",
                active_settings,
                storage,
            )
        else:
            try:
                result = await run_in_threadpool(_stage_and_enqueue, resolved, sub_input)
            except _RefusedError as refused:
                return refused.page(f"/tasks/{task.id}", "Повернутися до задачі")

        return RedirectResponse(url=f"/submissions/{result.submission_id}", status_code=303)

    @fastapi_app.get("/submissions", response_class=HTMLResponse)
    def submissions_history(
        request: Request,
        task_id: str | None = None,
        status: str | None = None,
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0, le=1_000_000_000),
    ) -> HTMLResponse:
        task_filter = task_id.strip() or None if task_id else None
        status_filter = status.strip() or None if status else None
        rows = storage.list_submissions(
            task_id=task_filter,
            status=status_filter,
            limit=limit + 1,
            offset=offset,
        )
        has_next = len(rows) > limit
        submissions = rows[:limit]
        prev_offset = max(0, offset - limit) if offset > 0 else None
        next_offset = offset + limit if has_next else None

        tasks = _published_specs()

        return templates.TemplateResponse(
            request=request,
            name="history.html",
            context={
                "submissions": submissions,
                "tasks": tasks,
                "all_statuses": ALL_STATUSES,
                "selected_task_id": task_filter or "",
                "selected_status": status_filter or "",
                "limit": limit,
                "offset": offset,
                "prev_offset": prev_offset,
                "next_offset": next_offset,
                "active_nav": "history",
            },
        )

    @fastapi_app.get("/submissions/{submission_id}", response_class=HTMLResponse)
    def submission_detail(request: Request, submission_id: str) -> HTMLResponse:
        sub_id = _validate_uuid(submission_id)
        result = storage.get_submission(sub_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Submission not found")

        task: TaskSpec | None = None
        try:
            task = _load_task_or_404(result.task_id, active_settings).spec
        except HTTPException:
            task = None  # hidden/removed task: the result's own snapshot still renders

        return templates.TemplateResponse(
            request=request,
            name="submission.html",
            context={
                "result": result,
                "task": task,
                "earlier": storage.earlier_results(sub_id),
                "is_in_progress": result.status in ("PENDING", "RUNNING"),
                "active_nav": "history",
            },
        )

    @fastapi_app.get("/api/v1/health")
    def api_health() -> dict[str, object]:
        health = check_docker_health(active_settings.docker_bin, active_settings.cs1_image)
        return {
            "status": "ok" if health.available and health.image_present else "degraded",
            "docker_available": health.available,
            "image_present": health.image_present,
            "image": active_settings.cs1_image,
            "cgroup_version": health.cgroup_version,
            "error": health.error,
        }

    @fastapi_app.get("/api/v1/tasks")
    def api_list_tasks() -> list[dict[str, object]]:
        # Anybody may ask, and the description says what the solution has to fulfil.
        return [task.model_dump(exclude={"random_data"}) for task in _published_specs()]

    @fastapi_app.post("/api/v1/tasks/{task_id}/submissions", status_code=202)
    def api_submit(task_id: str, payload: ApiSubmissionRequest) -> JSONResponse:
        _active_executor()
        resolved = _load_task_or_404(task_id, active_settings)
        clean_student, field_error = _validate_submission_fields(
            payload.student_name, payload.code_text or "", has_file=False
        )
        if field_error is not None:
            raise HTTPException(status_code=422, detail=field_error)

        has_code = payload.code_text is not None
        has_file = payload.file_base64 is not None
        if has_code == has_file:
            raise HTTPException(
                status_code=422,
                detail="Provide exactly one of code_text or file_base64",
            )

        if payload.code_text is not None:
            if not payload.code_text.lstrip("\ufeff").strip():
                raise HTTPException(status_code=422, detail="Submitted code text is empty")
            sub_input = SubmissionInput(student_name=clean_student, code_text=payload.code_text)
        else:
            assert payload.file_base64 is not None
            if not payload.file_name or not payload.file_name.strip():
                raise HTTPException(
                    status_code=422,
                    detail="file_name is required when file_base64 is provided",
                )
            try:
                file_bytes = base64.b64decode(payload.file_base64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"Invalid base64 payload: {exc}") from exc
            if len(file_bytes) > MAX_SUBMISSION_BYTES:
                raise HTTPException(
                    status_code=422,
                    detail=f"Uploaded submission exceeds {MAX_SUBMISSION_BYTES} bytes limit",
                )
            sub_input = SubmissionInput(
                student_name=clean_student,
                file_name=payload.file_name,
                file_bytes=file_bytes,
            )

        try:
            result = _stage_and_enqueue(resolved, sub_input)
        except _RefusedError as refused:
            raise HTTPException(refused.status, refused.message, refused.headers) from refused
        if result.status == "INVALID_SUBMISSION":
            raise HTTPException(status_code=422, detail=result.error_reason)
        if result.status != "PENDING":
            raise HTTPException(
                status_code=500,
                detail=result.error_reason or "Failed to stage or enqueue submission",
            )
        return JSONResponse(
            status_code=202,
            content=result.model_dump(),
            headers={"Location": f"/api/v1/submissions/{result.submission_id}"},
        )

    @fastapi_app.get("/api/v1/submissions/{submission_id}")
    def api_get_submission(submission_id: str) -> JSONResponse:
        sub_id = _validate_uuid(submission_id)
        result = storage.get_submission(sub_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Submission not found")
        return JSONResponse(content=result.model_dump())

    @fastapi_app.get("/api/v1/submissions/{submission_id}/download")
    def api_download_submission(submission_id: str) -> Response:
        sub_id = _validate_uuid(submission_id)
        result = storage.get_submission(sub_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Submission not found")
        return Response(
            content=result.model_dump_json(indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{sub_id}.json"'},
        )

    return fastapi_app

