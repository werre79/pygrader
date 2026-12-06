"""FastAPI web interface, background grading queue, and JSON API for PyGrader."""

from __future__ import annotations

import base64
import binascii
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from pygrader.config import Settings, get_settings
from pygrader.grader import (
    MAX_STUDENT_NAME_LENGTH,
    MAX_SUBMISSION_BYTES,
    SubmissionInput,
    _write_results_json,
    execute_grading,
    prepare_submission,
    record_invalid_submission,
    validate_student_name,
)
from pygrader.models import GradingResult, SubmissionStatus, TaskSpec
from pygrader.sandbox import (
    DockerHealth,
    check_docker_health,
    cleanup_orphan_containers,
)
from pygrader.storage import SubmissionStorage
from pygrader.tasks import InfraConfigError, TaskNotFoundError, list_tasks, load_task
from pygrader.utils import cleanup_tree, sanitize_utf8_text

MAX_HTTP_BODY_BYTES = 3 * 1024 * 1024
MAX_CODE_TEXT_BYTES = 512 * 1024
_UPLOAD_CHUNK_BYTES = 64 * 1024
# HTML pages show Docker readiness only as a hint; two docker CLI calls per page view are wasteful.
DOCKER_HEALTH_TTL_S = 15.0
_monotonic = time.monotonic

_WEB_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _WEB_DIR / "templates"
_STATIC_DIR = _WEB_DIR / "static"

ALL_STATUSES: tuple[SubmissionStatus, ...] = (
    "PENDING",
    "RUNNING",
    "PASSED",
    "PARTIAL",
    "FAILED",
    "SYNTAX_ERROR",
    "POLICY_VIOLATION",
    "TIMEOUT",
    "OOM_KILLED",
    "SANDBOX_ERROR",
    "INVALID_SUBMISSION",
    "INFRA_ERROR",
)


class MaxBodySizeMiddleware:
    """Pure ASGI middleware rejecting requests larger than ``max_bytes`` before parsing."""

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_HTTP_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    @staticmethod
    async def _send_json_error(send: Send, status_code: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {name.lower(): val for name, val in (scope.get("headers") or ())}
        raw_cl = headers.get(b"content-length")
        if raw_cl is not None:
            try:
                decoded_cl = raw_cl.decode("ascii").strip()
                if not decoded_cl.isdigit():
                    raise ValueError("non-digit content-length")
                content_length = int(decoded_cl)
            except (UnicodeDecodeError, ValueError):
                await self._send_json_error(send, 400, "Invalid Content-Length header")
                return
            if content_length > self.max_bytes:
                await self._send_json_error(
                    send,
                    413,
                    f"Request body exceeds {self.max_bytes} bytes limit",
                )
                return

        method = str(scope.get("method", "GET")).upper()
        has_body_hint = (
            method in {"POST", "PUT", "PATCH"}
            or b"transfer-encoding" in headers
            or (raw_cl is not None and raw_cl != b"0")
        )
        if not has_body_hint:
            await self.app(scope, receive, send)
            return

        # Pre-read streamed request chunks up to max_bytes before Starlette parses multipart/JSON.
        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            message = await receive()
            msg_type = message["type"]
            if msg_type == "http.disconnect":
                return
            if msg_type == "http.request":
                chunk = message.get("body", b"")
                total_bytes += len(chunk)
                if total_bytes > self.max_bytes:
                    await self._send_json_error(
                        send,
                        413,
                        f"Request body exceeds {self.max_bytes} bytes limit",
                    )
                    return
                if chunk:
                    chunks.append(chunk)
                if not message.get("more_body", False):
                    break

        buffered = b"".join(chunks)
        body_delivered = False

        async def replay_receive() -> Message:
            nonlocal body_delivered
            if not body_delivered:
                body_delivered = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


class _DockerHealthCache:
    """Thread-safe TTL cache around ``check_docker_health`` for HTML page rendering."""

    def __init__(self, settings: Settings, ttl_s: float = DOCKER_HEALTH_TTL_S) -> None:
        self._settings = settings
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._value: DockerHealth | None = None
        self._expires_at = 0.0

    def get(self) -> DockerHealth:
        with self._lock:
            now = _monotonic()
            if self._value is None or now >= self._expires_at:
                self._value = check_docker_health(self._settings.docker_bin, self._settings.cs1_image)
                self._expires_at = now + self._ttl_s
            return self._value


class ApiSubmissionRequest(BaseModel):
    """JSON payload accepted by ``POST /api/v1/tasks/{task_id}/submissions``."""

    student_name: str
    code_text: str | None = None
    file_name: str | None = None
    file_base64: str | None = None


def _validate_uuid(submission_id: str) -> str:
    try:
        parsed = uuid.UUID(submission_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Submission not found") from exc
    return str(parsed)


def _load_task_or_404(task_id: str, settings: Settings) -> TaskSpec:
    try:
        return load_task(task_id, settings.tasks_dir)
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


def _enqueue_grading(
    executor: Executor,
    submission_id: str,
    task: TaskSpec,
    submission_dir: Path,
    settings: Settings,
    storage: SubmissionStorage,
) -> GradingResult | None:
    try:
        executor.submit(
            execute_grading,
            submission_id,
            task,
            submission_dir,
            settings,
            storage,
            owner="web",
        )
    except Exception as exc:  # noqa: BLE001 — guarantee failed queue dispatch leaves no orphan PENDING row
        cleanup_tree(submission_dir)
        existing = storage.get_submission(submission_id)
        err_msg = sanitize_utf8_text(f"Failed to enqueue grading task: {exc}")[:500]
        if existing is not None:
            failed = existing.model_copy(
                update={
                    "status": "INFRA_ERROR",
                    "score": None,
                    "breakdown": None,
                    "error_reason": err_msg,
                }
            )
            storage.update_result(failed)
            _write_results_json(settings.runs_dir / submission_id, failed)
            return failed
        return GradingResult(
            submission_id=submission_id,
            task_id=task.id,
            student_name="unknown",
            filename=task.entry_file,
            created_at="",
            duration_ms=0,
            status="INFRA_ERROR",
            error_reason=err_msg,
            score=None,
            max_score=round(task.weights.total, 2),
        )
    return None


def create_app(
    settings: Settings | None = None,
    executor: Executor | None = None,
) -> FastAPI:
    """Create the configured FastAPI application for PyGrader."""
    active_settings = settings if settings is not None else get_settings()
    storage = SubmissionStorage(active_settings.db_path)
    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    health_cache = _DockerHealthCache(active_settings)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        storage.init_db()
        storage.recover_interrupted_runs(runs_dir=active_settings.runs_dir)
        if active_settings.runs_dir.is_dir():
            for staged_sub in active_settings.runs_dir.glob("*/submission"):
                if staged_sub.is_dir():
                    cleanup_tree(staged_sub)
        cleanup_orphan_containers(active_settings.docker_bin, owner="web")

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
    fastapi_app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
    fastapi_app.state.settings = active_settings
    fastapi_app.state.storage = storage
    fastapi_app.state.executor = executor

    def _active_executor() -> Executor:
        pool = cast(Executor | None, getattr(fastapi_app.state, "executor", None))
        if pool is None:
            raise HTTPException(status_code=503, detail="Grading worker pool is not initialized")
        return pool

    @fastapi_app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        try:
            tasks = list_tasks(active_settings.tasks_dir)
            config_error = None
        except InfraConfigError as exc:
            tasks = []
            config_error = str(exc)
        health = health_cache.get()
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "tasks": tasks,
                "docker_health": health,
                "config_error": config_error,
                "active_nav": "tasks",
            },
        )

    @fastapi_app.get("/tasks/{task_id}", response_class=HTMLResponse)
    def task_detail(request: Request, task_id: str) -> HTMLResponse:
        task = _load_task_or_404(task_id, active_settings)
        health = health_cache.get()
        return templates.TemplateResponse(
            request=request,
            name="task.html",
            context={
                "task": task,
                "docker_health": health,
                "max_student_name_length": MAX_STUDENT_NAME_LENGTH,
                "max_code_kb": MAX_CODE_TEXT_BYTES // 1024,
                "max_file_mb": MAX_SUBMISSION_BYTES // (1024 * 1024),
                "active_nav": "tasks",
            },
        )

    @fastapi_app.post("/tasks/{task_id}/submit")
    async def submit_html(request: Request, task_id: str) -> RedirectResponse:
        pool = _active_executor()
        task = _load_task_or_404(task_id, active_settings)
        invalid_reason: str | None = None
        sub_input: SubmissionInput | None = None
        async with request.form(max_part_size=MAX_HTTP_BODY_BYTES) as form:
            raw_student = form.get("student_name")
            raw_code = form.get("code_text")
            raw_file = form.get("file")

            student_name = raw_student if isinstance(raw_student, str) else ""
            code_text = raw_code if isinstance(raw_code, str) else ""
            upload = raw_file if isinstance(raw_file, StarletteUploadFile) else None

            clean_student, name_error = validate_student_name(student_name)
            has_file = upload is not None and bool(upload.filename)
            upload_name = upload.filename if has_file and upload is not None else None
            has_code = bool(code_text.lstrip("\ufeff").strip())
            code_encode_error: str | None = None
            raw_code_bytes = b""
            try:
                raw_code_bytes = code_text.encode("utf-8")
            except UnicodeEncodeError:
                code_encode_error = "Submitted code text must be valid UTF-8"

            if name_error is not None:
                invalid_reason = name_error
            elif code_encode_error is not None:
                invalid_reason = code_encode_error
            elif len(raw_code_bytes) > MAX_CODE_TEXT_BYTES:
                invalid_reason = f"Submitted code text exceeds {MAX_CODE_TEXT_BYTES} bytes limit"
            elif has_file and has_code:
                invalid_reason = "Provide either pasted code or an uploaded file, not both"
            elif has_file and upload is not None:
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
            else:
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
            result, sub_dir = await run_in_threadpool(
                prepare_submission, task, sub_input, active_settings, storage
            )
            if sub_dir is not None:
                await run_in_threadpool(
                    _enqueue_grading,
                    pool,
                    result.submission_id,
                    task,
                    sub_dir,
                    active_settings,
                    storage,
                )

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

        try:
            tasks = list_tasks(active_settings.tasks_dir)
        except InfraConfigError:
            tasks = []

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
            task = load_task(result.task_id, active_settings.tasks_dir)
        except (TaskNotFoundError, InfraConfigError):
            task = None

        return templates.TemplateResponse(
            request=request,
            name="submission.html",
            context={
                "result": result,
                "task": task,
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
        try:
            tasks = list_tasks(active_settings.tasks_dir)
        except InfraConfigError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return [task.model_dump() for task in tasks]

    @fastapi_app.post("/api/v1/tasks/{task_id}/submissions", status_code=202)
    def api_submit(task_id: str, payload: ApiSubmissionRequest) -> JSONResponse:
        pool = _active_executor()
        task = _load_task_or_404(task_id, active_settings)
        clean_student, name_error = validate_student_name(payload.student_name)
        if name_error is not None:
            raise HTTPException(status_code=422, detail=name_error)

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
            try:
                encoded_code = payload.code_text.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise HTTPException(
                    status_code=422, detail="Submitted code text must be valid UTF-8"
                ) from exc
            if len(encoded_code) > MAX_CODE_TEXT_BYTES:
                raise HTTPException(
                    status_code=422,
                    detail=f"Submitted code text exceeds {MAX_CODE_TEXT_BYTES} bytes limit",
                )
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

        result, sub_dir = prepare_submission(task, sub_input, active_settings, storage)
        if sub_dir is None:
            if result.status == "INVALID_SUBMISSION":
                raise HTTPException(status_code=422, detail=result.error_reason)
            raise HTTPException(
                status_code=500,
                detail=result.error_reason or "Failed to stage submission",
            )

        enqueue_failed = _enqueue_grading(
            pool,
            result.submission_id,
            task,
            sub_dir,
            active_settings,
            storage,
        )
        if enqueue_failed is not None:
            raise HTTPException(
                status_code=500,
                detail=enqueue_failed.error_reason or "Failed to enqueue grading task",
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


app = create_app()
