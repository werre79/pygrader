"""Teacher (admin) area: password login, signed session, CSRF and task management pages."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile

from pygrader.config import Settings
from pygrader.libraries import LIBRARIES
from pygrader.models import TaskSpec
from pygrader.random_data import EXAMPLES, MAX_CHECKS
from pygrader.task_store import (
    ResolvedTask,
    TaskExistsError,
    TaskStore,
    VersionConflictError,
)
from pygrader.task_validation import (
    FORM_BOUNDS,
    MAX_SUITE_FILES,
    build_spec,
    form_libraries,
    validate_random,
    validate_reference,
    validate_suite,
)
from pygrader.tasks import InfraConfigError, TaskNotFoundError
from pygrader.web.middleware import MAX_HTTP_BODY_BYTES

SESSION_COOKIE = "pygrader_session"
SECRET_KEY_FILE = ".secret_key"
LOGIN_FAILURE_DELAY_S = 1.0
_CSRF_KEY = "csrf"
_ADMIN_KEY = "admin"
_PASSWORD_TAG_KEY = "pw"


class AdminDisabled(Exception):
    """``PYGRADER_ADMIN_PASSWORD`` is not set: the admin area does not exist."""


class LoginRequired(Exception):
    """Request to an admin page without a logged-in session."""

    def __init__(self, next_path: str) -> None:
        super().__init__(next_path)
        self.next_path = next_path


class CsrfFailed(Exception):
    """Admin POST without a matching CSRF token."""


def load_or_create_secret(settings: Settings) -> str:
    """Session signing key: ``settings.secret_key``, else a random key kept in ``data/.secret_key``."""
    if settings.secret_key:
        return settings.secret_key
    key_file = settings.data_dir / SECRET_KEY_FILE
    if key_file.is_file():
        return key_file.read_text(encoding="utf-8").strip()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(48)
    fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(key)
    return key


def _settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def store_for(request: Request) -> TaskStore:
    return TaskStore.from_settings(_settings(request))


def _password_tag(settings: Settings) -> str:
    """Keyed fingerprint of the current password: changing the password ends old sessions.

    HMAC with the session secret, so the readable (signed, not encrypted) cookie never carries
    a crackable password hash.
    """
    key = load_or_create_secret(settings).encode("utf-8")
    return hmac.new(key, (settings.admin_password or "").encode("utf-8"), hashlib.sha256).hexdigest()


def _ensure_enabled(request: Request) -> None:
    if _settings(request).admin_password is None:
        raise AdminDisabled


def require_admin(request: Request) -> None:
    """Raise :class:`LoginRequired` unless the session belongs to the logged-in teacher."""
    _ensure_enabled(request)
    tag = request.session.get(_PASSWORD_TAG_KEY)
    if (
        request.session.get(_ADMIN_KEY) is not True
        or not isinstance(tag, str)
        or not hmac.compare_digest(tag, _password_tag(_settings(request)))
    ):
        raise LoginRequired(request.url.path)


def csrf_token(request: Request) -> str:
    token = request.session.get(_CSRF_KEY)
    if not isinstance(token, str):
        token = secrets.token_urlsafe(32)
        request.session[_CSRF_KEY] = token
    return token


def check_csrf(request: Request, form: FormData) -> None:
    sent = form.get("csrf_token")
    expected = request.session.get(_CSRF_KEY)
    if not (isinstance(sent, str) and isinstance(expected, str)):
        raise CsrfFailed
    if not hmac.compare_digest(sent.encode(), expected.encode()):
        raise CsrfFailed


def _safe_next(raw: object) -> str:
    # Only local admin paths: never an open redirect to another host.
    if isinstance(raw, str) and raw.startswith("/admin") and not raw.startswith("//"):
        return raw
    return "/admin"


# --- task form helpers -----------------------------------------------------------------

TaskFiles = dict[str, bytes]


@dataclass(slots=True)
class SubmittedTaskForm:
    """Text fields plus uploads; ``None`` for a file group means "nothing uploaded"."""

    fields: dict[str, str]
    visible: TaskFiles | None
    hidden: TaskFiles | None
    reference: tuple[str, bytes] | None


async def _uploads(form: FormData, key: str) -> TaskFiles | None:
    files: TaskFiles = {}
    for item in form.getlist(key):
        if isinstance(item, UploadFile) and item.filename:
            files[item.filename] = await item.read()
    return files or None


async def read_task_form(request: Request) -> SubmittedTaskForm:
    async with request.form(max_files=2 * MAX_SUITE_FILES + 1, max_part_size=MAX_HTTP_BODY_BYTES) as form:
        check_csrf(request, form)
        fields = {k: v for k, v in form.multi_items() if isinstance(v, str)}
        visible = await _uploads(form, "tests_visible")
        hidden = await _uploads(form, "tests_hidden")
        reference_files = await _uploads(form, "reference")
    reference = next(iter(reference_files.items())) if reference_files else None
    return SubmittedTaskForm(fields, visible, hidden, reference)


def fields_from_spec(spec: TaskSpec) -> dict[str, str]:
    rules = spec.ruff_rules
    return {
        "title": spec.title,
        "description": spec.description,
        "entry_file": spec.entry_file,
        "weight_visible": f"{spec.weights.visible_tests:g}",
        "weight_hidden": f"{spec.weights.hidden_tests:g}",
        "weight_static": f"{spec.weights.static_analysis:g}",
        "random_data": spec.random_data,
        "weight_random": f"{spec.weights.random_data:g}",
        "timeout_s": str(spec.limits.timeout_s),
        "memory_mb": str(spec.limits.memory_mb),
        "cpus": f"{spec.limits.cpus:g}",
        "pids_limit": str(spec.limits.pids_limit),
        **{f"library_{name}": "on" for name in spec.libraries},
        "ruff_select": ", ".join(rules.select),
        "ruff_banned_apis": ", ".join(rules.banned_apis),
        "ruff_block_codes": ", ".join(rules.block_codes),
        "ruff_max_complexity": str(rules.max_complexity),
        "ruff_penalty": f"{rules.penalty_per_issue:g}",
        "ruff_block_on_violation": "on" if rules.block_on_violation else "",
    }


def default_fields() -> dict[str, str]:
    return fields_from_spec(
        TaskSpec(id="new", title="", description="", entry_file="solution.py")
    )


def _validate_draft(
    submitted: SubmittedTaskForm,
    task_id: str,
    *,
    visible: TaskFiles,
    hidden: TaskFiles,
    reference: tuple[str, bytes] | None,
) -> tuple[TaskSpec | None, list[str]]:
    spec, errors = build_spec(submitted.fields, task_id)
    libraries = form_libraries(submitted.fields)
    errors += validate_suite(visible, "Видимі тести", libraries)
    errors += validate_suite(hidden, "Приховані тести", libraries)
    if reference is None:
        errors.append("Еталонний розв'язок: завантажте файл (потрібен для пробного запуску)")
    elif spec is not None:
        refused = validate_reference(reference[0], reference[1], spec.entry_file)
        errors += refused
        if spec.random_data and not refused:
            errors += validate_random(spec.random_data, reference, spec.entry_file, spec.libraries)
    return (spec if not errors else None), errors


def _file_view(files: TaskFiles) -> list[tuple[str, str]]:
    out = []
    for name, data in files.items():
        if name.endswith((".py", ".txt", ".csv", ".json", ".md", ".ini", ".cfg")):
            out.append((name, data.decode("utf-8", errors="replace")))
        else:
            out.append((name, f"(двійковий файл, {len(data)} байт)"))
    return out


def build_admin_router(
    templates: Jinja2Templates,
    version_context: Callable[[Request, str, int], dict[str, object]] = lambda *_a: {},
) -> APIRouter:
    """Admin routes; ``version_context`` adds trial-run details to the version page."""
    router = APIRouter()

    def render(request: Request, name: str, context: dict[str, object], status: int = 200) -> HTMLResponse:
        base: dict[str, object] = {"active_nav": "admin", "csrf_token": csrf_token(request)}
        return templates.TemplateResponse(
            request=request, name=name, context={**base, **context}, status_code=status
        )

    @router.get("/admin/login", response_class=HTMLResponse)
    def login_form(request: Request, next: str = "/admin") -> HTMLResponse:
        _ensure_enabled(request)
        return render(request, "admin/login.html", {"next": _safe_next(next), "error": None})

    @router.post("/admin/login")
    async def login(request: Request) -> Response:
        _ensure_enabled(request)
        async with request.form() as form:
            check_csrf(request, form)
            password = form.get("password")
            next_path = _safe_next(form.get("next"))
        expected = _settings(request).admin_password or ""
        if not (
            isinstance(password, str)
            and hmac.compare_digest(password.encode("utf-8"), expected.encode("utf-8"))
        ):
            # Async wait: never parks a shared worker thread (which would stall student pages).
            await asyncio.sleep(LOGIN_FAILURE_DELAY_S)
            return render(
                request, "admin/login.html", {"next": next_path, "error": "Невірний пароль"}, 401
            )
        request.session.clear()
        request.session[_ADMIN_KEY] = True
        request.session[_PASSWORD_TAG_KEY] = _password_tag(_settings(request))
        request.session[_CSRF_KEY] = secrets.token_urlsafe(32)
        return RedirectResponse(next_path, status_code=303)

    @router.post("/admin/logout")
    async def logout(request: Request) -> Response:
        require_admin(request)
        async with request.form() as form:
            check_csrf(request, form)
        request.session.clear()
        return RedirectResponse("/", status_code=303)

    @router.get("/admin", response_class=HTMLResponse)
    def admin_index(request: Request) -> HTMLResponse:
        require_admin(request)
        rows, errors = store_for(request).list_all()
        return render(request, "admin/index.html", {"rows": rows, "errors": errors})

    def message(request: Request, title: str, text: str, status: int) -> HTMLResponse:
        return render(request, "admin/message.html", {"title": title, "text": text}, status)

    def form_page(
        request: Request,
        *,
        mode: str,
        task_id: str,
        fields: dict[str, str],
        errors: list[str],
        status: int = 200,
        base_version: int | None = None,
        copy_from: str = "",
        current: ResolvedTask | None = None,
    ) -> HTMLResponse:
        store = store_for(request)
        current_files = None
        if current is not None:
            ref = store.reference_file(current)
            current_files = {
                "visible": list(store.suite_files(current, "tests_visible")),
                "hidden": list(store.suite_files(current, "tests_hidden")),
                "reference": ref[0] if ref else None,
            }
        return render(
            request,
            "admin/task_form.html",
            {
                "mode": mode,
                "task_id": task_id,
                "fields": fields,
                "errors": errors,
                "base_version": base_version,
                "copy_from": copy_from,
                "current_files": current_files,
                "max_body_mb": MAX_HTTP_BODY_BYTES // (1024 * 1024),
                "bounds": FORM_BOUNDS,
                "libraries": LIBRARIES,
                "max_checks": MAX_CHECKS,
                "max_examples": EXAMPLES,
            },
            status,
        )

    def copy_source(store: TaskStore, task_id: str) -> ResolvedTask | None:
        if not task_id:
            return None
        try:
            if store.is_builtin(task_id):
                return store.resolve_published(task_id)
            return store.resolve_version(task_id, store.read_meta(task_id).latest_version)
        except (TaskNotFoundError, InfraConfigError):
            return None

    @router.get("/admin/tasks/new", response_class=HTMLResponse)
    def new_task_form(request: Request, copy_from: str = "") -> HTMLResponse:
        require_admin(request)
        source = copy_source(store_for(request), copy_from)
        fields = fields_from_spec(source.spec) if source else default_fields()
        return form_page(
            request,
            mode="new",
            task_id="",
            fields=fields,
            errors=[],
            copy_from=source.spec.id if source else "",
            current=source,
        )

    @router.post("/admin/tasks/new")
    async def create_task(request: Request) -> Response:
        require_admin(request)
        submitted = await read_task_form(request)
        store = store_for(request)
        task_id = submitted.fields.get("task_id", "").strip()
        source = copy_source(store, submitted.fields.get("copy_from", "").strip())
        visible = submitted.visible or (store.suite_files(source, "tests_visible") if source else {})
        hidden = submitted.hidden or (store.suite_files(source, "tests_hidden") if source else {})
        reference = submitted.reference or (store.reference_file(source) if source else None)
        spec, errors = _validate_draft(
            submitted, task_id, visible=visible, hidden=hidden, reference=reference
        )
        if task_id and store.is_id_taken(task_id):
            errors.insert(0, f"Завдання з ідентифікатором «{task_id}» вже існує — оберіть інший")
        version = None
        if not errors and spec is not None and reference is not None:
            try:
                version = await run_in_threadpool(
                    store.create_version,
                    task_id,
                    spec,
                    visible=visible,
                    hidden=hidden,
                    reference=reference,
                    base_version=None,
                )
            except TaskExistsError:
                errors.append(f"Завдання з ідентифікатором «{task_id}» вже існує — оберіть інший")
        if version is None:
            return form_page(
                request,
                mode="new",
                task_id=task_id,
                fields=submitted.fields,
                errors=errors,
                status=422,
                copy_from=source.spec.id if source else "",
                current=source,
            )
        return RedirectResponse(f"/admin/tasks/{task_id}/versions/{version}", status_code=303)

    def latest_web_version(request: Request, task_id: str) -> ResolvedTask | HTMLResponse:
        store = store_for(request)
        if store.is_builtin(task_id):
            return message(
                request,
                "Вбудовану задачу не можна редагувати",
                "Вбудовані задачі зберігаються в теці tasks/ репозиторію. "
                "Створіть копію на сторінці викладача й редагуйте її.",
                404,
            )
        try:
            return store.resolve_version(task_id, store.read_meta(task_id).latest_version)
        except (TaskNotFoundError, InfraConfigError) as exc:
            return message(request, "Завдання не знайдено", str(exc), 404)

    @router.get("/admin/tasks/{task_id}/edit", response_class=HTMLResponse)
    def edit_task_form(request: Request, task_id: str) -> HTMLResponse:
        require_admin(request)
        latest = latest_web_version(request, task_id)
        if isinstance(latest, HTMLResponse):
            return latest
        return form_page(
            request,
            mode="edit",
            task_id=task_id,
            fields=fields_from_spec(latest.spec),
            errors=[],
            base_version=latest.version,
            current=latest,
        )

    @router.post("/admin/tasks/{task_id}/edit")
    async def edit_task(request: Request, task_id: str) -> Response:
        require_admin(request)
        submitted = await read_task_form(request)
        latest = latest_web_version(request, task_id)
        if isinstance(latest, HTMLResponse):
            return latest
        store = store_for(request)
        try:
            base_version = int(submitted.fields.get("base_version", ""))
        except ValueError:
            base_version = -1
        visible = submitted.visible or store.suite_files(latest, "tests_visible")
        hidden = submitted.hidden or store.suite_files(latest, "tests_hidden")
        reference = submitted.reference or store.reference_file(latest)
        spec, errors = _validate_draft(
            submitted, task_id, visible=visible, hidden=hidden, reference=reference
        )
        status = 422
        version = None
        if not errors and spec is not None and reference is not None:
            try:
                version = await run_in_threadpool(
                    store.create_version,
                    task_id,
                    spec,
                    visible=visible,
                    hidden=hidden,
                    reference=reference,
                    base_version=base_version,
                )
            except VersionConflictError:
                status = 409
                errors.append("Завдання вже змінено в іншому вікні — відкрийте форму заново")
        if version is None:
            return form_page(
                request,
                mode="edit",
                task_id=task_id,
                fields=submitted.fields,
                errors=errors,
                status=status,
                # Echo the version the form was opened on, so a stale form still conflicts.
                base_version=base_version if base_version > 0 else latest.version,
                current=latest,
            )
        return RedirectResponse(f"/admin/tasks/{task_id}/versions/{version}", status_code=303)

    @router.get("/admin/tasks/{task_id}/versions/{version}", response_class=HTMLResponse)
    def version_page(request: Request, task_id: str, version: int) -> HTMLResponse:
        require_admin(request)
        store = store_for(request)
        try:
            resolved = store.resolve_version(task_id, version)
            meta = store.read_meta(task_id)
        except (TaskNotFoundError, InfraConfigError) as exc:
            return message(request, "Версію не знайдено", str(exc), 404)
        reference = store.reference_file(resolved)
        return render(
            request,
            "admin/version.html",
            {
                "task": resolved.spec,
                "version": version,
                "meta": meta,
                "visible_files": _file_view(store.suite_files(resolved, "tests_visible")),
                "hidden_files": _file_view(store.suite_files(resolved, "tests_hidden")),
                "reference_files": _file_view(dict([reference])) if reference else [],
                **version_context(request, task_id, version),
            },
        )

    async def set_hidden(request: Request, task_id: str, hidden: bool) -> Response:
        require_admin(request)
        async with request.form() as form:
            check_csrf(request, form)
        try:
            await run_in_threadpool(store_for(request).set_hidden, task_id, hidden)
        except (TaskNotFoundError, InfraConfigError) as exc:
            return message(request, "Завдання не знайдено", str(exc), 404)
        return RedirectResponse("/admin", status_code=303)

    @router.post("/admin/tasks/{task_id}/hide")
    async def hide_task(request: Request, task_id: str) -> Response:
        return await set_hidden(request, task_id, True)

    @router.post("/admin/tasks/{task_id}/unhide")
    async def unhide_task(request: Request, task_id: str) -> Response:
        return await set_hidden(request, task_id, False)

    return router

