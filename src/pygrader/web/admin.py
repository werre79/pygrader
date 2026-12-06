"""Teacher (admin) area: password login, signed session, CSRF and task management pages."""

from __future__ import annotations

import hmac
import os
import secrets
import time
from typing import cast

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData

from pygrader.config import Settings
from pygrader.task_store import TaskStore

SESSION_COOKIE = "pygrader_session"
SECRET_KEY_FILE = ".secret_key"
LOGIN_FAILURE_DELAY_S = 1.0
_CSRF_KEY = "csrf"
_ADMIN_KEY = "admin"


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


def _ensure_enabled(request: Request) -> None:
    if _settings(request).admin_password is None:
        raise AdminDisabled


def require_admin(request: Request) -> None:
    """Raise :class:`LoginRequired` unless the session belongs to the logged-in teacher."""
    _ensure_enabled(request)
    if request.session.get(_ADMIN_KEY) is not True:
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


def build_admin_router(templates: Jinja2Templates) -> APIRouter:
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
            await run_in_threadpool(time.sleep, LOGIN_FAILURE_DELAY_S)
            return render(
                request, "admin/login.html", {"next": next_path, "error": "Невірний пароль"}, 401
            )
        request.session.clear()
        request.session[_ADMIN_KEY] = True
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

    return router

