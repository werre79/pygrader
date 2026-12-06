from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_web import _DeferredExecutor, _healthy, _make_settings

from pygrader.storage import SubmissionStorage
from pygrader.web import admin as admin_mod
from pygrader.web.app import create_app

PASSWORD = "s3cret"
_CSRF_RE = re.compile(r'name="csrf_token" value="([^"]+)"')


def _start(settings, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, _DeferredExecutor]:
    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr("pygrader.web.app.check_docker_health", _healthy)
    executor = _DeferredExecutor()
    return TestClient(create_app(settings=settings, executor=executor)), executor


@pytest.fixture
def admin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    settings = replace(_make_settings(tmp_path), admin_password=PASSWORD, secret_key="k" * 32)
    monkeypatch.setattr(admin_mod.time, "sleep", lambda _s: None)
    client, executor = _start(settings, monkeypatch)
    with client:
        yield SimpleNamespace(
            client=client,
            executor=executor,
            settings=settings,
            storage=SubmissionStorage(settings.db_path),
            monkeypatch=monkeypatch,
        )


def csrf_from(html: str) -> str:
    match = _CSRF_RE.search(html)
    assert match, "no csrf_token field on page"
    return match.group(1)


def login(client: TestClient, password: str = PASSWORD) -> str:
    """Log in and return the session's CSRF token."""
    token = csrf_from(client.get("/admin/login").text)
    resp = client.post(
        "/admin/login",
        data={"password": password, "csrf_token": token},
        follow_redirects=False,
    )
    assert resp.status_code == 303, resp.text
    return csrf_from(client.get("/admin").text)


def test_admin_disabled_without_password(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _start(_make_settings(tmp_path), monkeypatch)
    with client:
        for path in ("/admin", "/admin/login"):
            resp = client.get(path)
            assert resp.status_code == 404
            assert "PYGRADER_ADMIN_PASSWORD" in resp.text


@pytest.mark.parametrize(
    "path",
    ["/admin"],
)
def test_admin_pages_require_login(admin: SimpleNamespace, path: str) -> None:
    resp = admin.client.get(path, follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"].startswith("/admin/login")


def test_login_wrong_password_is_rejected(admin: SimpleNamespace) -> None:
    slept: list[float] = []
    admin.monkeypatch.setattr(admin_mod.time, "sleep", slept.append)
    token = csrf_from(admin.client.get("/admin/login").text)
    resp = admin.client.post("/admin/login", data={"password": "nope", "csrf_token": token})
    assert resp.status_code == 401
    assert "Невірний пароль" in resp.text
    assert slept
    assert admin.client.get("/admin", follow_redirects=False).status_code == 303


def test_login_success_and_logout(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    page = admin.client.get("/admin")
    assert page.status_code == 200
    assert "task_01_grade_stats" in page.text
    resp = admin.client.post("/admin/logout", data={"csrf_token": token}, follow_redirects=False)
    assert resp.status_code == 303
    assert admin.client.get("/admin", follow_redirects=False).status_code == 303


def test_post_without_or_with_wrong_csrf_is_403(admin: SimpleNamespace) -> None:
    login(admin.client)
    assert admin.client.post("/admin/logout", data={}).status_code == 403
    assert admin.client.post("/admin/logout", data={"csrf_token": "forged"}).status_code == 403
    assert admin.client.get("/admin", follow_redirects=False).status_code == 200


def test_login_without_csrf_is_403(admin: SimpleNamespace) -> None:
    admin.client.get("/admin/login")
    assert admin.client.post("/admin/login", data={"password": PASSWORD}).status_code == 403


def test_secret_key_file_created_with_0600_and_reused(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    first = admin_mod.load_or_create_secret(settings)
    second = admin_mod.load_or_create_secret(settings)
    key_file = settings.data_dir / ".secret_key"
    assert first == second and len(first) >= 32
    assert key_file.stat().st_mode & 0o777 == 0o600
    assert admin_mod.load_or_create_secret(replace(settings, secret_key="env-key")) == "env-key"


def test_session_cookie_is_httponly_and_samesite_lax(admin: SimpleNamespace) -> None:
    resp = admin.client.get("/admin/login")
    cookie = resp.headers["set-cookie"].lower()
    assert "pygrader_session=" in cookie
    assert "httponly" in cookie
    assert "samesite=lax" in cookie


def test_nav_links_to_teacher_area(admin: SimpleNamespace) -> None:
    assert 'href="/admin"' in admin.client.get("/").text
