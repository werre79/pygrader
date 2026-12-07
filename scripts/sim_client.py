"""HTTP helpers for the course-day simulation: student submissions, polling, teacher admin.

Every wait here has a bound: ``submit_with_retry`` gives up after ``max_retries`` 503 answers
and ``poll_until_terminal`` / ``admin_wait_trial`` stop at a deadline, so a stuck server shows
up as a recorded mismatch instead of a hanging run.
"""

from __future__ import annotations

import base64
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx2 as httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from corpus_cases import Case, case_payload

__all__ = [
    "TERMINAL_WAIT_STATUSES",
    "Case",
    "Outcome",
    "SimulationError",
    "admin_create_task",
    "admin_login",
    "admin_publish",
    "admin_trial",
    "admin_wait_trial",
    "html_submission_id",
    "poll_until_terminal",
    "submit_api",
    "submit_html",
    "submit_with_retry",
]

TERMINAL_WAIT_STATUSES = frozenset({"PENDING", "RUNNING"})
_CSRF_RE = re.compile(r'name="csrf_token" value="([^"]+)"')
_VERSION_RE = re.compile(r"/admin/tasks/[^/]+/versions/(\d+)$")
_REFRESH_MARK = 'http-equiv="refresh"'
_DEFAULT_RETRY_AFTER_S = 30


class SimulationError(RuntimeError):
    """The server answered in a way the simulation cannot continue from."""


@dataclass
class Outcome:
    """One observed submission, as the report records it."""

    case_id: str
    channel: Literal["api", "html"]
    submission_id: str | None
    http_status: int
    status: str | None
    score: float | None
    latency_s: float
    retries_503: int
    body_text: str
    error: str | None
    # Seconds from the first submit attempt (before any 503 pause) to the terminal status;
    # ``latency_s`` starts only once the server accepted the submission.
    wait_s: float = 0.0


def submit_api(client: httpx.Client, case: Case, student: str) -> httpx.Response:
    """Submit a corpus case through ``POST /api/v1/tasks/{id}/submissions``."""
    code_text, file_name, file_bytes = case_payload(case)
    payload: dict[str, str] = {"student_name": student}
    if code_text is not None:
        payload["code_text"] = code_text
    else:
        payload["file_name"] = file_name or ""
        payload["file_base64"] = base64.b64encode(file_bytes or b"").decode("ascii")
    return client.post(f"/api/v1/tasks/{case.task_id}/submissions", json=payload)


def submit_html(client: httpx.Client, case: Case, student: str) -> httpx.Response:
    """Submit a corpus case through the student HTML form (``POST /tasks/{id}/submit``)."""
    code_text, file_name, file_bytes = case_payload(case)
    url = f"/tasks/{case.task_id}/submit"
    if code_text is not None:
        return client.post(
            url, data={"student_name": student, "code_text": code_text}, follow_redirects=False
        )
    return client.post(
        url,
        data={"student_name": student},
        files={"file": (file_name or "upload", file_bytes or b"", "application/octet-stream")},
        follow_redirects=False,
    )


def html_submission_id(resp: httpx.Response) -> str | None:
    """Submission id from the form's 303 ``Location: /submissions/{id}``, else ``None``."""
    location = resp.headers.get("location", "")
    if resp.status_code != 303 or not location.startswith("/submissions/"):
        return None
    return location.rstrip("/").rsplit("/", 1)[-1] or None


def _retry_after(resp: httpx.Response) -> int:
    try:
        return max(0, int(resp.headers.get("retry-after", "")))
    except ValueError:
        return _DEFAULT_RETRY_AFTER_S


def submit_with_retry(
    send: Callable[[], httpx.Response],
    *,
    max_retries: int = 10,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[httpx.Response, int]:
    """Call ``send``; on 503 wait ``Retry-After`` seconds and retry, at most ``max_retries`` times.

    Returns the last response and how many retries were made.
    """
    resp = send()
    retries = 0
    while resp.status_code == 503 and retries < max_retries:
        sleep(_retry_after(resp))
        retries += 1
        resp = send()
    return resp, retries


def poll_until_terminal(
    client: httpx.Client,
    submission_id: str,
    *,
    timeout_s: float,
    interval_s: float = 0.5,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any] | None:
    """GET the submission until its status leaves PENDING/RUNNING; ``None`` at the deadline."""
    deadline = clock() + timeout_s
    while True:
        resp = client.get(f"/api/v1/submissions/{submission_id}")
        if resp.status_code == 200:
            data = resp.json()
            if data.get("status") not in TERMINAL_WAIT_STATUSES:
                return data
        if clock() >= deadline:
            return None
        sleep(interval_s)


def _csrf_from(html: str) -> str:
    match = _CSRF_RE.search(html)
    if match is None:
        raise SimulationError("no csrf_token field on the page")
    return match.group(1)


def admin_login(client: httpx.Client, password: str) -> str:
    """Log the teacher in and return the session's CSRF token (it changes at login)."""
    token = _csrf_from(client.get("/admin/login").text)
    resp = client.post(
        "/admin/login",
        data={"password": password, "csrf_token": token},
        follow_redirects=False,
    )
    if resp.status_code != 303:
        raise SimulationError(f"admin login failed: HTTP {resp.status_code}")
    return _csrf_from(client.get("/admin").text)


def admin_create_task(
    client: httpx.Client,
    token: str,
    *,
    task_id: str,
    form: dict[str, str],
    files: list[tuple[str, tuple[str, bytes, str]]],
    base_version: int | None,
) -> int:
    """Create a task (``base_version is None``) or a new version of it; return the version."""
    data = {**form, "csrf_token": token, "task_id": task_id}
    if base_version is None:
        url = "/admin/tasks/new"
    else:
        url = f"/admin/tasks/{task_id}/edit"
        data["base_version"] = str(base_version)
    resp = client.post(url, data=data, files=files, follow_redirects=False)
    match = _VERSION_RE.search(resp.headers.get("location", ""))
    if resp.status_code != 303 or match is None:
        raise SimulationError(f"saving task {task_id} failed: HTTP {resp.status_code}")
    return int(match.group(1))


def admin_trial(client: httpx.Client, token: str, task_id: str, version: int) -> None:
    """Start the reference-solution trial run of a task version."""
    resp = client.post(
        f"/admin/tasks/{task_id}/versions/{version}/trial",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    if resp.status_code != 303:
        raise SimulationError(f"trial of {task_id} v{version} failed: HTTP {resp.status_code}")


def admin_wait_trial(
    client: httpx.Client,
    task_id: str,
    version: int,
    timeout_s: float,
    *,
    interval_s: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Return the version page HTML once the trial is finished (no auto-refresh tag)."""
    deadline = clock() + timeout_s
    while True:
        page = client.get(f"/admin/tasks/{task_id}/versions/{version}").text
        if _REFRESH_MARK not in page:
            return page
        if clock() >= deadline:
            raise TimeoutError(f"trial of {task_id} v{version} still running after {timeout_s} s")
        sleep(interval_s)


def admin_publish(client: httpx.Client, token: str, task_id: str, version: int) -> int:
    """Try to publish a version; returns the HTTP status (303 published, 409 refused)."""
    resp = client.post(
        f"/admin/tasks/{task_id}/versions/{version}/publish",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    return resp.status_code
