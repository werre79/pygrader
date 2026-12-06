"""Live Docker: a teacher creates a task over HTTP, trial-runs it, publishes it, a student is graded."""

from __future__ import annotations

import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_admin import PASSWORD, csrf_from, files, login, task_form
from test_web import _make_settings

from pygrader.storage import SubmissionStorage
from pygrader.web.app import create_app

pytestmark = pytest.mark.integration


def _managed_containers() -> list[str]:
    out = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "label=pygrader.managed=1"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.split()


def _wait_for(predicate, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.5)
    raise AssertionError("timed out waiting for grading")


def test_live_trial_and_student_submission_on_web_task(tmp_path: Path) -> None:
    assert _managed_containers() == []
    settings = replace(_make_settings(tmp_path), admin_password=PASSWORD, secret_key="k" * 32)
    with TestClient(create_app(settings=settings)) as client:
        token = login(client)
        resp = client.post("/admin/tasks/new", data=task_form(token), files=files(), follow_redirects=False)
        assert resp.status_code == 303, resp.text
        assert client.post(
            "/admin/tasks/demo_sum/versions/1/trial", data={"csrf_token": token}, follow_redirects=False
        ).status_code == 303

        version_url = "/admin/tasks/demo_sum/versions/1"
        _wait_for(lambda: 'http-equiv="refresh"' not in client.get(version_url).text)
        page = client.get(version_url).text
        assert "PASSED" in page and "100.00 / 100" in page, page
        assert csrf_from(page)
        resp = client.post(
            "/admin/tasks/demo_sum/versions/1/publish", data={"csrf_token": token}, follow_redirects=False
        )
        assert resp.status_code == 303

        wrong = "def add(a, b):\n    return a - b\n"
        resp = client.post(
            "/tasks/demo_sum/submit",
            data={"student_name": "Студент", "code_text": wrong},
            follow_redirects=False,
        )
        assert resp.status_code == 303
        sub_id = resp.headers["location"].rsplit("/", 1)[1]
        storage = SubmissionStorage(settings.db_path)
        _wait_for(lambda: storage.get_submission(sub_id).status not in ("PENDING", "RUNNING"))  # type: ignore[union-attr]
        result = storage.get_submission(sub_id)
        assert result is not None
        assert result.status in ("PARTIAL", "FAILED"), result
        assert result.task_version == 1
        assert result.hidden_suite is not None and result.hidden_suite.total == 1
    assert _managed_containers() == []
