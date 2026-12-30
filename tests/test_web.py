from __future__ import annotations

import asyncio
import html
import io
import json
import re
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient

from pygrader.cli import _format_check_report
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
from pygrader.sandbox import DockerHealth
from pygrader.storage import INTERRUPTED_REASON, SubmissionStorage
from pygrader.task_store import ResolvedTask, TaskStore, write_random
from pygrader.tasks import InfraConfigError
from pygrader.web.app import create_app
from pygrader.web.middleware import MaxBodySizeMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def plain(page: str) -> str:
    """The text of a page as a reader sees it, in one line."""
    text = " ".join(html.unescape(re.sub(r"<[^>]*>", " ", page)).split())
    return re.sub(r"(?<=\() | (?=[,.:;)]+(?: |$))", "", text)  # around a link in brackets or before a comma


class _DeferredExecutor(Executor):
    """Test executor capturing submitted callables so PENDING state can be inspected deterministically."""

    def __init__(self) -> None:
        self.pending_jobs: list[tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]] = []

    def submit(
        self,
        fn: Callable[..., Any],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Future[Any]:
        self.pending_jobs.append((fn, args, kwargs))
        future: Future[Any] = Future()
        future.set_result(None)
        return future

    def run_all(self) -> None:
        while self.pending_jobs:
            fn, args, kwargs = self.pending_jobs.pop(0)
            fn(*args, **kwargs)


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        base_dir=PROJECT_ROOT,
        tasks_dir=PROJECT_ROOT / "tasks",
        data_dir=data_dir,
        db_path=data_dir / "pygrader.db",
        runs_dir=data_dir / "runs",
        ruff_bin=resolve_ruff_bin(),
        max_workers=1,
    )


def _seed_result(
    storage: SubmissionStorage,
    submission_id: str,
    *,
    task_id: str = "task_01_grade_stats",
    student_name: str = "Тестовий Студент",
    status: str = "PENDING",
    score: float | None = None,
    created_at: str = "2026-12-03T12:00:00+02:00",
) -> None:
    storage.save_result(
        GradingResult(
            submission_id=submission_id,
            task_id=task_id,
            student_name=student_name,
            filename="solution.py",
            created_at=created_at,
            duration_ms=0,
            status=status,  # type: ignore[arg-type]
            score=score,
            max_score=100.0,
        )
    )


def test_lifespan_recovers_stuck_jobs_and_cleans_web_containers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()
    running_id = "11111111-1111-4111-8111-111111111111"
    pending_id = "22222222-2222-4222-8222-222222222222"
    _seed_result(storage, running_id, status="RUNNING", score=None)
    _seed_result(storage, pending_id, status="PENDING", score=None)

    cleanup_calls: list[tuple[str, str]] = []

    def fake_cleanup(docker_bin: str = "docker", owner: str = "web") -> int:
        cleanup_calls.append((docker_bin, owner))
        return 1

    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", fake_cleanup)
    monkeypatch.setattr(
        "pygrader.web.app.check_docker_health",
        lambda _bin, _img: DockerHealth(available=True, image_present=True, cgroup_version="2"),
    )

    app = create_app(settings=settings, executor=_DeferredExecutor())
    with TestClient(app) as client:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        assert resp.json()["docker_available"] is True

        page = client.get(f"/submissions/{running_id}")
        assert page.status_code == 200
        assert "INFRA_ERROR" in page.text
        assert '<meta http-equiv="refresh"' not in page.text

    assert cleanup_calls == [(settings.docker_bin, "web")]
    for sub_id in (running_id, pending_id):
        recovered = storage.get_submission(sub_id)
        assert recovered is not None
        assert recovered.status == "INFRA_ERROR"
        assert recovered.score is None
        assert recovered.breakdown is None
        assert recovered.error_reason == INTERRUPTED_REASON


def test_lifespan_cleans_orphan_run_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_cleanup_run_dirs(*args: Any, **kwargs: Any) -> int:
        calls.append((args, kwargs))
        return 0

    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_run_dirs", fake_cleanup_run_dirs)
    monkeypatch.setattr("pygrader.web.app.check_docker_health", _healthy)

    app = create_app(settings=settings, executor=_DeferredExecutor())
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200

    assert calls == [((), {})]


@pytest.fixture
def web(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """A started app with healthy fake Docker and a deferred (manually drained) executor."""
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr("pygrader.web.app.check_docker_health", _healthy)
    executor = _DeferredExecutor()
    app = create_app(settings=settings, executor=executor)
    with TestClient(app) as client:
        yield SimpleNamespace(
            app=app,
            client=client,
            executor=executor,
            settings=settings,
            storage=SubmissionStorage(settings.db_path),
        )


def _fake_sandbox_all_pass(
    submission_dir: Path,
    tests_dir: Path,
    limits: Any,
    image: str,
    *,
    include_cases: bool = True,
    owner: str = "web",
    docker_bin: str = "docker",
    contract: dict[str, Any] | None = None,
    libraries: tuple[str, ...] = (),
) -> tuple[VisibleSuiteResult | HiddenSuiteResult, str | None]:
    if include_cases:
        return (
            VisibleSuiteResult(
                verdict="OK",
                duration_ms=42,
                passed=3,
                total=3,
                cases=[
                    CaseResult(name="test_visible_basic", status="passed", duration_ms=10),
                    CaseResult(name="test_visible_empty", status="passed", duration_ms=11),
                    CaseResult(name="test_visible_bounds", status="passed", duration_ms=12),
                ],
            ),
            None,
        )
    return (HiddenSuiteResult(verdict="OK", duration_ms=39, passed=3, total=3), None)


def test_index_lists_tasks_without_grading_details(web: SimpleNamespace) -> None:
    index_resp = web.client.get("/")
    assert index_resp.status_code == 200
    assert "task_01_grade_stats" in index_resp.text
    assert "task_02_mini_package" in index_resp.text
    assert "Один файл .py" in index_resp.text
    assert "Архів .zip" in index_resp.text
    assert "Відкрити задачу" in index_resp.text
    # Simplified index: grading rules and sandbox limits live on the task page only
    assert "Ліміти пісочниці" not in index_resp.text
    assert "Оцінювання (100 б.)" not in index_resp.text


def test_task_page_shows_submit_form_and_grading_rules(web: SimpleNamespace) -> None:
    task_resp = web.client.get("/tasks/task_01_grade_stats")
    assert task_resp.status_code == 200
    assert "/tasks/task_01_grade_stats/submit" in task_resp.text
    assert "solution.py" in task_resp.text
    assert "Вставте код" in task_resp.text
    assert "Або завантажте файл" in task_resp.text
    assert "Як оцінюється" in task_resp.text
    assert ">Перевірити</button>" in task_resp.text
    assert "2А." not in task_resp.text


@pytest.mark.parametrize(
    "path",
    ["/tasks/unknown", "/submissions/not-a-uuid", "/api/v1/submissions/not-a-uuid/download"],
)
def test_unknown_task_or_submission_is_404(web: SimpleNamespace, path: str) -> None:
    assert web.client.get(path).status_code == 404


@pytest.mark.parametrize(
    ("student_name", "code_text"),
    [
        ("Олена Коваль", "   "),
        ("Олена Коваль", "x = 1\n" * 100_000),  # ~600 KB > 512 KB, under the 3 MB HTTP limit
        ("А" * 121, "def summarize_grades(grades):\n    return {}\n"),
    ],
    ids=["blank-code", "code-over-512KB", "name-over-120-chars"],
)
def test_html_invalid_submission_redirects_to_final_invalid_report(
    web: SimpleNamespace, student_name: str, code_text: str
) -> None:
    resp = web.client.post(
        "/tasks/task_01_grade_stats/submit",
        data={"student_name": student_name, "code_text": code_text},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    location = resp.headers["location"]
    assert location.startswith("/submissions/")
    page = web.client.get(location)
    assert page.status_code == 200
    assert "INVALID_SUBMISSION" in page.text
    assert "0.0" in page.text
    assert '<meta http-equiv="refresh"' not in page.text


def test_html_submit_over_http_body_limit_is_413(web: SimpleNamespace) -> None:
    over_http_limit = web.client.post(
        "/tasks/task_01_grade_stats/submit",
        data={"student_name": "Test", "code_text": "a" * (3 * 1024 * 1024 + 64)},
        follow_redirects=False,
    )
    assert over_http_limit.status_code == 413


def test_api_submission_goes_pending_to_passed_with_private_report_and_download(
    web: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pygrader.grader.run_sandboxed_pytest", _fake_sandbox_all_pass)
    client = web.client
    valid_code = (
        "def summarize_grades(grades: list[int | float]) -> dict[str, float | int]:\n"
        "    if not grades or any(g < 0 or g > 100 for g in grades):\n"
        "        raise ValueError('invalid')\n"
        "    return {\n"
        "        'count': len(grades),\n"
        "        'average': round(sum(grades) / len(grades), 2),\n"
        "        'min': min(grades),\n"
        "        'max': max(grades),\n"
        "        'passed': sum(1 for g in grades if g >= 60),\n"
        "    }\n"
    )
    api_resp = client.post(
        "/api/v1/tasks/task_01_grade_stats/submissions",
        json={"student_name": "Іван Петренко", "code_text": valid_code},
    )
    assert api_resp.status_code == 202
    api_payload = api_resp.json()
    sub_id = api_payload["submission_id"]
    assert api_resp.headers["location"] == f"/api/v1/submissions/{sub_id}"
    assert api_payload["status"] in {"PENDING", "RUNNING", "PASSED", "SYNTAX_ERROR"}

    pending_html = client.get(f"/submissions/{sub_id}")
    assert pending_html.status_code == 200
    assert '<meta http-equiv="refresh" content="2">' in pending_html.text

    web.executor.run_all()

    done_html = client.get(f"/submissions/{sub_id}")
    assert done_html.status_code == 200
    assert '<meta http-equiv="refresh"' not in done_html.text
    assert "PASSED" in done_html.text
    assert "Усі тести пройдено" in done_html.text
    assert "Спробувати ще раз" in done_html.text
    assert '<progress class="score-bar"' in done_html.text
    assert "100.00" in done_html.text
    assert "test_visible_basic" in done_html.text
    assert "3 / 3" in done_html.text
    assert "test_hidden_" not in done_html.text
    assert str(tmp_path) not in done_html.text
    assert "Traceback" not in done_html.text

    api_get = client.get(f"/api/v1/submissions/{sub_id}")
    assert api_get.status_code == 200
    parsed_report = GradingResult.model_validate(api_get.json())
    assert parsed_report.status == "PASSED"
    assert parsed_report.score == 100.0
    assert api_get.json()["hidden_suite"] == {
        "verdict": "OK",
        "duration_ms": 39,
        "passed": 3,
        "total": 3,
    }
    assert "test_hidden_" not in api_get.text
    assert str(tmp_path) not in api_get.text

    dl_resp = client.get(f"/api/v1/submissions/{sub_id}/download")
    assert dl_resp.status_code == 200
    assert "application/json" in dl_resp.headers["content-type"]
    assert f"{sub_id}.json" in dl_resp.headers["content-disposition"]
    assert GradingResult.model_validate_json(dl_resp.text).submission_id == sub_id


def test_history_filtering_pagination_and_api_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr(
        "pygrader.web.app.check_docker_health",
        lambda _bin, _img: DockerHealth(available=False, image_present=False, error="down"),
    )
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()
    _seed_result(
        storage,
        "aaaa1111-1111-4111-8111-111111111111",
        task_id="task_01_grade_stats",
        student_name="First",
        status="PASSED",
        score=100.0,
        created_at="2026-12-03T10:00:00+02:00",
    )
    _seed_result(
        storage,
        "bbbb2222-2222-4222-8222-222222222222",
        task_id="task_01_grade_stats",
        student_name="Second",
        status="PASSED",
        score=90.0,
        created_at="2026-12-03T11:00:00+02:00",
    )
    _seed_result(
        storage,
        "cccc3333-3333-4333-8333-333333333333",
        task_id="task_02_mini_package",
        student_name="Third",
        status="FAILED",
        score=10.0,
        created_at="2026-12-03T12:00:00+02:00",
    )

    app = create_app(settings=settings, executor=_DeferredExecutor())
    with TestClient(app) as client:
        page = client.get("/submissions?task_id=task_01_grade_stats&status=PASSED&limit=1&offset=1")
        assert page.status_code == 200
        assert "First" in page.text
        assert "Усі тести пройдено" in page.text
        assert "Second" not in page.text
        assert "Third" not in page.text

        tasks_api = client.get("/api/v1/tasks")
        assert tasks_api.status_code == 200
        assert len(tasks_api.json()) == 2

        assert (
            client.post(
                "/api/v1/tasks/unknown/submissions",
                json={"student_name": "X", "code_text": "x=1"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/v1/tasks/task_01_grade_stats/submissions",
                json={"student_name": " ", "code_text": "x=1"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/tasks/task_01_grade_stats/submissions",
                json={"student_name": "X", "code_text": "a" * (512 * 1024 + 1)},
            ).status_code
            == 422
        )


@pytest.mark.anyio
async def test_max_body_size_middleware_rejects_streamed_body_without_content_length(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
    app = create_app(settings=settings, executor=_DeferredExecutor())

    # Wrap via ASGI directly using httpx2 AsyncClient without a Content-Length header
    async def chunk_stream() -> Any:
        chunk = b"x" * (512 * 1024)
        for _ in range(7):  # 3.5 MB > 3 MB
            yield chunk

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/tasks/task_01_grade_stats/submit",
            content=chunk_stream(),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    assert resp.status_code == 413

    async def multipart_stream() -> Any:
        yield (
            b'--b1\r\nContent-Disposition: form-data; name="student_name"\r\n\r\n'
            b"Alice\r\n"
            b'--b1\r\nContent-Disposition: form-data; name="file"; filename="big.zip"\r\n'
            b"Content-Type: application/zip\r\n\r\n"
        )
        chunk = b"P" * (512 * 1024)
        for _ in range(7):
            yield chunk
        yield b"\r\n--b1--\r\n"

    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
        mp_resp = await client.post(
            "/tasks/task_01_grade_stats/submit",
            content=multipart_stream(),
            headers={"Content-Type": "multipart/form-data; boundary=b1"},
        )
    assert mp_resp.status_code == 413
    assert MaxBodySizeMiddleware is not None


def test_default_executor_runs_web_owner_and_oversized_upload_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr(
        "pygrader.web.app.check_docker_health",
        lambda _bin, _img: DockerHealth(available=True, image_present=True, cgroup_version="2"),
    )
    observed_owners: list[str] = []

    def fake_sandbox(
        submission_dir: Path,
        tests_dir: Path,
        limits: Any,
        image: str,
        *,
        include_cases: bool = True,
        owner: str = "web",
        docker_bin: str = "docker",
        contract: dict[str, Any] | None = None,
        libraries: tuple[str, ...] = (),
    ) -> tuple[VisibleSuiteResult | HiddenSuiteResult, str | None]:
        observed_owners.append(owner)
        if include_cases:
            return (
                VisibleSuiteResult(
                    verdict="OK",
                    duration_ms=10,
                    passed=1,
                    total=1,
                    cases=[CaseResult(name="test_one", status="passed", duration_ms=5)],
                ),
                None,
            )
        return (HiddenSuiteResult(verdict="OK", duration_ms=10, passed=1, total=1), None)

    monkeypatch.setattr("pygrader.grader.run_sandboxed_pytest", fake_sandbox)

    app = create_app(settings=settings)
    with TestClient(app) as client:
        oversized_file = b"x" * (2 * 1024 * 1024 + 128)  # > 2 MB upload limit, < 3 MB ASGI limit
        too_big = client.post(
            "/tasks/task_01_grade_stats/submit",
            data={"student_name": "Марія Іванчук"},
            files={"file": ("solution.py", oversized_file, "text/x-python")},
            follow_redirects=False,
        )
        assert too_big.status_code == 303
        too_big_page = client.get(too_big.headers["location"])
        assert too_big_page.status_code == 200
        assert "INVALID_SUBMISSION" in too_big_page.text
        assert "0.0" in too_big_page.text

        good = client.post(
            "/tasks/task_01_grade_stats/submit",
            data={"student_name": "Марія Іванчук"},
            files={
                "file": (
                    "solution.py",
                    b"def summarize_grades(grades):\n    return {'count': len(grades)}\n",
                    "text/x-python",
                )
            },
            follow_redirects=False,
        )
        assert good.status_code == 303
        sub_id = good.headers["location"].rsplit("/", 1)[-1]

    # On lifespan exit, default ThreadPoolExecutor waits for queued grading jobs to complete.
    finished = SubmissionStorage(settings.db_path).get_submission(sub_id)
    assert finished is not None
    assert finished.status == "PASSED"
    assert observed_owners == ["web", "web"]


def test_lifespan_leaves_live_cli_run_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sqlite3
    import subprocess

    settings = _make_settings(tmp_path)
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()
    cli_id = "44444444-4444-4444-8444-444444444444"
    _seed_result(storage, cli_id, status="RUNNING", score=None)
    cli_sub_dir = settings.runs_dir / cli_id / "submission"
    cli_sub_dir.mkdir(parents=True)
    (cli_sub_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
    cli_process = subprocess.Popen(["sleep", "30"])  # stands in for a running `pygrader check`
    try:
        with sqlite3.connect(settings.db_path) as conn:
            conn.execute(
                "UPDATE submissions SET owner_pid = ? WHERE id = ?", (cli_process.pid, cli_id)
            )
        app = create_app(settings=settings, executor=_DeferredExecutor())
        with TestClient(app):
            row = storage.get_submission(cli_id)
            assert row is not None and row.status == "RUNNING"
            assert (cli_sub_dir / "solution.py").is_file()
    finally:
        cli_process.kill()
        cli_process.wait()


def test_lifespan_and_enqueue_failure_keep_the_code_and_write_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()

    stuck_id = "33333333-3333-4333-8333-333333333333"
    _seed_result(storage, stuck_id, status="RUNNING", score=None)
    stuck_sub_dir = settings.runs_dir / stuck_id / "submission"
    stuck_sub_dir.mkdir(parents=True)
    (stuck_sub_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr(
        "pygrader.web.app.check_docker_health",
        lambda _bin, _img: DockerHealth(available=True, image_present=True, cgroup_version="2"),
    )

    class _FailingExecutor(Executor):
        def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
            raise RuntimeError("executor down")

    app = create_app(settings=settings, executor=_FailingExecutor())
    with TestClient(app) as client:
        # 1) Lifespan recovery must keep the code of the stuck submission and write results.json
        assert (stuck_sub_dir / "solution.py").is_file()
        assert (settings.runs_dir / stuck_id / "results.json").is_file()

        # 2) Failed executor submit must transition to INFRA_ERROR, keep the code, write results.json
        resp = client.post(
            "/tasks/task_01_grade_stats/submit",
            data={"student_name": "FailedQueue", "code_text": "x = 1\n"},
            follow_redirects=False,
        )
        assert resp.status_code == 303
        sub_id = resp.headers["location"].rsplit("/", 1)[-1]
        saved = storage.get_submission(sub_id)
        assert saved is not None and saved.status == "INFRA_ERROR"
        assert (settings.runs_dir / sub_id / "submission" / "solution.py").is_file()
        assert (settings.runs_dir / sub_id / "results.json").is_file()

        # 3) API submit must NOT return stale 202 PENDING on enqueue failure
        api_err = client.post(
            "/api/v1/tasks/task_01_grade_stats/submissions",
            json={"student_name": "FailedQueueApi", "code_text": "x = 1\n"},
        )
        assert api_err.status_code == 500
        assert not any(
            sub.student_name == "FailedQueueApi" and sub.status == "PENDING"
            for sub in storage.list_submissions(limit=50)
        )


def _drive_body_size_middleware(headers: list[tuple[bytes, bytes]]) -> tuple[bool, list[dict[str, Any]]]:
    downstream_called = False

    async def dummy_app(scope, receive, send):
        nonlocal downstream_called
        downstream_called = True

    events = iter(
        [
            {"type": "http.request", "body": b"partial", "more_body": True},
            {"type": "http.disconnect"},
        ]
    )
    sent: list[dict[str, Any]] = []

    async def fake_receive():
        return next(events)

    async def fake_send(msg):
        sent.append(msg)

    mw = MaxBodySizeMiddleware(dummy_app, max_bytes=1024)
    asyncio.run(mw({"type": "http", "method": "POST", "headers": headers}, fake_receive, fake_send))
    return downstream_called, sent


def test_body_size_middleware_does_not_call_app_after_client_disconnect() -> None:
    downstream_called, sent = _drive_body_size_middleware([])
    assert downstream_called is False
    assert sent == []


def test_body_size_middleware_rejects_negative_content_length() -> None:
    _, sent = _drive_body_size_middleware([(b"content-length", b"-5")])
    assert sent and sent[0]["status"] == 400


def test_missing_executor_returns_503_before_creating_row_or_files(web: SimpleNamespace) -> None:
    web.app.state.executor = None
    r_html = web.client.post(
        "/tasks/task_01_grade_stats/submit",
        data={"student_name": "NoExec", "code_text": "x = 1\n"},
        follow_redirects=False,
    )
    assert r_html.status_code == 503
    r_api = web.client.post(
        "/api/v1/tasks/task_01_grade_stats/submissions",
        json={"student_name": "NoExec", "code_text": "x = 1\n"},
    )
    assert r_api.status_code == 503
    assert web.storage.list_submissions() == []
    runs_dir = web.settings.runs_dir
    assert not runs_dir.exists() or list(runs_dir.iterdir()) == []


@pytest.mark.parametrize(
    "payload",
    [
        {"student_name": "BomApi", "code_text": "\ufeff   "},
        {"student_name": "Surr", "code_text": "x='\ud800'"},
        {"student_name": "Bad\ud800Name", "code_text": "x=1"},
    ],
    ids=["bom-only-code", "lone-surrogate-in-code", "lone-surrogate-in-name"],
)
def test_api_rejects_bom_only_code_and_lone_surrogates_with_422(
    web: SimpleNamespace, payload: dict[str, str]
) -> None:
    resp = web.client.post(
        "/api/v1/tasks/task_01_grade_stats/submissions",
        content=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422


def test_invalid_submission_page_escapes_student_name(web: SimpleNamespace) -> None:
    bom_html = web.client.post(
        "/tasks/task_01_grade_stats/submit",
        data={"student_name": "<script>alert(1)</script>", "code_text": "\ufeff  \n"},
        follow_redirects=False,
    )
    assert bom_html.status_code == 303
    bom_page = web.client.get(bom_html.headers["location"])
    assert "INVALID_SUBMISSION" in bom_page.text
    assert "<script>alert(1)</script>" not in bom_page.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in bom_page.text


def test_history_pagination_links_url_encode_filters(web: SimpleNamespace) -> None:
    for sid, score, created in (
        ("dddd4444-4444-4444-8444-444444444444", 100.0, "2026-12-03T13:00:00+02:00"),
        ("eeee5555-5555-4555-8555-555555555555", 90.0, "2026-12-03T14:00:00+02:00"),
    ):
        _seed_result(web.storage, sid, task_id="a&b", status="PASSED", score=score, created_at=created)
    hist = web.client.get("/submissions?task_id=a%26b&status=PASSED&limit=1&offset=0")
    assert hist.status_code == 200
    assert "task_id=a%26b" in hist.text


def test_history_huge_offset_is_422_not_sqlite_overflow(web: SimpleNamespace) -> None:
    assert web.client.get("/submissions?offset=9999999999999999999999").status_code == 422


def test_html_zip_with_only_uppercase_py_is_invalid_submission(web: SimpleNamespace) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("SOLUTION.PY", "def broken(:\n")
    upper_zip_resp = web.client.post(
        "/tasks/task_01_grade_stats/submit",
        data={"student_name": "UpperZip"},
        files={"file": ("upper.zip", buf.getvalue(), "application/zip")},
        follow_redirects=False,
    )
    assert upper_zip_resp.status_code == 303
    upper_page = web.client.get(upper_zip_resp.headers["location"])
    assert "INVALID_SUBMISSION" in upper_page.text
    assert "0.0" in upper_page.text


def _healthy(_bin: str, _img: str) -> DockerHealth:
    return DockerHealth(available=True, image_present=True, cgroup_version="2")


def test_submit_html_runs_blocking_work_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import pygrader.web.app as app_mod

    settings = _make_settings(tmp_path)
    monkeypatch.setattr(app_mod, "cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr(app_mod, "check_docker_health", _healthy)
    on_loop: dict[str, bool] = {}

    def spy(name: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                asyncio.get_running_loop()
                on_loop[name] = True
            except RuntimeError:
                on_loop[name] = False
            return real(*args, **kwargs)

        return wrapper

    for name in ("prepare_submission", "record_invalid_submission", "_enqueue_grading"):
        monkeypatch.setattr(app_mod, name, spy(name, getattr(app_mod, name)))

    app = create_app(settings=settings, executor=_DeferredExecutor())
    with TestClient(app) as client:
        ok = client.post(
            "/tasks/task_01_grade_stats/submit",
            data={"student_name": "Студент", "code_text": "def f():\n    return 1\n"},
            follow_redirects=False,
        )
        assert ok.status_code == 303
        bad = client.post(
            "/tasks/task_01_grade_stats/submit",
            data={"student_name": "   ", "code_text": "x = 1\n"},
            follow_redirects=False,
        )
        assert bad.status_code == 303

    assert on_loop == {
        "prepare_submission": False,
        "record_invalid_submission": False,
        "_enqueue_grading": False,
    }


def test_docker_health_is_cached_for_html_pages_but_fresh_for_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pygrader.web.app as app_mod

    settings = _make_settings(tmp_path)
    monkeypatch.setattr(app_mod, "cleanup_orphan_containers", lambda *_a, **_kw: 0)
    calls = {"n": 0}

    def counting_health(_bin: str, _img: str) -> DockerHealth:
        calls["n"] += 1
        return _healthy(_bin, _img)

    clock = {"t": 1000.0}
    monkeypatch.setattr(app_mod, "check_docker_health", counting_health)
    monkeypatch.setattr(app_mod, "_monotonic", lambda: clock["t"])

    app = create_app(settings=settings, executor=_DeferredExecutor())
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/tasks/task_01_grade_stats").status_code == 200
        assert client.get("/").status_code == 200
        assert calls["n"] == 1

        clock["t"] += app_mod.DOCKER_HEALTH_TTL_S + 0.1
        assert client.get("/").status_code == 200
        assert calls["n"] == 2

        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/health").status_code == 200
        assert calls["n"] == 4


def test_index_warns_about_the_library_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The other image matters only when students see a task that needs it."""
    import pygrader.web.app as app_mod

    clock, state = {"t": 1000.0}, {"built": False, "asked": 0}
    hint = "Образ з бібліотеками не зібрано. Виконайте `pygrader build-images`"

    def sandbox_image(libraries: tuple[str, ...], _settings: Settings) -> str:
        assert libraries
        state["asked"] += 1
        if not state["built"]:
            raise InfraConfigError(hint)
        return "sha256:1"

    settings = _make_settings(tmp_path)
    monkeypatch.setattr(app_mod, "cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr(app_mod, "check_docker_health", _healthy)
    monkeypatch.setattr(app_mod, "sandbox_image", sandbox_image)
    monkeypatch.setattr(app_mod, "_monotonic", lambda: clock["t"])
    store = TaskStore.from_settings(settings)
    spec = TaskSpec(id="lab", title="Лаба", description="Умова", entry_file="solution.py", libraries=("numpy",))
    suite = {"test_a.py": b"def test_a(): pass\n"}
    store.create_version("lab", spec, visible=suite, hidden=suite, reference=("solution.py", b""), base_version=None)

    with TestClient(create_app(settings=settings, executor=_DeferredExecutor())) as client:
        assert hint not in client.get("/").text and state["asked"] == 0  # a draft only
        store.publish("lab", 1)
        assert hint in client.get("/").text
        state["built"] = True
        assert hint in client.get("/").text and state["asked"] == 1
        clock["t"] += app_mod.DOCKER_HEALTH_TTL_S + 0.1
        assert hint not in client.get("/").text and state["asked"] == 2

        down = DockerHealth(available=False, image_present=False, error="down")
        monkeypatch.setattr(app_mod, "check_docker_health", lambda *_a: down)
        state["built"] = False
        clock["t"] += app_mod.DOCKER_HEALTH_TTL_S + 0.1
        page = client.get("/").text
        assert "Docker недоступний" in page and hint not in page and state["asked"] == 2


def test_statuses_come_from_model_and_web_does_not_write_reports_itself() -> None:
    import typing

    import pygrader.web.app as app_mod
    from pygrader.models import SubmissionStatus

    assert app_mod.ALL_STATUSES == typing.get_args(SubmissionStatus)
    assert not hasattr(app_mod, "_write_results_json")


@pytest.mark.parametrize(
    ("student", "code", "has_file", "expected_error"),
    [
        ("Ann", "x = 1\n", False, None),
        ("Ann", "", True, None),
        ("   ", "x = 1\n", False, "Student name must not be empty"),
        ("Ann", "x = '\ud800'\n", False, "Submitted code text must be valid UTF-8"),
        ("Ann", "x" * (512 * 1024 + 1), False, "Submitted code text exceeds 524288 bytes limit"),
        ("Ann", "x = 1\n", True, "Provide either pasted code or an uploaded file, not both"),
    ],
)
def test_validate_submission_fields_shared_by_html_and_api(
    student: str, code: str, has_file: bool, expected_error: str | None
) -> None:
    from pygrader.web.app import _validate_submission_fields

    clean, error = _validate_submission_fields(student, code, has_file=has_file)
    assert error == expected_error
    if expected_error is None:
        assert clean == student.strip()


def test_local_time_filter_renders_utc_in_server_timezone(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import time as time_mod

    import pygrader.web.app as app_mod

    monkeypatch.setenv("TZ", "Europe/Kyiv")
    time_mod.tzset()
    try:
        assert app_mod._local_time("2026-12-06T10:30:00+00:00") == "2026-12-06 12:30"
        assert app_mod._local_time("2026-12-06T12:00:00+02:00") == "2026-12-06 12:00"
        assert app_mod._local_time("not-a-date") == "not-a-date"
    finally:
        monkeypatch.delenv("TZ")
        time_mod.tzset()
    assert os.environ.get("TZ") is None


class _HoldingExecutor(Executor):
    """Executor whose jobs stay in flight until released by the test."""

    def __init__(self) -> None:
        self.futures: list[Future[Any]] = []

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        future: Future[Any] = Future()
        self.futures.append(future)
        return future


def test_full_grading_queue_rejects_with_503_without_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    import pygrader.web.app as app_mod

    settings = dataclasses.replace(_make_settings(tmp_path), max_queued_submissions=2)
    monkeypatch.setattr(app_mod, "cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr(app_mod, "check_docker_health", _healthy)
    executor = _HoldingExecutor()
    app = create_app(settings=settings, executor=executor)
    form = {"student_name": "Q", "code_text": "def f():\n    return 1\n"}
    api_body = {"student_name": "Q", "code_text": "def f():\n    return 1\n"}

    with TestClient(app) as client:
        url = "/tasks/task_01_grade_stats/submit"
        assert client.post(url, data=form, follow_redirects=False).status_code == 303
        assert client.post(url, data=form, follow_redirects=False).status_code == 303
        runs_before = sorted(p.name for p in settings.runs_dir.iterdir())

        full_html = client.post(url, data=form, follow_redirects=False)
        assert full_html.status_code == 503
        assert full_html.headers.get("retry-after") == "30"
        full_api = client.post("/api/v1/tasks/task_01_grade_stats/submissions", json=api_body)
        assert full_api.status_code == 503
        assert sorted(p.name for p in settings.runs_dir.iterdir()) == runs_before
        assert len(SubmissionStorage(settings.db_path).list_submissions()) == 2

        # Invalid submissions are recorded without taking a grading slot.
        blank = client.post(url, data={"student_name": " ", "code_text": "x"}, follow_redirects=False)
        assert blank.status_code == 303

        executor.futures[0].set_result(None)
        assert client.post(url, data=form, follow_redirects=False).status_code == 303


def test_submission_page_uses_weights_snapshot(web: SimpleNamespace) -> None:
    from pygrader.models import ScoreBreakdown, TaskWeights

    web.storage.save_result(
        GradingResult(
            submission_id="11111111-1111-4111-8111-111111111111",
            task_id="task_01_grade_stats",
            student_name="Студент",
            filename="solution.py",
            created_at="2026-12-03T12:00:00+00:00",
            duration_ms=0,
            status="PARTIAL",
            score=70.0,
            breakdown=ScoreBreakdown(visible_score=40.0, hidden_score=10.0, static_score=20.0),
            task_title="Стара назва",
            weights=TaskWeights(visible_tests=50.0, hidden_tests=30.0, static_analysis=20.0),
        )
    )
    page = web.client.get("/submissions/11111111-1111-4111-8111-111111111111").text
    assert "/ 50" in page
    assert "/ 30" in page
    assert "/ 40" not in page
    assert "Стара назва" in page


def test_task_description_preserves_line_breaks() -> None:
    css = "".join(p.read_text(encoding="utf-8") for p in (PROJECT_ROOT / "src/pygrader/web/static").glob("*.css"))
    rule = css.split(".task-desc", 1)[1].split("}", 1)[0]
    assert "white-space: pre-wrap" in rule


def _publish_demo_task(settings: Settings, *, publish: bool = True) -> None:
    from pygrader.models import TaskSpec
    from pygrader.task_store import TaskStore

    store = TaskStore.from_settings(settings)
    store.create_version(
        "demo_sum",
        TaskSpec(id="demo_sum", title="Сума", description="d", entry_file="solution.py"),
        visible={"test_v.py": b"def test_a():\n    assert True\n"},
        hidden={"test_h.py": b"def test_b():\n    assert True\n"},
        reference=("solution.py", b"x = 1\n"),
        base_version=None,
    )
    if publish:
        store.publish("demo_sum", 1)


def test_index_survives_one_broken_task(web: SimpleNamespace, tmp_path: Path) -> None:
    import shutil

    builtin = tmp_path / "builtin"
    shutil.copytree(PROJECT_ROOT / "tasks/task_01_grade_stats", builtin / "task_01_grade_stats")
    (builtin / "broken_task").mkdir()
    (builtin / "broken_task/task.json").write_text("{not json", encoding="utf-8")
    web.settings.tasks_dir = builtin

    resp = web.client.get("/")
    assert resp.status_code == 200
    assert "task_01_grade_stats" in resp.text
    assert "broken_task" not in resp.text


def test_student_submit_uses_published_version_root(
    web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _publish_demo_task(web.settings)
    seen: list[Path] = []

    def recording_sandbox(submission_dir: Path, tests_dir: Path, *args: Any, **kwargs: Any) -> Any:
        seen.append(Path(tests_dir))
        return _fake_sandbox_all_pass(submission_dir, tests_dir, *args, **kwargs)

    monkeypatch.setattr("pygrader.grader.run_sandboxed_pytest", recording_sandbox)
    resp = web.client.post(
        "/tasks/demo_sum/submit",
        data={"student_name": "Студент", "code_text": "x = 1\n"},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    web.executor.run_all()

    version_root = (web.settings.web_tasks_root / "demo_sum/versions/v1").resolve()
    assert seen and all(p.parent == version_root for p in seen)
    sub_id = resp.headers["location"].rsplit("/", 1)[1]
    stored = web.storage.get_submission(sub_id)
    assert stored is not None and stored.task_version == 1


def test_draft_only_task_is_404_for_students_and_api(web: SimpleNamespace) -> None:
    _publish_demo_task(web.settings, publish=False)
    assert web.client.get("/tasks/demo_sum").status_code == 404
    api = web.client.post(
        "/api/v1/tasks/demo_sum/submissions", json={"student_name": "S", "code_text": "x = 1\n"}
    )
    assert api.status_code == 404
    assert all(t["id"] != "demo_sum" for t in web.client.get("/api/v1/tasks").json())
    assert "demo_sum" not in web.client.get("/").text


def test_unit_tests_never_scan_the_real_temp_dir() -> None:
    import pygrader.sandbox
    import pygrader.web.app

    assert pygrader.web.app.cleanup_orphan_run_dirs is not pygrader.sandbox.cleanup_orphan_run_dirs
    assert pygrader.web.app.cleanup_orphan_run_dirs("docker", "img", owner="web") == 0


# --- random data ------------------------------------------------------------------------

RANDOM_LINES = """\
# найбільші числа
top_k(lists(integers(0, 9), 1, 6), 1)

# корені рівняння
roots(integers(-9, 9))"""
RECORD = {
    "format": 1,
    "clock": [],
    "checks": [
        {
            "title": "найбільші числа", "text": RANDOM_LINES.split("\n\n")[0], "line": 1, "uses": ["top_k"],
            "examples": 100, "typed": False, "asks": "", "tells": "", "dropped": {}, "refusal": "", "edge": "", "tiny": False, "live": [], "always": "", "signs": "", "loose": [], "stopped": None,
            "shown": [["top_k([0], 1)", "[0]"], ["top_k([7, 7], 1)", "[7]"]], "data": "ALL_EXAMPLES",
        },
        {
            "title": "корені рівняння", "text": RANDOM_LINES.split("\n\n")[1], "line": 4, "uses": ["roots"],
            "examples": 64, "typed": False, "asks": "", "tells": "", "dropped": {"refused:ValueError": 36}, "refusal": "ValueError: no roots",
            "edge": "", "tiny": False, "live": [], "always": "", "signs": "", "loose": [], "stopped": None, "shown": [["roots(0)", "[0.0]"]], "data": "ALL_EXAMPLES",
        },
    ],
}  # fmt: skip
SECRET = ("lists(", "roots(", "top_k", "ALL_EXAMPLES")  # what the description and the record say
RIGHT = RandomCheckResult(title="корені рівняння", status="passed", examples=64)
WRONG = RandomCheckResult(
    title="найбільші числа", status="failed", examples=100, wrong=41,
    example="top_k([7, 7], 1)", got="[7, 7]", expected="[7]",
)  # fmt: skip


def random_suite(*checks: RandomCheckResult) -> RandomSuiteResult:
    passed = sum(check.status == "passed" for check in checks)
    return RandomSuiteResult(verdict="OK", duration_ms=900, passed=passed, total=len(checks), checks=[*checks])


def publish_random_task(settings: Settings, record: dict[str, Any] | None = RECORD) -> ResolvedTask:
    """``demo_sum`` with two checks on random data."""
    store = TaskStore.from_settings(settings)
    spec = TaskSpec(
        id="demo_sum", title="Сума", description="d", entry_file="solution.py", random_data=RANDOM_LINES,
        weights=TaskWeights(visible_tests=40, hidden_tests=20, static_analysis=20, random_data=20),
    )  # fmt: skip
    tests = {"test_v.py": b"def test_a():\n    assert True\n"}
    reference = ("solution.py", b"def top_k(xs, k): ...\ndef roots(n): ...\n")
    store.create_version("demo_sum", spec, visible=tests, hidden=tests, reference=reference, base_version=None)
    task = store.resolve_version("demo_sum", 1)
    if record is not None:
        write_random(task.root, record)
    store.publish("demo_sum", 1)
    return task


def random_report(*checks: RandomCheckResult, **changes: Any) -> GradingResult:
    suite = random_suite(*checks)
    report = GradingResult(
        submission_id="11111111-1111-4111-8111-111111111111", task_id="demo_sum", student_name="Студент",
        filename="solution.py", created_at="2026-12-03T12:00:00+00:00", duration_ms=0, status="PARTIAL", score=90.0,
        weights=TaskWeights(visible_tests=40, hidden_tests=20, static_analysis=20, random_data=20),
        breakdown=ScoreBreakdown(
            visible_score=40, hidden_score=20, static_score=20, random_score=20 * suite.passed / suite.total
        ),
        random_suite=suite,
    )  # fmt: skip
    return report.model_copy(update=changes)


def _shown(web: SimpleNamespace, report: GradingResult) -> str:
    web.storage.save_result(report)
    return web.client.get(f"/submissions/{report.submission_id}").text


def test_task_page_names_the_checks(web: SimpleNamespace) -> None:
    task = publish_random_task(web.settings)
    page = web.client.get("/tasks/demo_sum").text
    row = "Випадкові дані 20 б. — до 100 прикладів на кожну перевірку"
    assert f"{row}: найбільші числа, корені рівняння Стиль коду" in plain(page)
    assert [secret for secret in SECRET if secret in page] == []
    for damaged in ("{", None):
        (task.root / "random.json").unlink()
        if damaged is not None:
            (task.root / "random.json").write_text(damaged, encoding="utf-8")
        assert f"{row} Стиль коду" in plain(web.client.get("/tasks/demo_sum").text)


def test_api_does_not_give_the_description(web: SimpleNamespace) -> None:
    publish_random_task(web.settings)
    answer = web.client.get("/api/v1/tasks")
    assert [secret for secret in SECRET if secret in answer.text] == []
    tasks = {task["id"]: task for task in answer.json()}
    assert {*tasks} == {"demo_sum", "task_01_grade_stats", "task_02_mini_package"}
    for task in tasks.values():
        assert {*task} == {"id", "title", "description", "entry_file", "limits", "weights", "ruff_rules", "libraries"}
    assert tasks["demo_sum"]["weights"]["random_data"] == 20  # it stands on the page of the task too


def test_report_shows_the_simplest_example(web: SimpleNamespace) -> None:
    text = plain(_shown(web, random_report(WRONG, RIGHT)))
    assert "Випадкові дані Пройдено 1 / 2 перевірок 10.00 / 20" in text
    assert (
        "найбільші числа не пройдено Помилка у 41 зі 100 прикладів. Найпростіший: top_k([7, 7], 1) "
        "Ваша програма: [7, 7] Правильна відповідь: [7]"
    ) in text
    assert "корені рівняння пройдено 64 приклади" in text
    assert text.count("попередніх викликів") == 1


@pytest.mark.parametrize(
    ("changes", "shown"),
    [
        (
            {"wrong": 1, "examples": 1},
            "Помилка у 1 із 1 прикладу. Найпростіший: top_k([7, 7], 1) Ваша програма: [7, 7]",
        ),
        (
            {"wrong": 0, "got": None, "note": "не відповіла за 7 с"},
            "зупинилася на прикладі: top_k([7, 7], 1) Ваша програма: не відповіла за 7 с Правильна відповідь: [7]",
        ),
        (
            {"wrong": 3, "note": "далі програма не відповіла за 7 с"},
            "Помилка щонайменше у 3 зі 100 прикладів, далі програма не відповіла за 7 с. Найпростіший: top_k([7, 7], 1)",
        ),
        (
            {"wrong": 0, "example": None, "got": None, "expected": None, "note": "завершилася посеред перевірки"},
            "найбільші числа не пройдено Ваша програма: завершилася посеред перевірки",
        ),
    ],
    ids=["one", "hangs", "wrong and hangs", "gone at once"],
)
def test_report_says_how_the_program_ended(web: SimpleNamespace, changes: dict[str, Any], shown: str) -> None:
    text = plain(_shown(web, random_report(WRONG.model_copy(update=changes))))
    assert shown in text and "None" not in text
    assert ("попередніх викликів" in text) == (changes["wrong"] > 0)  # nothing to try again by itself
    assert "Пройдено 0 / 1 перевірки 0.00 / 20" in text


def test_report_of_a_keyboard_program(web: SimpleNamespace) -> None:
    typed = WRONG.model_copy(update={"typed": True, "example": "\n2\n3  4", "got": "сума\n  7", "expected": "8"})
    page = _shown(web, random_report(typed))
    assert (
        "Найпростіший: Введено з клавіатури: (порожній рядок) 2 3 4 Ваша програма: сума 7 Правильна відповідь: 8"
    ) in plain(page)
    assert "2<br>3  4" in page and "сума<br>  7" in page
    assert "keyboard" not in page and "викликів" not in page


def test_report_without_random_data(web: SimpleNamespace) -> None:
    """The ordinary tests ran out of time, or Docker failed in the third suite."""
    hung = random_report(RIGHT, status="TIMEOUT", score=0.0, random_suite=None)
    text = plain(_shown(web, hung.model_copy(update={"breakdown": ScoreBreakdown(visible_score=0, hidden_score=0, static_score=0)})))
    assert "Випадкові дані — 0.00 / 20" in text
    failed = random_suite().model_copy(update={"verdict": "INFRA_ERROR", "total": 2})
    broken = random_report(RIGHT, status="INFRA_ERROR", score=None, breakdown=None, error_reason="Docker", random_suite=failed)
    broken = broken.model_copy(update={"submission_id": "22222222-2222-4222-8222-222222222222"})
    assert "Випадкові дані" not in plain(_shown(web, broken))


def test_old_task_looks_the_same(web: SimpleNamespace) -> None:
    old = random_report(
        RIGHT,
        task_id="task_01_grade_stats",
        random_suite=None,
        weights=TaskWeights(visible_tests=50, hidden_tests=30, static_analysis=20),
        breakdown=ScoreBreakdown(visible_score=40, hidden_score=30, static_score=20),
    )
    pages = [web.client.get(path).text for path in ("/", "/tasks/task_01_grade_stats")]
    for text in (*pages, _shown(web, old), _format_check_report(old)):
        assert "випадков" not in text.lower() and "random" not in text.lower()
    assert "Breakdown     : visible=40.00, hidden=30.00, static=20.00\n" in f"{_format_check_report(old)}\n"
