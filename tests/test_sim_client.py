"""Unit tests for the course-day simulation HTTP client (no Docker, ``httpx.MockTransport``)."""

from __future__ import annotations

import base64
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from urllib.parse import parse_qs

import httpx2 as httpx
import pytest
from corpus_cases import case_payload, load_cases

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import sim_client

Handler = Callable[[httpx.Request], httpx.Response]


def _client(handler: Handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://sim.test")


def _sequence(responses: list[httpx.Response]) -> tuple[Handler, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    feed: Iterator[httpx.Response] = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return next(feed)

    return handler, seen


def _case(case_id: str) -> sim_client.Case:
    return next(case for case in load_cases() if case.id == case_id)


def test_submit_with_retry_honours_retry_after() -> None:
    handler, _ = _sequence(
        [
            httpx.Response(503, headers={"Retry-After": "30"}),
            httpx.Response(503, headers={"Retry-After": "30"}),
            httpx.Response(202, json={"submission_id": "x"}),
        ]
    )
    sleeps: list[float] = []
    with _client(handler) as client:
        resp, retries = sim_client.submit_with_retry(
            lambda: client.post("/api/v1/tasks/t/submissions"), sleep=sleeps.append
        )
    assert resp.status_code == 202
    assert retries == 2
    assert sleeps == [30, 30]


def test_submit_with_retry_gives_up_after_max_retries() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, headers={"Retry-After": "30"})

    sleeps: list[float] = []
    with _client(handler) as client:
        resp, retries = sim_client.submit_with_retry(
            lambda: client.post("/x"), max_retries=3, sleep=sleeps.append
        )
    assert resp.status_code == 503
    assert retries == 3
    assert sleeps == [30, 30, 30]


def test_poll_until_terminal_returns_final_json() -> None:
    handler, seen = _sequence(
        [
            httpx.Response(200, json={"status": "PENDING"}),
            httpx.Response(200, json={"status": "RUNNING"}),
            httpx.Response(200, json={"status": "PASSED", "score": 100.0}),
        ]
    )
    with _client(handler) as client:
        final = sim_client.poll_until_terminal(client, "abc", timeout_s=60, sleep=lambda _s: None)
    assert final is not None
    assert final["status"] == "PASSED"
    assert [r.url.path for r in seen] == ["/api/v1/submissions/abc"] * 3


def test_poll_until_terminal_times_out() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "PENDING"})

    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    with _client(handler) as client:
        final = sim_client.poll_until_terminal(
            client, "abc", timeout_s=5, interval_s=0.5, clock=lambda: now[0], sleep=sleep
        )
    assert final is None
    assert now[0] >= 5


def test_submit_api_sends_base64_for_zip_case() -> None:
    case = _case("t2_correct_package")
    _, _, expected_bytes = case_payload(case)
    handler, seen = _sequence([httpx.Response(202, json={"submission_id": "x"})])
    with _client(handler) as client:
        resp = sim_client.submit_api(client, case, "Олена Коваль")
    assert resp.status_code == 202
    sent = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/v1/tasks/task_02_mini_package/submissions"
    assert sent["student_name"] == "Олена Коваль"
    assert sent["file_name"] == "submission.zip"
    assert "code_text" not in sent
    assert base64.b64decode(sent["file_base64"]) == expected_bytes


def test_submit_api_sends_code_text_byte_exact() -> None:
    case = _case("t1_bom_crlf_pasted")
    code_text, _, _ = case_payload(case)
    handler, seen = _sequence([httpx.Response(202, json={"submission_id": "x"})])
    with _client(handler) as client:
        sim_client.submit_api(client, case, "s1")
    sent = json.loads(seen[0].content)
    assert sent["code_text"] == code_text
    assert sent["code_text"].startswith("﻿")
    assert "\r\n" in sent["code_text"]
    assert "file_base64" not in sent


def test_submit_html_posts_file_and_reads_id_from_location() -> None:
    case = _case("t1_correct_clean")
    handler, seen = _sequence(
        [httpx.Response(303, headers={"Location": "/submissions/1234-abcd"})]
    )
    with _client(handler) as client:
        resp = sim_client.submit_html(client, case, "s2")
    assert resp.status_code == 303
    assert sim_client.html_submission_id(resp) == "1234-abcd"
    assert seen[0].url.path == "/tasks/task_01_grade_stats/submit"
    body = seen[0].content
    assert b'name="file"; filename="solution.py"' in body
    assert b'name="student_name"' in body


def test_html_submission_id_is_none_without_redirect() -> None:
    assert sim_client.html_submission_id(httpx.Response(503)) is None


def _admin_handler(log: list[httpx.Request]) -> Handler:
    login_page = '<form><input type="hidden" name="csrf_token" value="tok-login"></form>'
    admin_page = '<form><input type="hidden" name="csrf_token" value="tok-admin"></form>'

    def handler(request: httpx.Request) -> httpx.Response:
        log.append(request)
        if request.method == "GET" and request.url.path == "/admin/login":
            return httpx.Response(200, text=login_page)
        if request.method == "POST" and request.url.path == "/admin/login":
            form = parse_qs(request.content.decode())
            if form.get("csrf_token") != ["tok-login"] or form.get("password") != ["pw"]:
                return httpx.Response(401, text="bad")
            return httpx.Response(303, headers={"Location": "/admin"})
        if request.method == "GET" and request.url.path == "/admin":
            return httpx.Response(200, text=admin_page)
        return httpx.Response(404)

    return handler


def test_admin_login_returns_csrf_token() -> None:
    log: list[httpx.Request] = []
    with _client(_admin_handler(log)) as client:
        token = sim_client.admin_login(client, "pw")
    assert token == "tok-admin"
    assert [(r.method, r.url.path) for r in log] == [
        ("GET", "/admin/login"),
        ("POST", "/admin/login"),
        ("GET", "/admin"),
    ]


def test_admin_login_raises_on_wrong_password() -> None:
    with _client(_admin_handler([])) as client, pytest.raises(sim_client.SimulationError):
        sim_client.admin_login(client, "wrong")


@pytest.mark.parametrize(
    ("base_version", "path"),
    [(None, "/admin/tasks/new"), (1, "/admin/tasks/demo/edit")],
)
def test_admin_create_task_returns_version_from_location(
    base_version: int | None, path: str
) -> None:
    version = 1 if base_version is None else base_version + 1
    handler, seen = _sequence(
        [httpx.Response(303, headers={"Location": f"/admin/tasks/demo/versions/{version}"})]
    )
    with _client(handler) as client:
        got = sim_client.admin_create_task(
            client,
            "tok",
            task_id="demo",
            form={"title": "T"},
            files=[("reference", ("solution.py", b"x = 1\n", "text/x-python"))],
            base_version=base_version,
        )
    assert got == version
    assert seen[0].url.path == path
    body = seen[0].content
    assert b'name="csrf_token"\r\n\r\ntok' in body
    assert b'name="task_id"\r\n\r\ndemo' in body
    assert (b'name="base_version"' in body) is (base_version is not None)


def test_admin_create_task_raises_without_redirect() -> None:
    handler, _ = _sequence([httpx.Response(422, text="errors")])
    with _client(handler) as client, pytest.raises(sim_client.SimulationError):
        sim_client.admin_create_task(
            client, "tok", task_id="demo", form={}, files=[], base_version=None
        )


def test_admin_wait_trial_returns_page_once_refresh_is_gone() -> None:
    refreshing = '<meta http-equiv="refresh" content="3"><p>PENDING</p>'
    handler, seen = _sequence(
        [
            httpx.Response(200, text=refreshing),
            httpx.Response(200, text=refreshing),
            httpx.Response(200, text="<p>PASSED · 100.00 / 100</p>"),
        ]
    )
    with _client(handler) as client:
        page = sim_client.admin_wait_trial(
            client, "demo", 2, timeout_s=60, sleep=lambda _s: None
        )
    assert "100.00 / 100" in page
    assert seen[0].url.path == "/admin/tasks/demo/versions/2"


def test_admin_wait_trial_times_out() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='<meta http-equiv="refresh" content="3">')

    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    with _client(handler) as client, pytest.raises(TimeoutError):
        sim_client.admin_wait_trial(
            client, "demo", 1, timeout_s=5, clock=lambda: now[0], sleep=sleep
        )


@pytest.mark.parametrize("code", [303, 409])
def test_admin_publish_returns_status_code(code: int) -> None:
    handler, seen = _sequence([httpx.Response(code)])
    with _client(handler) as client:
        assert sim_client.admin_publish(client, "tok", "demo", 2) == code
    assert seen[0].url.path == "/admin/tasks/demo/versions/2/publish"
    assert parse_qs(seen[0].content.decode())["csrf_token"] == ["tok"]


def test_admin_trial_posts_csrf() -> None:
    handler, seen = _sequence(
        [httpx.Response(303, headers={"Location": "/admin/tasks/demo/versions/1"})]
    )
    with _client(handler) as client:
        sim_client.admin_trial(client, "tok", "demo", 1)
    assert seen[0].url.path == "/admin/tasks/demo/versions/1/trial"
    assert parse_qs(seen[0].content.decode())["csrf_token"] == ["tok"]
