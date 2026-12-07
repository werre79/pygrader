"""Unit tests for the course-day simulation's judging logic (no Docker, no server)."""

from __future__ import annotations

import html
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from corpus_cases import load_cases

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import simulate_course_day as sim
from sim_client import Outcome

BASE_DIR = Path("/tmp/pygrader_sim_unit")


def _case(case_id: str) -> sim.Case:
    return next(case for case in load_cases() if case.id == case_id)


def _outcome(case_id: str = "t1_correct_clean", **kw: Any) -> Outcome:
    base: dict[str, Any] = {
        "case_id": case_id,
        "channel": "api",
        "submission_id": "abc",
        "http_status": 202,
        "status": "PASSED",
        "score": 100.0,
        "latency_s": 1.0,
        "retries_503": 0,
        "body_text": json.dumps({"status": "PASSED", "score": 100.0}),
        "error": None,
    }
    base.update(kw)
    return Outcome(**base)


def _row(stage: str = "3-students", **kw: Any) -> sim.Row:
    return sim.Row(stage, "Студент 01", "PASSED 100", _outcome(**kw))


@pytest.fixture
def forbidden() -> tuple[str, ...]:
    return sim.leak_markers(sim.PYGRADER_ROOT / "tasks", BASE_DIR)


# --- markers ---------------------------------------------------------------------------------


def test_leak_markers_hold_real_host_paths(forbidden: tuple[str, ...]) -> None:
    assert str(sim.PYGRADER_ROOT) in forbidden
    assert str(Path.home()) in forbidden
    assert str(BASE_DIR) in forbidden
    assert str(Path(tempfile.gettempdir()) / sim.RUN_DIR_PREFIX) in forbidden
    assert "/home/" not in forbidden


def test_host_markers_skip_a_root_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/")
    assert "/" not in sim.host_markers(BASE_DIR)


def test_every_hidden_code_marker_occurs_in_a_hidden_suite() -> None:
    hidden = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((sim.PYGRADER_ROOT / "tasks").glob("*/tests_hidden/*.py"))
    )
    for marker in sim.HIDDEN_CODE_MARKERS:
        if marker.endswith(".py"):
            continue
        assert marker in hidden, marker


@pytest.mark.parametrize(
    "text",
    [
        json.dumps({"log": 'evaluate_records(["A:70"])'}),
        f"<pre>{html.escape('evaluate_records([\"A:70\"])')}</pre>",
        "<pre>evaluate_records([&#34;A:70&#34;])</pre>",
    ],
)
def test_forbidden_found_sees_through_json_and_html_escaping(text: str) -> None:
    assert sim.forbidden_found(text, ['evaluate_records(["A:70"])'])


def test_forbidden_found_sees_a_non_ascii_path_in_ascii_json() -> None:
    path = "/home/u/КУРСОВА/pygrader"
    assert sim.forbidden_found(json.dumps({"error_reason": path}), [path])


# --- case_reasons / api_reject_reasons -------------------------------------------------------


def test_case_reasons_empty_for_a_matching_outcome(forbidden: tuple[str, ...]) -> None:
    assert sim.case_reasons(_case("t1_correct_clean"), _outcome(), forbidden) == []


def test_case_reasons_flags_a_wrong_status(forbidden: tuple[str, ...]) -> None:
    reasons = sim.case_reasons(_case("t1_correct_clean"), _outcome(status="FAILED"), forbidden)
    assert any(r.startswith("status FAILED") for r in reasons)


@pytest.mark.parametrize("score", [99.0, None])
def test_case_reasons_flags_a_wrong_or_missing_score(
    score: float | None, forbidden: tuple[str, ...]
) -> None:
    reasons = sim.case_reasons(_case("t1_correct_clean"), _outcome(score=score), forbidden)
    assert any(r.startswith(f"score {score}") for r in reasons)


@pytest.mark.parametrize(
    "leak",
    ["summarize_grades([59.5, 60.0, 70.0])", str(sim.PYGRADER_ROOT), str(Path.home()), str(BASE_DIR)],
)
def test_case_reasons_flags_a_leaked_marker(leak: str, forbidden: tuple[str, ...]) -> None:
    body = json.dumps({"status": "PASSED", "score": 100.0, "stdout": f"x {leak} y"})
    reasons = sim.case_reasons(_case("t1_correct_clean"), _outcome(body_text=body), forbidden)
    assert any(r.startswith("leaks") for r in reasons)


def test_case_reasons_keeps_the_transport_error(forbidden: tuple[str, ...]) -> None:
    reasons = sim.case_reasons(_case("t1_correct_clean"), _outcome(error="poll failed"), forbidden)
    assert "poll failed" in reasons


def test_api_reject_reasons(forbidden: tuple[str, ...]) -> None:
    case = _case("t2_not_a_zip")
    want = case.expected_http["api"]
    ok = _outcome(case.id, http_status=want, status=None, score=None, body_text='{"detail": "bad zip"}')
    assert sim.api_reject_reasons(case, ok, forbidden) == []

    wrong = replace(ok, http_status=500)
    assert sim.api_reject_reasons(case, wrong, forbidden) == [f"HTTP 500 != {want}"]

    leaked = replace(ok, body_text=json.dumps({"detail": f"{Path.home()}/x.zip"}))
    assert any(r.startswith("leaks") for r in sim.api_reject_reasons(case, leaked, forbidden))


# --- helpers ---------------------------------------------------------------------------------


def test_same_score() -> None:
    assert sim.same_score(None, None)
    assert sim.same_score(70.0, 70.0 + 1e-9)
    assert not sim.same_score(None, 0.0)
    assert not sim.same_score(70.0, 71.0)


def test_latency_stats_ignores_unfinished_rows() -> None:
    rows = [
        _row(latency_s=1.0),
        _row(latency_s=3.0),
        _row(latency_s=10.0),
        _row(latency_s=0.0),
        _row(status=None, latency_s=50.0),
    ]
    assert sim.latency_stats(rows) == {"n": 3, "median_s": 3.0, "max_s": 10.0}
    assert sim.latency_stats([]) == {"n": 0}


def test_latency_stats_on_the_wait_from_the_first_attempt() -> None:
    rows = [_row(latency_s=2.0, wait_s=32.0), _row(latency_s=1.0, wait_s=1.0)]
    assert sim.latency_stats(rows, "wait_s") == {"n": 2, "median_s": 16.5, "max_s": 32.0}


def test_wrong_reference_trial_needs_a_parsed_status() -> None:
    assert not sim.wrong_reference_rejected(None, None)
    assert not sim.wrong_reference_rejected("PASSED", "100.00")
    assert sim.wrong_reference_rejected("PARTIAL", "40.00")


# --- stages and verdict ----------------------------------------------------------------------


def _stage_list(calls: list[str], crash: str | None = None, exc: Exception | None = None) -> list[Any]:
    def make(name: str) -> Any:
        def run() -> None:
            calls.append(name)
            if name == crash:
                raise exc or RuntimeError("boom")

        return run

    return [(name, make(name)) for name in sim.STAGE_NAMES]


def test_run_stages_records_an_unexpected_crash_and_goes_on() -> None:
    report, calls, completed = sim.Report(), [], []
    sim.run_stages(report, _stage_list(calls, crash="4-overload", exc=KeyError("x")), completed)

    assert calls == list(sim.STAGE_NAMES)
    assert "4-overload" not in completed
    (failed,) = [c for c in report.checks if not c.ok]
    assert (failed.stage, failed.name) == ("4-overload", "stage completed")
    assert "KeyError" in failed.detail
    assert sim.verdict(report, completed) == "FAIL"


def test_run_stages_stops_after_a_fatal_stage() -> None:
    report, calls, completed = sim.Report(), [], []
    sim.run_stages(report, _stage_list(calls, crash="1-setup"), completed)

    assert calls == ["1-setup"]
    assert completed == []
    assert sim.verdict(report, completed) == "FAIL"


def test_verdict_pass_needs_every_stage_completed() -> None:
    report, calls, completed = sim.Report(), [], []
    sim.run_stages(report, _stage_list(calls), completed)
    assert completed == list(sim.STAGE_NAMES)
    assert sim.verdict(report, completed) == "PASS"

    assert sim.verdict(report, completed[:-1]) == "FAIL"


def test_verdict_fails_on_a_mismatched_row() -> None:
    report = sim.Report()
    report.add(sim.Row("3-students", "Студент 01", "PASSED 100", _outcome(status="FAILED"), ["status"]))
    assert sim.verdict(report, list(sim.STAGE_NAMES)) == "FAIL"


def test_run_submission_survives_a_non_json_202(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx2 as httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(202, text="<html>oops</html>")

    real_client = httpx.Client
    monkeypatch.setattr(
        sim.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    sub = sim.run_submission("http://sim.test", _case("t1_correct_clean"), "S", "api", poll_timeout=1.0)

    assert sub.outcome.error is not None
    assert sub.outcome.status is None
