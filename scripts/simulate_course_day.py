"""Course-day simulation against a live ``pygrader serve`` (acceptance testing, spec §6.4).

Stages: setup → teacher publishes a blocking task → students submit the corpus → overload burst
→ repeat → crash restart (``SIGKILL``) → leak scan → report. Every observation is checked
against the corpus case's hand-derived expectations. The verdict is PASS only if all seven
stages ran to the end and every check and submission matched; otherwise it is FAIL and the
exit code is 1.

Run from ``pygrader/``::

    .venv/bin/python scripts/simulate_course_day.py --out <dir>
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import platform
import random
import re
import secrets
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx2 as httpx

PYGRADER_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PYGRADER_ROOT / "scripts"), str(PYGRADER_ROOT / "tests")]

from corpus_cases import load_cases
from sim_client import (
    Case,
    Outcome,
    SimulationError,
    admin_create_task,
    admin_login,
    admin_publish,
    admin_trial,
    admin_wait_trial,
    html_submission_id,
    poll_until_terminal,
    submit_api,
    submit_html,
    submit_with_retry,
)

from pygrader.sandbox import RUN_DIR_PREFIX
from pygrader.storage import INTERRUPTED_REASON

log = logging.getLogger("simulate_course_day")

Channel = Literal["api", "html"]

BLOCKED_TASK_ID = "course_day_blocked"
SOURCE_TASK_ID = "task_01_grade_stats"
WRONG_REFERENCE_CASE = "t1_returns_empty_dict"
RIGHT_REFERENCE_CASE = "blk_correct_reference"
BURST_CASE = "t1_correct_clean"
SLOW_CASE = "t1_infinite_loop"
BURST_SIZE = 30
SUBMIT_WINDOW_S = 15.0
HTML_SHARE = 0.25
HEALTH_TIMEOUT_S = 30.0
TRIAL_TIMEOUT_S = 120.0
RECOVERY_TIMEOUT_S = 30.0
STOP_TIMEOUT_S = 15.0
SCORE_EPS = 1e-6
# Fragments of the hidden suites (one per task, quote-free so no escaping can hide them) and
# the hidden file name; they must never reach a student. Test names are hidden too: the
# result keeps only aggregate counts for the hidden suite.
HIDDEN_CODE_MARKERS = (
    "summarize_grades([59.5, 60.0, 70.0])",
    "pytest.approx(71.3333333, abs=1e-4)",
    "test_hidden.py",
)
STAGE_NAMES = (
    "1-setup",
    "2-teacher",
    "3-students",
    "4-overload",
    "5-repeat",
    "6-restart",
    "7-leaks",
)
# A crash in these stages leaves no usable server, so the run stops there.
FATAL_STAGES = frozenset({"1-setup", "6-restart"})
_HIDDEN_TEST_RE = re.compile(r"^def (test_\w+)", re.MULTILINE)
_TRIAL_STATUS_RE = re.compile(r'Статус: <span class="pill [^"]*">(\w+)</span>')
_TRIAL_SCORE_RE = re.compile(r"(\d+\.\d\d) / 100\b")


# --- report model --------------------------------------------------------------------------


@dataclass
class Check:
    stage: str
    name: str
    ok: bool
    detail: str = ""


@dataclass
class Row:
    """One submission observation together with what was expected of it."""

    stage: str
    student: str
    expected: str
    outcome: Outcome
    reasons: list[str] = field(default_factory=list)
    retry_after: list[str | None] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.reasons


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def check(self, stage: str, name: str, ok: bool, detail: str = "") -> bool:
        with self.lock:
            self.checks.append(Check(stage, name, ok, detail))
        log.info("[%s] %s %s %s", stage, "OK  " if ok else "FAIL", name, detail)
        return ok

    def add(self, row: Row) -> Row:
        with self.lock:
            self.rows.append(row)
        log.info(
            "[%s] %s %-30s %-4s %-18s %s",
            row.stage,
            "✓" if row.ok else "✗",
            row.outcome.case_id,
            row.outcome.channel,
            f"{row.outcome.status} {row.outcome.score}",
            "; ".join(row.reasons),
        )
        return row


# --- expectations ---------------------------------------------------------------------------


def expected_text(case: Case) -> str:
    statuses = "|".join(sorted(case.expected_status))
    if case.score_min is None:
        return statuses
    if case.score_min == case.score_max:
        return f"{statuses} {case.score_min:g}"
    return f"{statuses} {case.score_min:g}–{case.score_max:g}"


def hidden_markers(tasks_dir: Path) -> tuple[str, ...]:
    names = {
        name
        for path in sorted(tasks_dir.glob("*/tests_hidden/*.py"))
        for name in _HIDDEN_TEST_RE.findall(path.read_text(encoding="utf-8"))
    }
    return (*HIDDEN_CODE_MARKERS, *sorted(names))


def host_markers(base_dir: Path) -> tuple[str, ...]:
    """Real host paths a student must never see: repo root, home, base dir, sandbox run dirs."""
    paths = (PYGRADER_ROOT, Path.home(), base_dir, Path(tempfile.gettempdir()) / RUN_DIR_PREFIX)
    # A root path (``HOME=/``) would match every response; such a marker proves nothing.
    return tuple(dict.fromkeys(str(p) for p in paths if len(p.parts) > 1))


def leak_markers(tasks_dir: Path, base_dir: Path) -> tuple[str, ...]:
    return (*hidden_markers(tasks_dir), *host_markers(base_dir))


def _json_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _json_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _json_strings(item)


def searchable_text(text: str) -> str:
    """``text`` plus its unescaped forms: HTML entities decoded and JSON strings unquoted.

    JSON writes ``"`` as ``\\"`` (and may write non-ASCII as ``\\uXXXX``); Jinja writes it as
    ``&#34;``. A marker is searched in all three forms, so escaping cannot hide a leak.
    """
    parts = [text, html.unescape(text)]
    try:
        parts += _json_strings(json.loads(text))
    except ValueError:
        pass
    return "\n".join(parts)


def forbidden_found(text: str, forbidden: Iterable[str]) -> list[str]:
    haystack = searchable_text(text)
    return [f"leaks {item!r}" for item in forbidden if item in haystack]


def case_reasons(case: Case, outcome: Outcome, forbidden: tuple[str, ...]) -> list[str]:
    """Mismatches between a terminal outcome and the case's expectations."""
    reasons = [outcome.error] if outcome.error else []
    if outcome.status not in case.expected_status:
        reasons.append(f"status {outcome.status} not in {sorted(case.expected_status)}")
    if case.score_min is not None and case.score_max is not None:
        score = outcome.score
        if score is None or not case.score_min - SCORE_EPS <= score <= case.score_max + SCORE_EPS:
            reasons.append(f"score {score} outside {case.score_min:g}–{case.score_max:g}")
    reasons += [f"missing {s!r}" for s in case.must_contain if s not in outcome.body_text]
    reasons += forbidden_found(outcome.body_text, (*case.must_not_contain, *forbidden))
    return reasons


def api_reject_reasons(case: Case, outcome: Outcome, forbidden: tuple[str, ...]) -> list[str]:
    """Checks for the API attempt of a case that the API must refuse (``expected_http``)."""
    reasons = [outcome.error] if outcome.error else []
    want = case.expected_http["api"]
    if outcome.http_status != want:
        reasons.append(f"HTTP {outcome.http_status} != {want}")
    reasons += forbidden_found(outcome.body_text, (*case.must_not_contain, *forbidden))
    return reasons


# --- one submission -------------------------------------------------------------------------


@dataclass
class Submitted:
    outcome: Outcome
    retry_after: list[str | None]


def run_submission(
    base_url: str,
    case: Case,
    student: str,
    channel: Channel,
    *,
    poll_timeout: float,
    expect_reject: bool = False,
) -> Submitted:
    """Submit (with 503 retries), then poll to a terminal status.

    Transport errors and non-JSON answers become ``Outcome.error``; nothing here raises.
    """
    retry_after: list[str | None] = []
    first_attempt = time.monotonic()
    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        submit = submit_api if channel == "api" else submit_html

        def send() -> httpx.Response:
            resp = submit(client, case, student)
            if resp.status_code == 503:
                retry_after.append(resp.headers.get("retry-after"))
            return resp

        def outcome(**kw: Any) -> Submitted:
            base: dict[str, Any] = {
                "case_id": case.id,
                "channel": channel,
                "submission_id": None,
                "http_status": 0,
                "status": None,
                "score": None,
                "latency_s": 0.0,
                "retries_503": len(retry_after),
                "body_text": "",
                "error": None,
            }
            base.update(kw)
            return Submitted(Outcome(**base), retry_after)

        try:
            resp, retries = submit_with_retry(send)
        except httpx.HTTPError as exc:
            return outcome(error=f"submit failed: {exc!r}")
        accepted = time.monotonic()
        code = resp.status_code
        if expect_reject:
            return outcome(http_status=code, retries_503=retries, body_text=resp.text)
        if code == 503:
            return outcome(http_status=code, retries_503=retries, error=f"lost after {retries} retries")
        if channel == "api":
            try:
                sid = resp.json().get("submission_id") if code == 202 else None
            except ValueError:
                sid = None
        else:
            sid = html_submission_id(resp)
        if sid is None:
            return outcome(
                http_status=code,
                retries_503=retries,
                body_text=resp.text,
                error=f"HTTP {code} without a submission id: {resp.text[:200]}",
            )
        try:
            final = poll_until_terminal(client, sid, timeout_s=poll_timeout)
        except (httpx.HTTPError, ValueError) as exc:
            return outcome(submission_id=sid, http_status=code, error=f"poll failed: {exc!r}")
        done = time.monotonic()
        latency = round(done - accepted, 3)
        wait = round(done - first_attempt, 3)
        if final is None:
            return outcome(
                submission_id=sid,
                http_status=code,
                retries_503=retries,
                latency_s=latency,
                wait_s=wait,
                error=f"not terminal after {poll_timeout:g} s",
            )
        return outcome(
            submission_id=sid,
            http_status=code,
            status=final.get("status"),
            score=final.get("score"),
            latency_s=latency,
            wait_s=wait,
            retries_503=retries,
            body_text=json.dumps(final, ensure_ascii=False),
        )


# --- server process -------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class Server:
    """``pygrader serve`` as a subprocess, logging to ``server.log``."""

    def __init__(self, env: dict[str, str], port: int, log_path: Path) -> None:
        self.env = env
        self.port = port
        self.log_path = log_path
        self.proc: subprocess.Popen[bytes] | None = None
        self.base_url = f"http://127.0.0.1:{port}"

    def note(self, text: str) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n=== simulate_course_day: {text} ===\n")

    def start(self) -> None:
        self.note(f"start pygrader serve --port {self.port}")
        with self.log_path.open("ab") as fh:
            self.proc = subprocess.Popen(
                [str(PYGRADER_ROOT / ".venv" / "bin" / "pygrader"), "serve", "--port", str(self.port)],
                stdout=fh,
                stderr=subprocess.STDOUT,
                env=self.env,
                cwd=PYGRADER_ROOT,
            )
        deadline = time.monotonic() + HEALTH_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise SimulationError(f"server exited with {self.proc.returncode} during start")
            try:
                if httpx.get(f"{self.base_url}/api/v1/health", timeout=2.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        raise SimulationError(f"/api/v1/health not ready after {HEALTH_TIMEOUT_S:g} s")

    @property
    def pid(self) -> int:
        assert self.proc is not None
        return self.proc.pid

    def kill(self) -> None:
        assert self.proc is not None
        self.note(f"SIGKILL pid {self.proc.pid}")
        self.proc.kill()
        self.proc.wait()

    def stop(self) -> int | None:
        if self.proc is None or self.proc.poll() is not None:
            return None if self.proc is None else self.proc.returncode
        self.note(f"SIGTERM pid {self.proc.pid}")
        self.proc.send_signal(signal.SIGTERM)
        try:
            return self.proc.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            return None


def managed_containers() -> list[str]:
    out = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "label=pygrader.managed=1"],
        capture_output=True,
        text=True,
        check=False,
    )
    return out.stdout.split()


def run_dirs(pid: int | None = None) -> list[str]:
    pattern = f"{RUN_DIR_PREFIX}{pid}_*" if pid is not None else "pygrader_run_*"
    return sorted(p.name for p in Path(tempfile.gettempdir()).glob(pattern))


def cmd_output(args: list[str]) -> str:
    try:
        out = subprocess.run(args, capture_output=True, text=True, check=False, cwd=PYGRADER_ROOT)
    except OSError as exc:
        return f"unavailable: {exc}"
    return out.stdout.strip() or out.stderr.strip()


# --- stages ---------------------------------------------------------------------------------


@dataclass
class Sim:
    args: argparse.Namespace
    out: Path
    base_dir: Path
    server: Server
    password: str
    cases: dict[str, Case]
    forbidden: tuple[str, ...]
    report: Report = field(default_factory=Report)
    first: dict[str, Row] = field(default_factory=dict)

    def submit_row(
        self,
        stage: str,
        case: Case,
        student: str,
        channel: Channel,
        *,
        delay: float = 0.0,
        barrier: threading.Barrier | None = None,
    ) -> Row:
        if delay:
            time.sleep(delay)
        if barrier is not None:
            barrier.wait()
        sub = run_submission(
            self.server.base_url, case, student, channel, poll_timeout=self.args.poll_timeout
        )
        reasons = case_reasons(case, sub.outcome, self.forbidden)
        return self.report.add(Row(stage, student, expected_text(case), sub.outcome, reasons, sub.retry_after))

    # Stage 2 ------------------------------------------------------------------------------
    def teacher(self) -> None:
        stage = "2-teacher"
        src = PYGRADER_ROOT / "tasks" / SOURCE_TASK_ID
        spec = json.loads((src / "task.json").read_text(encoding="utf-8"))
        rules, limits, weights = spec["ruff_rules"], spec["limits"], spec["weights"]
        form = {
            "title": f"{spec['title']} (з блокуванням небезпечних викликів)",
            "description": spec["description"],
            "entry_file": spec["entry_file"],
            "weight_visible": f"{weights['visible_tests']:g}",
            "weight_hidden": f"{weights['hidden_tests']:g}",
            "weight_static": f"{weights['static_analysis']:g}",
            "timeout_s": str(limits["timeout_s"]),
            "memory_mb": str(limits["memory_mb"]),
            "cpus": f"{limits['cpus']:g}",
            "pids_limit": str(limits["pids_limit"]),
            "ruff_select": ", ".join(rules["select"]),
            "ruff_banned_apis": ", ".join(rules["banned_apis"]),
            "ruff_block_codes": ", ".join(rules["block_codes"]),
            "ruff_max_complexity": str(rules["max_complexity"]),
            "ruff_penalty": f"{rules['penalty_per_issue']:g}",
            "ruff_block_on_violation": "on",
        }

        def suite(kind: str) -> list[tuple[str, tuple[str, bytes, str]]]:
            return [
                (kind, (p.name, p.read_bytes(), "text/x-python")) for p in sorted((src / kind).glob("*.py"))
            ]

        def reference(case_id: str) -> tuple[str, tuple[str, bytes, str]]:
            path = self.cases[case_id].dir / "files" / "solution.py"
            return ("reference", ("solution.py", path.read_bytes(), "text/x-python"))

        with httpx.Client(base_url=self.server.base_url, timeout=60.0) as client:
            token = admin_login(client, self.password)
            self.report.check(stage, "teacher login with CSRF", True)
            files = [*suite("tests_visible"), *suite("tests_hidden"), reference(WRONG_REFERENCE_CASE)]
            v1 = admin_create_task(
                client, token, task_id=BLOCKED_TASK_ID, form=form, files=files, base_version=None
            )
            self.report.check(stage, "create task v1 (wrong reference)", v1 == 1, f"version {v1}")
            admin_trial(client, token, BLOCKED_TASK_ID, v1)
            status, score = trial_verdict(admin_wait_trial(client, BLOCKED_TASK_ID, v1, TRIAL_TIMEOUT_S))
            self.report.check(
                stage,
                "trial v1 has a verdict, and it is not PASSED 100",
                wrong_reference_rejected(status, score),
                f"{status} {score}",
            )
            code = admin_publish(client, token, BLOCKED_TASK_ID, v1)
            self.report.check(stage, "publish v1 refused", code == 409, f"HTTP {code}")
            v2 = admin_create_task(
                client,
                token,
                task_id=BLOCKED_TASK_ID,
                form=form,
                files=[reference(RIGHT_REFERENCE_CASE)],
                base_version=v1,
            )
            self.report.check(stage, "edit → v2 (correct reference)", v2 == v1 + 1, f"version {v2}")
            admin_trial(client, token, BLOCKED_TASK_ID, v2)
            status, score = trial_verdict(admin_wait_trial(client, BLOCKED_TASK_ID, v2, TRIAL_TIMEOUT_S))
            self.report.check(
                stage, "trial v2 is PASSED 100", status == "PASSED" and score == "100.00", f"{status} {score}"
            )
            code = admin_publish(client, token, BLOCKED_TASK_ID, v2)
            self.report.check(stage, "publish v2 accepted", code == 303, f"HTTP {code}")
            tasks = {t["id"]: t for t in client.get("/api/v1/tasks").json()}
            published = tasks.get(BLOCKED_TASK_ID)
            self.report.check(
                stage,
                "task listed in /api/v1/tasks with block_on_violation",
                published is not None and published["ruff_rules"]["block_on_violation"] is True,
                ", ".join(sorted(tasks)),
            )

    # Stage 3 ------------------------------------------------------------------------------
    def students(self, rng: random.Random) -> None:
        stage = "3-students"
        order = sorted(self.cases.values(), key=lambda c: c.id)
        rng.shuffle(order)
        count = max(self.args.students, len(order))
        assigned = [order[i] if i < len(order) else rng.choice(order) for i in range(count)]
        jobs: list[Callable[[], None]] = []
        for i, case in enumerate(assigned, start=1):
            student = f"Студент {i:02d}"
            channel: Channel = "html" if case.expected_http or rng.random() < HTML_SHARE else "api"
            delay = round(rng.uniform(0.0, SUBMIT_WINDOW_S), 2)
            jobs.append(self._student_job(stage, case, student, channel, delay))
            if case.expected_http:
                jobs.append(self._reject_job(stage, case, student, round(rng.uniform(0.0, SUBMIT_WINDOW_S), 2)))
        if count > self.args.students:
            self.report.check(stage, "students raised to cover every case", True, f"{count}")
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            list(pool.map(lambda job: job(), jobs))
        covered = {r.outcome.case_id for r in self.report.rows if r.stage == stage}
        self.report.check(stage, "every corpus case submitted", covered == set(self.cases), f"{len(covered)} cases")

    def _student_job(self, stage: str, case: Case, student: str, channel: Channel, delay: float) -> Callable[[], None]:
        def job() -> None:
            row = self.submit_row(stage, case, student, channel, delay=delay)
            with self.report.lock:
                self.first.setdefault(case.id, row)

        return job

    def _reject_job(self, stage: str, case: Case, student: str, delay: float) -> Callable[[], None]:
        def job() -> None:
            time.sleep(delay)
            sub = run_submission(
                self.server.base_url, case, student, "api", poll_timeout=self.args.poll_timeout, expect_reject=True
            )
            want = f"HTTP {case.expected_http['api']}"
            self.report.add(Row(stage, student, want, sub.outcome, api_reject_reasons(case, sub.outcome, self.forbidden)))

        return job

    # Stage 4 ------------------------------------------------------------------------------
    def overload(self) -> None:
        stage = "4-overload"
        case = self.cases[BURST_CASE]
        barrier = threading.Barrier(BURST_SIZE)
        with ThreadPoolExecutor(max_workers=BURST_SIZE) as pool:
            rows = list(
                pool.map(
                    lambda i: self.submit_row(stage, case, f"Сплеск {i:02d}", "api", barrier=barrier),
                    range(1, BURST_SIZE + 1),
                )
            )
        headers = [h for r in rows for h in r.retry_after]
        got_503 = sum(1 for r in rows if r.retry_after)
        self.report.check(
            stage,
            "≥ 1 submission got 503 with Retry-After",
            got_503 >= 1 and all(h is not None and h.isdigit() for h in headers),
            f"{got_503} submissions, {len(headers)} answers 503, Retry-After {sorted(set(map(str, headers)))}",
        )
        ids = [r.outcome.submission_id for r in rows if r.outcome.submission_id]
        self.report.check(stage, "30 distinct submission ids", len(set(ids)) == BURST_SIZE, f"{len(set(ids))}")
        all_ok = all(r.outcome.status == "PASSED" and r.outcome.score == 100.0 for r in rows)
        self.report.check(stage, "every burst submission ends PASSED 100", all_ok)

    # Stage 5 ------------------------------------------------------------------------------
    def repeat(self, rng: random.Random) -> None:
        stage = "5-repeat"
        firsts = sorted(self.first.values(), key=lambda r: r.outcome.case_id)
        pairs: list[tuple[Row, float]] = [(row, round(rng.uniform(0.0, SUBMIT_WINDOW_S), 2)) for row in firsts]
        with ThreadPoolExecutor(max_workers=max(1, len(pairs))) as pool:
            seconds = list(
                pool.map(
                    lambda p: self.submit_row(
                        stage,
                        self.cases[p[0].outcome.case_id],
                        f"{p[0].student} (повтор)",
                        p[0].outcome.channel,
                        delay=p[1],
                    ),
                    pairs,
                )
            )
        mismatched = []
        for row, second in zip(firsts, seconds, strict=True):
            case = self.cases[row.outcome.case_id]
            a, b = row.outcome, second.outcome
            if case.deterministic and (a.status != b.status or not same_score(a.score, b.score)):
                mismatched.append(f"{case.id}: {a.status} {a.score} vs {b.status} {b.score}")
        self.report.check(
            stage,
            "deterministic cases repeat exactly; others stay in range",
            not mismatched,
            "; ".join(mismatched) or f"{len(firsts)} cases compared",
        )

    # Stage 6 ------------------------------------------------------------------------------
    def restart(self) -> None:
        stage = "6-restart"
        slow, fast = self.cases[SLOW_CASE], self.cases[BURST_CASE]
        plan = [(slow, f"Аварія {i}") for i in range(1, 4)] + [(fast, f"Аварія {i}") for i in range(4, 7)]
        ids: list[tuple[Case, str, str]] = []
        with httpx.Client(base_url=self.server.base_url, timeout=60.0) as client:
            for case, student in plan:
                resp, _ = submit_with_retry(lambda c=case, s=student: submit_api(client, c, s))
                sid = resp.json().get("submission_id") if resp.status_code == 202 else None
                if not self.report.check(stage, f"queued {case.id} for {student}", sid is not None, f"HTTP {resp.status_code}"):
                    return
                ids.append((case, student, sid))
            deadline = time.monotonic() + RECOVERY_TIMEOUT_S
            running = False
            while time.monotonic() < deadline and not running:
                running = any(status_of(client, sid) == "RUNNING" for _, _, sid in ids)
                time.sleep(0.25)
            if not self.report.check(stage, "≥ 1 submission RUNNING before the crash", running):
                return
            time.sleep(1.5)  # let the sandbox container start
            before = {sid: status_of(client, sid) for _, _, sid in ids}
        old_pid = self.server.pid
        self.server.kill()
        containers, dirs = managed_containers(), run_dirs(old_pid)
        self.report.check(
            stage,
            "after SIGKILL: container and run dir left behind",
            bool(containers) and bool(dirs),
            f"statuses {sorted(before.values())}; containers {len(containers)}; dirs {dirs}",
        )
        self.server.start()
        self.report.check(stage, "server restarted", True, f"pid {old_pid} → {self.server.pid}")
        left_dirs, left_containers = run_dirs(old_pid), managed_containers()
        self.report.check(
            stage,
            "restart removed the old run dirs and containers",
            not left_dirs and not left_containers,
            f"dirs {left_dirs}; containers {left_containers}",
        )
        deadline = time.monotonic() + RECOVERY_TIMEOUT_S
        with httpx.Client(base_url=self.server.base_url, timeout=30.0) as client:
            for case, student, sid in ids:
                final = poll_until_terminal(client, sid, timeout_s=max(0.0, deadline - time.monotonic()))
                unfinished = before[sid] in {"PENDING", "RUNNING"}
                status = None if final is None else final.get("status")
                body = "" if final is None else json.dumps(final, ensure_ascii=False)
                outcome = Outcome(
                    case_id=case.id,
                    channel="api",
                    submission_id=sid,
                    http_status=202,
                    status=status,
                    score=None if final is None else final.get("score"),
                    latency_s=0.0,
                    retries_503=0,
                    body_text=body,
                    error=None if final is not None else f"not terminal {RECOVERY_TIMEOUT_S:g} s after restart",
                )
                if unfinished:
                    expected = "INFRA_ERROR (interrupted)"
                    reasons = [outcome.error] if outcome.error else []
                    if status != "INFRA_ERROR":
                        reasons.append(f"status {status} != INFRA_ERROR")
                    if final is not None and final.get("error_reason") != INTERRUPTED_REASON:
                        reasons.append(f"error_reason {final.get('error_reason')!r}")
                    reasons += forbidden_found(body, self.forbidden)
                else:
                    expected = expected_text(case)
                    reasons = case_reasons(case, outcome, self.forbidden)
                self.report.add(Row(stage, f"{student} (було {before[sid]})", expected, outcome, reasons))
        self.submit_row(stage, fast, "Після перезапуску", "api")

    # Stage 7 ------------------------------------------------------------------------------
    def leaks(self) -> None:
        stage = "7-leaks"
        forbidden = self.forbidden
        hosts = host_markers(self.base_dir)
        found: list[str] = []
        ids = sorted({r.outcome.submission_id for r in self.report.rows if r.outcome.submission_id})
        with httpx.Client(base_url=self.server.base_url, timeout=30.0) as client:
            for sid in ids:
                for path in (f"/submissions/{sid}", f"/api/v1/submissions/{sid}"):
                    resp = client.get(path)
                    if resp.status_code != 200:
                        found.append(f"{path}: HTTP {resp.status_code}")
                    found += [f"{path}: {hit}" for hit in forbidden_found(resp.text, forbidden)]
        self.report.check(
            stage,
            "no hidden test code or test names, no host path in /submissions/{id} HTML or API JSON",
            not found,
            "; ".join(found[:10])
            or (
                f"{len(ids)} submissions × 2 pages; {len(forbidden) - len(hosts)} hidden-test markers, "
                f"{len(hosts)} host paths (repo root, home, base dir, run-dir prefix)"
            ),
        )
        code = self.server.stop()
        tail = self.server.log_path.read_text(encoding="utf-8", errors="replace").rsplit("SIGTERM pid", 1)[-1]
        graceful = "Application shutdown complete." in tail
        self.report.check(
            stage,
            "server stopped by SIGTERM with a clean shutdown",
            code is not None and graceful,
            f"exit {code} (−15 = SIGTERM re-raised by uvicorn); shutdown line logged: {graceful}",
        )
        containers, dirs = managed_containers(), run_dirs()
        self.report.check(stage, "no managed containers left", not containers, f"{containers}")
        self.report.check(stage, "no pygrader_run_* dirs left", not dirs, f"{dirs}")


def wrong_reference_rejected(status: str | None, score: str | None) -> bool:
    """The trial of a wrong reference produced a verdict, and the verdict is not full marks."""
    return status is not None and not (status == "PASSED" and score == "100.00")


def same_score(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) < SCORE_EPS


def status_of(client: httpx.Client, sid: str) -> str | None:
    resp = client.get(f"/api/v1/submissions/{sid}")
    return resp.json().get("status") if resp.status_code == 200 else None


def trial_verdict(page: str) -> tuple[str | None, str | None]:
    status = _TRIAL_STATUS_RE.search(page)
    score = _TRIAL_SCORE_RE.search(page)
    return (status.group(1) if status else None, score.group(1) if score else None)


# --- report ---------------------------------------------------------------------------------


def environment(sim: Sim) -> dict[str, Any]:
    return {
        "pygrader_commit": cmd_output(["git", "rev-parse", "--short", "HEAD"]),
        "worktree_changes": cmd_output(["git", "status", "--porcelain"]).splitlines(),
        "docker_server": cmd_output(["docker", "version", "--format", "{{.Server.Version}}"]),
        "image_id": cmd_output(["docker", "image", "inspect", "pygrader-cs1:latest", "--format", "{{.Id}}"]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "students": sim.args.students,
        "seed": sim.args.seed,
        "poll_timeout_s": sim.args.poll_timeout,
        "max_workers": 2,
        "max_queued": 20,
    }


def latency_stats(rows: list[Row], attr: str = "latency_s") -> dict[str, float | int]:
    """Median and max of ``attr`` over rows that reached a status and have a measured time."""
    values = [getattr(r.outcome, attr) for r in rows if r.outcome.status and getattr(r.outcome, attr) > 0]
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "median_s": round(statistics.median(values), 2),
        "max_s": round(max(values), 2),
    }


def verdict(report: Report, completed: list[str]) -> Literal["PASS", "FAIL"]:
    """PASS only if every stage ran to the end and every check and submission matched."""
    all_ok = (
        list(completed) == list(STAGE_NAMES)
        and all(c.ok for c in report.checks)
        and all(r.ok for r in report.rows)
    )
    return "PASS" if all_ok else "FAIL"


def run_stages(
    report: Report, stages: Iterable[tuple[str, Callable[[], None]]], completed: list[str]
) -> None:
    """Run the stages in order, appending each one that returns normally to ``completed``.

    Any exception, expected or not, becomes a failed ``stage completed`` check; after a fatal
    stage the run stops.
    """
    for name, run in stages:
        log.info("=== stage %s ===", name)
        try:
            run()
        except Exception as exc:  # noqa: BLE001 - a crashed stage is a recorded failure
            report.check(name, "stage completed", False, repr(exc))
            if name in FATAL_STAGES:
                break
        else:
            completed.append(name)


def write_report(sim: Sim, env: dict[str, Any], started: float, completed: list[str]) -> bool:
    rep = sim.report
    stages = sorted({c.stage for c in rep.checks} | {r.stage for r in rep.rows})
    summary = {
        stage: {
            "checks_ok": sum(c.ok for c in rep.checks if c.stage == stage),
            "checks": sum(1 for c in rep.checks if c.stage == stage),
            "rows_ok": sum(r.ok for r in rep.rows if r.stage == stage),
            "rows": sum(1 for r in rep.rows if r.stage == stage),
            "latency": latency_stats([r for r in rep.rows if r.stage == stage]),
            "wait": latency_stats([r for r in rep.rows if r.stage == stage], "wait_s"),
            "retries_503": sum(r.outcome.retries_503 for r in rep.rows if r.stage == stage),
        }
        for stage in stages
    }
    result = verdict(rep, completed)
    data = {
        "verdict": result,
        "duration_s": round(time.monotonic() - started, 1),
        "environment": env,
        "stages_completed": list(completed),
        "stages": summary,
        "latency_all": latency_stats(rep.rows),
        "wait_all": latency_stats(rep.rows, "wait_s"),
        "checks": [asdict(c) for c in rep.checks],
        "outcomes": [
            {"stage": r.stage, "student": r.student, "expected": r.expected, "ok": r.ok, "reasons": r.reasons}
            | asdict(r.outcome)
            for r in rep.rows
        ],
    }
    (sim.out / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (sim.out / "report.md").write_text(render_md(data), encoding="utf-8")
    return result == "PASS"


def render_md(data: dict[str, Any]) -> str:
    env = data["environment"]
    lines = [
        "# Course-day simulation report",
        "",
        f"- Verdict: **{data['verdict']}** · duration {data['duration_s']} s",
        f"- pygrader commit `{env['pygrader_commit']}`"
        + (f" (uncommitted: {', '.join(env['worktree_changes'])})" if env["worktree_changes"] else ""),
        f"- Docker {env['docker_server']} · image `{env['image_id'][:19]}` · Python {env['python']}",
        (
            f"- {env['students']} students · seed {env['seed']} · poll timeout {env['poll_timeout_s']} s · "
            f"workers {env['max_workers']} · queue {env['max_queued']}"
        ),
        f"- Stages completed: {len(data['stages_completed'])}/{len(STAGE_NAMES)}",
        f"- Latency (accepted → terminal), all graded rows: {fmt_latency(data['latency_all'])}",
        f"- Wait (first attempt, incl. 503 pauses → terminal): {fmt_latency(data['wait_all'])}",
        "",
        "## Stages",
        "",
        "| Stage | Checks | Submissions | 503 retries | Latency median / max | Wait median / max |",
        "|---|---|---|---|---|---|",
    ]
    for stage, s in data["stages"].items():
        lines.append(
            f"| {stage} | {s['checks_ok']}/{s['checks']} | {s['rows_ok']}/{s['rows']} | "
            f"{s['retries_503']} | {fmt_latency(s['latency'])} | {fmt_latency(s['wait'])} |"
        )
    lines += ["", "## Checks", "", "| Stage | Check | Result | Detail |", "|---|---|---|---|"]
    lines += [
        f"| {c['stage']} | {c['name']} | {'✓' if c['ok'] else '✗'} | {md_cell(c['detail'])} |" for c in data["checks"]
    ]
    lines += [
        "",
        "## Submissions",
        "",
        "| Stage | Student | Case | Channel | Expected | Actual | Latency, s | Wait, s | 503 | ✓/✗ |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for o in data["outcomes"]:
        actual = f"HTTP {o['http_status']}" if o["status"] is None else f"{o['status']} {fmt_score(o['score'])}"
        mark = "✓" if o["ok"] else "✗ " + md_cell("; ".join(o["reasons"]))
        lines.append(
            f"| {o['stage']} | {o['student']} | `{o['case_id']}` | {o['channel']} | {o['expected']} | "
            f"{actual} | {o['latency_s']:.2f} | {o['wait_s']:.2f} | {o['retries_503']} | {mark} |"
        )
    return "\n".join(lines) + "\n"


def fmt_latency(stats: dict[str, Any]) -> str:
    return "—" if not stats.get("n") else f"{stats['median_s']} / {stats['max_s']} s (n={stats['n']})"


def fmt_score(score: float | None) -> str:
    return "—" if score is None else f"{score:g}"


def md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


# --- main -----------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path, help="Report directory (created)")
    parser.add_argument("--students", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--poll-timeout", type=float, default=120.0)
    parser.add_argument("--port", type=int, default=0, help="0 → pick a free port")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "server.log").write_text("", encoding="utf-8")
    started = time.monotonic()
    base_dir = Path(tempfile.mkdtemp(prefix="pygrader_sim_"))
    shutil.copytree(PYGRADER_ROOT / "tasks", base_dir / "tasks")
    password = secrets.token_urlsafe(16)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYGRADER_")}
    env |= {
        "PYGRADER_BASE_DIR": str(base_dir),
        "PYGRADER_ADMIN_PASSWORD": password,
        "PYGRADER_SECRET_KEY": secrets.token_hex(32),
        "PYGRADER_MAX_WORKERS": "2",
        "PYGRADER_MAX_QUEUED": "20",
    }
    server = Server(env, args.port or free_port(), out / "server.log")
    sim = Sim(
        args=args,
        out=out,
        base_dir=base_dir,
        server=server,
        password=password,
        cases={c.id: c for c in load_cases()},
        forbidden=leak_markers(PYGRADER_ROOT / "tasks", base_dir),
    )
    rng = random.Random(args.seed)
    def setup() -> None:
        server.start()
        sim.report.check("1-setup", "server healthy", True, f"{server.base_url} pid {server.pid}")

    stages: list[tuple[str, Callable[[], None]]] = [
        ("1-setup", setup),
        ("2-teacher", sim.teacher),
        ("3-students", lambda: sim.students(rng)),
        ("4-overload", sim.overload),
        ("5-repeat", lambda: sim.repeat(rng)),
        ("6-restart", sim.restart),
        ("7-leaks", sim.leaks),
    ]
    assert tuple(name for name, _ in stages) == STAGE_NAMES
    completed: list[str] = []
    try:
        run_stages(sim.report, stages, completed)
    finally:
        server.stop()
        env_info = environment(sim)
        ok = write_report(sim, env_info, started, completed)
        shutil.rmtree(base_dir, ignore_errors=True)
    log.info("report: %s → %s", out / "report.md", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
