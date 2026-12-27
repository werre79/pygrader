import contextlib
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from pygrader.models import GradingResult, ScoreBreakdown
from pygrader.storage import SubmissionStorage
from pygrader.tasks import InfraConfigError, TaskNotFoundError, load_task


def _make_result(
    sub_id: str,
    *,
    task_id: str = "task_01",
    status: str = "PENDING",
    score: float | None = None,
    created_at: str = "2026-12-01T10:00:00+02:00",
) -> GradingResult:
    breakdown = (
        ScoreBreakdown(visible_score=40.0, hidden_score=40.0, static_score=20.0)
        if status == "PASSED"
        else None
    )
    return GradingResult(
        submission_id=sub_id,
        task_id=task_id,
        student_name="Студент А.",
        filename="solution.py",
        created_at=created_at,
        duration_ms=10,
        status=status,
        score=score,
        max_score=100.0,
        breakdown=breakdown,
    )


def test_storage_crud_and_filtering(tmp_path):
    storage = SubmissionStorage(tmp_path / "pygrader.db")
    storage.init_db()

    pending = _make_result("sub-1", task_id="task_01", created_at="2026-12-01T10:00:00+02:00")
    passed_other = _make_result(
        "sub-2",
        task_id="task_02",
        status="PASSED",
        score=100.0,
        created_at="2026-12-01T10:01:00+02:00",
    )
    failed = _make_result(
        "sub-3",
        task_id="task_01",
        status="FAILED",
        score=10.0,
        created_at="2026-12-01T10:02:00+02:00",
    )
    storage.save_result(pending)
    storage.save_result(passed_other)
    storage.save_result(failed)

    updated = pending.model_copy(update={"status": "PASSED", "score": 96.0})
    storage.update_result(updated)

    loaded = storage.get_submission("sub-1")
    assert loaded is not None and loaded.status == "PASSED" and loaded.score == 96.0
    assert storage.get_submission("missing") is None

    by_task = storage.list_submissions(task_id="task_01")
    assert [r.submission_id for r in by_task] == ["sub-3", "sub-1"]

    by_status = storage.list_submissions(status="PASSED")
    assert [r.submission_id for r in by_status] == ["sub-2", "sub-1"]

    page_two = storage.list_submissions(limit=1, offset=1)
    assert len(page_two) == 1 and page_two[0].submission_id == "sub-2"


def test_wal_and_concurrent_writes(tmp_path):
    db_path = tmp_path / "pygrader.db"
    storage = SubmissionStorage(db_path)
    storage.init_db()

    with sqlite3.connect(db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    def _worker(idx: int) -> None:
        sub_id = f"sub-{idx}"
        rec = _make_result(sub_id, created_at=f"2026-12-01T10:00:{idx:02d}+02:00")
        storage.save_result(rec)
        storage.update_result(rec.model_copy(update={"status": "PASSED", "score": 100.0}))
        assert storage.get_submission(sub_id) is not None

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_worker, i) for i in range(10)]
        for fut in futures:
            fut.result()

    assert len(storage.list_submissions(limit=20)) == 10


def test_recover_interrupted_runs(tmp_path):
    storage = SubmissionStorage(tmp_path / "pygrader.db")
    storage.init_db()

    storage.save_result(_make_result("s-pending", status="PENDING", score=None))
    storage.save_result(_make_result("s-running", status="RUNNING", score=None))
    storage.save_result(_make_result("s-passed", status="PASSED", score=100.0))

    recovered = storage.recover_interrupted_runs()
    assert recovered == 2

    for sid in ("s-pending", "s-running"):
        row = storage.get_submission(sid)
        assert row is not None
        assert row.status == "INFRA_ERROR"
        assert row.score is None
        assert row.error_reason

    passed = storage.get_submission("s-passed")
    assert passed is not None and passed.status == "PASSED" and passed.score == 100.0


def test_load_task_errors_and_listing(tmp_path):
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()

    with pytest.raises(TaskNotFoundError):
        load_task("nonexistent", tasks_dir)
    with pytest.raises(TaskNotFoundError):
        load_task("../evil", tasks_dir)

    bad_json_dir = tasks_dir / "bad_json"
    bad_json_dir.mkdir()
    (bad_json_dir / "task.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(InfraConfigError):
        load_task("bad_json", tasks_dir)

    bad_weights_dir = tasks_dir / "bad_weights"
    bad_weights_dir.mkdir()
    (bad_weights_dir / "task.json").write_text(
        '{"id": "bad_weights", "title": "Bad", "description": "D", "entry_file": "s.py", '
        '"weights": {"visible_tests": 50, "hidden_tests": 40, "static_analysis": 20}}',
        encoding="utf-8",
    )
    with pytest.raises(InfraConfigError):
        load_task("bad_weights", tasks_dir)

    good_dir = tasks_dir / "task_01"
    good_dir.mkdir()
    (good_dir / "task.json").write_text(
        '{"id": "task_01", "title": "Good", "description": "D", "entry_file": "solution.py"}',
        encoding="utf-8",
    )
    spec = load_task("task_01", tasks_dir)
    assert spec.id == "task_01" and spec.weights.total == 100.0


def test_storage_closes_connections_and_skips_wal_pragma_on_reads(tmp_path, monkeypatch):
    real_connect = sqlite3.connect
    tracked: list[tuple[object, list[str]]] = []

    class _ConnProxy:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner
            self.closed = False
            self.sqls: list[str] = []
            tracked.append((self, self.sqls))

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._inner.__exit__(exc_type, exc, tb)

        def execute(self, sql: str, *args, **kwargs):
            self.sqls.append(sql)
            return self._inner.execute(sql, *args, **kwargs)

        def executescript(self, sql: str):
            self.sqls.append(sql)
            return self._inner.executescript(sql)

        def close(self) -> None:
            self.closed = True
            self._inner.close()

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def __setattr__(self, name: str, value: object) -> None:
            if name in {"_inner", "closed", "sqls"}:
                object.__setattr__(self, name, value)
            else:
                setattr(self._inner, name, value)

    monkeypatch.setattr(
        "pygrader.storage.sqlite3.connect",
        lambda *args, **kwargs: _ConnProxy(real_connect(*args, **kwargs)),
    )

    storage = SubmissionStorage(tmp_path / "closed.db")
    storage.init_db()
    rec = _make_result("sub-close", status="PASSED", score=100.0)
    storage.save_result(rec)
    storage.update_result(rec)
    assert storage.get_submission("sub-close") is not None
    assert len(storage.list_submissions()) == 1
    assert storage.recover_interrupted_runs() == 0

    assert len(tracked) == 6
    assert all(proxy.closed for proxy, _ in tracked)  # type: ignore[attr-defined]
    # PRAGMA journal_mode=WAL belongs only in init_db(), not subsequent CRUD/read calls
    for _, sqls in tracked[1:]:
        assert not any("journal_mode=WAL" in s for s in sqls)


def test_storage_closes_connection_when_pragma_fails(tmp_path, monkeypatch):
    real_connect = sqlite3.connect
    created: list[object] = []

    class _FailingPragmaConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner
            self.closed = False
            created.append(self)

        def execute(self, sql: str, *args, **kwargs):
            if "PRAGMA synchronous" in sql:
                raise sqlite3.OperationalError("database is locked")
            return self._inner.execute(sql, *args, **kwargs)

        def close(self) -> None:
            self.closed = True
            self._inner.close()

        def __setattr__(self, name: str, value: object) -> None:
            if name in {"_inner", "closed"}:
                object.__setattr__(self, name, value)
            else:
                setattr(self._inner, name, value)

    monkeypatch.setattr(
        "pygrader.storage.sqlite3.connect",
        lambda *args, **kwargs: _FailingPragmaConn(real_connect(*args, **kwargs)),
    )

    storage = SubmissionStorage(tmp_path / "fail_pragma.db")
    with pytest.raises(sqlite3.OperationalError):
        storage.init_db()
    assert len(created) == 1
    assert created[0].closed is True  # type: ignore[attr-defined]


def test_load_task_rejects_bad_entry_file_as_infra_config_error(tmp_path):
    tasks_dir = tmp_path / "tasks"
    bad_dir = tasks_dir / "bad_entry"
    bad_dir.mkdir(parents=True)
    (bad_dir / "task.json").write_text(
        '{"id": "bad_entry", "title": "Bad", "description": "D", "entry_file": "../evil.py"}',
        encoding="utf-8",
    )
    with pytest.raises(InfraConfigError):
        load_task("bad_entry", tasks_dir)


@pytest.mark.parametrize("trials", [True, False])
def test_recover_interrupted_runs_removes_only_the_code_of_trials(tmp_path, trials):
    import os

    storage = SubmissionStorage(tmp_path / "pygrader.db")
    storage.init_db()
    runs_dir = tmp_path / "runs"
    sub_id = "sub-chmod000"
    storage.save_result(_make_result(sub_id, status="RUNNING", score=None))

    sub_dir = runs_dir / sub_id / "submission"
    locked = sub_dir / "locked"
    locked.mkdir(parents=True)
    (locked / "secret.py").write_text("x = 1\n", encoding="utf-8")
    os.chmod(locked, 0o000)

    recovered = storage.recover_interrupted_runs(runs_dir=runs_dir, trials=trials)
    assert recovered == 1
    assert sub_dir.exists() is not trials
    assert (runs_dir / sub_id / "results.json").is_file()
    if not trials:
        os.chmod(locked, 0o700)
        assert (locked / "secret.py").is_file()


def test_list_submissions_clamps_extreme_offset_and_limit(tmp_path):
    storage = SubmissionStorage(tmp_path / "pygrader.db")
    storage.init_db()
    storage.save_result(_make_result("sub-clamp", status="PASSED", score=100.0))

    assert storage.list_submissions(limit=10**20, offset=2**100) == []
    assert [r.submission_id for r in storage.list_submissions(limit=10**20, offset=-5)] == [
        "sub-clamp"
    ]



def test_list_submissions_orders_by_instant_across_utc_offsets(tmp_path):
    storage = SubmissionStorage(tmp_path / "db.sqlite")
    storage.init_db()
    # 10:30 UTC is later than 12:00+02:00 (= 10:00 UTC) although it sorts earlier as text.
    storage.save_result(_make_result("legacy-local", created_at="2026-12-06T12:00:00+02:00"))
    storage.save_result(_make_result("new-utc", created_at="2026-12-06T10:30:00+00:00"))
    assert [r.submission_id for r in storage.list_submissions()] == ["new-utc", "legacy-local"]


def test_now_iso_is_utc():
    from pygrader.grader import _now_iso

    assert _now_iso().endswith("+00:00")


def _spawn_dead_pid() -> int:
    import subprocess

    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def _set_owner_pid(db_path, submission_id: str, pid: int | None) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE submissions SET owner_pid = ? WHERE id = ?", (pid, submission_id))


def test_save_result_records_owning_process_pid(tmp_path):
    import os

    storage = SubmissionStorage(tmp_path / "pygrader.db")
    storage.init_db()
    storage.save_result(_make_result("s-own", status="PENDING", score=None))
    with sqlite3.connect(tmp_path / "pygrader.db") as conn:
        (pid,) = conn.execute("SELECT owner_pid FROM submissions WHERE id = 's-own'").fetchone()
    assert pid == os.getpid()


def test_recover_skips_unfinished_rows_owned_by_another_live_process(tmp_path):
    import subprocess

    db_path = tmp_path / "pygrader.db"
    runs_dir = tmp_path / "runs"
    storage = SubmissionStorage(db_path)
    storage.init_db()
    for sid in ("s-live", "s-dead", "s-legacy"):
        storage.save_result(_make_result(sid, status="RUNNING", score=None))
        (runs_dir / sid / "submission").mkdir(parents=True)

    live = subprocess.Popen(["sleep", "30"])
    try:
        _set_owner_pid(db_path, "s-live", live.pid)
        _set_owner_pid(db_path, "s-dead", _spawn_dead_pid())
        _set_owner_pid(db_path, "s-legacy", None)

        assert storage.recover_interrupted_runs(runs_dir=runs_dir) == 2
    finally:
        live.kill()
        live.wait()

    live_row = storage.get_submission("s-live")
    assert live_row is not None and live_row.status == "RUNNING"
    assert (runs_dir / "s-live" / "submission").is_dir()
    assert not (runs_dir / "s-live" / "results.json").exists()
    for sid in ("s-dead", "s-legacy"):
        row = storage.get_submission(sid)
        assert row is not None and row.status == "INFRA_ERROR"
        assert (runs_dir / sid / "submission").is_dir()


def test_init_db_adds_owner_pid_column_to_legacy_database(tmp_path):
    db_path = tmp_path / "pygrader.db"
    legacy = _make_result("s-old", status="PENDING", score=None)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE submissions (id TEXT PRIMARY KEY, task_id TEXT NOT NULL, "
            "student_name TEXT NOT NULL, filename TEXT NOT NULL, status TEXT NOT NULL, "
            "score REAL, max_score REAL NOT NULL, duration_ms INTEGER NOT NULL, "
            "created_at TEXT NOT NULL, report_json TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO submissions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                legacy.submission_id, legacy.task_id, legacy.student_name, legacy.filename,
                legacy.status, None, legacy.max_score, 0, legacy.created_at,
                legacy.model_dump_json(),
            ),
        )
    storage = SubmissionStorage(db_path)
    storage.init_db()
    storage.init_db()  # idempotent
    assert storage.recover_interrupted_runs() == 1
    row = storage.get_submission("s-old")
    assert row is not None and row.status == "INFRA_ERROR"


def test_replaced_result_keeps_the_old_one(tmp_path):
    storage = SubmissionStorage(tmp_path / "pygrader.db")
    storage.init_db()
    first = _make_result("s-1", status="PARTIAL", score=60.0)
    storage.save_result(first)
    storage.save_result(_make_result("s-2", status="PARTIAL", score=10.0))
    for score in (80.0, 75.0):
        assert storage.replace_result(_make_result("s-1", status="PARTIAL", score=score)) is True

    current = storage.get_submission("s-1")
    assert (current.score, current.created_at) == (75.0, first.created_at)
    assert [result.score for result in storage.earlier_results("s-1")] == [80.0, 60.0]
    assert storage.earlier_results("s-1")[-1] == first
    assert storage.earlier_results("s-2") == []
    assert sorted(result.score for result in storage.all_submissions()) == [10.0, 75.0]
    assert [result.score for result in storage.list_submissions(status="PARTIAL", limit=5)].count(75.0) == 1


def test_replace_after_delete_changes_nothing(tmp_path):
    storage = SubmissionStorage(tmp_path / "pygrader.db")
    storage.init_db()
    storage.save_result(_make_result("s-1", status="PASSED", score=100.0))
    storage.replace_result(_make_result("s-1", status="FAILED", score=0.0))
    assert storage.delete_submission("s-1") is True
    assert storage.delete_submission("s-1") is False
    assert storage.replace_result(_make_result("s-1", status="PASSED", score=100.0)) is False
    assert storage.get_submission("s-1") is None
    assert storage.earlier_results("s-1") == []


@pytest.mark.parametrize("status", ["PENDING", "RUNNING"])
def test_row_being_graded_is_not_deleted(tmp_path, status):
    storage = SubmissionStorage(tmp_path / "pygrader.db")
    storage.init_db()
    storage.save_result(_make_result("s-1", status=status))
    assert storage.delete_submission("s-1") is False
    assert storage.get_submission("s-1").status == status


def test_all_submissions_have_no_limit(tmp_path):
    db_path = tmp_path / "pygrader.db"
    storage = SubmissionStorage(db_path)
    storage.init_db()
    storage.save_result(_make_result("newest", created_at="2026-12-03T10:00:00+00:00"))
    storage.save_result(_make_result("other", task_id="task_02", created_at="2026-12-02T10:00:00+00:00"))
    storage.save_result(_make_result("oldest", created_at="2026-12-01T10:00:00+00:00"))
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 1100) "
            "INSERT INTO submissions SELECT 'copy-' || i, task_id, student_name, filename, status, score, "
            "max_score, duration_ms, '2026-12-02T12:00:00+00:00', report_json, owner_pid "
            "FROM n, submissions WHERE id = 'oldest'"
        )
    everything = storage.all_submissions()
    assert len(everything) == 1103
    assert (everything[0].submission_id, everything[-1].submission_id) == ("newest", "oldest")
    assert [result.submission_id for result in storage.all_submissions("task_02")] == ["other"]


def test_database_of_stage_2_opens(tmp_path):
    """The schema of 3c9de6a and a report written before ``graded_at``."""
    db_path = tmp_path / "pygrader.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            "CREATE TABLE submissions (id TEXT PRIMARY KEY, task_id TEXT NOT NULL, "
            "student_name TEXT NOT NULL, filename TEXT NOT NULL, status TEXT NOT NULL, score REAL, "
            "max_score REAL NOT NULL, duration_ms INTEGER NOT NULL, created_at TEXT NOT NULL, "
            "report_json TEXT NOT NULL, owner_pid INTEGER);"
            "CREATE INDEX idx_submissions_task_status_created "
            "ON submissions (task_id, status, created_at DESC);"
            "CREATE INDEX idx_submissions_status_created ON submissions (status, created_at DESC);"
        )
        for sub_id in ("s-1", "s-2"):
            old = _make_result(sub_id, status="PASSED", score=100.0)
            conn.execute(
                "INSERT INTO submissions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sub_id, old.task_id, old.student_name, old.filename, old.status, old.score, 100.0, 10,
                 old.created_at, old.model_dump_json(exclude={"graded_at"}), 1),
            )
    storage = SubmissionStorage(db_path)
    storage.init_db()
    assert [result.graded_at for result in storage.all_submissions()] == [None, None]
    assert storage.replace_result(_make_result("s-1", status="FAILED", score=0.0))
    assert [result.score for result in storage.earlier_results("s-1")] == [100.0]
    assert storage.delete_submission("s-1") and storage.compact()
    assert [result.submission_id for result in storage.all_submissions()] == ["s-2"]


def test_compact_says_when_the_database_is_busy(tmp_path):
    db_path = tmp_path / "pygrader.db"
    storage = SubmissionStorage(db_path)
    storage.init_db()
    storage.save_result(_make_result("s-1", status="PASSED", score=100.0))
    with contextlib.closing(sqlite3.connect(db_path, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        assert storage.compact() is False
        assert time.monotonic() - started < 4
        other.execute("ROLLBACK")
    assert storage.compact() is True
    assert storage.get_submission("s-1").score == 100.0


def test_update_result_raises_when_row_is_missing(tmp_path):
    from pygrader.storage import SubmissionNotFoundError

    storage = SubmissionStorage(tmp_path / "pygrader.db")
    storage.init_db()
    with pytest.raises(SubmissionNotFoundError, match="s-ghost"):
        storage.update_result(_make_result("s-ghost", status="PASSED", score=100.0))
    assert storage.get_submission("s-ghost") is None
