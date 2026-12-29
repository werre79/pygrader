from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_web import PROJECT_ROOT, _DeferredExecutor, _healthy, _make_settings

from pygrader.libraries import LIBRARIES, read_lock
from pygrader.storage import SubmissionStorage
from pygrader.task_store import TaskStore
from pygrader.web import admin as admin_mod
from pygrader.web.app import create_app

PASSWORD = "s3cret"
_CSRF_RE = re.compile(r'name="csrf_token" value="([^"]+)"')


def _start(settings, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, _DeferredExecutor]:
    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr("pygrader.web.app.check_docker_health", _healthy)
    executor = _DeferredExecutor()
    return TestClient(create_app(settings=settings, executor=executor)), executor


async def _no_wait(_seconds: float) -> None:
    return None


@pytest.fixture
def admin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    settings = replace(_make_settings(tmp_path), admin_password=PASSWORD, secret_key="k" * 32)
    monkeypatch.setattr(admin_mod.asyncio, "sleep", _no_wait)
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
    ["/admin", "/admin/tasks/new", "/admin/tasks/demo_sum/edit", "/admin/tasks/demo_sum/versions/1"],
)
def test_admin_pages_require_login(admin: SimpleNamespace, path: str) -> None:
    resp = admin.client.get(path, follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"].startswith("/admin/login")


def test_login_wrong_password_is_rejected(admin: SimpleNamespace) -> None:
    slept: list[float] = []

    async def record(seconds: float) -> None:
        slept.append(seconds)

    admin.monkeypatch.setattr(admin_mod.asyncio, "sleep", record)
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


# --- Task forms -------------------------------------------------------------------------

VIS_TEST = b"from solution import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
HID_TEST = b"from solution import add\n\n\ndef test_neg():\n    assert add(-1, -2) == -3  # HIDDEN_MARKER_42\n"
REF = b"def add(a, b):\n    return a + b\n"


def task_form(token: str, **overrides: str) -> dict[str, str]:
    form = {
        "csrf_token": token,
        "task_id": "demo_sum",
        "title": "Сума двох чисел",
        "description": "Реалізуйте add(a, b).\nПоверніть суму.",
        "entry_file": "solution.py",
        "weight_visible": "40",
        "weight_hidden": "40",
        "weight_static": "20",
        "timeout_s": "10",
        "memory_mb": "256",
        "cpus": "1",
        "pids_limit": "64",
    }
    form.update(overrides)
    return form


def files(
    visible: dict[str, bytes] | None = None,
    hidden: dict[str, bytes] | None = None,
    reference: tuple[str, bytes] | None = ("solution.py", REF),
) -> list[tuple[str, tuple[str, bytes, str]]]:
    out = []
    for name, data in (visible if visible is not None else {"test_vis.py": VIS_TEST}).items():
        out.append(("tests_visible", (name, data, "text/x-python")))
    for name, data in (hidden if hidden is not None else {"test_hid.py": HID_TEST}).items():
        out.append(("tests_hidden", (name, data, "text/x-python")))
    if reference is not None:
        out.append(("reference", (reference[0], reference[1], "application/octet-stream")))
    return out


def create_demo(admin: SimpleNamespace, token: str) -> None:
    resp = admin.client.post("/admin/tasks/new", data=task_form(token), files=files(), follow_redirects=False)
    assert resp.status_code == 303, resp.text
    assert resp.headers["location"] == "/admin/tasks/demo_sum/versions/1"


def test_create_task_happy_path(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    create_demo(admin, token)
    page = admin.client.get("/admin/tasks/demo_sum/versions/1")
    assert page.status_code == 200
    assert "Чернетка" in page.text
    assert admin.client.get("/tasks/demo_sum").status_code == 404
    assert "demo_sum" in admin.client.get("/admin").text


def test_new_task_form_explains_formats(admin: SimpleNamespace) -> None:
    login(admin.client)
    page = admin.client.get("/admin/tasks/new").text
    assert ".zip" in page
    assert "pd.testing.assert_frame_equal" in page and "ax.get_title()" in page
    assert "сума = 100" in page
    assert "Розширені налаштування Ruff" in page
    assert "3 МіБ" in page


def ticked(page: str) -> list[str]:
    return re.findall(r'name="library_(\w+)" value="on"[^>]*\bchecked', page)


def versions_of(*names: str) -> list[str]:
    lock = read_lock(PROJECT_ROOT)
    assert lock is not None
    return [f"{name} {lock.versions[name]}" for name in names]


def test_form_with_libraries(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    page = admin.client.get("/admin/tasks/new").text
    assert ticked(page) == [] and all(name in page for name in versions_of(*LIBRARIES))

    form = task_form(token, library_matplotlib="on")
    resp = admin.client.post("/admin/tasks/new", data=form, files=files(), follow_redirects=False)
    assert resp.status_code == 303, resp.text
    store = TaskStore.from_settings(admin.settings)
    assert store.resolve_version("demo_sum", 1).spec.libraries == ("numpy", "matplotlib")
    assert ticked(admin.client.get("/admin/tasks/demo_sum/edit").text) == ["numpy", "matplotlib"]
    assert ticked(admin.client.get("/admin/tasks/new?copy_from=demo_sum").text) == ["numpy", "matplotlib"]

    form = task_form(token, base_version="1")  # nothing is ticked any more
    resp = admin.client.post("/admin/tasks/demo_sum/edit", data=form, follow_redirects=False)
    assert resp.status_code == 303, resp.text
    assert store.resolve_version("demo_sum", 2).spec.libraries == ()


def test_form_keeps_libraries_and_says_what_is_wrong_with_them(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    resp = admin.client.post(
        "/admin/tasks/new",
        data=task_form(token, library_pandas="on", memory_mb="64"),
        files=files(visible={"test_vis.py": b"import pandas\nimport scipy\n" + VIS_TEST}),
    )
    assert resp.status_code == 422 and ticked(resp.text) == ["pandas"]
    assert "Завдання з бібліотеками потребує щонайменше 128 МіБ пам’яті й 0,25 процесора" in resp.text
    assert "Видимі тести: test_vis.py імпортує scipy, але цю бібліотеку" in resp.text
    assert "імпортує pandas" not in resp.text


RANDOM = {"weight_hidden": "20", "weight_random": "20"}


def test_task_with_random_data(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    store = TaskStore.from_settings(admin.settings)
    text = "# сума\r\nadd(integers(0, 9), 1)\r\n"
    form = task_form(token, random_data=text, **RANDOM)
    resp = admin.client.post("/admin/tasks/new", data=form, files=files(), follow_redirects=False)
    assert resp.status_code == 303, resp.text
    spec = store.resolve_version("demo_sum", 1).spec
    assert (spec.random_data, spec.weights.random_data) == ("# сума\nadd(integers(0, 9), 1)", 20)
    fields = admin_mod.fields_from_spec(spec)
    assert (fields["random_data"], fields["weight_random"]) == (spec.random_data, "20")
    assert (admin_mod.default_fields()["random_data"], admin_mod.default_fields()["weight_random"]) == ("", "0")


def test_mistake_in_random_data(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    form = task_form(token, random_data="add(1, 2)\r\n\r\nsub(1, 2)", **RANDOM)
    resp = admin.client.post("/admin/tasks/new", data=form, files=files())
    assert resp.status_code == 422 and "рядок 3" in resp.text and "«sub»" in resp.text
    assert not (admin.settings.web_tasks_root / "demo_sum").exists()

    broken = ("solution.py", b"def add(a, b:\n")  # what the reference has inside is not known yet
    resp = admin.client.post("/admin/tasks/new", data=form, files=files(reference=broken))
    assert resp.status_code == 422 and "Еталонний" in resp.text and "«sub»" not in resp.text


def test_pages_show_libraries_and_versions(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    store = TaskStore.from_settings(admin.settings)
    for version, more in ((1, {}), (2, {"library_matplotlib": "on", "base_version": "1"})):
        path = "/admin/tasks/new" if version == 1 else "/admin/tasks/demo_sum/edit"
        form = task_form(token, **more)
        assert admin.client.post(path, data=form, files=files(), follow_redirects=False).status_code == 303
        store.publish("demo_sum", version)
        line = ", ".join(versions_of("numpy", "matplotlib"))
        for page in ("/tasks/demo_sum", f"/admin/tasks/demo_sum/versions/{version}"):
            text = admin.client.get(page).text
            assert (line in text, "ібліотеки" in text) == ((version == 2,) * 2), page


def test_pages_without_the_list_of_versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PyGrader installed without ``docker/`` knows the names only."""
    built_in = tmp_path / "tasks"
    built_in.mkdir()
    settings = replace(_make_settings(tmp_path), base_dir=tmp_path, tasks_dir=built_in, admin_password=PASSWORD)
    client, _ = _start(settings, monkeypatch)
    with client:
        login(client)
        page = client.get("/admin/tasks/new").text
    assert re.findall(r'value="on"\s*> (\w+)</label>', page) == list(LIBRARIES)


def test_create_invalid_task_shows_errors_and_keeps_values(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    bad_test = b"from solution import f\n\ndef test_a():\n    assert eval(f()) == 1\n"
    resp = admin.client.post(
        "/admin/tasks/new",
        data=task_form(token, weight_visible="50", title="Моя задача"),
        files=files(visible={"test_vis.py": bad_test}),
    )
    assert resp.status_code == 422
    assert "100" in resp.text
    assert "eval()" in resp.text
    assert 'value="Моя задача"' in resp.text
    assert not (admin.settings.web_tasks_root / "demo_sum").exists()


def test_create_without_reference_is_rejected(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    resp = admin.client.post("/admin/tasks/new", data=task_form(token), files=files(reference=None))
    assert resp.status_code == 422
    assert "Еталонний розв" in resp.text


def test_create_with_existing_id_is_rejected(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    resp = admin.client.post(
        "/admin/tasks/new", data=task_form(token, task_id="task_01_grade_stats"), files=files()
    )
    assert resp.status_code == 422
    assert "вже існує" in resp.text


def test_edit_without_files_keeps_previous_suites(admin: SimpleNamespace) -> None:
    from pygrader.task_store import TaskStore

    token = login(admin.client)
    create_demo(admin, token)
    edit_page = admin.client.get("/admin/tasks/demo_sum/edit").text
    assert 'value="Сума двох чисел"' in edit_page
    resp = admin.client.post(
        "/admin/tasks/demo_sum/edit",
        data=task_form(token, title="Нова назва", base_version="1"),
        files=[("tests_visible", ("", b"", "application/octet-stream"))],
        follow_redirects=False,
    )
    assert resp.status_code == 303, resp.text
    store = TaskStore.from_settings(admin.settings)
    v1, v2 = store.resolve_version("demo_sum", 1), store.resolve_version("demo_sum", 2)
    assert v2.spec.title == "Нова назва"
    for suite in ("tests_visible", "tests_hidden"):
        assert store.suite_files(v2, suite) == store.suite_files(v1, suite)
    assert store.reference_file(v2) == store.reference_file(v1)


def test_edit_with_new_files_replaces_whole_suite(admin: SimpleNamespace) -> None:
    from pygrader.task_store import TaskStore

    token = login(admin.client)
    create_demo(admin, token)
    new_test = b"from solution import add\n\n\ndef test_zero():\n    assert add(0, 0) == 0\n"
    resp = admin.client.post(
        "/admin/tasks/demo_sum/edit",
        data=task_form(token, base_version="1"),
        files=files(visible={"test_zero.py": new_test}, hidden={}, reference=None),
        follow_redirects=False,
    )
    assert resp.status_code == 303, resp.text
    store = TaskStore.from_settings(admin.settings)
    v2 = store.resolve_version("demo_sum", 2)
    assert store.suite_files(v2, "tests_visible") == {"test_zero.py": new_test}
    assert store.suite_files(v2, "tests_hidden") == {"test_hid.py": HID_TEST}


def test_edit_with_stale_base_version_is_409(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    create_demo(admin, token)
    data = task_form(token, base_version="1")
    assert admin.client.post("/admin/tasks/demo_sum/edit", data=data, follow_redirects=False).status_code == 303
    resp = admin.client.post("/admin/tasks/demo_sum/edit", data=data)
    assert resp.status_code == 409
    assert "відкрийте форму заново" in resp.text


def test_builtin_task_edit_is_404_but_copy_works(admin: SimpleNamespace) -> None:
    from pygrader.task_store import TaskStore

    token = login(admin.client)
    resp = admin.client.get("/admin/tasks/task_01_grade_stats/edit")
    assert resp.status_code == 404
    assert "Створіть копію" in resp.text
    copy_page = admin.client.get("/admin/tasks/new?copy_from=task_01_grade_stats").text
    assert "Аналіз оцінок групи" in copy_page
    ref = (
        b"def summarize_grades(grades):\n"
        b"    return {'count': len(grades)}\n"
    )
    resp = admin.client.post(
        "/admin/tasks/new?copy_from=task_01_grade_stats",
        data=task_form(token, task_id="grades_copy", copy_from="task_01_grade_stats"),
        files=[("reference", ("solution.py", ref, "text/x-python"))],
        follow_redirects=False,
    )
    assert resp.status_code == 303, resp.text
    store = TaskStore.from_settings(admin.settings)
    copy = store.resolve_version("grades_copy", 1)
    builtin = store.resolve_published("task_01_grade_stats")
    assert store.suite_files(copy, "tests_hidden") == store.suite_files(builtin, "tests_hidden")


def test_hidden_test_source_only_on_admin_page(admin: SimpleNamespace) -> None:
    from pygrader.task_store import TaskStore

    token = login(admin.client)
    create_demo(admin, token)
    assert "HIDDEN_MARKER_42" in admin.client.get("/admin/tasks/demo_sum/versions/1").text
    TaskStore.from_settings(admin.settings).publish("demo_sum", 1)
    admin.client.post("/admin/logout", data={"csrf_token": token})
    for path in ("/", "/tasks/demo_sum", "/api/v1/tasks", "/admin/tasks/demo_sum/versions/1"):
        assert "HIDDEN_MARKER_42" not in admin.client.get(path).text, path


def test_hide_and_unhide(admin: SimpleNamespace) -> None:
    from pygrader.task_store import TaskStore

    token = login(admin.client)
    create_demo(admin, token)
    TaskStore.from_settings(admin.settings).publish("demo_sum", 1)
    assert admin.client.get("/tasks/demo_sum").status_code == 200
    resp = admin.client.post("/admin/tasks/demo_sum/hide", data={"csrf_token": token}, follow_redirects=False)
    assert resp.status_code == 303
    assert admin.client.get("/tasks/demo_sum").status_code == 404
    assert "прихована" in admin.client.get("/admin").text
    admin.client.post("/admin/tasks/demo_sum/unhide", data={"csrf_token": token})
    assert admin.client.get("/tasks/demo_sum").status_code == 200


def test_admin_template_escapes_test_source(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    evil = VIS_TEST + b"# <script>alert(1)</script>\n"
    admin.client.post("/admin/tasks/new", data=task_form(token), files=files(visible={"test_vis.py": evil}))
    page = admin.client.get("/admin/tasks/demo_sum/versions/1").text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<script>alert(1)</script>" not in page


# --- Trial run and publish ----------------------------------------------------------------


def _record_suites(monkeypatch: pytest.MonkeyPatch, *, fail: bool = False) -> list[Path]:
    from pygrader.models import HiddenSuiteResult, VisibleSuiteResult
    from pygrader.models import TestCaseResult as CaseResult

    seen: list[Path] = []

    def sandbox(submission_dir, tests_dir, *args, include_cases: bool = True, **kwargs):
        seen.append(Path(tests_dir))
        passed = 0 if fail else 1
        if include_cases:
            status = "failed" if fail else "passed"
            case = CaseResult(name="test_add", status=status, duration_ms=1)
            return VisibleSuiteResult(verdict="OK", duration_ms=1, passed=passed, total=1, cases=[case]), None
        return HiddenSuiteResult(verdict="OK", duration_ms=1, passed=passed, total=1), None

    monkeypatch.setattr("pygrader.grader.run_sandboxed_pytest", sandbox)
    return seen


def run_trial(admin: SimpleNamespace, token: str, version: int = 1) -> str:
    resp = admin.client.post(
        f"/admin/tasks/demo_sum/versions/{version}/trial",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert resp.status_code == 303, resp.text
    return admin.client.get(f"/admin/tasks/demo_sum/versions/{version}").text


def publish(admin: SimpleNamespace, token: str, version: int = 1):
    return admin.client.post(
        f"/admin/tasks/demo_sum/versions/{version}/publish",
        data={"csrf_token": token},
        follow_redirects=False,
    )


def student_submit(admin: SimpleNamespace) -> str:
    resp = admin.client.post(
        "/tasks/demo_sum/submit",
        data={"student_name": "Студент", "code_text": REF.decode()},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    admin.executor.run_all()
    return resp.headers["location"]


def test_trial_run_goes_pending_to_passed_and_enables_publish(admin: SimpleNamespace) -> None:
    _record_suites(admin.monkeypatch)
    token = login(admin.client)
    create_demo(admin, token)
    page = run_trial(admin, token)
    assert '<meta http-equiv="refresh" content="3">' in page
    assert "disabled" in page.split("Опублікувати")[0].rsplit("<button", 1)[1]

    admin.executor.run_all()
    page = admin.client.get("/admin/tasks/demo_sum/versions/1").text
    assert 'http-equiv="refresh"' not in page
    assert "PASSED" in page
    resp = publish(admin, token)
    assert resp.status_code == 303
    assert admin.client.get("/tasks/demo_sum").status_code == 200
    assert "Пробний запуск" not in admin.client.get("/submissions").text


def test_publish_without_passing_trial_is_409(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    create_demo(admin, token)
    resp = publish(admin, token)
    assert resp.status_code == 409
    assert "PASSED 100" in resp.text

    _record_suites(admin.monkeypatch, fail=True)
    run_trial(admin, token)
    admin.executor.run_all()
    assert "FAILED" in admin.client.get("/admin/tasks/demo_sum/versions/1").text
    assert publish(admin, token).status_code == 409
    assert admin.client.get("/tasks/demo_sum").status_code == 404


def test_trial_interrupted_by_restart_is_marked_infra_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = replace(_make_settings(tmp_path), admin_password=PASSWORD, secret_key="k" * 32)
    monkeypatch.setattr(admin_mod.asyncio, "sleep", _no_wait)
    client, _executor = _start(settings, monkeypatch)
    with client:
        token = login(client)
        resp = client.post("/admin/tasks/new", data=task_form(token), files=files(), follow_redirects=False)
        assert resp.status_code == 303
        client.post("/admin/tasks/demo_sum/versions/1/trial", data={"csrf_token": token})
        assert "PENDING" in client.get("/admin/tasks/demo_sum/versions/1").text

    client2, _ = _start(settings, monkeypatch)
    with client2:
        token = login(client2)
        page = client2.get("/admin/tasks/demo_sum/versions/1").text
        assert "INFRA_ERROR" in page
        assert 'http-equiv="refresh"' not in page
        resp = client2.post(
            "/admin/tasks/demo_sum/versions/1/publish", data={"csrf_token": token}, follow_redirects=False
        )
        assert resp.status_code == 409


def test_publish_new_weights_keeps_old_result_numbers(admin: SimpleNamespace) -> None:
    _record_suites(admin.monkeypatch)
    token = login(admin.client)
    create_demo(admin, token)
    run_trial(admin, token)
    admin.executor.run_all()
    assert publish(admin, token).status_code == 303
    old_result = student_submit(admin)

    resp = admin.client.post(
        "/admin/tasks/demo_sum/edit",
        data=task_form(token, base_version="1", weight_visible="60", weight_hidden="20"),
        follow_redirects=False,
    )
    assert resp.status_code == 303, resp.text
    run_trial(admin, token, version=2)
    admin.executor.run_all()
    assert publish(admin, token, version=2).status_code == 303

    old_page = admin.client.get(old_result).text
    assert old_page.count("/ 40") == 2
    assert "/ 60" not in old_page
    new_page = admin.client.get(student_submit(admin)).text
    assert "/ 60" in new_page


def test_trial_uses_draft_tests_while_students_use_published(admin: SimpleNamespace) -> None:
    seen = _record_suites(admin.monkeypatch)
    token = login(admin.client)
    create_demo(admin, token)
    run_trial(admin, token)
    admin.executor.run_all()
    publish(admin, token)
    other = b"from solution import add\n\n\ndef test_one():\n    assert add(1, 0) == 1\n"
    resp = admin.client.post(
        "/admin/tasks/demo_sum/edit",
        data=task_form(token, base_version="1"),
        files=files(visible={"test_one.py": other}, hidden={}, reference=None),
        follow_redirects=False,
    )
    assert resp.status_code == 303
    versions = (admin.settings.web_tasks_root / "demo_sum/versions").resolve()

    seen.clear()
    run_trial(admin, token, version=2)
    admin.executor.run_all()
    assert seen and all(p.parent == versions / "v2" for p in seen)

    seen.clear()
    student_submit(admin)
    assert seen and all(p.parent == versions / "v1" for p in seen)


# --- Final review fixes -------------------------------------------------------------------


def test_failed_login_waits_without_blocking_worker_threads(admin: SimpleNamespace) -> None:
    waited: list[float] = []

    async def fake_async_sleep(seconds: float) -> None:
        waited.append(seconds)

    def forbidden_threadpool(*_a: object, **_kw: object) -> None:
        raise AssertionError("a blocking wait would park a shared worker thread")

    admin.monkeypatch.setattr(admin_mod.asyncio, "sleep", fake_async_sleep)
    admin.monkeypatch.setattr(admin_mod, "run_in_threadpool", forbidden_threadpool)
    token = csrf_from(admin.client.get("/admin/login").text)
    resp = admin.client.post("/admin/login", data={"password": "nope", "csrf_token": token})
    assert resp.status_code == 401
    assert waited == [admin_mod.LOGIN_FAILURE_DELAY_S]


def test_session_cookie_ends_with_browser_session(admin: SimpleNamespace) -> None:
    cookie = admin.client.get("/admin/login").headers["set-cookie"].lower()
    assert "max-age" not in cookie
    assert "expires" not in cookie


def test_changing_admin_password_logs_out_existing_sessions(admin: SimpleNamespace) -> None:
    login(admin.client)
    assert admin.client.get("/admin", follow_redirects=False).status_code == 200
    admin.settings.admin_password = "rotated"
    assert admin.client.get("/admin", follow_redirects=False).status_code == 303


def test_validation_error_keeps_submitted_base_version(admin: SimpleNamespace) -> None:
    token = login(admin.client)
    create_demo(admin, token)
    data = task_form(token, base_version="1")
    assert admin.client.post("/admin/tasks/demo_sum/edit", data=data, follow_redirects=False).status_code == 303
    stale_invalid = task_form(token, base_version="1", weight_visible="50")
    resp = admin.client.post("/admin/tasks/demo_sum/edit", data=stale_invalid)
    assert resp.status_code == 422
    assert 'name="base_version" value="1"' in resp.text
