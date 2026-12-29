"""Pages where the teacher reads, grades again and deletes submissions."""

from __future__ import annotations

import ast
import hashlib
import html
import re
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_admin import PASSWORD, login
from test_regrading import CODE, HUNDRED, Lab, _zip
from test_web import RIGHT, _DeferredExecutor, _healthy, plain, random_report

from pygrader import grader
from pygrader.models import (
    GradingResult,
    HiddenSuiteResult,
    RandomCheckResult,
    VisibleSuiteResult,
)
from pygrader.utils import cleanup_tree
from pygrader.web.app import create_app
from pygrader.web.works import Doubt, doubts, plural, visible
from pygrader.works import LEAST_FREE, code_dir, person_key

UNKNOWN = "99999999-9999-4999-8999-999999999999"
ADDRESSES = {
    ("get", "/admin/works"),
    ("get", "/admin/works/{task_id}"),
    ("get", "/admin/submissions/{submission_id}"),
    ("post", "/admin/works/{task_id}/regrade"),
    ("post", "/admin/submissions/{submission_id}/regrade"),
    ("get", "/admin/regrading"),
    ("post", "/admin/regrading/stop"),
    ("get", "/admin/delete"),
    ("post", "/admin/delete"),
    ("get", "/admin/works/{task_id}/similarity"),
    ("get", "/admin/works/{task_id}/similarity/{a}/{b}"),
    ("post", "/admin/works/{task_id}/shared"),
    ("post", "/admin/works/{task_id}/shared/remove"),
}


class Site(Lab):
    """The app over the same data as :class:`Lab`, with the teacher logged in."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__(tmp_path, monkeypatch)
        self.settings = replace(self.settings, admin_password=PASSWORD, secret_key="k" * 32)
        monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
        monkeypatch.setattr("pygrader.web.app.check_docker_health", _healthy)
        self.executor = _DeferredExecutor()
        self.app = create_app(settings=self.settings, executor=self.executor)
        self.client = TestClient(self.app, follow_redirects=False)
        self.token = ""

    def page(self, path: str, status: int = 200) -> str:
        answer = self.client.get(path)
        assert answer.status_code == status, (path, answer.status_code, answer.text[:300])
        return answer.text

    def press(self, path: str, status: int = 303, **fields: str) -> Any:
        answer = self.client.post(path, data={"csrf_token": self.token, **fields})
        assert answer.status_code == status, (path, answer.status_code, answer.text[:300])
        return answer

    def work(self, student: str = "Олена Коваль", **changes: Any) -> str:
        """A graded work of a student; ``changes`` go straight into its row."""
        submission_id = self.hand_in()
        self.change(submission_id, student_name=student, **changes)
        return submission_id

    def change(self, submission_id: str, **changes: Any) -> None:
        self.storage.update_result(self.storage.get_submission(submission_id).model_copy(update=changes))

    def deletion_form(self, path: str) -> dict[str, str]:
        """The hidden fields of the deletion form on a page."""
        return dict(re.findall(r'<input type="hidden" name="(\w+)" value="([^"]*)">', self.page(path)))


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Site]:
    site = Site(tmp_path, monkeypatch)
    site.publish()
    with site.client:
        site.token = login(site.client)
        yield site


# --- who may open what ------------------------------------------------------------------------


def _teacher_addresses(app: FastAPI, submission_id: str) -> set[tuple[str, str, str]]:
    """Method, pattern and a real path of everything below ``/admin``.

    The schema knows them all; ``app.routes`` does not show those of included routers.
    """
    return {
        (method, pattern, pattern.format(task_id="lab", submission_id=submission_id, version=1, a="1", b="2"))
        for pattern, methods in app.openapi()["paths"].items()
        if pattern.startswith("/admin")
        for method in methods
    }


def _ask(client: TestClient, method: str, path: str) -> Any:
    return client.get(path) if method == "get" else client.post(path, data={})


def test_every_teacher_address_needs_the_password(site: Site, tmp_path: Path) -> None:
    submission_id = site.work("Унікальне Ім'я")
    addresses = _teacher_addresses(site.app, submission_id)
    assert {(method, pattern) for method, pattern, _path in addresses} >= ADDRESSES
    assert len(addresses) >= 24

    stranger = TestClient(site.app, follow_redirects=False)
    without_password = TestClient(
        create_app(settings=replace(site.settings, admin_password=None), executor=_DeferredExecutor()),
        follow_redirects=False,
    )
    for method, pattern, path in sorted(addresses):
        answer = _ask(stranger, method, path)
        if pattern != "/admin/login":
            assert answer.status_code == 303, (method, path)
            assert answer.headers["location"].startswith("/admin/login?next="), (method, path)
            assert answer.text == ""
        assert _ask(without_password, method, path).status_code == 404, (method, path)
        if method == "post":
            assert _ask(site.client, method, path).status_code == 403, path
    assert site.storage.get_submission(submission_id) is not None


def test_public_pages_never_show_the_code(site: Site) -> None:
    marker = "unmistakable_line_of_the_program"
    submission_id = site.hand_in(data=CODE + f"# {marker}\n".encode())
    site.publish(base=1)
    site.press(f"/admin/submissions/{submission_id}/regrade")
    site.executor.run_all()
    assert marker in site.page(f"/admin/submissions/{submission_id}")

    stranger = TestClient(site.app)
    asked = 0
    for pattern, methods in site.app.openapi()["paths"].items():
        if "get" in methods and not pattern.startswith("/admin"):
            path = pattern.format(task_id="lab", submission_id=submission_id)
            answer = stranger.get(path)
            assert answer.status_code == 200, path
            assert marker not in answer.text, path
            asked += 1
    assert asked >= 7
    for path in (f"/data/runs/{submission_id}/submission/solution.py", f"/static/../runs/{submission_id}"):
        assert stranger.get(path).status_code == 404


def test_public_page_shows_earlier_results(site: Site) -> None:
    submission_id = site.work(graded_at="2026-12-01T10:00:00+00:00")
    path = f"/submissions/{submission_id}"
    assert "Попередні перевірки" not in site.page(path)
    site.publish(base=1)
    site.press(f"/admin/submissions/{submission_id}/regrade")
    site.executor.run_all()

    page = plain(site.page(path))
    assert "80.00 / 100" in page
    earlier = page[page.index("Попередні перевірки") :]
    assert "60.00" in earlier and "2026-12-01" in earlier
    api = site.client.get(f"/api/v1/submissions/{submission_id}").json()
    assert api["score"] == 80.0 and "earlier" not in str(api)


# --- the lists --------------------------------------------------------------------------------


def test_tasks_with_works(site: Site) -> None:
    assert "Робіт ще немає" in plain(site.page("/admin/works"))
    site.work("Олена Коваль", created_at="2026-09-10T10:00:00+00:00")
    site.work("коваль  олена", created_at="2026-10-10T10:00:00+00:00")
    site.work("Марко Лис")
    site.outcomes["task_01_grade_stats"] = HUNDRED
    site.hand_in(task="task_01_grade_stats")
    site.work("Юлія Кос", task_id="old_lab", task_title="Стара лабораторна")
    page = plain(site.page("/admin/works"))
    assert "Лабораторна lab 3 2 2026-09-10" in page
    assert "Аналіз оцінок групи task_01_grade_stats 1 1" in page
    assert "Стара лабораторна old_lab вилучене 1 1" in page
    site.store.set_hidden("lab", True)
    assert "Лабораторна lab приховане 3 2" in plain(site.page("/admin/works"))
    assert 'href="/admin/works"' in site.page("/admin")


def test_works_of_a_task(site: Site) -> None:
    graded = site.work("Олена Коваль", created_at="2026-09-10T10:00:00+00:00")
    old = site.work("Марко Лис", score=None, status="INFRA_ERROR")
    shutil.rmtree(code_dir(site.settings, old))
    refused = grader.SubmissionInput(student_name="Юлія Кос", file_name="work.txt", file_bytes=b"x")
    grader.grade_submission("lab", refused, site.settings, site.storage)
    page = site.page("/admin/works/lab")
    assert f'href="/admin/submissions/{graded}"' in page
    text = plain(page)
    assert "Олена Коваль 60.00 v1 2026-09-10" in text and "Марко Лис код не збережено — v1" in text
    assert text.count("код не збережено") == 2  # an old work and a file that was not accepted
    assert "Подання не прийнято" in text and "Юлія Кос" in text


@pytest.mark.parametrize(
    "path",
    [
        "/admin/works/no_such_task",
        "/admin/works/.lab",
        "/admin/works/lab%0A",
        "/admin/works/%D0%B0",
        f"/admin/submissions/{UNKNOWN}",
        "/admin/submissions/not-a-uuid",
        f"/admin/delete?submission={UNKNOWN}",
    ],
)
def test_unknown_task_or_work(site: Site, path: str) -> None:
    site.page(path, status=404)


def test_task_without_works(site: Site) -> None:
    assert "Робіт ще немає" in plain(site.page("/admin/works/lab"))


# --- works that agree against the reference ---------------------------------------------------

SEARCH = RandomCheckResult(
    title="місце для вставки", status="failed", examples=100, wrong=30,
    example="search(1, [1, 4])", got="1", expected="0",
)  # fmt: skip
TWO_OF_TWO = {"verdict": "OK", "duration_ms": 1, "passed": 2, "total": 2}


def other(**changes: Any) -> RandomCheckResult:
    return SEARCH.model_copy(update=changes)


def report(*checks: RandomCheckResult, student: str = "Олена Коваль", **changes: Any) -> GradingResult:
    """A work that passed all ordinary tests of the first version."""
    fields = {
        "submission_id": str(uuid.uuid4()),
        "student_name": student,
        "task_version": 1,
        "visible_suite": VisibleSuiteResult(**TWO_OF_TWO),  # type: ignore[arg-type]
        "hidden_suite": HiddenSuiteResult(**TWO_OF_TWO),  # type: ignore[arg-type]
    }
    return random_report(*checks, **{**fields, **changes})


def test_two_people_with_one_answer() -> None:
    marko, olena = report(SEARCH, RIGHT, student="Марко Лис"), report(RIGHT, SEARCH)
    [doubt] = doubts([marko, report(RIGHT, student="Юлія Кос"), olena], 1)
    assert doubt == Doubt("місце для вставки", "search(1, [1, 4])", False, "0", "1", [marko, olena])


def test_most_frequent_doubts_come_first() -> None:
    people = ["Олена Коваль", "Марко Лис", "Юлія Кос"]
    works = [
        report(*(other(title=f"перевірка {n}") for n in range(7) if n != 4 or person != "Марко Лис"), student=person)
        for person in people[:2]
    ]
    works.append(report(other(title="перевірка 5"), student=people[2]))
    found = doubts(works, 1)
    assert [doubt.title for doubt in found] == [f"перевірка {n}" for n in (5, 0, 1, 2, 3)]
    assert [len(doubt.works) for doubt in found] == [3, 2, 2, 2, 2]


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        ("0.30000000000000004", "0.3", True),
        ("[-0.0, 1e-17, 2.5000000000000004e+20]", "[0.0, 0.0, 2.5e+20]", True),
        ("3.0", "3", True),
        ("0.301", "0.3", False),
        ("1234567", "1234568", False),
        ("[2, 1]", "[1, 2]", False),
    ],
)
def test_answers_are_one_up_to_the_last_digits(first: str, second: str, same: bool) -> None:
    """The judge compares fractions this way too."""
    works = [report(other(got=first)), report(other(got=second), student="Марко Лис")]
    assert [doubt.got for doubt in doubts(works, 1)] == [first] * same


def test_one_person_twice_is_not_a_reason() -> None:
    newer, older = report(SEARCH, student="коваль  ОЛЕНА"), report(SEARCH)
    assert doubts([newer, older], 1) == []
    marko = report(SEARCH, student="Марко Лис")
    assert [doubt.works for doubt in doubts([newer, marko, older], 1)] == [[newer, marko]]


@pytest.mark.parametrize(
    ("check", "changes"),
    [
        (SEARCH, {"visible_suite": VisibleSuiteResult(**TWO_OF_TWO | {"passed": 1})}),  # type: ignore[arg-type]
        (SEARCH, {"hidden_suite": HiddenSuiteResult(**TWO_OF_TWO | {"passed": 1})}),  # type: ignore[arg-type]
        (SEARCH, {"hidden_suite": None}),
        (SEARCH, {"task_version": 2}),
        (SEARCH, {"random_suite": None}),
        (other(got="2"), {}),
        (other(example="search(2, [2, 4])"), {}),
        (other(title="інша перевірка"), {}),
        (other(got=None, note="не відповіла за 10 с", wrong=0), {}),
        (other(status="passed", got=None, example=None, expected=None, wrong=0), {}),
    ],
)
def test_what_does_not_count(check: RandomCheckResult, changes: dict[str, Any]) -> None:
    works = [report(check, student="Марко Лис", **changes), report(SEARCH)]
    assert doubts(works, 1) == []
    hanging = other(got=None, note="не відповіла за 10 с", wrong=0)
    assert doubts([report(hanging), report(hanging, student="Марко Лис")], 1) == []
    assert doubts([report(SEARCH), report(SEARCH, student="Марко Лис")], None) == []  # there is nothing to correct


def test_block_on_the_page(site: Site) -> None:
    works = [report(SEARCH, RIGHT, task_id="lab"), report(RIGHT, SEARCH, task_id="lab", student="<b>Марко\u202e")]
    site.storage.save_result(works[0])
    assert "Перевірте опис" not in site.page("/admin/works/lab")
    site.storage.save_result(works[1])
    page = site.page("/admin/works/lab")
    text = plain(page)
    block = text[text.index("Перевірте опис") : text.index("Перевірити всі") if "Перевірити всі" in text else None]
    assert "місце для вставки search(1, [1, 4]) Еталон: 0 2 роботи: 1" in block
    assert "Якщо умова дозволяє таку відповідь" in block and "опублікуйте нову версію" in block
    for work in works:
        assert page.count(f'href="/admin/submissions/{work.submission_id}"') == 2  # in the block and in the list
    assert 'href="/admin/tasks/lab/edit"' in page and "<b>Марко" not in page and "\u202e" not in page
    site.publish(base=1)
    assert "Перевірте опис" not in site.page("/admin/works/lab")


def test_block_of_a_keyboard_program(site: Site) -> None:
    typed = other(example="2\n\n5 7", typed=True, got="Сума:\n0", expected="Сума:\n12")
    names = [f"Студент {letter}" for letter in "абвгдежзиклмн"]
    for name in names:
        site.storage.save_result(report(typed, task_id="lab", student=name))
    text = plain(site.page("/admin/works/lab"))
    assert "Введено з клавіатури: 2 (порожній рядок) 5 7 Еталон: Сума: 12 13 робіт: Сума: 0" in text
    assert "і ще 3" in text and text.count("Студент н") == 2 and text.count("Студент а") == 1


# --- one work ---------------------------------------------------------------------------------


def _numbered(page: str) -> list[tuple[int, str]]:
    """Numbers and texts of the lines of code on a page."""
    rows = re.findall(r'<td class="line-number">(\d+)</td>\s*<td class="line">(.*?)</td>', page, re.DOTALL)
    return [(int(number), html.unescape(re.sub(r"<[^>]*>", "", text))) for number, text in rows]


def test_work_page(site: Site) -> None:
    submission_id = site.work(graded_at="2026-12-01T10:00:00+00:00")
    page = site.page(f"/admin/submissions/{submission_id}")
    assert _numbered(page) == [(1, "def total(values):"), (2, "    return sum(values)")]
    text = plain(page)
    assert "Олена Коваль" in text and "solution.py" in text and "60.00" in text
    assert "Попередні перевірки" not in text
    assert f'href="/admin/delete?submission={submission_id}"' in page
    assert f'action="/admin/submissions/{submission_id}/regrade"' in page

    site.publish(base=1)
    site.press(f"/admin/submissions/{submission_id}/regrade")
    site.executor.run_all()
    text = plain(site.page(f"/admin/submissions/{submission_id}"))
    assert "80.00" in text and "v2" in text
    assert "Попередні перевірки" in text and "60.00" in text[text.index("Попередні перевірки") :]


def test_work_page_shows_every_file_of_an_archive(site: Site) -> None:
    files = {
        "empty.txt": b"",
        "notes/data.csv": b"a;b\n1;2\n",
        "picture.png": b"\x89PNG\r\n\xff" * 3,
        "solution.py": CODE,
    }
    submission_id = site.hand_in("work.zip", _zip(files))
    page = site.page(f"/admin/submissions/{submission_id}")
    text = plain(page)
    code = text[text.index("return sum(values)") - 100 :]  # the program first, whatever the names are
    assert code.index("return sum(values)") < code.index("notes/data.csv") < code.index("picture.png")
    assert (2, "1;2") in _numbered(page)
    assert "двійковий файл, 21 байт" in text and "порожній файл" in text
    assert "PNG" not in page


def test_work_without_code(site: Site) -> None:
    submission_id = site.work()
    shutil.rmtree(code_dir(site.settings, submission_id))
    page = site.page(f"/admin/submissions/{submission_id}")
    assert "код не збережено" in plain(page).lower()
    assert "/regrade" not in page
    assert f'href="/admin/delete?submission={submission_id}"' in page


def test_hostile_text(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    evil = "<script>alert(1)</script>\u202e\u200b"
    files = {"solution.py": f"# {evil}\n".encode() + CODE, f"{evil}.txt".replace("/", ""): evil.encode()}
    submission_id = site.hand_in("work.zip", _zip(files))
    site.change(submission_id, student_name=evil, filename=evil, error_reason=evil)
    site.storage.replace_result(site.storage.get_submission(submission_id))
    paths = [
        f"/admin/submissions/{submission_id}",
        "/admin/works/lab",
        "/admin/works",
        f"/admin/delete?submission={submission_id}",
        "/admin/delete?task=lab",
    ]

    def broken(*_args: Any) -> None:
        raise RuntimeError(f"{evil}\nsecond line")

    monkeypatch.setattr("pygrader.regrading.grade_again", broken)
    site.press(f"/admin/submissions/{submission_id}/regrade")
    site.executor.run_all()
    for path in [*paths, "/admin/regrading"]:
        answer = site.client.get(path)
        page = answer.text
        assert "<script" not in page and "\u202e" not in page and "\u200b" not in page, path
        assert "default-src 'none'" in answer.headers["content-security-policy"], path
        assert answer.headers["cache-control"] == "no-store", path
        if path not in ("/admin/works", "/admin/delete?task=lab"):
            assert "&lt;script&gt;" in page and "U+202E" in page and "U+200B" in page, path
    assert "(60). RuntimeError: " in plain(page) and "second line" in page  # the score is as it was


def test_visible() -> None:
    assert str(visible("a\tb <b> 'ї' 日本 👍")) == "a\tb &lt;b&gt; &#39;ї&#39; 日本 👍"
    for char in (
        "\x00\x07\n\x7f\x85\xa0\xad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b\u180d\u180f\u2028\u2029\u2066\u2800"
        "\u3000\u3164\ufe00\ufe0f\ufeff\uffa0\U000e0100\U000e01ef"
    ):
        assert f"U+{ord(char):04X}" in visible(f"a{char}b"), hex(ord(char))
        assert char not in visible(f"a{char}b")


def test_lines_are_counted_as_python_does(site: Site) -> None:
    code = "a = 1  # \x0c\nb = 2  # \u2028\x85\x1c\r\nc = 3\rd = 4\n\ne = 5"
    submission_id = site.hand_in(data=code.encode())
    numbers = {text.split()[0]: number for number, text in _numbered(site.page(f"/admin/submissions/{submission_id}")) if text}
    names = {node.targets[0].id: node.lineno for node in ast.parse(code).body}
    assert numbers == names == {"a": 1, "b": 2, "c": 3, "d": 4, "e": 6}


@pytest.mark.parametrize(
    "files, shown, rest",
    [
        ({"a.py": b"x = 1\n" * 4999, "solution.py": CODE}, 5000, "ще 1 рядок"),
        ({"a.py": b"x = 1\n" * 4998, "solution.py": CODE}, 5000, None),
        ({"a.txt": b"y" * 1_000_000, "b.txt": b"z\n", "solution.py": CODE}, 2, "ще 2 рядки"),
        ({"a.txt": b"y" * 299_960 + b"\nz\n\n", "solution.py": CODE}, 3, "ще 2 рядки"),
        ({"a.txt": b"y" * 299_961 + b"\nz\n\n", "solution.py": CODE}, 2, "ще 3 рядки"),
    ],
)
def test_only_the_beginning_is_shown(site: Site, files: dict[str, bytes], shown: int, rest: str | None) -> None:
    submission_id = site.hand_in("work.zip", _zip(files))
    page = site.page(f"/admin/submissions/{submission_id}")
    text = plain(page)
    assert len(_numbered(page)) == shown and len(page) < 700_000
    folder = str(code_dir(site.settings, submission_id))
    assert (rest in text and folder in text) if rest else ("ще " not in text and folder not in text)


def test_big_work(site: Site) -> None:
    submission_id = site.hand_in(data=b"x = 1\n" * 100_000)
    started = time.monotonic()
    page = site.page(f"/admin/submissions/{submission_id}")
    assert time.monotonic() - started < 3
    assert len(_numbered(page)) == 5000
    text = plain(page)
    assert "ще 95 000 рядків" in text
    assert str(code_dir(site.settings, submission_id)) in text


# --- deletion ---------------------------------------------------------------------------------


def test_delete_page_counts_and_asks_again(site: Site) -> None:
    works = [
        site.work("Олена Коваль", created_at="2026-09-10T10:00:00+00:00"),
        site.work("Олена Коваль", created_at="2026-10-10T10:00:00+00:00"),
        site.work("Марко Лис", created_at="2026-11-10T10:00:00+00:00"),
    ]
    form = site.deletion_form("/admin/delete?task=lab")
    text = plain(site.page("/admin/delete?task=lab"))
    assert "3 роботи 2 студентів" in text and "2026-09-10" in text and "2026-11-10" in text

    site.works.delete([works.pop()])
    works.append(site.work("Марко Лис", created_at="2026-11-10T10:00:00+00:00"))
    assert site.client.post("/admin/delete", data=form).status_code == 409  # as many works, but another one
    form = site.deletion_form("/admin/delete?task=lab")

    works.append(site.work("Юлія Кос"))
    answer = site.client.post("/admin/delete", data=form)
    assert answer.status_code == 409
    assert "4 роботи 3 студентів" in plain(answer.text) and "змінився" in plain(answer.text)
    assert len(site.storage.all_submissions()) == 4

    text = plain(site.press("/admin/delete", 200, **site.deletion_form("/admin/delete?task=lab")).text)
    assert "Видалено 4 роботи" in text
    assert site.storage.all_submissions() == []
    assert not any((site.settings.runs_dir / work).exists() for work in works)


def test_delete_one_work(site: Site) -> None:
    first, second = site.work(), site.work("Марко Лис")
    text = plain(site.page(f"/admin/delete?submission={first}"))
    assert "Олена Коваль" in text and "Марко" not in text
    site.press("/admin/delete", 200, **site.deletion_form(f"/admin/delete?submission={first}"))
    assert [work.submission_id for work in site.storage.all_submissions()] == [second]


def test_button_pressed_twice(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    """A browser shows the answer to the second press, so it has to tell what the first one did."""
    for student in ("Анна Гнатюк", "Олена Коваль", "Марко Лис"):
        site.work(student)
    form = site.deletion_form("/admin/delete?task=lab")
    answers: list[str] = []
    second = threading.Thread(target=lambda: answers.append(site.press("/admin/delete", 200, **form).text))

    def slowly(folder: Path) -> None:
        if second.ident is None:
            second.start()
            second.join(0.3)
        cleanup_tree(folder)

    monkeypatch.setattr("pygrader.works.cleanup_tree", slowly)
    answers.append(site.press("/admin/delete", 200, **form).text)
    second.join(10)
    answers.append(site.press("/admin/delete", 200, **form).text)
    assert len(answers) == 3 and all("Видалено 3 роботи" in plain(answer) for answer in answers)

    work = site.work("Юлія Кос")
    one = site.deletion_form(f"/admin/delete?submission={work}")
    for _press in range(2):
        assert "Видалено 1 роботу" in plain(site.press("/admin/delete", 200, **one).text)
    assert "Нічого не видалено" in plain(site.press("/admin/delete", 409, **form).text)  # long ago
    site.press("/admin/delete", 404, submission=UNKNOWN, seen=hashlib.sha256(b"").hexdigest())


def test_deletion_is_tried_again(site: Site) -> None:
    """The same form means the same works, also when the first attempt left them."""
    work = site.work()
    form = site.deletion_form(f"/admin/delete?submission={work}")
    site.settings.runs_dir.chmod(0o500)
    try:
        text = plain(site.press("/admin/delete", 200, **form).text)
    finally:
        site.settings.runs_dir.chmod(0o700)
    assert "Видалено 0 робіт" in text and "лишилися в списку" in text and work in text
    assert "Видалено 1 роботу" in plain(site.press("/admin/delete", 200, **form).text)


def test_forged_deletion_form(site: Site) -> None:
    site.work()
    for fields in ({}, {"task": "lab"}, {"task": "lab", "seen": "0" * 64}, {"before": "tomorrow", "seen": ""}):
        answer = site.client.post("/admin/delete", data={"csrf_token": site.token, **fields})
        assert answer.status_code in (303, 409), fields
    assert len(site.storage.all_submissions()) == 1


def test_delete_names_what_was_left(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    removed, busy, stuck = site.work("Анна Гнатюк"), site.work("Олена Коваль"), site.work("Марко Лис")
    site.change(busy, status="RUNNING")
    form = site.deletion_form("/admin/delete?task=lab")
    folder = site.settings.runs_dir / stuck
    (folder / "locked").mkdir()
    (folder / "locked/file").write_text("x")
    real = shutil.rmtree

    def cannot(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) != folder:
            real(path, *args, **kwargs)

    monkeypatch.setattr("pygrader.utils.shutil.rmtree", cannot)
    monkeypatch.setattr("pygrader.storage.COMPACT_WAIT_MS", 50)
    reader = sqlite3.connect(site.settings.db_path, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM submissions").fetchall()
    try:
        text = plain(site.press("/admin/delete", 200, **form).text)
    finally:
        reader.close()
    assert "Видалено 1 роботу" in text
    assert "Олена Коваль" in text[text.index("саме перевіряють") - 120 :]
    assert "Марко Лис" in text and str(folder) in text
    assert "під час наступного запуску" in text
    assert site.storage.get_submission(removed) is None
    assert {work.submission_id for work in site.storage.all_submissions()} == {busy, stuck}


def test_delete_page_without_a_choice(site: Site) -> None:
    site.work()
    for path in ("/admin/delete", "/admin/delete?before=", "/admin/delete?before=2026-13-45", "/admin/delete?task="):
        assert site.client.get(path).headers["location"] == "/admin/works", path
    page = site.page("/admin/delete?before=2020-01-01")
    assert "немає" in plain(page) and 'action="/admin/delete"' not in page


def test_date_is_local(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "Europe/Kyiv")
    time.tzset()
    try:
        night = site.work("Олена Коваль", created_at="2026-08-31T21:30:00+00:00")  # 00:30 on 1 September
        evening = site.work("Марко Лис", created_at="2026-08-31T20:30:00+00:00")
        old = site.work("Юлія Кос", created_at="2026-08-31T23:59:00+03:00")
        text = plain(site.page("/admin/delete?before=2026-09-01"))
        assert "2 роботи" in text and "2026-08-31" in text
        site.press("/admin/delete", 200, **site.deletion_form("/admin/delete?before=2026-09-01"))
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()
    assert [work.submission_id for work in site.storage.all_submissions()] == [night]
    assert site.storage.get_submission(evening) is None and site.storage.get_submission(old) is None


# --- grading again ----------------------------------------------------------------------------


def test_regrade_buttons(site: Site) -> None:
    old, without_code = site.work("Олена Коваль"), site.work("Марко Лис")
    shutil.rmtree(code_dir(site.settings, without_code))
    site.publish(base=1)
    new = site.work("Юлія Кос")
    page = site.page("/admin/works/lab")
    assert "Перевірити всі (2)" in plain(page) and "Лише зі старішою версією (1)" in plain(page)

    assert site.press("/admin/works/lab/regrade", scope="older").headers["location"] == "/admin/regrading"
    assert "Інша перевірка ще триває" in plain(site.press("/admin/works/lab/regrade", 409, scope="all").text)
    assert site.press(f"/admin/submissions/{new}/regrade", 409)
    site.executor.run_all()
    assert (site.score(old), site.storage.get_submission(old).task_version) == (80.0, 2)
    assert site.storage.earlier_results(new) == []
    assert "Лише зі старішою версією" not in plain(site.page("/admin/works/lab"))

    site.press("/admin/works/lab/regrade", scope="all")
    site.executor.run_all()
    assert len(site.storage.earlier_results(new)) == 1 and len(site.storage.earlier_results(old)) == 2
    assert site.press("/admin/works/lab/regrade", scope="older").headers["location"] == "/admin/works/lab"
    site.press("/admin/works/lab/regrade", 404, scope="something")
    site.press(f"/admin/submissions/{UNKNOWN}/regrade", 404)


def test_regrade_buttons_of_other_tasks(site: Site) -> None:
    site.outcomes["task_01_grade_stats"] = HUNDRED
    site.hand_in(task="task_01_grade_stats")
    page = plain(site.page("/admin/works/task_01_grade_stats"))
    assert "Перевірити всі (1)" in page and "Лише зі старішою версією" not in page
    submission_id = site.work()
    shutil.rmtree(site.settings.web_tasks_root / "lab")
    for path in ("/admin/works/lab", f"/admin/submissions/{submission_id}"):
        page = site.page(path)
        assert "/regrade" not in page and "вилучено" in plain(page), path


def test_regrading_page(site: Site) -> None:
    assert "ще не було" in plain(site.page("/admin/regrading"))
    changed, same = site.work("Олена Коваль"), site.work("Марко Лис", score=80.0)
    kept = site.hand_in("work.zip", _zip({"solution.py": CODE, "help.py": b"x = 1\n"}))
    site.change(kept, student_name="Юлія Кос", created_at="2026-01-01T10:00:00+00:00")
    deleted = site.work("Анна Гнатюк", created_at="2026-01-01T09:00:00+00:00")
    site.publish("lab.py", base=1)

    site.press("/admin/works/lab/regrade", scope="all")
    page = site.page("/admin/regrading")
    assert "0 з 4" in plain(page) and 'http-equiv="refresh"' in page
    assert 'action="/admin/regrading/stop"' in page
    site.press("/admin/delete", 200, **site.deletion_form(f"/admin/delete?submission={deleted}"))
    site.executor.run_all()

    page = site.page("/admin/regrading")
    text = plain(page)
    assert 'http-equiv="refresh"' not in page and "/admin/regrading/stop" not in page
    assert "Олена Коваль : було 60, стало 80" in text or "Олена Коваль: було 60, стало 80" in text
    assert "Бал не змінився: 1 робота" in text and "Марко Лис" not in text
    assert "Юлія Кос" in text and "lab.py" in text
    assert "Анна Гнатюк" not in text
    assert [site.score(work) for work in (changed, same, kept)] == [80.0, 80.0, 60.0]


def test_stop_button(site: Site) -> None:
    works = [site.work() for _ in range(3)]
    site.publish(base=1)
    site.press("/admin/works/lab/regrade", scope="all")

    def stop_during_the_first() -> None:
        site.while_grading = lambda: None
        site.press("/admin/regrading/stop")
        assert "поточну роботу" in plain(site.page("/admin/regrading"))

    site.while_grading = stop_during_the_first
    site.executor.run_all()
    text = plain(site.page("/admin/regrading"))
    assert "Зупинено викладачем" in text and "1 з 3" in text
    assert sorted(site.score(work) for work in works) == [60.0, 60.0, 80.0]


def test_first_score_after_an_interruption(site: Site) -> None:
    site.work(status="INFRA_ERROR", score=None)
    site.press("/admin/works/lab/regrade", scope="all")
    site.executor.run_all()
    assert "бала не було, стало 60" in plain(site.page("/admin/regrading"))


def test_failures_are_explained(site: Site) -> None:
    for _ in range(5):
        site.work()
    site.outcomes["v1"] = "INFRA_ERROR"
    site.press("/admin/works/lab/regrade", scope="all")
    site.executor.run_all()
    text = plain(site.page("/admin/regrading"))
    assert "Три технічні збої поспіль" in text and "3 з 5" in text and "reason of INFRA_ERROR" in text


def test_lost_containers_are_explained(site: Site) -> None:
    for _ in range(5):
        site.work()
    site.outcomes["v1"] = "SANDBOX_ERROR"
    site.press("/admin/works/lab/regrade", scope="all")
    site.executor.run_all()
    text = plain(site.page("/admin/regrading"))
    assert "Три технічні збої поспіль. Решта робіт зберегла свої бали" in text and "3 з 5" in text
    assert text.count("було 60, стало 0 Помилка ізоляції") == 3


def test_version_page_reminds(site: Site) -> None:
    works = [site.work() for _ in range(5)]
    before = site.storage.all_submissions()
    assert "старішими версіями" not in plain(site.page("/admin/tasks/lab/versions/1"))
    site.publish(base=1)
    assert site.storage.all_submissions() == before  # publishing alone changes no score
    page = site.page("/admin/tasks/lab/versions/2")
    assert "5 робіт перевірено старішими версіями" in plain(page) and 'href="/admin/works/lab"' in page
    assert "старішими версіями" not in plain(site.page("/admin/tasks/lab/versions/1"))
    shutil.rmtree(code_dir(site.settings, works[0]))  # it can never be graded again
    assert "4 роботи перевірено старішими версіями" in plain(site.page("/admin/tasks/lab/versions/2"))
    site.press("/admin/works/lab/regrade", scope="older")
    site.executor.run_all()
    assert "старішими версіями" not in plain(site.page("/admin/tasks/lab/versions/2"))


# --- two windows ------------------------------------------------------------------------------


def test_teacher_sees_that_the_disk_is_full(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    for free, told in ((LEAST_FREE - 1, True), (LEAST_FREE, False)):
        monkeypatch.setattr("pygrader.works.shutil.disk_usage", lambda _path, free=free: SimpleNamespace(free=free))
        assert ("Нові роботи не приймаються" in plain(site.page("/admin/works"))) is told


def test_deleted_work_disappears_everywhere(site: Site) -> None:
    submission_id = site.work("Унікальне Ім'я")
    site.publish(base=1)
    form = site.deletion_form(f"/admin/delete?submission={submission_id}")
    site.press("/admin/works/lab/regrade", scope="all")
    site.executor.run_all()
    assert "Унікальне" in plain(site.page("/admin/regrading"))
    for _press in range(2):
        assert "Унікальне" not in site.press("/admin/delete", 200, **form).text

    site.page(f"/admin/submissions/{submission_id}", status=404)
    site.page(f"/submissions/{submission_id}", status=404)
    site.page(f"/admin/delete?submission={submission_id}", status=404)
    site.press(f"/admin/submissions/{submission_id}/regrade", 404)
    for path in ("/admin/regrading", "/admin/works", "/admin/works/lab", "/submissions"):
        assert "Унікальне" not in plain(site.page(path)), path


# --- small helpers ----------------------------------------------------------------------------


def test_person_key() -> None:
    same = ["О’Коннор Анна", "анна  о'коннор", "Анна Оʼконнор", "АННА\u00a0О`КОННОР", "Анна О\u2018Коннор"]
    assert len({person_key(name, str(number)) for number, name in enumerate(same)}) == 1
    assert person_key("Марі\u0439ка", "1") == person_key("Марі\u0438\u0306ка", "2")
    assert person_key("Олена Коваль", "1") != person_key("Олена Ковальчук", "1")
    for nobody in ("CLI Student", "cli student", "anonymous", "", "  "):
        assert person_key(nobody, "1") != person_key(nobody, "2"), nobody
        assert person_key(nobody, "1") == person_key(nobody, "1")


def test_plural() -> None:
    words = ("робота", "роботи", "робіт")
    expected = {0: 2, 1: 0, 2: 1, 4: 1, 5: 2, 11: 2, 12: 2, 21: 0, 22: 1, 25: 2, 111: 2, 112: 2, 121: 0, 1001: 0}
    assert {number: plural(number, *words) for number in expected} == {
        number: f"{number:,} {words[form]}".replace(",", "\u00a0") for number, form in expected.items()
    }
