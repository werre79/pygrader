"""The pages about similar works: the list of pairs, two works side by side, shared code of the teacher."""

from __future__ import annotations

import gc
import html
import re
import shutil
import weakref
from collections.abc import Iterator, Mapping
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from similar_programs import PROGRAMS, disguised
from test_admin import login
from test_regrading import _zip
from test_web_works import UNKNOWN, Site, plain

from pygrader import grader, similarity
from pygrader.works import code_dir, shared_code

LIST = "/admin/works/lab/similarity"


class Group(Site):
    """A site where a whole group hands in the same task."""

    def add(self, student: str, code: str | Mapping[str, str], **changes: Any) -> str:
        """A graded work with this code: one file or an archive."""
        if isinstance(code, str):
            work = self.hand_in(data=code.encode())
        else:
            work = self.hand_in("work.zip", _zip({name: text.encode() for name, text in code.items()}))
        self.change(work, student_name=student, **changes)
        return work

    def everybody(self) -> dict[str, str]:
        """Six students who worked on their own."""
        return {student: self.add(student, code) for student, code in PROGRAMS.items()}

    def give(self, name: str, data: bytes | str, status: int = 303, task: str = "lab") -> str:
        """The teacher adds a file of shared code."""
        answer = self.client.post(
            f"/admin/works/{task}/shared",
            data={"csrf_token": self.token},
            files={"file": (name, data.encode() if isinstance(data, str) else data)},
        )
        assert answer.status_code == status, (answer.status_code, answer.text[:300])
        return plain(answer.text)


@pytest.fixture
def group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Group]:
    group = Group(tmp_path, monkeypatch)
    group.publish()
    with group.client:
        group.token = login(group.client)
        yield group


def _rows(page: str) -> list[str]:
    """The rows of the list of pairs, as a reader sees them."""
    table = page[page.index("<tbody>") : page.index("</tbody>")] if "<tbody>" in page else ""
    return [plain(row) for row in re.findall(r"<tr.*?</tr>", table, re.DOTALL)]


def _link(one: str, other: str) -> str:
    return f"{LIST}/{one}/{other}"


# --- the list ---------------------------------------------------------------------------------


def test_similarity_page(group: Group) -> None:
    works = group.everybody()
    copy = group.add("Марко Лис", disguised(PROGRAMS["Олена Коваль"]))
    assert f'href="{LIST}"' in group.page("/admin/works/lab")

    page = group.page(LIST)
    rows = _rows(page)
    assert len(rows) == 21
    first = re.fullmatch(r"Олена Коваль - Марко Лис варто глянути (\d+) % до (\d+) % (\d+) рядків", rows[0])
    assert first, rows[0]
    percent, usual, lines = map(int, first.groups())
    assert percent >= 95 and usual <= 10 and lines == 10
    assert f'href="{_link(works["Олена Коваль"], copy)}"' in page
    assert not any("варто глянути" in row for row in rows[1:])
    text = plain(page)
    assert "7 робіт 7 студентів" in text and "Відсоток не доводить списування, рішення за вами" in text
    assert "наскільки схожий на інших студентів той із двох, хто схожий на них менше" in text
    assert "плагіат" not in text.lower()
    assert "Група з" not in text and "замало коду" not in text and "Не порівняно" not in text


def test_group_is_named(group: Group) -> None:
    group.everybody()
    group.add("Марко Лис", disguised(PROGRAMS["Олена Коваль"]))
    group.add("Петро Мельник", PROGRAMS["Олена Коваль"])
    group.add("Петро Мельник", PROGRAMS["Олена Коваль"])
    group.add("Софія Дуб", PROGRAMS["Тарас Швець"])
    text = plain(group.page(LIST))
    assert "Група з 3 робіт: Олена Коваль, Петро Мельник, Марко Лис" in text
    assert "Не показано 1 пару робіт того самого студента" in text


def test_crowd_is_explained(group: Group) -> None:
    for number in range(6):
        group.add(f"Студент {number}", PROGRAMS["Юлія Кос"])
    page = group.page(LIST)
    assert "Більшість робіт тут схожі між собою" in plain(page)
    rows = _rows(page)
    assert len(rows) == 15 and all("100 %" in row and "варто глянути" not in row for row in rows)


def test_too_few_students_for_marks(group: Group) -> None:
    """Neither small works nor a second work of the same person make the group larger."""
    for student in ("Олена Коваль", "Тарас Швець", "Юлія Кос"):
        group.add(student, PROGRAMS[student])
    group.add("Марко Лис", PROGRAMS["Юлія Кос"])
    group.add("Марко Лис", PROGRAMS["Юлія Кос"])
    group.add("Софія Дуб", "x = 1\n")
    page = group.page(LIST)
    assert "100 % до" in _rows(page)[0]
    assert "варто глянути" not in " ".join(_rows(page))
    assert "роботи щонайменше п’ятьох студентів" in plain(page)
    group.add("Іван Гай", PROGRAMS["Іван Гай"])
    page = group.page(LIST)
    assert "варто глянути" in _rows(page)[0]
    assert "щонайменше п’ятьох" not in plain(page)


def test_works_left_out_are_named(group: Group) -> None:
    group.everybody()
    group.add("Марко Лис", "text = input()\nprint(sum(map(int, text.split())))\n")
    group.add("Софія Дуб", "marks = input()\nprint(sum(map(int, marks.split())))\n")
    group.add("Лев Рак", "def f(:\n")
    group.add("Ада Мак", "x = [\n" + "a, b(c),\n" * 9_000 + "]\nprint(x)\n")
    shutil.rmtree(code_dir(group.settings, group.add("Стара Робота", PROGRAMS["Іван Гай"])))
    refused = grader.SubmissionInput(student_name="Не Той Файл", file_name="work.txt", file_bytes=b"x")
    grader.grade_submission("lab", refused, group.settings, group.storage)

    page = group.page(LIST)
    text = plain(page)
    assert "У 2 роботах замало коду для висновків: Марко Лис, Софія Дуб." in text
    assert "Не порівняно: Лев Рак (синтаксична помилка), Ада Мак (завеликий код), 1 робота (код не збережено)" in text
    assert "Стара Робота" not in text and "Не Той Файл" not in text
    small = next(row for row in _rows(page) if row.startswith("Марко Лис - Софія Дуб"))
    assert small == "Марко Лис - Софія Дуб 100 % замало коду 2 рядки"
    group.add("Петро Мельник", PROGRAMS["Іван Гай"])
    one_is_small = [row for row in _rows(group.page(LIST)) if ("Марко Лис" in row) != ("Софія Дуб" in row)]
    assert {row.split(" - ")[0] == "Марко Лис" for row in one_is_small} == {True, False}
    assert len(one_is_small) == 14 and all("замало коду" in row for row in one_is_small)


def test_nothing_to_compare(group: Group) -> None:
    text = plain(group.page(LIST))
    assert "Порівнювати ще нічого" in text and "п’ятьох студентів" not in text
    group.add("Олена Коваль", PROGRAMS["Олена Коваль"])
    group.add("олена  коваль", PROGRAMS["Олена Коваль"])
    assert "Порівнювати ще нічого" in plain(group.page(LIST))
    group.page("/admin/works/no_such_task/similarity", status=404)
    group.page("/admin/works/.lab/similarity", status=404)


def test_orders_and_date(group: Group) -> None:
    today = datetime.now().astimezone()
    last_year = (today - timedelta(days=300)).isoformat()
    for student in ("Олена Коваль", "Ірина Бойко", "Анна Гнатюк", "Тарас Швець"):
        group.add(student, PROGRAMS[student], created_at=last_year)
    beginning = PROGRAMS["Тарас Швець"][: PROGRAMS["Тарас Швець"].index("        if parts[0] in names")]
    group.add("Юлія Кос", f"{beginning}    return bad\n\n\n" + PROGRAMS["Юлія Кос"], created_at=last_year)
    group.add("Іван Гай", PROGRAMS["Іван Гай"])
    for student in ("Марко Лис", "Софія Дуб"):
        group.add(student, "text = input()\nprint(sum(map(int, text.split())))\n", created_at=last_year)

    assert _rows(group.page(LIST))[0].startswith("Марко Лис - Софія Дуб")
    page = group.page(f"{LIST}?order=longest")
    assert _rows(page)[0].startswith("Тарас Швець - Юлія Кос")
    assert '<option value="longest" selected>' in page

    page = group.page(f"{LIST}?order=longest&since={today.date()}")
    rows = _rows(page)
    assert len(rows) == 7 and all("Іван Гай" in row for row in rows)
    assert f'value="{today.date()}"' in page and '<option value="longest" selected>' in page
    tomorrow = today.date() + timedelta(days=1)
    assert "Таких пар немає" in plain(group.page(f"{LIST}?since={tomorrow}"))
    assert len(_rows(group.page(f"{LIST}?since=&order="))) == len(_rows(group.page(f"{LIST}?since=x"))) == 28


def test_hundred_rows(group: Group, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(similarity, "MOST_ROWS", 10)
    group.everybody()
    page = group.page(LIST)
    assert len(_rows(page)) == 10
    assert "далі ще 5 пар" in plain(page)


def test_page_continues(group: Group, monkeypatch: pytest.MonkeyPatch) -> None:
    group.everybody()
    group.add("Марко Лис", PROGRAMS["Олена Коваль"])
    with monkeypatch.context() as patch:
        patch.setattr("pygrader.web.works.MAX_SECONDS", 0.0)
        assert "Порівняно 0 з 21 пари. Оновіть сторінку, щоб продовжити" in plain(group.page(LIST))
    page = group.page(LIST)
    assert "варто глянути" in _rows(page)[0] and "Оновіть сторінку" not in plain(page)


def test_unfinished_list(group: Group, monkeypatch: pytest.MonkeyPatch) -> None:
    group.everybody()
    group.add("Марко Лис", PROGRAMS["Олена Коваль"])
    board = similarity.Comparison.board

    def unfinished(*args: Any, **options: Any) -> similarity.Board:
        whole = board(*args, **options)
        pairs = [replace(pair, usual=None, marked=False) for pair in whole.pairs]
        return replace(whole, pairs=pairs, groups=[], done=12_000, total=44_850)

    monkeypatch.setattr(similarity.Comparison, "board", unfinished)
    page = group.page(LIST)
    assert "Порівняно 12 000 з 44 850 пар. Оновіть сторінку, щоб продовжити" in plain(page)
    assert re.fullmatch(r"Олена Коваль - Марко Лис 100 % — \d+ рядків", _rows(page)[0])


# --- two works side by side -------------------------------------------------------------------


def _columns(page: str) -> list[list[tuple[str, str, int, str]]]:
    """Both works: the class of every line, the links before it, its number and its text."""
    row = (
        r'<tr(?: class="([^"]*)")?><td class="fragment">(.*?)</td>'
        r'<td class="line-number">(\d+)</td><td class="line">(.*?)</td></tr>'
    )
    return [
        [
            (tone, links, int(number), html.unescape(re.sub(r"<[^>]*>", "", text)))
            for tone, links, number, text in re.findall(row, side, re.DOTALL)
        ]
        for side in page.split('<section class="side"')[1:]
    ]


def _line(code: str, text: str) -> int:
    """The number of the first line that has this text."""
    return next(number for number, line in enumerate(code.splitlines(), 1) if text in line)


def _function(code: str, name: str) -> str:
    return next(part for part in code.split("\n\n\n") if part.startswith(f"def {name}(")).strip() + "\n"


def test_pair_page(group: Group) -> None:
    code = PROGRAMS["Олена Коваль"]
    copy = disguised(code)
    first = group.add("Олена Коваль", code, created_at="2026-12-14T10:00:00+00:00")
    second = group.add("Петро Мельник", copy, created_at="2026-12-15T10:00:00+00:00")
    for student in ("Ірина Бойко", "Тарас Швець", "Юлія Кос", "Іван Гай"):
        group.add(student, _function(code, "average") + "\n\n" + PROGRAMS[student])

    page = group.page(_link(first, second))
    text = plain(page)
    head = r"Олена Коваль, 2026-12-14 ..:.. 9\d % цієї роботи є в сусідній Петро Мельник, 2026-12-15 ..:.. 9\d % цієї"
    assert re.search(head, text)
    assert text.count("цієї роботи є в сусідній") == 2
    assert "Разом з іменами, числами й текстами збігається 0 %" in text
    assert "плагіат" not in text.lower()
    assert f'href="/admin/submissions/{first}"' in page and f'href="/admin/submissions/{second}"' in page

    reading = [
        (_line(code, "def read_marks"), _line(code, "    return marks")),
        (_line(copy, ".splitlines()") - 3, len(copy.splitlines())),
    ]
    assert "Фрагмент 1: рядки {}-{} і {}-{}, більше ні в кого немає".format(*reading[0], *reading[1]) in text
    known = re.search(r"Фрагмент (\d): рядки (\d+)-\d+ і \d+-\d+, є ще в 4 роботах", text)
    assert known and abs(int(known[2]) - _line(code, "def average")) <= 2
    assert len(re.findall(r"Фрагмент \d", text)) == 4

    left, right = _columns(page)
    assert [line for *_, line in left] == code.splitlines() and [line for *_, line in right] == copy.splitlines()
    ranges = re.findall(r"Фрагмент (\d): рядки (\d+)-\d+ і (\d+)-\d+", text)
    for number, *first_lines in ranges:
        for column, here, there, first_line in zip((left, right), "ab", "ba", first_lines, strict=True):
            found = [(links, line) for _, links, line, _ in column if f'id="{here}{number}"' in links]
            assert len(found) == 1 and f'href="#{there}{number}"' in found[0][0]
            assert number in plain(found[0][0]).split() and found[0][1] == int(first_line)
    tones = [
        {tone for tone, _, number, line in column if first <= number <= last and line and "nothing" not in line}
        for column, (first, last) in zip((left, right), reading, strict=True)
    ]
    assert tones[0] == tones[1] == {"tone-1"}
    assert len({tone for tone, *_ in left if tone}) == 4


def test_pair_of_archives(group: Group) -> None:
    code = PROGRAMS["Олена Коваль"]
    tools = _function(code, "read_marks")
    works = [
        group.add("Олена Коваль", {"solution.py": "import tools\n", "tools.py": tools, "marks.csv": "a;b;60\n"}),
        group.add("Петро Мельник", {"solution.py": code}),
    ]
    page = group.page(_link(*works))
    assert "Фрагмент 1: рядки 1-10 (tools.py) і 4-13 (solution.py), більше ні в кого немає" in plain(page)
    assert "marks.csv" not in page and "a;b;60" not in page
    assert re.findall(r'<h3 class="file-name"><code>(.*?)</code>', page) == ["solution.py", "tools.py", "solution.py"]


def test_pair_says_what_was_not_searched(group: Group) -> None:
    """A work with a mistake in it may have the same code, and so may one whose code was not kept."""
    code = PROGRAMS["Олена Коваль"]
    path = _link(group.add("Олена Коваль", code), group.add("Марко Лис", code))
    group.add("Тарас Швець", PROGRAMS["Тарас Швець"])
    group.add("Марко Лис", "def f(:\n")
    shutil.rmtree(code_dir(group.settings, group.add("Олена Коваль", code)))
    refused = grader.SubmissionInput(student_name="Не Той Файл", file_name="work.txt", file_bytes=b"x")
    grader.grade_submission("lab", refused, group.settings, group.storage)
    text = plain(group.page(path))
    assert "Фрагмент 1: рядки 4-39 і 4-39, більше ні в кого немає" in text and "не вдалося" not in text

    group.add("Лев Рак", code + "def f(:\n")
    shutil.rmtree(code_dir(group.settings, group.add("Стара Робота", code)))
    text = plain(group.page(path))
    assert "Фрагмент 1: рядки 4-39 і 4-39, серед решти прочитаних робіт немає" in text
    assert "2 роботи інших студентів прочитати не вдалося" in text and "ні в кого немає" not in text

    group.add("Юлія Кос", code.replace("==", "!=").replace("> 0", ">= 0"))
    assert "Фрагмент 1: рядки 4-39 і 4-39, є ще в 1 роботі" in plain(group.page(path))


def test_pair_while_works_are_still_read(group: Group, monkeypatch: pytest.MonkeyPatch) -> None:
    works = list(group.everybody().values())
    copy = group.add("Марко Лис", PROGRAMS["Олена Коваль"])
    notice = "Прочитано ще не всі роботи"
    with monkeypatch.context() as patch:
        patch.setattr("pygrader.web.works.MAX_SECONDS", 0.0)
        text = plain(group.page(_link(works[0], copy)))
        assert notice in text and "Фрагмент 1" in text and "ні в кого немає" not in text
    text = plain(group.page(_link(works[0], copy)))
    assert notice not in text and "ні в кого немає" in text


def test_pair_that_cannot_be_compared(group: Group) -> None:
    good, broken, lost = (group.add("Іван Гай", code) for code in (PROGRAMS["Іван Гай"], "def f(:\n", "x = 1\n"))
    shutil.rmtree(code_dir(group.settings, lost))
    assert "синтаксична помилка" in plain(group.page(_link(good, broken), status=422))
    assert "код не збережено" in plain(group.page(_link(lost, good), status=422))


def test_long_work_is_cut(group: Group) -> None:
    code = PROGRAMS["Іван Гай"]
    works = group.add("Іван Гай", code), group.add("Марко Лис", "# рядок\n" * 4_990 + code)
    page = group.page(_link(*works))
    left, right = _columns(page)
    assert (len(left), len(right)) == (len(code.splitlines()), 5_000)
    assert f"Показано лише початок, ще {len(code.splitlines()) - 10} рядк" in plain(page)


def _sent(group: Group, path: str) -> dict[str, str]:
    return {name: value for name, value in group.deletion_form(path).items() if name != "csrf_token"}


def test_deleted_work_disappears_everywhere(group: Group) -> None:
    works = group.everybody()
    kept = works["Олена Коваль"]
    copies = [group.add(student, PROGRAMS["Олена Коваль"]) for student in ("Марко Лис", "Петро Мельник")]
    elsewhere = group.hand_in(task="task_01_grade_stats")
    group.page(_link(kept, copies[0]))
    assert "Група з 3 робіт: Олена Коваль, Марко Лис, Петро Мельник" in plain(group.page(LIST))

    group.press("/admin/delete", status=200, **_sent(group, f"/admin/delete?submission={copies[0]}"))
    page = plain(group.page(LIST))
    assert "Марко Лис" not in page and "Група з" not in page and "Олена Коваль - Петро Мельник" in page
    for one, other in (
        (kept, copies[0]),
        (copies[0], kept),
        (kept, kept),
        (kept, elsewhere),
        (elsewhere, kept),
        (kept, UNKNOWN),
        (kept, "secret"),
    ):
        group.page(_link(one, other), status=404)
    group.page(f"/admin/works/task_01_grade_stats/similarity/{kept}/{copies[1]}", status=404)


def test_nothing_of_a_deleted_work_stays_in_memory(group: Group, monkeypatch: pytest.MonkeyPatch) -> None:
    counted: list[weakref.ref[similarity.Comparison]] = []

    class Watched(similarity.Comparison):
        def __init__(self, *args: Any) -> None:
            super().__init__(*args)
            counted.append(weakref.ref(self))

    monkeypatch.setattr("pygrader.web.works.Comparison", Watched)
    works = list(group.everybody().values())
    group.page(LIST)
    group.page(LIST)
    assert len(counted) == 1 and counted[0]() is not None
    group.press("/admin/delete", status=200, **_sent(group, f"/admin/delete?submission={works[0]}"))
    gc.collect()
    assert counted[0]() is None
    assert len(_rows(group.page(LIST))) == 10


def test_many_fragments_and_many_names(group: Group) -> None:
    """There are eight kinds of background, and a list of names has an end."""
    parts = [f"def part_{n}(a, b):\n    return [a] * {n} + [b.{word}()]\n" for n, word in enumerate("abcdefghij")]
    code = "\n\n".join(f"{part}\n\nprint(part_{n}({', '.join('x' * n)}))\n" for n, part in enumerate(parts))
    other = "\n\n".join(f"{part}\n\nprint(part_{n}({', '.join('5' * (n + 1))}))\n" for n, part in enumerate(parts))
    page = group.page(_link(group.add("Олена Коваль", code), group.add("Марко Лис", other)))
    fragments = len(re.findall(r"Фрагмент \d+", plain(page)))
    tones = {tone for column in _columns(page) for tone, *_ in column if tone}
    assert fragments >= 9 and tones == {f"tone-{number}" for number in range(1, 9)}

    for number in range(22):
        group.add(f"Студент {number}", "x = 1\n")
        group.add(f"Студентка {number}", "def f(:\n")
    text = plain(group.page(LIST))
    assert "У 22 роботах замало коду для висновків: Студент 0, " in text and "Студент 19 і ще 2." in text
    assert "Студентка 19 (синтаксична помилка) і ще 2." in text


def test_hostile_text(group: Group) -> None:
    evil = "<script>alert(1)</script>\u202e\u200b"
    name = f"{evil}.py".replace("/", "")
    code = f"# {evil}\nx = {evil!r}\nprint(x, '''{evil}''')\n" + PROGRAMS["Іван Гай"]
    works = [group.add(f"{evil}{number}", {"solution.py": code, name: code}) for number in range(3)]
    group.add(evil, "print(1)\n")
    group.add(evil, "def f(:\n")
    group.give("заготовка <b>.py", "x = 1\n")
    for path in (LIST, _link(works[0], works[1])):
        answer = group.client.get(path)
        page = answer.text
        assert answer.status_code == 200
        assert "<script" not in page and "<b>" not in page and "\u202e" not in page and "\u200b" not in page, path
        assert "&lt;script&gt;" in page and "U+202E" in page and "U+200B" in page, path
        assert "default-src 'none'" in answer.headers["content-security-policy"], path
        assert answer.headers["cache-control"] == "no-store" and "style=" not in page, path


# --- shared code of the teacher ---------------------------------------------------------------

HANDOUT = _function(PROGRAMS["Олена Коваль"], "read_marks")


def _class_with_a_handout(group: Group) -> dict[str, str]:
    return {
        student: group.add(student, HANDOUT + "\n\n" + code)
        for student, code in PROGRAMS.items()
        if student != "Олена Коваль"
    }


def _percents(group: Group) -> list[int]:
    return [int(re.search(r"(\d+) %", row)[1]) for row in _rows(group.page(LIST))]


def test_shared_code(group: Group) -> None:
    works = list(_class_with_a_handout(group).values())
    before = _percents(group)
    assert min(before) >= 20
    group.give("заготовка.py", HANDOUT)
    page = group.page(LIST)
    assert "заготовка.py" in plain(page)
    assert max(_percents(group)) <= 7

    page = group.page(_link(works[0], works[1]))
    lines = len(HANDOUT.splitlines())
    for column in _columns(page):
        assert {tone for tone, *_ in column[:lines]} == {"given"}
        assert "given" not in {tone for tone, *_ in column[lines:]}
    assert "Сірим позначено спільний код" in plain(page)

    group.press("/admin/works/lab/shared/remove", file="заготовка.py")
    assert _percents(group) == before
    assert "заготовка.py" not in plain(group.page(LIST))
    assert "Сірим" not in plain(group.page(_link(works[0], works[1])))


def test_shared_code_of_a_built_in_task(group: Group) -> None:
    group.give("lecture.py", HANDOUT, task="task_01_grade_stats")
    assert "lecture.py" in plain(group.page("/admin/works/task_01_grade_stats/similarity"))
    assert "lecture.py" not in plain(group.page(LIST))
    group.give("lecture.py", HANDOUT, task="no_such_task", status=404)
    assert not (group.settings.data_dir / "shared" / "no_such_task").exists()


@pytest.mark.parametrize(
    "name, data, words",
    [
        ("notes.txt", "x = 1\n", "Потрібен файл .py"),
        ("", "x = 1\n", "Потрібен файл .py"),
        ("a.py", "ім'я = 1".encode("cp1251"), "UTF-8"),
        ("a.py", "def f(:\n", "синтаксична помилка"),
        ("a.py", "x = 1\n" * 50_000, "завеликий код"),
        ("я" * 127 + ".py", "x = 1\n", "Назва файлу задовга"),
    ],
)
def test_bad_shared_file(group: Group, name: str, data: str | bytes, words: str) -> None:
    text = group.give(name, data, status=422)
    assert "Файл не додано" in text and words in text
    assert shared_code(group.settings, "lab") == {}


def test_number_of_shared_files(group: Group) -> None:
    for number in range(20):
        group.give(f"part_{number}.py", f"x = {number}\n")
    assert "20 файлів" in group.give("one_more.py", "x = 1\n", status=422)
    group.give("part_3.py", "x = 'new'\n")  # a file with the same name takes its place
    assert len(shared_code(group.settings, "lab")) == 20
    assert shared_code(group.settings, "lab")["part_3.py"] == b"x = 'new'\n"


def test_names_of_shared_files(group: Group) -> None:
    group.give("../../x.py", "x = 1\n")
    group.give("C:\\Users\\teacher\\Лекція 3.PY", b"\xef\xbb\xbf" + HANDOUT.encode())  # from Notepad
    assert sorted(shared_code(group.settings, "lab")) == ["x.py", "Лекція 3.py"]
    folder = group.settings.data_dir / "shared" / "lab"
    assert sorted(path.name for path in folder.iterdir()) == ["x.py", "Лекція 3.py"]
    _class_with_a_handout(group)
    assert max(_percents(group)) <= 7

    for name in ("../lab/x.py", "../../admin.py", "", "."):
        group.press("/admin/works/lab/shared/remove", file=name)
    assert len(shared_code(group.settings, "lab")) == 2


def test_shared_code_needs_the_token(group: Group) -> None:
    answer = group.client.post("/admin/works/lab/shared", files={"file": ("a.py", b"x = 1\n")})
    assert answer.status_code == 403
    assert group.client.post("/admin/works/lab/shared/remove", data={"file": "a.py"}).status_code == 403
    assert shared_code(group.settings, "lab") == {}
