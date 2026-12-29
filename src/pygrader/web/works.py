"""Pages where the teacher reads, compares, grades again and deletes the works of students.

Students write the code, the names and the file names that these pages show. All of them go through
:func:`visible`, and the headers forbid the browser to run anything or to keep a copy.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import cast

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from pygrader.config import Settings
from pygrader.models import GradingResult
from pygrader.regrading import Regrader, Run, Step
from pygrader.similarity import (
    LEAST_PEOPLE,
    Comparison,
    Entry,
    Marks,
    PairView,
    Unreadable,
)
from pygrader.storage import SubmissionStorage
from pygrader.task_store import ResolvedTask
from pygrader.tasks import InfraConfigError, TaskNotFoundError
from pygrader.utils import SAFE_TASK_ID_RE
from pygrader.web.admin import check_csrf, csrf_token, require_admin, store_for
from pygrader.works import (
    Deleted,
    Works,
    add_shared,
    code_dir,
    disk_is_full,
    person_key,
    read_code,
    remove_shared,
    shared_code,
)

MAX_SHOWN_LINES = 5000
MAX_SHOWN_CHARS = 300_000
MAX_SECONDS = 20.0  # that a page may spend on comparing; the next one goes on
MAX_DOUBTS = 5
_TONES = 8  # kinds of background for fragments, in style.css
_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
}
_UNFINISHED = ("PENDING", "RUNNING")
# Letters and signs that Python calls printable, but that are drawn as nothing.
_BLANKS = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\u2800\u3164\ufe00-\ufe0f\uffa0\U000e0100-\U000e01ef]"
)
_LINE_END = re.compile(r"\r\n|\r|\n")
_FRACTION = re.compile(r"-?[0-9]+(?:\.[0-9]+(?:e[+-]?[0-9]+)?|e[+-]?[0-9]+)")


# --- foreign text -----------------------------------------------------------------------------


def visible(text: str) -> Markup:
    """Text of a student for a page: escaped, and what cannot be seen stands as its code."""
    if text.isprintable() and not _BLANKS.search(text):
        return escape(text)
    return Markup("").join(
        char
        if char == "\t" or (char.isprintable() and not _BLANKS.match(char))
        else Markup("<mark>U+{:04X}</mark>").format(ord(char))
        for char in text
    )


def grouped(number: int) -> str:
    """12 000 with a space that does not break."""
    return f"{number:,}".replace(",", "\u00a0")


def plural(number: int, one: str, few: str, many: str) -> str:
    """The number with the right form of the word: 1 робота, 2 роботи, 5 робіт, 21 робота."""
    ones, tens = number % 10, number % 100
    if ones == 1 and tens != 11:
        word = one
    elif ones in (2, 3, 4) and tens not in (12, 13, 14):
        word = few
    else:
        word = many
    return f"{grouped(number)} {word}"


def split_lines(text: str) -> list[str]:
    """Lines as Python counts them: ``splitlines()`` would also cut at a form feed or at U+2028."""
    lines = _LINE_END.split(text)
    return lines if lines[-1] else lines[:-1]


@dataclass(frozen=True, slots=True)
class ShownFile:
    """The beginning of a file, or a note that says why there are no lines."""

    name: str
    lines: list[str]
    note: str | None = None


def shown_files(files: Mapping[str, bytes]) -> tuple[list[ShownFile], int]:
    """Files for a page, programs first, and how many lines did not fit."""
    shown: list[ShownFile] = []
    lines_left, chars_left, rest = MAX_SHOWN_LINES, MAX_SHOWN_CHARS, 0
    for name in sorted(files, key=lambda name: (not name.endswith(".py"), name)):
        data = files[name]
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = "\0"
        if "\0" in text:
            size = plural(len(data), "байт", "байти", "байтів")
            shown.append(ShownFile(name, [], f"двійковий файл, {size}"))
            continue
        lines = split_lines(text)
        taken = 0
        while taken < len(lines) and lines_left and len(lines[taken]) <= chars_left:
            chars_left -= len(lines[taken])
            lines_left -= 1
            taken += 1
        note = None
        if taken < len(lines):
            rest += len(lines) - taken
            lines_left = 0  # nothing after the first gap: a reader would take it for the whole
            note = f"далі ще {plural(len(lines) - taken, 'рядок', 'рядки', 'рядків')}"
        elif not lines:
            note = "порожній файл"
        shown.append(ShownFile(name, lines[:taken], note))
    return shown, rest


# --- what the pages are about -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TaskWorks:
    """A task with its works; it may be hidden, broken or gone."""

    task_id: str
    title: str
    state: str  # empty if there is nothing special about it
    published: ResolvedTask | None  # ``None``: its works cannot be graded again
    works: list[GradingResult]  # newest first

    @property
    def students(self) -> int:
        return _students(self.works)

    @property
    def oldest(self) -> date | None:
        return min(_days(self.works), default=None)


@dataclass(frozen=True, slots=True)
class Choice:
    """The works that a deletion is about. The form carries the way they were chosen, not their ids."""

    field: str
    value: str
    works: list[GradingResult]

    @property
    def seen(self) -> str:
        """Another value if a work has come or gone while the teacher was reading the question."""
        ids = sorted(work.submission_id for work in self.works)
        return hashlib.sha256("\n".join(ids).encode()).hexdigest()

    @property
    def students(self) -> int:
        return _students(self.works)

    @property
    def days(self) -> list[date]:
        """The first and the last day of handing in; one if they are the same."""
        days = _days(self.works)
        return sorted({min(days), max(days)}) if days else []


def _students(works: Iterable[GradingResult]) -> int:
    return len({person_key(work.student_name, work.submission_id) for work in works})


def _day(work: GradingResult) -> date | None:
    """The local day of handing in, ``None`` if the report does not say it."""
    try:
        return datetime.fromisoformat(work.created_at).astimezone().date()
    except (ValueError, OverflowError):
        return None


def _days(works: Iterable[GradingResult]) -> list[date]:
    return [day for work in works if (day := _day(work)) is not None]


def _gradable(settings: Settings, works: Iterable[GradingResult]) -> list[GradingResult]:
    return [
        work
        for work in works
        if work.status not in _UNFINISHED and code_dir(settings, work.submission_id).is_dir()
    ]


def outdated(
    settings: Settings, works: Iterable[GradingResult], published: int | None
) -> list[GradingResult]:
    """Works graded by another version than the published one; built-in tasks have no versions.

    Those without code do not count: they can never be graded again.
    """
    if published is None:
        return []
    return _gradable(settings, [work for work in works if work.task_version != published])


@dataclass(frozen=True, slots=True)
class Doubt:
    """Works of several people that agree with each other and not with the reference."""

    title: str
    example: str
    typed: bool
    expected: str
    got: str
    works: list[GradingResult]  # one of each person, newest first


def _passed_ordinary_tests(work: GradingResult) -> bool:
    return all(suite and suite.passed == suite.total for suite in (work.visible_suite, work.hidden_suite))


def _rounded(text: str) -> str:
    """The same text for answers that differ in the last digits only: the judge takes them for equal too."""
    return _FRACTION.sub(lambda found: f"{round(float(found.group()), 6) + 0.0:.6g}", text)


def doubts(works: Iterable[GradingResult], published: int | None) -> list[Doubt]:
    """Where the description of random data may be wrong and not the students, the most frequent first.

    Works graded by another version do not count: the description may have been corrected since.
    """
    found: dict[tuple[str, str, str], Doubt] = {}
    people: defaultdict[tuple[str, str, str], set[str]] = defaultdict(set)
    for work in works:
        if work.task_version != published or work.random_suite is None or not _passed_ordinary_tests(work):
            continue
        person = person_key(work.student_name, work.submission_id)
        for check in work.random_suite.checks:
            if check.got is None:  # right, or no answer at all
                continue
            example = check.example or ""
            answer = check.title, example, _rounded(check.got)
            doubt = Doubt(check.title, example, check.typed, check.expected or "", check.got, [])
            if person not in people[answer]:
                people[answer].add(person)
                found.setdefault(answer, doubt).works.append(work)
    several = [doubt for doubt in found.values() if len(doubt.works) > 1]
    return sorted(several, key=lambda doubt: -len(doubt.works))[:MAX_DOUBTS]


@dataclass(frozen=True, slots=True)
class Side:
    """One of two works that stand next to each other."""

    work: GradingResult
    percent: int  # of it that is in the other one
    files: list[ShownFile]
    rest: int
    here: str  # what the anchors of its fragments begin with, and those of the other work
    there: str
    marks: Marks
    starts: Mapping[tuple[str, int], list[int]]

    def tone(self, file: str, line: int) -> str | None:
        """The class of a line: a fragment looks the same in both works."""
        number = self.marks.get((file, line))
        if number is None:
            return None
        return f"tone-{(number - 1) % _TONES + 1}" if number else "given"

    def begins(self, file: str, line: int) -> list[int]:
        """The fragments that begin in a line."""
        return self.starts.get((file, line), [])


def _choice(storage: SubmissionStorage, fields: Mapping[str, str]) -> Choice | None:
    """``None`` if nothing is chosen: the login page, for example, loses what stood after "?"."""
    if submission_id := fields.get("submission"):
        work = storage.get_submission(submission_id)
        return Choice("submission", submission_id, [work] if work else [])
    if task_id := fields.get("task"):
        return Choice("task", task_id, storage.all_submissions(task_id))
    try:
        before = date.fromisoformat(fields.get("before", ""))
    except ValueError:
        return None
    works = [work for work in storage.all_submissions() if (day := _day(work)) and day < before]
    return Choice("before", before.isoformat(), works)


# --- the pages --------------------------------------------------------------------------------


def _settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def _storage(request: Request) -> SubmissionStorage:
    return cast(SubmissionStorage, request.app.state.storage)


def _task(request: Request, task_id: str, works: list[GradingResult]) -> TaskWorks:
    store = store_for(request)
    try:
        published = store.resolve_published(task_id, even_hidden=True)
        hidden = published.source == "web" and store.read_meta(task_id).hidden
        return TaskWorks(task_id, published.spec.title, "приховане" if hidden else "", published, works)
    except TaskNotFoundError:
        state = "вилучене"
    except InfraConfigError:
        state = "не завантажується"
    title = next((work.task_title for work in works if work.task_title), task_id)
    return TaskWorks(task_id, title, state, None, works)


def _entries(settings: Settings, works: Sequence[GradingResult]) -> list[Entry]:
    """The works that have code, the oldest first: in a pair the earlier one stands on the left."""
    return [
        Entry(work.submission_id, person_key(work.student_name, work.submission_id))
        for work in reversed(works)
        if code_dir(settings, work.submission_id).is_dir()
    ]


def _without_code(works: Iterable[GradingResult], entries: Iterable[Entry]) -> list[GradingResult]:
    """Works whose code was not kept; a file that was refused at once is not a work."""
    kept = {entry.id for entry in entries}
    return [work for work in works if work.submission_id not in kept and work.status != "INVALID_SUBMISSION"]


def _sides(works: Sequence[GradingResult], codes: Sequence[Mapping[str, bytes]], view: PairView) -> list[Side]:
    sides = []
    for index, (work, files) in enumerate(zip(works, codes, strict=True)):
        starts: defaultdict[tuple[str, int], list[int]] = defaultdict(list)
        for fragment in view.fragments:
            place = fragment.places[index]
            starts[place.file, place.first].append(fragment.number)
        shown, rest = shown_files({name: data for name, data in files.items() if name.endswith(".py")})
        here, there = "ab" if index == 0 else "ba"
        sides.append(
            Side(work, view.percents[index], shown, rest, here, there, view.marks[index], starts)
        )
    return sides


async def _form(request: Request) -> dict[str, str]:
    """The text fields of a form with the right token."""
    async with request.form() as form:
        check_csrf(request, form)
        return {name: value for name, value in form.multi_items() if isinstance(value, str)}


def build_works_router(templates: Jinja2Templates, works: Works, regrader: Regrader) -> APIRouter:
    """Every address of this router asks for the password of the teacher."""
    router = APIRouter(dependencies=[Depends(require_admin)])
    templates.env.filters.update(visible=visible, plural=plural, grouped=grouped)
    # What is counted about the works of a task, as long as its shared code stays the same.
    comparisons: dict[str, tuple[dict[str, bytes], Comparison]] = {}
    opening = threading.Lock()
    # The last deletion, by what its form had seen: a button may be pressed twice.
    finished: dict[str, Deleted] = {}
    deleting = threading.Lock()

    def render(request: Request, name: str, status: int = 200, **context: object) -> HTMLResponse:
        base = {"active_nav": "admin", "csrf_token": csrf_token(request)}
        return templates.TemplateResponse(
            request=request, name=name, context=base | context, status_code=status, headers=_HEADERS
        )

    def message(
        request: Request, status: int, title: str, text: str, back: tuple[str, str]
    ) -> HTMLResponse:
        return render(request, "admin/message.html", status, title=title, text=text, back=back)

    def no_such_work(request: Request) -> HTMLResponse:
        return message(
            request, 404, "Роботу не знайдено", "Можливо, її вже видалено.", ("/admin/works", "Роботи студентів")
        )

    def find_task(request: Request, task_id: str) -> TaskWorks | None:
        """``None`` if there is neither such a task nor works of it."""
        if not SAFE_TASK_ID_RE.fullmatch(task_id):
            return None
        task = _task(request, task_id, _storage(request).all_submissions(task_id))
        return task if task.works or task.published else None

    def no_such_task(request: Request) -> HTMLResponse:
        return message(
            request, 404, "Завдання не знайдено", "І робіт із нього немає.", ("/admin/works", "Роботи студентів")
        )

    # --- reading ---

    @router.get("/admin/works", response_class=HTMLResponse)
    def works_index(request: Request) -> HTMLResponse:
        by_task: dict[str, list[GradingResult]] = {}
        for work in _storage(request).all_submissions():
            by_task.setdefault(work.task_id, []).append(work)
        tasks = [_task(request, task_id, by_task[task_id]) for task_id in sorted(by_task)]
        full = disk_is_full(_settings(request))
        return render(request, "admin/works.html", tasks=tasks, run=regrader.run(), disk_is_full=full)

    @router.get("/admin/works/{task_id}", response_class=HTMLResponse)
    def task_works(request: Request, task_id: str) -> HTMLResponse:
        task = find_task(request, task_id)
        if task is None:
            return no_such_task(request)
        found, settings = task.works, _settings(request)
        version = task.published.version if task.published else None
        return render(
            request,
            "admin/task_works.html",
            task=task,
            version=version,
            with_code={w.submission_id for w in found if code_dir(settings, w.submission_id).is_dir()},
            gradable=len(_gradable(settings, found)) if task.published else 0,
            outdated=len(outdated(settings, found, version)),
            doubts=doubts(found, version),
        )

    @router.get("/admin/submissions/{submission_id}", response_class=HTMLResponse)
    def one_work(request: Request, submission_id: str) -> HTMLResponse:
        storage, settings = _storage(request), _settings(request)
        work = storage.get_submission(submission_id)
        if work is None:
            return no_such_work(request)
        files, rest = shown_files(read_code(settings, submission_id))
        task = _task(request, work.task_id, [work])
        return render(
            request,
            "admin/work.html",
            work=work,
            task=task,
            earlier=storage.earlier_results(submission_id),
            files=files,
            rest=rest,
            folder=code_dir(settings, submission_id),
            in_progress=work.status in _UNFINISHED,
        )

    # --- comparing ---

    def comparison(settings: Settings, task_id: str) -> tuple[Comparison, list[str]]:
        """What is known about the works of a task, and the names of its shared files."""
        shared = shared_code(settings, task_id)
        with opening:
            if task_id not in comparisons or comparisons[task_id][0] != shared:
                comparisons[task_id] = shared, Comparison(shared)
            return comparisons[task_id][1], list(shared)

    @router.get("/admin/works/{task_id}/similarity", response_class=HTMLResponse)
    def similarity(request: Request, task_id: str, order: str = "", since: str = "") -> HTMLResponse:
        task = find_task(request, task_id)
        if task is None:
            return no_such_task(request)
        settings, longest = _settings(request), order == "longest"
        try:
            first_day = date.fromisoformat(since)
        except ValueError:
            first_day = None
        fresh = first_day and frozenset(
            work.submission_id for work in task.works if (day := _day(work)) and day >= first_day
        )
        entries = _entries(settings, task.works)
        known, shared = comparison(settings, task_id)
        board = known.board(
            entries, lambda work: read_code(settings, work), longest_first=longest, fresh=fresh, budget_s=MAX_SECONDS
        )
        left_out = {*board.small, *board.unread}
        return render(
            request,
            "admin/similarity.html",
            task=task,
            board=board,
            names={work.submission_id: work.student_name for work in task.works},
            few=len({entry.person for entry in entries if entry.id not in left_out}) < LEAST_PEOPLE,
            without_code=len(_without_code(task.works, entries)),
            shared=shared,
            longest=longest,
            since=first_day,
        )

    @router.get("/admin/works/{task_id}/similarity/{a}/{b}", response_class=HTMLResponse)
    def pair(request: Request, task_id: str, a: str, b: str) -> HTMLResponse:
        settings = _settings(request)
        works = _storage(request).all_submissions(task_id)
        both = [work for wanted in (a, b) for work in works if work.submission_id == wanted]
        if a == b or len(both) < 2:
            return no_such_work(request)
        codes = {work: read_code(settings, work) for work in (a, b)}
        entries = _entries(settings, works)
        try:
            if not all(codes.values()):
                raise Unreadable("код не збережено")
            view = comparison(settings, task_id)[0].pair(
                a, b, entries, lambda work: codes.get(work) or read_code(settings, work), budget_s=MAX_SECONDS
            )
        except Unreadable as error:
            back = f"/admin/works/{task_id}/similarity", "Схожість"
            return message(request, 422, "Порівняти не можна", f"Причина: {error}.", back)
        sides = _sides(both, [codes[a], codes[b]], view)
        people = {person_key(work.student_name, work.submission_id) for work in both}
        lost = [
            work
            for work in _without_code(works, entries)
            if person_key(work.student_name, work.submission_id) not in people
        ]
        return render(
            request,
            "admin/pair.html",
            task_id=task_id,
            view=view,
            sides=sides,
            not_searched=view.unread + len(lost),
            several_files=any(len(side.files) > 1 for side in sides),
            given=any(0 in side.marks.values() for side in sides),
        )

    @router.post("/admin/works/{task_id}/shared")
    async def add_shared_file(request: Request, task_id: str) -> Response:
        async with request.form() as form:
            check_csrf(request, form)
            file = form.get("file")
            name, data = (file.filename or "", await file.read()) if isinstance(file, UploadFile) else ("", b"")

        def add() -> Response:
            if find_task(request, task_id) is None:
                return no_such_task(request)
            back = f"/admin/works/{task_id}/similarity"
            try:
                add_shared(_settings(request), task_id, name, data)
            except ValueError as error:
                return message(request, 422, "Файл не додано", str(error), (back, "Схожість"))
            return RedirectResponse(back, status_code=303)

        return await run_in_threadpool(add)

    @router.post("/admin/works/{task_id}/shared/remove")
    async def remove_shared_file(request: Request, task_id: str) -> Response:
        name = (await _form(request)).get("file", "")

        def remove() -> Response:
            if find_task(request, task_id) is None:
                return no_such_task(request)
            remove_shared(_settings(request), task_id, name)
            return RedirectResponse(f"/admin/works/{task_id}/similarity", status_code=303)

        return await run_in_threadpool(remove)

    # --- grading again ---

    def begin(request: Request, title: str, chosen: Sequence[GradingResult]) -> Response:
        if not regrader.start(title, [work.submission_id for work in chosen]):
            return message(
                request,
                409,
                "Інша перевірка ще триває",
                "Дочекайтеся, доки вона закінчиться, або зупиніть її.",
                ("/admin/regrading", "До перевірки, яка триває"),
            )
        return RedirectResponse("/admin/regrading", status_code=303)

    @router.post("/admin/works/{task_id}/regrade")
    async def regrade_task(request: Request, task_id: str) -> Response:
        scope = (await _form(request)).get("scope")

        def start() -> Response:
            settings = _settings(request)
            task = _task(request, task_id, _storage(request).all_submissions(task_id))
            if task.published is None or scope not in ("all", "older"):
                return message(
                    request,
                    404,
                    "Перевіряти нічим",
                    "Завдання вилучено або воно не завантажується.",
                    ("/admin/works", "Роботи студентів"),
                )
            chosen = (
                _gradable(settings, task.works)
                if scope == "all"
                else outdated(settings, task.works, task.published.version)
            )
            if not chosen:  # another window was faster
                return RedirectResponse(f"/admin/works/{task_id}", status_code=303)
            return begin(request, task.title, chosen)

        return await run_in_threadpool(start)

    @router.post("/admin/submissions/{submission_id}/regrade")
    async def regrade_one(request: Request, submission_id: str) -> Response:
        await _form(request)

        def start() -> Response:
            work = _storage(request).get_submission(submission_id)
            if work is None:
                return no_such_work(request)
            return begin(request, _task(request, work.task_id, [work]).title, [work])

        return await run_in_threadpool(start)

    @router.get("/admin/regrading", response_class=HTMLResponse)
    def regrading(request: Request) -> HTMLResponse:
        run = regrader.run()
        return render(request, "admin/regrading.html", run=run, **_outcome(_storage(request), run))

    @router.post("/admin/regrading/stop")
    async def stop_regrading(request: Request) -> Response:
        await _form(request)
        regrader.stop()
        return RedirectResponse("/admin/regrading", status_code=303)

    # --- deletion ---

    def question(request: Request, choice: Choice, *, changed: bool = False) -> HTMLResponse:
        title = _task(request, choice.value, choice.works).title if choice.field == "task" else None
        return render(
            request, "admin/delete.html", 409 if changed else 200, choice=choice, task_title=title, changed=changed
        )

    @router.get("/admin/delete", response_class=HTMLResponse)
    def ask_before_deleting(
        request: Request, submission: str = "", task: str = "", before: str = ""
    ) -> Response:
        choice = _choice(_storage(request), {"submission": submission, "task": task, "before": before})
        if choice is None:
            return RedirectResponse("/admin/works", status_code=303)
        if submission and not choice.works:
            return no_such_work(request)
        return question(request, choice)

    @router.post("/admin/delete")
    async def delete_works(request: Request) -> Response:
        fields = await _form(request)

        def delete() -> Response:
            storage, seen = _storage(request), fields.get("seen", "")
            choice = _choice(storage, fields)
            if choice is None:
                return RedirectResponse("/admin/works", status_code=303)
            if choice.works and seen == choice.seen:
                finished.clear()
                finished[seen] = works.delete(work.submission_id for work in choice.works)
                with opening:
                    comparisons.clear()  # nothing of the works stays in memory either
            elif seen not in finished:
                if choice.field == "submission" and not choice.works:
                    return no_such_work(request)
                return question(request, choice, changed=True)
            return render(request, "admin/deleted.html", **_remains(_settings(request), storage, finished[seen]))

        def one_at_a_time() -> Response:
            with deleting:
                return delete()

        return await run_in_threadpool(one_at_a_time)

    return router


def _outcome(storage: SubmissionStorage, run: Run | None) -> dict[str, object]:
    """What a run has done so far. Names are read anew: a deleted work has none."""
    changed: list[tuple[GradingResult, Step]] = []
    left: list[tuple[GradingResult, Step]] = []
    same = deleted = 0
    for step in run.steps if run else ():
        work = storage.get_submission(step.submission_id)
        if work is None:
            deleted += 1
        elif step.kind == "changed":
            changed.append((work, step))
        elif step.kind == "same":
            same += 1
        else:
            left.append((work, step))
    return {"changed": changed, "left": left, "same": same, "deleted": deleted}


def _remains(settings: Settings, storage: SubmissionStorage, deleted: Deleted) -> dict[str, object]:
    """How many works are gone and which are still there. Names are read anew here too."""

    def still_there(submission_ids: Iterable[str]) -> list[GradingResult]:
        return [work for submission_id in submission_ids if (work := storage.get_submission(submission_id))]

    return {
        "removed": len(deleted.removed),
        "busy": still_there(deleted.busy),
        "stuck": [(work, settings.runs_dir / work.submission_id) for work in still_there(deleted.stuck)],
        "clean": deleted.clean,
    }
