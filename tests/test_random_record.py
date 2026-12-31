"""The examples of a version: who records them, when they are used again, what a reference cannot do.

The judge and the program are two plain local processes here, without Docker.
"""

from __future__ import annotations

import base64
import json
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import local_pair
import pytest
from test_web import _make_settings

from pygrader import grader, random_suite
from pygrader.config import Settings
from pygrader.container_pair import ContainerState, PairResult
from pygrader.contracts import RandomDataError, ensure_random
from pygrader.models import (
    GradingResult,
    HiddenSuiteResult,
    RandomCheckResult,
    RandomSuiteResult,
    ScoreBreakdown,
    TaskSpec,
    VisibleSuiteResult,
)
from pygrader.storage import SubmissionStorage
from pygrader.task_store import ResolvedTask, TaskStore, read_random
from pygrader.tasks import InfraConfigError

EXITED = ContainerState("exited", False, 0)
IMAGE = "pygrader-cs1:latest"
REFERENCE = "def top_k(xs, k): return sorted(set(xs), reverse=True)[:k]\n"
TEXT = "top_k(lists(integers(0, 9), 1, 6), integers(1, 3))"


class LocalPairs:
    """In place of ``run_pair``; remembers what it was asked for: the mode, the image, the seed of hashes."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str, int]] = []
        self.budgets: list[float] = []
        self.jobs: list[dict[str, Any]] = []
        self.instead: list[PairResult] = []  # these come back without a run

    def __call__(
        self, folder: Path, config: dict[str, Any], limits: Any, image: str, *,
        libraries: tuple[str, ...], owner: str, docker_bin: str, hash_seed: int = 0,
    ) -> PairResult:  # fmt: skip
        self.asked.append((config["random"]["mode"], image, hash_seed))
        self.budgets.append(limits.timeout_s)
        self.jobs.append(config["random"])
        if self.instead:
            return self.instead.pop(0)
        report = local_pair.run_pair(folder, config, limits.timeout_s, libraries, hash_seed)
        return PairResult(report=report, judge=EXITED, student=EXITED)


@pytest.fixture
def pairs(monkeypatch: pytest.MonkeyPatch) -> LocalPairs:
    fake = LocalPairs()
    monkeypatch.setattr(random_suite, "run_pair", fake)
    return fake


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return _make_settings(tmp_path)


def _version(
    settings: Settings, text: str = TEXT, reference: str = REFERENCE, *, base: int | None = None, timeout_s: int = 10
) -> ResolvedTask:
    weights = {"visible_tests": 30, "hidden_tests": 30, "static_analysis": 20, "random_data": 20}
    spec = TaskSpec.model_validate({
        "id": "demo", "title": "Demo", "description": "", "entry_file": "solution.py", "random_data": text,
        "weights": weights if text else {"visible_tests": 40, "hidden_tests": 40, "static_analysis": 20},
        "limits": {"timeout_s": timeout_s},
    })  # fmt: skip
    store = TaskStore.from_settings(settings)
    tests = {"test_t.py": b"def test_a(): pass"}
    version = store.create_version(
        "demo", spec, visible=tests, hidden=tests, reference=("solution.py", reference.encode()), base_version=base
    )
    return store.resolve_version("demo", version)


def _ensure(task: ResolvedTask, settings: Settings, image: str = IMAGE, **options: Any) -> tuple[Any, Any]:
    return ensure_random(task.spec, task.root, settings, image, **options)


@pytest.fixture(scope="module")
def first_trial(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    """What the first trial run of ``_version()`` writes: the examples, and the contract by its name."""
    settings = _make_settings(tmp_path_factory.mktemp("first"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(random_suite, "run_pair", LocalPairs())
        task = _version(settings)
        _ensure(task, settings, make=True)
    [contract] = _contracts(settings)
    return {"random.json": (task.root / "random.json").read_bytes(), contract.name: contract.read_bytes()}


def _recorded(settings: Settings, first_trial: dict[str, bytes]) -> ResolvedTask:
    """The same version after its first trial run."""
    task = _version(settings)
    settings.contracts_root.mkdir()
    for name, data in first_trial.items():
        ((task.root if name == "random.json" else settings.contracts_root) / name).write_bytes(data)
    return task


def _file(task: ResolvedTask) -> tuple[int, int]:
    """Another one if the examples were written again."""
    found = (task.root / "random.json").stat()
    return found.st_ino, found.st_mtime_ns


def _contracts(settings: Settings) -> list[Path]:
    return sorted(settings.contracts_root.iterdir()) if settings.contracts_root.is_dir() else []


# --- the record -------------------------------------------------------------------------


def test_a_trial_makes_the_record_once(settings: Settings, pairs: LocalPairs) -> None:
    task = _version(settings)
    checks, contract = _ensure(task, settings, make=True)
    assert pairs.asked == [("make", IMAGE, 0), ("check", IMAGE, 1)]
    assert pairs.budgets == [40, 40]  # nobody loses anything when the reference needs more
    assert (pairs.jobs[0]["count"], pairs.jobs[0]["budget_ms"]) == (100, 500)
    file = task.root / "random.json"
    record = json.loads(file.read_bytes())
    assert (record["format"], record["clock"], record["checks"]) == (1, [], checks)
    [check] = checks
    assert check.keys() == {
        "title", "text", "line", "uses", "examples", "typed", "asks", "tells", "dropped", "refusal", "edge", "tiny", "live", "always", "signs", "loose", "stopped", "shown", "data"
    }  # fmt: skip
    assert (check["title"], check["text"], check["line"], check["uses"]) == ("top_k", TEXT, 1, ["top_k"])
    assert check["examples"] == 100 and len(check["shown"]) == 10 and base64.b64decode(check["data"])
    assert contract["modules"] == {"solution": False} and len(_contracts(settings)) == 1

    before = file.read_bytes()
    assert _ensure(task, settings, make=True) == _ensure(task, settings) == (checks, contract)
    assert len(pairs.asked) == 2 and file.read_bytes() == before
    assert not [path for path in task.root.iterdir() if path.name.startswith(".")]


def test_each_check_has_a_share_of_the_time(settings: Settings, pairs: LocalPairs) -> None:
    _ensure(_version(settings, f"{TEXT}\n\ntop_k([1], 1)", timeout_s=4), settings, make=True)
    assert pairs.budgets == [16, 16] and pairs.jobs[0]["budget_ms"] == 100 and pairs.jobs[0]["only"] == [0, 1]


def test_only_a_trial_makes_it(settings: Settings, pairs: LocalPairs) -> None:
    task = _version(settings)
    with pytest.raises(InfraConfigError, match="зробіть пробний запуск"):
        _ensure(task, settings)
    assert pairs.asked == [] and not (task.root / "random.json").exists()


def test_same_version_same_examples(settings: Settings, pairs: LocalPairs) -> None:
    task = _version(settings)
    checks, _ = _ensure(task, settings, make=True)
    (task.root / "random.json").unlink()
    assert _ensure(task, settings, make=True)[0] == checks
    other, _ = _ensure(_version(settings, base=1), settings, make=True)
    assert other[0]["data"] != checks[0]["data"] and other[0]["text"] == checks[0]["text"]


def test_new_image_keeps_the_examples(settings: Settings, pairs: LocalPairs, first_trial: Any) -> None:
    task = _recorded(settings, first_trial)
    checks, contract = _ensure(task, settings)
    before = _file(task)
    assert pairs.asked == []
    assert _ensure(task, settings, "rebuilt") == (checks, contract)
    assert pairs.asked == [("check", "rebuilt", 1)] and _file(task) == before
    assert len(_contracts(settings)) == 2
    assert _ensure(task, settings, "rebuilt") == (checks, contract) and len(pairs.asked) == 1


def test_another_description_has_its_own_contract(settings: Settings, pairs: LocalPairs, first_trial: Any) -> None:
    """The tests and the reference are the same there, but the places where objects may come are not."""
    _recorded(settings, first_trial)
    reference = REFERENCE + "class Bag:\n    def __init__(self, n): self.n = n\n"
    first = _version(settings, "top_k([1], 1)", reference, base=1)
    second = _version(settings, "Bag(integers(0, 9)).n", reference, base=2)
    places = [_ensure(task, settings, make=True)[1]["places"] for task in (first, second)]
    assert places[0] != places[1] and len(_contracts(settings)) == 3


def test_first_works_at_once_record_only_once(settings: Settings, pairs: LocalPairs) -> None:
    task = _version(settings)
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda _: _ensure(task, settings, make=True), range(3)))
    assert results[0] == results[1] == results[2] and [mode for mode, _, _ in pairs.asked] == ["make", "check"]


def test_clock_is_a_warning(settings: Settings, pairs: LocalPairs) -> None:
    text = "from datetime import date\ndef left(year):\n    return year - date.today().year\n"
    task = _version(settings, "left(integers(2030, 2040))", text)
    _ensure(task, settings, make=True)
    record = read_random(task.root)
    assert record is not None and record["clock"] == ["рядок 3: date.today()"]


@pytest.mark.parametrize("damage", [
    lambda text: text[:-20], lambda text: text.replace('"format":1', '"format":2'), lambda _text: "[]",
    lambda text: text.replace('"data"', '"date"'), lambda _text: '{"format": 1, "clock": [], "checks": []}',
])  # fmt: skip
def test_damaged_record(settings: Settings, pairs: LocalPairs, first_trial: Any, damage: Callable[[str], str]) -> None:
    task = _recorded(settings, first_trial)
    file = task.root / "random.json"
    damaged = damage(file.read_text())
    assert damaged != file.read_text()
    file.write_text(damaged)
    for make in (True, False):
        with pytest.raises(InfraConfigError, match="збережіть завдання ще раз"):
            _ensure(task, settings, make=make)
    assert pairs.asked == [] and file.read_text() == damaged


# --- what a reference cannot do ---------------------------------------------------------


def _refused(task: ResolvedTask, settings: Settings) -> list[RandomCheckResult]:
    with pytest.raises(RandomDataError) as caught:
        _ensure(task, settings, make=True)
    assert not (task.root / "random.json").exists() and _contracts(settings) == []
    result = caught.value.result
    assert result.verdict == "OK" and result.passed < result.total == len(result.checks)
    assert result.passed == sum(check.status == "passed" for check in result.checks)
    return result.checks


@pytest.mark.parametrize(("reference", "text", "words"), [
    ("def f(xs): return min(xs, key=hash)", 'f(lists(texts("abc", 1), 1, 5))', "по-різному"),
    ("def f(xs): return list(set(xs))", 'f(lists(texts("abc", 1), 1, 5))', "рядок 1: відповідь еталона залежить від порядку, якого Python не обіцяє"),
    ("def f(x):\n    while x > 5: pass\n    return x", "f(integers(0, 9))", "еталон не відповів за 4 с"),
    ("class A: pass\ndef f(x): return A()", "f(integers(0, 9))", "жодного прикладу: еталон відповів об'єктом: об'єкт A."),
    ("def f(x): raise ValueError('zero')", "f(integers(0, 9))", "жодного прикладу: еталон відмовився: ValueError: zero."),
    ("def f(x): return x", "f(integers(5, 1))", "жодного прикладу"),
    ("def f(x): return x", "xs = [1]\nf(xs[integers(3, 4)])", "рядок 2"),
    ("def f(x): return 5", "i = f(integers(1, 3))\n0 <= i <= 2", "еталон не виконує цієї умови"),
    ("def f(xs): return xs", "f(lists(texts('ab', 10_000), 100))", "рядок 1: приклад завеликий"),
    ("def f(xs): return xs", "f(lists(texts('ab', 1000), 90))", "завеликі"),
    ("def f(x): return float('nan')", "f(integers(0, 9))", "нескінченніст"),
    ("def f(x): pass", "f(integers(0, 9))", "нічого не повернув"),
    ("def f(xs): return xs[0] * 10 // 1", "xs = [one_of(0.3, 0.7), 1]\nxs.sort()\nf(xs)", "жодного прикладу: відповідь «на межі», наприклад f([0.3, 1]). Її вирішує похибка округлення"),
    ("import os\ndef f(x): os._exit(1)", "f(integers(0, 9))", "еталон завершився"),
    ("print(int(input()) + int(input()))", "keyboard(integers(0, 9))", "відмовився: EOFError: EOF when reading a line. Опишіть у keyboard(...) кожен рядок, який він читає"),
    ("n = int(input('n = '))", "keyboard(integers(0, 9))", "жодного прикладу: еталон нічого не повернув, не змінив і не надрукував"),
])  # fmt: skip
def test_what_the_reference_cannot(settings: Settings, pairs: LocalPairs, reference: str, text: str, words: str) -> None:
    [check] = _refused(_version(settings, text, reference, timeout_s=1), settings)
    assert check.status == "failed" and check.note is not None and words in check.note


def test_example_where_the_reference_differs(settings: Settings, pairs: LocalPairs) -> None:
    text = 'f(lists(texts("abc", 1), 1, 5))\n\ng(integers(0, 9))'
    unsure, sure = _refused(_version(settings, text, "def f(xs): return min(xs, key=hash)\ndef g(x): return x"), settings)
    assert unsure.wrong and unsure.example is not None and unsure.example.startswith("f(['")
    assert unsure.got != unsure.expected and sure.model_dump(exclude_defaults=True) == {
        "title": "g", "status": "passed", "examples": 10}  # fmt: skip


def test_example_where_the_reference_hangs(settings: Settings, pairs: LocalPairs) -> None:
    text = "g(integers(0, 9))\n\nf(one_of(6))\n\nh(1)"
    reference = "def f(x):\n    while x > 5: pass\ndef g(x): return x\ndef h(x): return x"
    right, hangs, unknown = _refused(_version(settings, text, reference, timeout_s=1), settings)
    assert (right.status, right.examples, right.note) == ("passed", 10, None)
    assert (hangs.status, hangs.example, hangs.examples) == ("failed", "f(6)", 0)
    assert unknown.status == "failed" and unknown.note == "не перевірено: еталон зупинився раніше"


def test_reference_that_answers_otherwise_in_a_new_image(settings: Settings, pairs: LocalPairs, first_trial: Any) -> None:
    """Nobody can be graded then, and the examples stay as they are."""
    task = _recorded(settings, first_trial)
    record = (task.root / "random.json").read_bytes()
    (task.root / "reference" / "solution.py").write_text(REFERENCE.replace("[:k]", "[:k + 1]"))
    with pytest.raises(RandomDataError, match="Причину викладач побачить у пробному запуску") as caught:
        _ensure(task, settings, "rebuilt")
    [check] = caught.value.result.checks
    assert check.wrong and check.note is not None and "по-різному" in check.note and "top_k" not in str(caught.value)
    assert (task.root / "random.json").read_bytes() == record and len(_contracts(settings)) == 1


@pytest.mark.parametrize("after", [0, 1])
def test_docker_fails_in_a_trial(settings: Settings, pairs: LocalPairs, first_trial: Any, after: int) -> None:
    task = _recorded(settings, first_trial) if after else _version(settings)
    pairs.instead = [PairResult(error="Docker volume error: no space")]
    with pytest.raises(InfraConfigError, match="no space") as caught:
        _ensure(task, settings, "another", make=True)
    assert not isinstance(caught.value, RandomDataError)
    assert (task.root / "random.json").exists() == bool(after) and len(_contracts(settings)) == after


def _pair(results: dict[str, Any], *tests: tuple[str, str], errors: Any = ()) -> PairResult:
    ran = [{"name": f"test_{n}", "outcome": outcome, "message": message} for n, (outcome, message) in enumerate(tests)]
    return PairResult(report={"state": "ok", "tests": ran, "errors": list(errors), "random": results}, judge=EXITED)


@pytest.mark.parametrize(("pair", "why"), [
    (_pair({}, errors=[{"where": "test_random.py", "message": "NameError: Block"}]), "NameError: Block"),
    (_pair({}), "top_k"),
    (_pair({"0": {}}, ("failed", "KeyError: 'uses'")), "KeyError: 'uses'"),
    (_pair({"0": {"examples": 9, "wrong": 0}}, ("failed", "KeyError: 'data'")), "KeyError: 'data'"),
])  # fmt: skip
def test_judge_fails_in_a_trial(settings: Settings, pairs: LocalPairs, pair: PairResult, why: str) -> None:
    """The teacher is not told to correct a description that has nothing wrong."""
    task, pairs.instead = _version(settings), [pair]
    with pytest.raises(InfraConfigError, match=why) as caught:
        _ensure(task, settings, make=True)
    assert not isinstance(caught.value, RandomDataError) and not (task.root / "random.json").exists()


def test_most_frequent_reason_is_named(settings: Settings, pairs: LocalPairs) -> None:
    reference = "class A: pass\ndef f(x):\n    if x < 3: return A()\n    raise ValueError(x)"
    [check] = _refused(_version(settings, "f(integers(0, 9))", reference), settings)
    assert check.note is not None and check.note.startswith("жодного прикладу: еталон відмовився: ValueError: ")
    [check] = _refused(_version(settings, "f(integers(0, 4))", reference, base=1), settings)
    assert check.note is not None and check.note.startswith("жодного прикладу: еталон відповів об'єктом: об'єкт A. ")


def test_no_memory_for_the_examples(settings: Settings, pairs: LocalPairs) -> None:
    """An endless line of the description, or one that needs all the memory: nobody knows which one."""
    pairs.instead = [PairResult(judge=ContainerState("exited", True, 137))]
    checks = _refused(_version(settings, f"{TEXT}\n\ntop_k([1], 1)"), settings)
    assert [check.status for check in checks] == ["failed"] * 2
    assert checks[0].note == checks[1].note and "не вдалося скласти приклади" in str(checks[0].note)


def test_description_that_was_changed_by_hand(settings: Settings, pairs: LocalPairs) -> None:
    [check] = _refused(_version(settings, "top_k(numbers(1))"), settings)
    assert pairs.asked == [] and check.note is not None and check.note.startswith("рядок 1: ")


# --- the grader -------------------------------------------------------------------------


@pytest.fixture
def suites(monkeypatch: pytest.MonkeyPatch) -> dict[str, tuple[str, int]]:
    """Verdict and number of passed tests (of 2) of both ordinary suites, without a run."""
    outcome = {"visible": ("OK", 2), "hidden": ("OK", 2)}

    def fake(*_args: Any, include_cases: bool, **_options: Any) -> tuple[Any, str | None]:
        verdict, passed = outcome["visible" if include_cases else "hidden"]
        kind = VisibleSuiteResult if include_cases else HiddenSuiteResult
        return kind(verdict=verdict, duration_ms=1, passed=passed, total=2), None if verdict == "OK" else "too long"

    monkeypatch.setattr(grader, "run_sandboxed_pytest", fake)
    monkeypatch.setattr(grader, "ensure_random", ensure_random)
    return outcome


def _graded(task: ResolvedTask, settings: Settings, code: str = REFERENCE, *, trial: bool = False) -> GradingResult:
    storage = SubmissionStorage(settings.db_path)
    storage.init_db()
    pending, folder = grader.prepare_submission(
        task.spec, grader.SubmissionInput("Студент", code_text=code), settings, storage, task_version=task.version
    )
    assert folder is not None
    result = grader.execute_grading(
        pending.submission_id, task.spec, folder, settings, storage, tests_root=task.root, owner="web", trial=trial
    )
    assert storage.get_submission(str(uuid.UUID(result.submission_id))) == result
    return result


def test_trial_and_then_a_work(settings: Settings, pairs: LocalPairs, suites: Any) -> None:
    task = _version(settings, f"{TEXT}\n\ntop_k([5], 1)")
    trial = _graded(task, settings, trial=True)
    assert (trial.status, trial.score, trial.error_reason) == ("PASSED", 100.0, None)
    assert trial.random_suite is not None and [c.examples for c in trial.random_suite.checks] == [100, 1]
    assert [mode for mode, _, _ in pairs.asked] == ["make", "check", "check"]
    wrong = _graded(task, settings, "def top_k(xs, k): return sorted(xs, reverse=True)[:k]\n")
    assert (wrong.status, wrong.score) == ("PARTIAL", 90.0)
    assert wrong.breakdown == ScoreBreakdown(visible_score=30, hidden_score=30, static_score=20, random_score=10)
    assert wrong.random_suite is not None and [c.status for c in wrong.random_suite.checks] == ["failed", "passed"]
    first = wrong.random_suite.checks[0]
    assert first.example is not None and first.example.startswith("top_k([") and first.got != first.expected
    assert len(pairs.asked) == 4


def test_works_wait_for_a_trial(settings: Settings, pairs: LocalPairs, suites: Any) -> None:
    result = _graded(_version(settings), settings)
    assert (result.status, result.score, result.random_suite, pairs.asked) == ("INFRA_ERROR", None, None, [])
    assert result.error_reason is not None and "зробіть пробний запуск" in result.error_reason


def test_trial_that_fails_on_random_data(settings: Settings, pairs: LocalPairs, suites: Any) -> None:
    trial = _graded(_version(settings, 'top_k(lists(texts("abc", 1), 5), 3)', "def top_k(xs, k): return min(xs, key=hash)\n"), settings, trial=True)
    assert (trial.status, trial.score) == ("PARTIAL", 80.0) and trial.random_suite is not None
    [check] = trial.random_suite.checks
    assert check.note is not None and "по-різному" in check.note


def test_reference_that_cannot_judge_costs_a_student_nothing(
    settings: Settings, pairs: LocalPairs, suites: Any, first_trial: Any
) -> None:
    task = _recorded(settings, first_trial)
    for file in _contracts(settings):
        file.unlink()
    (task.root / "reference" / "solution.py").write_text("def top_k(xs, k): return xs")
    result = _graded(task, settings)
    assert (result.status, result.score, result.random_suite) == ("INFRA_ERROR", None, None)
    assert result.error_reason is not None and "Причину викладач побачить" in result.error_reason


def test_docker_fails_in_the_third_suite(settings: Settings, pairs: LocalPairs, suites: Any, first_trial: Any) -> None:
    task = _recorded(settings, first_trial)
    pairs.instead = [PairResult(error=f"Docker volume error: {settings.data_dir}/x")]
    result = _graded(task, settings)
    assert (result.status, result.score) == ("INFRA_ERROR", None)
    assert result.error_reason == "Docker volume error: <host>/x"
    assert result.visible_suite is not None and result.visible_suite.passed == 2
    assert result.random_suite is not None and result.random_suite.verdict == "INFRA_ERROR"


@pytest.mark.parametrize("suite", ["visible", "hidden"])
def test_third_suite_waits_for_the_other_two(
    settings: Settings, pairs: LocalPairs, suites: Any, first_trial: Any, suite: str
) -> None:
    task = _recorded(settings, first_trial)
    suites[suite] = ("TIMEOUT", 0)
    result = _graded(task, settings)
    assert (result.status, result.score, result.random_suite, pairs.asked) == ("TIMEOUT", 0.0, None, [])


def test_wrong_program_is_asked_all_the_same(settings: Settings, pairs: LocalPairs, suites: Any, first_trial: Any) -> None:
    """Failed tests do not cost the points for random data."""
    task = _recorded(settings, first_trial)
    suites["visible"], suites["hidden"] = ("OK", 0), ("OK", 0)
    result = _graded(task, settings)
    assert (result.status, result.score) == ("PARTIAL", 40.0)


def test_old_task_has_two_suites(settings: Settings, pairs: LocalPairs, suites: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grader, "ensure_random", lambda *_a, **_kw: pytest.fail("must not be called"))
    for trial in (True, False):
        result = _graded(_version(settings, "", base=None if trial else 1), settings, trial=trial)
        assert (result.status, result.score, result.random_suite) == ("PASSED", 100.0, None)
    assert pairs.asked == []


def test_failed_trial_does_not_reach_random_data(
    settings: Settings, pairs: LocalPairs, suites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    visible = VisibleSuiteResult(verdict="OK", duration_ms=1, passed=1, total=2)

    def failing(*_args: Any, **_options: Any) -> None:
        raise grader.ReferenceFailsError({"tests_visible": (visible, None), "tests_hidden": (visible, None)})

    monkeypatch.setattr(grader, "ensure_contracts", failing)
    task = _version(settings)
    trial = _graded(task, settings, trial=True)
    assert (trial.status, trial.random_suite, pairs.asked) == ("PARTIAL", None, [])
    assert trial.breakdown is not None and trial.breakdown.random_score == 0.0 and trial.score == 50.0
    assert not (task.root / "random.json").exists()


def test_checked_again(settings: Settings, pairs: LocalPairs, suites: Any, first_trial: Any) -> None:
    """The way of a stored work goes through the same three suites."""
    task = _recorded(settings, first_trial)
    wrong = _graded(task, settings, "def top_k(xs, k): return xs\n")
    assert wrong.score == 80.0
    again = grader.grade_again(wrong, {"solution.py": REFERENCE.encode()}, task, settings)
    assert again.score == 100.0 and isinstance(again.random_suite, RandomSuiteResult) and again.random_suite.passed == 1
