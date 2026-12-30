"""The suite with random data: one pair of containers for all the checks, and a new one after a hang."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pytest
from docker_fakes import FakeDocker

from pygrader import random_suite
from pygrader.container_pair import ContainerState, PairResult
from pygrader.models import RandomSuiteResult, TaskSpec
from pygrader.random_suite import run_checks, why_dropped

EXITED = ContainerState("exited", False, 0)
RUNNING = ContainerState("running", False, 0)
OUT_OF_MEMORY = ContainerState("exited", True, 137)
SPEC = TaskSpec.model_validate({
    "id": "demo", "title": "Demo", "description": "", "entry_file": "solution.py", "random_data": "f(1)",
    "weights": {"visible_tests": 30, "hidden_tests": 30, "static_analysis": 20, "random_data": 20},
    "limits": {"timeout_s": 7, "memory_mb": 256},
})  # fmt: skip
CONTRACT: dict[str, Any] = {"modules": {"solution": False}, "places": []}


class FakePairs:
    """In place of Docker. ``ends`` tells for each check how it goes, once for every time that it is run.

    A number is the time that the program needs. The words are "wrong", "wrong, then hangs" and those of
    a pair that ends in the middle of this check: "lost", "memory", "protocol". The last of them is for
    all the next runs. ``whole`` are pairs without a report: they come first.
    """

    def __init__(self, *ends: Any, whole: tuple[PairResult, ...] = ()) -> None:
        self.ends = [list(one) if isinstance(one, list) else [one] for one in ends]
        self.whole = list(whole)
        self.only: list[list[int]] = []
        self.configs: list[dict[str, Any]] = []
        self.options: list[dict[str, Any]] = []

    def __call__(self, folder: Path, config: dict[str, Any], limits: Any, image: str, **options: Any) -> PairResult:
        assert (folder, limits, image) == (Path("work"), SPEC.limits, "image")
        self.only.append(config["random"]["only"])
        self.configs.append(json.loads(json.dumps(config)))
        self.options.append(options)
        if self.whole:
            return self.whole.pop(0)
        report: dict[str, Any] = {"state": "ok", "detail": "", "tests": [], "errors": [], "random": {}}
        left, student = float(limits.timeout_s), EXITED
        for number in config["random"]["only"]:
            ends = self.ends[number]
            end = ends.pop(0) if len(ends) > 1 else ends[0]
            result: dict[str, Any] = {"examples": 100, "wrong": 0}
            if isinstance(end, str) and end.startswith("wrong"):
                result |= {"wrong": 41, "example": "top_k([7, 7], 1)", "got": "[7, 7]", "expected": "[7]"}
                end = math.inf if end.endswith("hangs") else 0
            if isinstance(end, (int, float)) and end <= left:
                left -= end
            else:
                report["state"] = "timeout" if isinstance(end, (int, float)) else "lost" if end == "memory" else end
                student = OUT_OF_MEMORY if end == "memory" else EXITED
                result = {"expected": "[7]"} | result | {"broke_on": "top_k([9, 9], 1)"}
            right = not result["wrong"] and "broke_on" not in result
            report["tests"].append({"file": "test_random.py", "name": f"test_{number}", "outcome": "passed" if right else "failed", "ms": 1.0, "message": None})
            report["random"][str(number)] = result
            if report["state"] != "ok":
                break
        return PairResult(report=report, judge=EXITED, student=student)


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Any:
    def run(pairs: FakePairs) -> tuple[RandomSuiteResult, str | None]:
        monkeypatch.setattr(random_suite, "run_pair", pairs)
        checks = [
            {"title": f"check {n}", "text": "f(1)", "line": n + 1, "uses": ["f"], "examples": 100, "typed": n == 1, "data": f"data {n}"}
            for n in range(len(pairs.ends))
        ]
        return run_checks(Path("work"), SPEC, checks, "image", contract=CONTRACT, owner="web")

    return run


def _statuses(result: RandomSuiteResult) -> list[str]:
    assert result.verdict == "OK" and result.total == len(result.checks)
    assert result.passed == sum(check.status == "passed" for check in result.checks)
    assert [check.title for check in result.checks] == [f"check {n}" for n in range(result.total)]
    return [check.status for check in result.checks]


def test_one_pair_is_enough(run: Any) -> None:
    pairs = FakePairs(1, "wrong", 1)
    result, error = run(pairs)
    assert pairs.only == [[0, 1, 2]] and error is None and _statuses(result) == ["passed", "failed", "passed"]
    right, wrong, _ = result.checks
    assert right.model_dump(exclude_defaults=True) == {"title": "check 0", "status": "passed", "examples": 100}
    assert (wrong.wrong, wrong.typed, wrong.note) == (41, True, None)
    assert (wrong.example, wrong.got, wrong.expected) == ("top_k([7, 7], 1)", "[7, 7]", "[7]")
    [config], [options] = pairs.configs, pairs.options
    assert config["contract"] == CONTRACT and config["random"]["mode"] == "check"
    assert [check["data"] for check in config["random"]["checks"]] == ["data 0", "data 1", "data 2"]
    assert options["owner"] == "web" and options["libraries"] == () and not options.get("hash_seed")


def test_hang_costs_one_check(run: Any) -> None:
    pairs = FakePairs(1, math.inf, 1)
    result, error = run(pairs)
    assert error is None and _statuses(result) == ["passed", "failed", "passed"]
    assert pairs.only == [[0, 1, 2], [1, 2], [2]]
    hung = result.checks[1]
    assert (hung.note, hung.example, hung.got, hung.expected) == ("не відповіла за 7 с", "top_k([9, 9], 1)", None, "[7]")
    assert "data" not in pairs.configs[2]["random"]["checks"][0]  # each pair gets only what it needs


def test_slow_program_gets_its_time(run: Any) -> None:
    pairs = FakePairs(3, 3, 5)
    result, _ = run(pairs)
    assert _statuses(result) == ["passed"] * 3 and pairs.only == [[0, 1, 2], [2]]


def test_stopped_from_outside(run: Any) -> None:
    """Somebody else may stop a container, so once is no reason."""
    pairs = FakePairs(["lost", 1], 1)
    assert _statuses(run(pairs)[0]) == ["passed", "passed"] and pairs.only == [[0, 1], [0, 1]]
    pairs = FakePairs(1, "lost", 1)
    result, _ = run(pairs)
    assert _statuses(result) == ["passed", "failed", "passed"] and pairs.only == [[0, 1, 2], [1, 2], [2]]
    assert result.checks[1].note == "завершилася посеред перевірки"
    pairs = FakePairs(5, [5, "lost", 1])  # too late, then stopped, and only then it runs to its end
    assert _statuses(run(pairs)[0]) == ["passed", "passed"] and pairs.only == [[0, 1], [1], [1]]
    gone = PairResult(report=_report(state="lost", tests=[], random={}))  # before the first question
    pairs = FakePairs(1, 1, whole=(gone, gone))
    assert _statuses(run(pairs)[0]) == ["failed", "passed"] and pairs.only == [[0, 1], [0, 1], [1]]


def test_out_of_memory(run: Any) -> None:
    pairs = FakePairs("memory", 1)
    result, _ = run(pairs)
    assert _statuses(result) == ["failed", "passed"] and pairs.only == [[0, 1], [1]]
    assert result.checks[0].note == "вичерпала пам'ять (256 МіБ)"
    assert _statuses(run(FakePairs(1, ["memory", 1]))[0]) == ["passed", "passed"]  # what the first check has left behind


def test_invalid_messages(run: Any) -> None:
    result, _ = run(FakePairs("protocol", 1))
    assert _statuses(result) == ["failed", "passed"] and result.checks[0].note == "порушила зв'язок із перевіркою"


def test_wrong_before_it_hangs(run: Any) -> None:
    """The example is known already, so nobody has to wait for the hang once more."""
    pairs = FakePairs(1, "wrong, then hangs", 1)
    result, _ = run(pairs)
    assert _statuses(result) == ["passed", "failed", "passed"] and pairs.only == [[0, 1, 2], [2]]
    check = result.checks[1]
    assert (check.wrong, check.example, check.got, check.expected) == (41, "top_k([7, 7], 1)", "[7, 7]", "[7]")
    assert check.note == "далі програма не відповіла за 7 с"


@pytest.mark.parametrize("silent", [
    PairResult(timed_out=True, judge=RUNNING),
    PairResult(judge=OUT_OF_MEMORY),
    PairResult(judge=ContainerState("exited", False, 139)),
])  # fmt: skip
def test_judge_without_a_report(run: Any, silent: PairResult) -> None:
    pairs = FakePairs(1, 1, 1, whole=(silent, PairResult(report=None, judge=OUT_OF_MEMORY)))
    result, error = run(pairs)
    assert error is None and _statuses(result) == ["failed", "passed", "passed"]
    assert pairs.only == [[0, 1, 2], [0], [1], [2]]
    assert result.checks[0].note == "відповіді завеликі, щоб їх порівняти"


def test_judge_that_crashes_after_its_report(run: Any) -> None:
    pairs = FakePairs(1, whole=(PairResult(report=_report(), judge=ContainerState("exited", False, 139)),))
    assert _statuses(run(pairs)[0]) == ["passed"] and len(pairs.only) == 1


def _report(**changes: Any) -> dict[str, Any]:
    test = {"file": "test_random.py", "name": "test_0", "outcome": "passed", "ms": 1.0, "message": None}
    return {"state": "ok", "detail": "", "tests": [test], "errors": [], "random": {"0": {"examples": 9, "wrong": 0}}} | changes


@pytest.mark.parametrize(("pair", "why"), [
    (PairResult(error="Docker volume error: no space"), "no space"),
    (PairResult(timed_out=True, judge=ContainerState("created", False, 0)), "did not start the judge"),
    (PairResult(judge=ContainerState("exited", False, 137)), "without a report"),
    (PairResult(report={"state": "no_student", "detail": "the submission's container did not connect"}), "did not connect"),
    (PairResult(report=_report(state="broken", detail="the test run was broken off")), "broken off"),
    (PairResult(report=_report(tests=[], random={}, errors=[{"where": "test_random.py", "message": "NameError: x"}])), "NameError"),
    (PairResult(report=_report(tests=[_report()["tests"][0] | {"outcome": "failed", "message": "KeyError: 'a'"}])), "KeyError"),
    (PairResult(report=_report(random={})), "check 0"),
])  # fmt: skip
def test_infrastructure(run: Any, pair: PairResult, why: str) -> None:
    """The system has failed and not the student: there is a reason and no result of any check."""
    pairs = FakePairs(1, whole=(pair,))
    result, error = run(pairs)
    assert result.verdict == "INFRA_ERROR" and error is not None and why in error
    assert (result.passed, result.total, result.checks) == (0, 1, []) and len(pairs.only) == 1


def test_infrastructure_fails_after_some_results(run: Any) -> None:
    tests = [_report()["tests"][0] | {"name": f"test_{n}", "outcome": end} for n, end in enumerate(("passed", "failed"))]
    results = {"0": {"examples": 9, "wrong": 0}, "1": {"examples": 9, "wrong": 0, "broke_on": "f(1)"}}
    hung = PairResult(report=_report(state="timeout", tests=tests, random=results))
    result, error = run(FakePairs(1, 1, whole=(hung, PairResult(error="no space"))))
    assert (result.verdict, result.passed, result.checks, error) == ("INFRA_ERROR", 0, [], "no space")


def test_always_ends(run: Any) -> None:
    chance = random.Random(4)
    silent = PairResult(judge=OUT_OF_MEMORY)
    for _ in range(500):
        words = [1, 3, 6, math.inf, "wrong", "wrong, then hangs", "lost", "memory", "protocol"]
        count = chance.randint(1, 10)
        pairs = FakePairs(*([chance.choice(words) for _ in range(4)] for _ in range(count)), whole=(silent,) * chance.randint(0, 2))
        result, error = run(pairs)
        assert error is None and len(_statuses(result)) == count
        assert len(pairs.only) <= 1 + 3 * count


def test_texts_can_be_stored(run: Any) -> None:
    result = {"examples": 9, "wrong": 1, "example": "f('\ud800')", "got": "'\udfff'", "expected": "'a'"}
    test = _report()["tests"][0] | {"outcome": "failed"}
    [check] = run(FakePairs(1, whole=(PairResult(report=_report(tests=[test], random={"0": result})),)))[0].checks
    assert json.loads(check.model_dump_json())["example"].startswith("f('") and check.got is not None
    check.model_dump_json().encode("utf-8")


def test_docker_gets_two_containers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = FakeDocker(report=_report())
    monkeypatch.setattr("subprocess.Popen", fake.popen)
    monkeypatch.setattr("subprocess.run", fake.run)
    (tmp_path / "solution.py").write_text("x = 1")
    checks = [{"title": "f", "text": "f(1)", "line": 1, "uses": ["f"], "data": "AA=="}]
    result, error = run_checks(tmp_path, SPEC, checks, "image", contract=CONTRACT)
    assert error is None and result.passed == 1 and len(fake.called("run")) == 2


def test_why_dropped() -> None:
    assert why_dropped({"dropped": {"slow": 5}, "edge": ""}) == "еталон думав надто довго"
    assert why_dropped({"dropped": {"edge": 1}, "edge": "grade(60.0)"}) == "відповідь «на межі», наприклад grade(60.0)"
    assert why_dropped({"dropped": {"edge": 1}, "edge": ""}) == "відповідь «на межі»"
    assert why_dropped({"dropped": {"hidden": 2, "stuck": 1}, "edge": ""}) == (
        "похибка округлення сховала від еталона нуль у матриці (2); еталон зависає на майже таких самих числах (1)"
    )
    given = {"edge": 3, "refused:ValueError": 9, "object": 1, "later": 1}  # the last one is not known to this version
    assert why_dropped({"dropped": given, "edge": "grade(60.0)"}) == (
        "еталон відмовився, ValueError (9); відповідь «на межі», наприклад grade(60.0) (3); еталон відповів об'єктом (1); later (1)"
    )
