"""The third suite: a submission answers the examples with random data that a trial run has recorded.

``make_record`` and ``repeat_answers`` are the two runs of the reference in the first trial, and
``run_checks`` is what every submission goes through.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pygrader.container_pair import PairResult, run_pair
from pygrader.models import RandomCheckResult, RandomSuiteResult, TaskLimits, TaskSpec
from pygrader.random_data import EXAMPLES, names_of, parse
from pygrader.sandbox_runtime import Contract, random_config
from pygrader.tasks import InfraConfigError
from pygrader.utils import sanitize_utf8_text, start_stopwatch

SLOWER = 20  # a right program may be so many times slower than the reference
REFERENCE_TIME = 4  # the reference has so many times more: nobody loses points while the examples are made


class _Infrastructure(InfraConfigError):
    """Docker or the judge has failed, so nobody knows whether the submission is right."""


def run_checks(
    submission_dir: Path,
    spec: TaskSpec,
    checks: Sequence[Mapping[str, Any]],
    image: str,
    *,
    contract: Contract,
    owner: str = "cli",
    docker_bin: str = "docker",
) -> tuple[RandomSuiteResult, str | None]:
    """Compare a submission with the recorded examples. The second value is the reason of an INFRA_ERROR.

    A submission that hangs loses one check, and the others go on in a new pair of containers with the
    whole time again. Only the first check of a pair had all the time and all the memory. Another one,
    where the pair ends, becomes the first of the next pair instead of being lost.
    """
    elapsed_ms = start_stopwatch(clock=time.monotonic)
    found: dict[int, RandomCheckResult] = {}
    groups, lost, error = [list(range(len(checks)))], Counter[int](), None
    try:
        while groups:
            only = groups.pop(0)
            job = {"mode": "check", "checks": [dict(one) if n in only else {} for n, one in enumerate(checks)], "only": only}
            config = random_config(submission_dir, spec.entry_file, job, contract, spec.libraries)
            pair = run_pair(
                submission_dir, config, spec.limits, image, libraries=spec.libraries, owner=owner, docker_bin=docker_bin
            )
            groups += _read_pair(pair, only, checks, spec.limits, lost, found)
    except _Infrastructure as exc:
        found, error = {}, str(exc)
    results = [found[number] for number in sorted(found)]
    suite = RandomSuiteResult(
        verdict="OK" if error is None else "INFRA_ERROR",
        duration_ms=elapsed_ms(),
        passed=sum(check.status == "passed" for check in results),
        total=len(checks),
        checks=results,
    )
    return suite, error


def _read_pair(
    pair: PairResult,
    only: list[int],
    checks: Sequence[Mapping[str, Any]],
    limits: TaskLimits,
    lost: Counter[int],
    found: dict[int, RandomCheckResult],
) -> list[list[int]]:
    """Put what a pair has found out into ``found``. Returns the groups of checks that have to run after it."""
    state = _end_of(pair)
    if pair.report is None:
        if len(only) > 1:  # one of them is guilty, and nobody knows which one
            return [[number] for number in only]
        found[only[0]] = _result(checks[only[0]], {}, _why(state, limits))
        return []
    tests = {int(test["name"].removeprefix("test_")): test for test in pair.report["tests"]}
    results = {int(number): result for number, result in pair.report["random"].items()}
    done, rest = [number for number in only if number in tests], [number for number in only if number not in tests]
    if state == "ok" and rest:
        raise _Infrastructure(f"The checks {rest} did not run: {pair.report['errors']}")
    if state != "ok":
        last = done.pop() if done else rest.pop(0)
        result, note = results.get(last, {}), _why(state, limits)
        lost[last] += state == "lost"  # somebody else may have stopped the container: once is no reason
        if result.get("wrong"):
            found[last] = _result(checks[last], result, f"далі програма {note}")
        elif last == only[0] and (state != "lost" or lost[last] > 1):
            found[last] = _result(checks[last], result, note)
        else:
            rest.insert(0, last)
    for number in done:
        found[number] = _verdict(checks[number], tests[number], results.get(number, {}))
    return [rest] if rest else []


def _end_of(pair: PairResult) -> str:
    """The state of the report. "memory" if the program had too little, "silent" if the judge has no report."""
    if pair.error is not None:
        raise _Infrastructure(pair.error)
    if pair.timed_out and pair.judge.status in ("", "created"):
        raise _Infrastructure("Docker did not start the judge")
    if pair.report is None:
        if pair.timed_out or pair.judge.oom_killed or pair.judge.crashed:
            return "silent"
        raise _Infrastructure("The judge stopped without a report")
    state: str = pair.report["state"]
    if state not in ("ok", "timeout", "lost", "protocol"):
        raise _Infrastructure(pair.report["detail"])
    return "memory" if state == "lost" and pair.student.oom_killed else state


def _why(state: str, limits: TaskLimits) -> str:
    return {
        "timeout": f"не відповіла за {limits.timeout_s:g} с",
        "memory": f"вичерпала пам'ять ({limits.memory_mb} МіБ)",
        "lost": "завершилася посеред перевірки",
        "protocol": "порушила зв'язок із перевіркою",
        "silent": "відповіді завеликі, щоб їх порівняти",
    }[state]


# --- the reference ----------------------------------------------------------------------

# Why an example is left out, and what a teacher can do when none is left.
DROPPED = {
    "refused": ("еталон відмовився", "Якщо так і має бути, опишіть це через raises(...)"),
    "object": ("еталон відповів об'єктом", "Порівняти можна лише звичайні дані: візьміть їх з об'єкта в останньому рядку"),
    "answered": ("еталон не кинув винятку", "А raises(...) каже, що він має це зробити"),
    "silent": ("еталон нічого не повернув, не змінив і не надрукував", "Порівнювати нема чого"),
    "infinite": ("еталон відповів нескінченністю або NaN", "Опишіть дані, на яких відповідь є числом"),
    "huge": ("відповідь завелика проти даних", "Так буває, коли похибка округлення сховала нуль"),
    "hidden": ("похибка округлення сховала від еталона нуль у матриці", "Додайте щось до діагоналі, наприклад 50 * np.eye(n)"),
    "stuck": ("еталон зависає на майже таких самих числах", "Мабуть, він чекає на точну рівність: порівнюйте дроби з похибкою"),
    "edge": ("відповідь «на межі»", "Її вирішує похибка округлення, у кожної програми своя: порівнюйте округлене або запишіть умову"),
    "order": ("порядок у множині або серед рівних", "Порівнюйте в останньому рядку sorted(...) чи set(...) або опишіть дані без повторів"),
    "unstable": ("еталон відповів по-різному на ті самі дані", "Такий еталон не може судити інших"),
    "endless": ("відповідь без кінця", "Візьміть з неї кілька перших значень"),
    "slow": ("еталон думав надто довго", f"На всі приклади разом він має 1/{SLOWER} від «Час, с»: зменште дані"),
}


def why_dropped(check: Mapping[str, Any]) -> str:
    """For the teacher, the most frequent reason first: ``еталон відмовився, ValueError (9); еталон думав надто довго (3)``."""
    dropped, reasons = check["dropped"], []
    for reason, count in sorted(dropped.items(), key=lambda item: -item[1]):
        kind, _, error = reason.partition(":")
        words = _what_is_wrong(kind, check) if kind in DROPPED else kind
        reasons.append(words + (f", {error}" if error else "") + (f" ({count})" if len(dropped) > 1 else ""))
    return "; ".join(reasons)


def _what_is_wrong(kind: str, check: Mapping[str, Any]) -> str:
    """The teacher may have named 60.0 to see what a program says about it, so an example on the edge is told."""
    return DROPPED[kind][0] + (f", наприклад {check['edge']}" if kind == "edge" and check["edge"] else "")


def make_record(
    submission_dir: Path, spec: TaskSpec, seed: str, image: str, *, owner: str = "cli", docker_bin: str = "docker"
) -> tuple[dict[str, Any], RandomSuiteResult]:
    """Make the examples and ask the reference for its answers. A failed check has a note for the teacher."""
    names = names_of(submission_dir, spec.entry_file)
    parsed, errors = parse(spec.random_data, names, spec.libraries)
    if errors:
        return {}, _suite([RandomCheckResult(title="опис", status="failed", note=error) for error in errors], 0)
    checks = [asdict(check) for check in parsed]
    budget_ms = spec.limits.timeout_s * 1000 / SLOWER / len(checks)
    job = {"mode": "make", "seed": seed, "count": EXAMPLES, "budget_ms": budget_ms}
    result, report = _ask_reference(submission_dir, spec, checks, job, image, 0, owner, docker_bin)
    made = [check | report.get("random", {}).get(str(number), {}) for number, check in enumerate(checks)]
    return {"format": 1, "clock": list(names.clock), "checks": made}, result


def repeat_answers(
    submission_dir: Path,
    spec: TaskSpec,
    checks: Sequence[Mapping[str, Any]],
    image: str,
    *,
    owner: str = "cli",
    docker_bin: str = "docker",
) -> tuple[Contract, RandomSuiteResult]:
    """Ask the reference once more, with another order of its sets. This run also records the contract."""
    result, report = _ask_reference(submission_dir, spec, checks, {"mode": "check"}, image, 1, owner, docker_bin)
    return report.get("contract", {}), result


def _ask_reference(
    submission_dir: Path,
    spec: TaskSpec,
    checks: Sequence[Mapping[str, Any]],
    job: dict[str, Any],
    image: str,
    hash_seed: int,
    owner: str,
    docker_bin: str,
) -> tuple[RandomSuiteResult, dict[str, Any]]:
    elapsed_ms = start_stopwatch(clock=time.monotonic)
    limits = spec.limits.model_copy(update={"timeout_s": REFERENCE_TIME * spec.limits.timeout_s})
    job = job | {"checks": [dict(check) for check in checks], "only": [*range(len(checks))]}
    config = random_config(submission_dir, spec.entry_file, job, None, spec.libraries)
    pair = run_pair(
        submission_dir, config, limits, image, libraries=spec.libraries, owner=owner, docker_bin=docker_bin, hash_seed=hash_seed
    )
    state, report = _end_of(pair), pair.report or {}
    if report.get("errors"):
        raise _Infrastructure(f"The judge has failed: {report['errors']}")
    results, tests = report.get("random", {}), {test["name"]: test for test in report.get("tests", [])}
    found = [
        _of_reference(check, results.get(str(number)), tests.get(f"test_{number}", {}), state, limits)
        for number, check in enumerate(checks)
    ]
    return _suite(found, elapsed_ms()), report


def _of_reference(
    check: Mapping[str, Any], result: Mapping[str, Any] | None, test: Mapping[str, Any], state: str, limits: TaskLimits
) -> RandomCheckResult:
    """The result of one check, with a note if the reference cannot judge others by it."""
    note = None
    if state == "silent":
        note = "не вдалося скласти приклади: дані завеликі або рядок опису рахується надто довго"
    elif result is None:
        note = "не перевірено: еталон зупинився раніше"
    elif "error" in result:
        note = f"рядок {result['line']}: {result['error']}"
    elif result.get("stopped") == "big":
        note = "приклади й відповіді завеликі, разом понад 4 МіБ: зменште довжину списків або текстів"
    elif "broke_on" in result:
        note = _why_reference(state, limits)
    elif result.get("wrong"):
        note = "еталон відповідає по-різному: цього разу інакше, ніж коли приклади записували"
    elif result.get("examples") == 0:
        note = _no_examples(result)
    if (state == "ok" and result is None) or (note is None and test.get("outcome") != "passed"):
        raise _Infrastructure(f"The judge has failed in {check['title']}: {test.get('message')}")
    return _result({**check, "examples": (result or {}).get("examples", 0)}, {"wrong": 0, **(result or {})}, note)


def _why_reference(state: str, limits: TaskLimits) -> str:
    return "еталон " + {
        "timeout": f"не відповів за {limits.timeout_s:g} с",
        "memory": f"вичерпав пам'ять ({limits.memory_mb} МіБ)",
        "lost": "завершився посеред перевірки",
        "protocol": "порушив зв'язок із перевіркою",
    }[state]


def _no_examples(result: Mapping[str, Any]) -> str:
    if not result["dropped"]:
        return "жодного прикладу: опис не дає даних. Перевірте межі: в integers(5, 1) немає жодного числа"
    reason = max(result["dropped"], key=result["dropped"].get).partition(":")[0]
    what, advice = _what_is_wrong(reason, result), DROPPED[reason][1]
    if reason == "refused" and result["typed"]:  # raises(...) is for functions
        advice = "Опишіть у keyboard(...) кожен рядок, який він читає, і саме в такому вигляді"
    text = f"{what}: {result['refusal']}" if reason in ("refused", "object") else what
    return f"жодного прикладу: {text}. {advice}"


def _suite(checks: list[RandomCheckResult], duration_ms: int) -> RandomSuiteResult:
    passed = sum(check.status == "passed" for check in checks)
    return RandomSuiteResult(verdict="OK", duration_ms=duration_ms, passed=passed, total=len(checks), checks=checks)


# --- one check --------------------------------------------------------------------------


def _verdict(check: Mapping[str, Any], test: Mapping[str, Any], result: Mapping[str, Any]) -> RandomCheckResult:
    if "wrong" not in result or (test["outcome"] == "passed") == bool(result["wrong"]):
        raise _Infrastructure(f"The judge has failed in {check['title']}: {test['message']}")
    return _result(check, result, None)


def _result(check: Mapping[str, Any], result: Mapping[str, Any], note: str | None) -> RandomCheckResult:
    example = result.get("example") or result.get("broke_on")

    def text(value: str | None) -> str | None:
        return sanitize_utf8_text(value) if value else None

    return RandomCheckResult(
        title=check["title"],
        status="failed" if note or result["wrong"] else "passed",
        examples=check.get("examples", 0),
        wrong=result.get("wrong", 0),
        example=text(example),
        typed=check.get("typed", False),
        got=text(result.get("got")),
        expected=text(result.get("expected")),
        note=note,
    )
