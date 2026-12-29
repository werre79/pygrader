"""The third suite: a submission answers the examples with random data that a trial run has recorded."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pygrader.container_pair import PairResult, run_pair
from pygrader.models import RandomCheckResult, RandomSuiteResult, TaskLimits, TaskSpec
from pygrader.sandbox_runtime import Contract, random_config
from pygrader.utils import sanitize_utf8_text, start_stopwatch


class _Infrastructure(Exception):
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
