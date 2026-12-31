"""Runs the judge and the student program as two plain local processes: the same code, no Docker.

The tests in ``tests/in_image`` use it inside the image with the libraries, so it may import only
the standard library and those modules of PyGrader that need nothing else.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pygrader.random_data import names_of, parse
from pygrader.sandbox_runtime import (
    RUNTIME_DIR,
    judge_config,
    random_config,
    student_args,
)


def run_local(
    submission: Path,
    suite: Path,
    *,
    contract: dict[str, Any] | None = None,
    budget_s: float = 10.0,
    libraries: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The judge's report. Without ``contract`` this is a recording run, only for a reference."""
    return run_pair(submission, judge_config(submission, suite, contract, libraries), budget_s, libraries)


def run_random(
    submission: Path,
    job: dict[str, Any],
    *,
    entry_file: str = "solution.py",
    contract: dict[str, Any] | None = None,
    budget_s: float = 10.0,
    hash_seed: int = 0,
    libraries: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The judge's report about the checks with random data."""
    return run_pair(submission, random_config(submission, entry_file, job, contract, libraries), budget_s, libraries, hash_seed)


def run_pair(
    submission: Path, config: dict[str, Any], budget_s: float, libraries: tuple[str, ...], hash_seed: int = 0
) -> dict[str, Any]:
    """The report of the judge with this input; ``container_pair.run_pair`` does the same with Docker."""
    run_dir = Path(tempfile.mkdtemp(prefix="pg_"))  # short: a socket path fits in 107 bytes
    files, judge_tmp = run_dir / "files", run_dir / "tmp"
    files.mkdir()
    judge_tmp.mkdir()
    config |= {
        "budget_s": budget_s,
        "socket": f"{files}/.judge",
        "files": str(files),
        "report": f"{run_dir}/report.json",
    }
    env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
    student = subprocess.Popen(
        [sys.executable, str(RUNTIME_DIR / "pygrader_student.py"), config["socket"], str(submission)]
        + student_args(libraries),
        cwd=files,
        env=env | {"TMPDIR": str(files), "PYTHONHASHSEED": str(hash_seed)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        judge = subprocess.run(
            [sys.executable, str(RUNTIME_DIR / "pygrader_judge.py")],
            input=json.dumps(config),
            cwd=files,
            env=env | {"TMPDIR": str(judge_tmp)},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        report_file = run_dir / "report.json"
        assert report_file.is_file(), judge.stdout + judge.stderr
        return json.loads(report_file.read_bytes())
    finally:
        student.kill()
        student.wait()
        shutil.rmtree(run_dir)


def outcomes(report: dict[str, Any]) -> dict[str, str]:
    return {test["name"]: test["outcome"] for test in report["tests"]}


def passed(report: dict[str, Any]) -> set[str]:
    return {test["name"] for test in report["tests"] if test["outcome"] == "passed"}


def failures(reports: dict[str, dict[str, Any]]) -> dict[str, dict[str, str]]:
    """What went wrong with each program; empty when all of them passed every test."""
    wrong = {
        name: {test["name"]: test["message"] for test in report["tests"] if test["outcome"] != "passed"}
        | ({} if report["state"] == "ok" else {"state": report["detail"]})
        for name, report in reports.items()
    }
    return {name: found for name, found in wrong.items() if found}


def write_files(root: Path, files: dict[str, str] | str, name: str = "solution.py") -> Path:
    """A folder with these files; one text alone becomes the file ``name``."""
    for file, text in (files if isinstance(files, dict) else {name: files}).items():
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_text(text, encoding="utf-8")
    return root


def grade_local(
    root: Path,
    reference: dict[str, str] | str,
    suite: dict[str, str] | str,
    programs: dict[str, dict[str, str]] | dict[str, str],
    *,
    libraries: tuple[str, ...] = (),
) -> dict[str, dict[str, Any]]:
    """Record the reference, which must pass, and return the judge's report for every program."""
    tests = write_files(root / "suite", suite, "test_t.py")
    trial = run_local(write_files(root / "reference", reference), tests, libraries=libraries)
    failed = {test["name"]: test["message"] for test in trial["tests"] if test["outcome"] != "passed"}
    assert trial["tests"] and not failed and not trial["errors"] and trial["state"] == "ok", (failed, trial)

    def grade(number: int, program: dict[str, str] | str) -> dict[str, Any]:
        solution = write_files(root / f"program{number}", program)
        return run_local(solution, tests, contract=trial["contract"], libraries=libraries)

    with ThreadPoolExecutor(3 if libraries else 1) as pool:  # a library is loaded for a second in every run
        return dict(zip(programs, pool.map(grade, range(len(programs)), programs.values()), strict=True))


def everywhere(
    root: Path, program: str, suite: str, *, libraries: tuple[str, ...] = (), budget_s: float = 10.0
) -> dict[str, Any]:
    """The report of the trial run. Every test passes there, in one process and in the next run as well."""
    tests, solution = write_files(root / "suite", suite, "test_t.py"), write_files(root / "reference", program)
    alone = plain_pytest(solution, tests)
    assert set(alone.values()) == {"passed"}, alone
    trial = run_local(solution, tests, libraries=libraries, budget_s=budget_s)
    again = run_local(solution, tests, libraries=libraries, budget_s=budget_s, contract=trial["contract"])
    wrong = failures({"trial": trial, "next run": again})
    assert (wrong, trial["errors"], again["errors"]) == ({}, [], []), (wrong, trial["errors"], again["errors"])
    assert outcomes(trial).keys() == outcomes(again).keys() == alone.keys()
    return trial


def plain_pytest(submission: Path, suite: Path, cwd: Path | None = None) -> dict[str, str]:
    """Outcomes when pytest imports the submission directly, as teachers run it themselves, in this folder."""
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rA", "--tb=no", "-p", "no:cacheprovider", str(suite)],
        env=os.environ | {"PYTHONPATH": str(submission), "PYTHONDONTWRITEBYTECODE": "1"},
        cwd=cwd or suite,
        capture_output=True,
        text=True,
        check=False,
    )
    words = {"PASSED": "passed", "FAILED": "failed", "ERROR": "error"}
    verdicts: dict[str, str] = {}
    for line in run.stdout.splitlines():
        word, _, rest = line.partition(" ")
        if word in words and "::" in rest:
            name = ".".join(rest.partition("[")[0].partition(" - ")[0].split("::")[1:])
            if verdicts.get(name, "passed") == "passed":
                verdicts[name] = words[word]
    assert verdicts, run.stdout
    return verdicts


class Trial:
    """The trial run: the examples of the reference, and then its rule, with another order of sets."""

    def __init__(self, root: Path, text: str, reference: str | dict[str, str], *, entry_file: str = "solution.py", libraries: tuple[str, ...] = ()) -> None:
        self.root, self.entry_file, self.programs, self.libraries = root, entry_file, 0, libraries
        folder = write_files(root / "reference", reference, entry_file)
        checks, errors = parse(text, names_of(folder, entry_file), libraries)
        assert not errors, errors
        self.checks: list[dict[str, Any]] = [dataclasses.asdict(check) for check in checks]
        self.made = self._run(folder, "make", seed="task 1", count=100, budget_ms=500)
        assert self.made["state"] == "ok", self.made
        for number, check in enumerate(self.checks):
            check |= self.made["random"][str(number)]
        self.checks = json.loads(json.dumps(self.checks))  # as it lies in a file
        self.again = self._run(folder, "check", hash_seed=1) if all("data" in check for check in self.checks) else {}

    def _run(self, folder: Path, mode: str, only: list[int] | None = None, **options: Any) -> dict[str, Any]:
        job = {"mode": mode, "checks": self.checks, "only": list(range(len(self.checks))) if only is None else only}
        job |= {name: options.pop(name) for name in ("seed", "count", "budget_ms") if name in options}
        return run_random(folder, job, entry_file=self.entry_file, libraries=self.libraries, **options)

    def grade(self, program: str | dict[str, str], only: list[int] | None = None, **options: Any) -> dict[str, Any]:
        self.programs += 1
        folder = write_files(self.root / f"program{self.programs}", program, self.entry_file)
        return self._run(folder, "check", only, contract=self.again["contract"], **options)

    def results(self, program: str | dict[str, str], **options: Any) -> list[dict[str, Any]]:
        report = self.grade(program, **options)
        found = [report["random"][name] for name in sorted(report["random"], key=int)]
        for test, result in zip(report["tests"], found, strict=True):
            assert test["outcome"] == ("failed" if result["wrong"] else "passed"), report
        return found
