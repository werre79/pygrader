"""Runs the judge and the student program as two plain local processes: the same code, no Docker.

The tests in ``tests/in_image`` use it inside the image with the libraries, so it may import only
the standard library and ``pygrader.sandbox_runtime``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pygrader.sandbox_runtime import RUNTIME_DIR, judge_config, student_args


def run_local(
    submission: Path,
    suite: Path,
    *,
    contract: dict[str, Any] | None = None,
    budget_s: float = 10.0,
    libraries: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The judge's report. Without ``contract`` this is a recording run, only for a reference."""
    run_dir = Path(tempfile.mkdtemp(prefix="pg_"))  # short: a socket path fits in 107 bytes
    files, judge_tmp = run_dir / "files", run_dir / "tmp"
    files.mkdir()
    judge_tmp.mkdir()
    config = judge_config(submission, suite, contract, libraries) | {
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
        env=env | {"TMPDIR": str(files)},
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


def plain_pytest(submission: Path, suite: Path) -> dict[str, str]:
    """Outcomes when pytest imports the submission directly, as teachers run it themselves."""
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rA", "--tb=no", "-p", "no:cacheprovider", str(suite)],
        env=os.environ | {"PYTHONPATH": str(submission), "PYTHONDONTWRITEBYTECODE": "1"},
        cwd=suite,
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
