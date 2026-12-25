"""Runs the judge and the student program as two plain local processes: the same code, no Docker."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pygrader.sandbox_runtime import RUNTIME_DIR, judge_config


def run_local(
    submission: Path, suite: Path, *, contract: dict[str, Any] | None = None, budget_s: float = 10.0
) -> dict[str, Any]:
    """The judge's report. Without ``contract`` this is a recording run, only for a reference."""
    run_dir = Path(tempfile.mkdtemp(prefix="pg_"))  # short: a socket path fits in 107 bytes
    files, judge_tmp = run_dir / "files", run_dir / "tmp"
    files.mkdir()
    judge_tmp.mkdir()
    config = judge_config(submission, suite, contract) | {
        "budget_s": budget_s,
        "socket": f"{files}/.judge",
        "files": str(files),
        "report": f"{run_dir}/report.json",
    }
    env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
    student = subprocess.Popen(
        [sys.executable, str(RUNTIME_DIR / "pygrader_student.py"), config["socket"], str(submission)],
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
