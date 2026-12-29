from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

from pygrader import grader
from pygrader.config import Settings, close_data_dir, get_settings
from pygrader.libraries import LOCK_LABEL, read_lock
from pygrader.models import GradingResult, RandomSuiteResult
from pygrader.storage import SubmissionStorage
from pygrader.task_store import TaskStore
from pygrader.tasks import InfraConfigError, TaskNotFoundError


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return value


def _non_negative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return value


def _port_int(raw: str) -> int:
    value = int(raw)
    if not (1 <= value <= 65535):
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level ``pygrader`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pygrader",
        description="Self-hosted Python coursework autograder CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-images", help="Build sandbox Docker images")
    p_build.add_argument(
        "--profile",
        choices=["cs1", "libs"],
        default=None,
        help="Only the base image or only the one with numpy, pandas, scipy and matplotlib",
    )

    sub.add_parser("list-tasks", help="List available grading tasks")

    p_check = sub.add_parser("check", help="Grade a .py or .zip submission synchronously")
    p_check.add_argument("task_id", help="Task directory identifier")
    p_check.add_argument("path", help="Path to .py file or .zip archive")
    p_check.add_argument("--student", default="CLI Student", help="Student name for report")
    p_check.add_argument("--json-out", default=None, help="Optional output path for JSON report")

    p_bench = sub.add_parser("benchmark", help="Benchmark grading latency in an isolated DB")
    p_bench.add_argument("task_id", help="Task directory identifier")
    p_bench.add_argument("path", help="Path to .py file or .zip archive")
    p_bench.add_argument("--runs", type=_positive_int, default=5, help="Measured runs (>= 1)")
    p_bench.add_argument("--warmup", type=_non_negative_int, default=1, help="Warmup runs (>= 0)")
    p_bench.add_argument("--student", default="Benchmark", help="Student label for benchmark")
    p_bench.add_argument("--json-out", default=None, help="Optional output path for JSON stats")

    p_serve = sub.add_parser("serve", help="Start FastAPI web UI and API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=_port_int, default=8000)
    p_serve.add_argument(
        "--workers",
        type=_positive_int,
        default=None,
        help="Parallel grading workers (sets PYGRADER_MAX_WORKERS; default 2)",
    )

    return parser


def _write_json_out(path_str: str | None, payload: str) -> None:
    if not path_str:
        return
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")


def _missing_file_error(file_path: Path) -> str | None:
    return None if file_path.is_file() else f"Submission file not found: {file_path}"


def _load_checked_submission(
    file_path: Path, student_name: str
) -> tuple[grader.SubmissionInput | None, str | None]:
    """Read an existing submission file, refusing oversized ones before reading them."""
    # Check file size via stat() before reading bytes so huge local files never exhaust RAM.
    file_size = file_path.stat().st_size
    if file_size > grader.MAX_SUBMISSION_BYTES:
        return (
            None,
            f"Submission file exceeds 2 MiB limit ({file_size} > {grader.MAX_SUBMISSION_BYTES} bytes)",
        )
    return (
        grader.SubmissionInput(
            student_name=student_name,
            file_name=file_path.name,
            file_bytes=file_path.read_bytes(),
        ),
        None,
    )


def _safe(text: str) -> str:
    """Text of a student for a terminal: line breaks stay, characters that would steer it stand as their codes."""
    return "".join(
        char if char.isprintable() or char == "\n" else char.encode("unicode_escape").decode() for char in text
    )


def _random_lines(suite: RandomSuiteResult) -> Iterator[str]:
    yield f"Random Suite  : {suite.verdict} ({suite.passed}/{suite.total}, {suite.duration_ms} ms)"
    for check in suite.checks:
        examples = f"{check.wrong} of {check.examples} examples wrong" if check.wrong else f"{check.examples} examples"
        note = f" - {check.note}" if check.note else ""
        yield _safe(f"  [{check.status}] {check.title} ({examples}){note}")
        label = "typed in" if check.typed else "example"
        for name, text in ((label, check.example), ("got", check.got), ("expected", check.expected)):
            if text:
                first, *rest = _safe(text).split("\n")
                yield f"    {name:<8} : {first}"
                yield from (f"{' ' * 15}{line}".rstrip() for line in rest)


def _format_check_report(result: GradingResult) -> str:
    score_str = f"{result.score:.2f} / {result.max_score:.2f}" if result.score is not None else "N/A"
    lines = [
        f"Submission ID : {result.submission_id}",
        f"Task          : {result.task_id}",
        f"Student       : {result.student_name}",
        f"Filename      : {result.filename}",
        f"Status        : {result.status}",
        f"Score         : {score_str}",
        f"Duration      : {result.duration_ms} ms",
    ]
    if result.breakdown is not None:
        random = f", random={result.breakdown.random_score:.2f}" if result.weights and result.weights.random_data else ""
        lines.append(
            "Breakdown     : "
            f"visible={result.breakdown.visible_score:.2f}, "
            f"hidden={result.breakdown.hidden_score:.2f}, "
            f"static={result.breakdown.static_score:.2f}{random}"
        )
    if result.visible_suite is not None:
        vs = result.visible_suite
        lines.append(
            f"Visible Suite : {vs.verdict} ({vs.passed}/{vs.total}, {vs.duration_ms} ms)"
        )
        for case in vs.cases:
            detail = f" - {case.message}" if case.message else ""
            lines.append(f"  [{case.status}] {case.name} ({case.duration_ms} ms){detail}")
    if result.hidden_suite is not None:
        hs = result.hidden_suite
        lines.append(
            f"Hidden Suite  : {hs.verdict} ({hs.passed}/{hs.total}, {hs.duration_ms} ms)"
        )
    if result.random_suite is not None:
        lines += _random_lines(result.random_suite)
    if result.static_analysis is not None:
        sa = result.static_analysis
        lines.append(
            f"Static Check  : syntax_valid={sa.syntax_valid}, ruff_issues={len(sa.ruff_issues)}"
        )
        for issue in sa.ruff_issues:
            loc = f":{issue.location.get('row')}" if issue.location else ""
            lines.append(
                f"  - {issue.code} ({issue.filename or '<unknown>'}{loc}): "
                f"{issue.message} [-{issue.penalty:.1f}]"
            )
    if result.error_reason:
        lines.append(f"Error Reason  : {result.error_reason}")
    return "\n".join(lines)


def _percentile(sorted_values: list[float], pct: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * (pct / 100.0)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * frac


def _inspect_docker_metadata(docker_bin: str, image: str) -> tuple[str, str, list[str]]:
    docker_version = "unavailable"
    image_id = "unavailable"
    repo_digests: list[str] = []

    try:
        ver_proc = subprocess.run(
            [docker_bin, "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if ver_proc.returncode == 0 and ver_proc.stdout.strip():
            docker_version = ver_proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass

    try:
        img_proc = subprocess.run(
            [docker_bin, "image", "inspect", "--format", "{{.Id}}|{{json .RepoDigests}}", image],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if img_proc.returncode == 0 and img_proc.stdout.strip():
            raw_id, _, raw_digests = img_proc.stdout.strip().partition("|")
            if raw_id:
                image_id = raw_id
            if raw_digests:
                parsed = json.loads(raw_digests)
                if isinstance(parsed, list):
                    repo_digests = [str(item) for item in parsed]
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass

    return docker_version, image_id, repo_digests


def _cmd_build_images(args: argparse.Namespace, settings: Settings) -> int:
    if args.profile != "libs":
        code = _build_image(settings, "cs1", settings.cs1_image)
        if code != 0 or args.profile == "cs1":
            return code
    lock = read_lock(settings.base_dir)
    label = f"{LOCK_LABEL}={lock.fingerprint if lock is not None else ''}"
    base = f"BASE={settings.cs1_image}"
    code = _build_image(settings, "libs", settings.libs_image, "--build-arg", base, "--label", label)
    if code != 0 and args.profile is None:
        print(
            "The base image is ready: tasks without libraries work. "
            "To build the other one again: pygrader build-images --profile libs",
            file=sys.stderr,
        )
    return code


def _build_image(settings: Settings, name: str, image: str, *options: str) -> int:
    dockerfile = settings.base_dir / "docker" / f"{name}.Dockerfile"
    if not dockerfile.is_file():
        print(f"Dockerfile not found: {dockerfile}", file=sys.stderr)
        return 1
    cmd = [
        settings.docker_bin,
        "build",
        "-f",
        str(dockerfile),
        *options,
        "-t",
        image,
        str(settings.base_dir),
    ]
    try:
        proc = subprocess.run(cmd, check=False)
    except OSError as exc:
        print(f"Failed to execute docker build: {exc}", file=sys.stderr)
        return 1
    return 0 if proc.returncode == 0 else proc.returncode


def _cmd_list_tasks(settings: Settings) -> int:
    resolved, errors = TaskStore.from_settings(settings).list_published()
    for error in errors:
        print(f"Error loading task {error}", file=sys.stderr)
    specs = [r.spec for r in resolved]

    if not specs:
        print("No tasks found.")
        return 0

    for spec in specs:
        print(f"{spec.id}\t[{', '.join(spec.libraries) or '-'}]\t{spec.entry_file}\t{spec.title}")
    return 0


def _cmd_check(args: argparse.Namespace, settings: Settings) -> int:
    file_path = Path(args.path)
    missing = _missing_file_error(file_path)
    if missing is not None:
        print(missing, file=sys.stderr)
        return 2

    try:
        task = TaskStore.from_settings(settings).resolve_published(args.task_id).spec
    except (TaskNotFoundError, InfraConfigError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    submission_input, pre_err = _load_checked_submission(file_path, args.student)
    close_data_dir(settings.data_dir)
    if pre_err is not None or submission_input is None:
        storage = SubmissionStorage(settings.db_path)
        storage.init_db()
        result = grader.record_invalid_submission(
            task,
            args.student,
            file_path.name,
            pre_err or "Invalid submission file",
            settings,
            storage,
        )
        _write_json_out(args.json_out, result.model_dump_json(indent=2))
        print(_format_check_report(result))
        return 1

    result = grader.grade_submission(args.task_id, submission_input, settings)
    _write_json_out(args.json_out, result.model_dump_json(indent=2))
    print(_format_check_report(result))
    if result.status in {"INFRA_ERROR", "INVALID_SUBMISSION"}:
        return 1
    return 0


def _cmd_benchmark(args: argparse.Namespace, settings: Settings) -> int:
    file_path = Path(args.path)
    pre_err = _missing_file_error(file_path)
    submission_input = None
    if pre_err is None:
        submission_input, pre_err = _load_checked_submission(file_path, args.student)
    if pre_err is not None or submission_input is None:
        print(f"Error: {pre_err}", file=sys.stderr)
        return 2

    try:
        task = TaskStore.from_settings(settings).resolve_published(args.task_id).spec
    except (TaskNotFoundError, InfraConfigError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    image = settings.libs_image if task.libraries else settings.cs1_image

    warmup_ms: list[float] = []
    measured_ms: list[float] = []
    statuses: list[str] = []

    # Isolate benchmark runs in a temporary DB/runs dir so demo web DB stays clean.
    with tempfile.TemporaryDirectory(prefix="pygrader_bench_") as bench_root:
        bench_dir = Path(bench_root)
        bench_settings = Settings(
            base_dir=settings.base_dir,
            tasks_dir=settings.tasks_dir,
            web_tasks_dir=settings.web_tasks_root,
            data_dir=bench_dir,
            db_path=bench_dir / "pygrader.db",
            runs_dir=bench_dir / "runs",
            cs1_image=settings.cs1_image,
            libs_image=settings.libs_image,
            ruff_bin=settings.ruff_bin,
            docker_bin=settings.docker_bin,
            max_workers=settings.max_workers,
        )
        storage = SubmissionStorage(bench_settings.db_path)
        storage.init_db()

        for _ in range(args.warmup):
            t0 = time.perf_counter()
            res = grader.grade_submission(args.task_id, submission_input, bench_settings, storage)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            warmup_ms.append(round(dt_ms, 2))
            statuses.append(res.status)
            if res.status == "INFRA_ERROR":
                print(f"Benchmark warmup failed with INFRA_ERROR: {res.error_reason}", file=sys.stderr)
                return 1

        for _ in range(args.runs):
            t0 = time.perf_counter()
            res = grader.grade_submission(args.task_id, submission_input, bench_settings, storage)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            measured_ms.append(round(dt_ms, 2))
            statuses.append(res.status)
            if res.status == "INFRA_ERROR":
                print(f"Benchmark run failed with INFRA_ERROR: {res.error_reason}", file=sys.stderr)
                return 1

    sorted_ms = sorted(measured_ms)
    cold_ms = warmup_ms[0] if warmup_ms else None
    mean_ms = round(statistics.mean(measured_ms), 2)
    min_ms = round(sorted_ms[0], 2)
    max_ms = round(sorted_ms[-1], 2)
    stdev_ms = round(statistics.stdev(measured_ms), 2) if len(measured_ms) >= 2 else 0.0
    p95_ms = round(_percentile(sorted_ms, 95.0), 2)
    docker_version, image_id, repo_digests = _inspect_docker_metadata(settings.docker_bin, image)

    payload = {
        "task_id": args.task_id,
        "file": str(file_path),
        "warmup": args.warmup,
        "runs": args.runs,
        "cold_ms": cold_ms,
        "mean_ms": mean_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "stdev_ms": stdev_ms,
        "p95_ms": p95_ms,
        "warmup_ms": warmup_ms,
        "measured_ms": measured_ms,
        "statuses": statuses,
        "docker_version": docker_version,
        "image": image,
        "image_id": image_id,
        "repo_digests": repo_digests,
    }
    _write_json_out(args.json_out, json.dumps(payload, indent=2))

    cold_display = f"{cold_ms:.2f} ms" if cold_ms is not None else "N/A"
    print(f"Task           : {args.task_id}")
    print(f"Runs / Warmup  : {args.runs} / {args.warmup}")
    print(f"Cold Start     : {cold_display}")
    print(f"Mean           : {mean_ms:.2f} ms")
    print(f"Min / Max      : {min_ms:.2f} ms / {max_ms:.2f} ms")
    print(f"Stdev          : {stdev_ms:.2f} ms")
    print(f"p95            : {p95_ms:.2f} ms")
    print(f"Docker Version : {docker_version}")
    print(f"Image ID       : {image_id}")
    if repo_digests:
        print(f"Image Digests  : {', '.join(repo_digests)}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.workers is not None:
        # create_app() reads Settings from the environment when uvicorn calls the factory.
        os.environ["PYGRADER_MAX_WORKERS"] = str(args.workers)
    uvicorn.run("pygrader.web.app:create_app", factory=True, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python -m pygrader`` and the ``pygrader`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "build-images":
        return _cmd_build_images(args, settings)
    if args.command == "list-tasks":
        return _cmd_list_tasks(settings)
    if args.command == "check":
        return _cmd_check(args, settings)
    if args.command == "benchmark":
        return _cmd_benchmark(args, settings)
    if args.command == "serve":
        return _cmd_serve(args)

    parser.print_help()
    return 2
