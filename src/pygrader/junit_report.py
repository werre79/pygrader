"""Safe reading of sandbox report output and JUnit XML verification (canary, test set)."""

from __future__ import annotations

import math
import os
import stat
from collections import Counter
from pathlib import Path

from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException

from pygrader.models import SuiteVerdict, TestCaseResult
from pygrader.utils import sanitize_utf8_text

MAX_JUNIT_BYTES = 1024 * 1024
MAX_REPORT_DIR_BYTES = 4 * 1024 * 1024
MAX_REPORT_FILES = 100


def _read_regular_file_bounded(path: Path, max_bytes: int) -> bytes:
    """Safely open and read a regular non-symlink file without blocking on FIFOs."""
    lstat = os.lstat(path)
    if stat.S_ISLNK(lstat.st_mode) or not stat.S_ISREG(lstat.st_mode):
        raise OSError("Report path is not a regular file")
    if lstat.st_size <= 0 or lstat.st_size > max_bytes:
        raise OSError("Report file is empty or exceeds size limit")

    # O_NOFOLLOW blocks symlink swap races; O_NONBLOCK prevents hanging if a student replaces junit.xml with a FIFO.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        fstat = os.fstat(fd)  # Re-verify via fd after open to eliminate lstat-to-open TOCTOU races.
        if not stat.S_ISREG(fstat.st_mode) or fstat.st_size <= 0 or fstat.st_size > max_bytes:
            raise OSError("Opened report descriptor failed regular-file bounds check")
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            while True:
                chunk = handle.read(16 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise OSError("Report file exceeded byte limit during read")
                chunks.append(chunk)
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)


def check_report_dir_limits(report_dir: Path) -> str | None:
    """Verify report directory stays free of symlinks/FIFOs and within entry/byte caps."""
    total_entries = 0
    total_bytes = 0
    walk_errors: list[str] = []

    def _on_walk_error(exc: OSError) -> None:
        # os.walk silently skips PermissionError by default, which would let
        # student code hide oversized files or symlinks inside chmod-000 dirs.
        target = exc.filename or str(report_dir)
        walk_errors.append(f"Unreadable report directory entry: {target}")

    for dirpath, dirnames, filenames in os.walk(
        report_dir, followlinks=False, onerror=_on_walk_error
    ):
        if walk_errors:
            return walk_errors[0]
        cur_dir = Path(dirpath)
        for dname in dirnames:
            total_entries += 1
            if total_entries > MAX_REPORT_FILES:
                return f"Report directory exceeded maximum of {MAX_REPORT_FILES} entries"
            try:
                dst = os.lstat(cur_dir / dname)
            except OSError:
                return f"Unreadable report directory entry: {dname}"
            if stat.S_ISLNK(dst.st_mode) or not stat.S_ISDIR(dst.st_mode):
                return "Unsafe directory or symlink in report output"
        for fname in filenames:
            total_entries += 1
            if total_entries > MAX_REPORT_FILES:
                return f"Report directory exceeded maximum of {MAX_REPORT_FILES} entries"
            try:
                fst = os.lstat(cur_dir / fname)
            except OSError:
                return f"Unreadable report directory entry: {fname}"
            if stat.S_ISLNK(fst.st_mode) or not stat.S_ISREG(fst.st_mode):
                return f"Unsafe non-regular file in report output: {fname}"
            total_bytes += fst.st_size
            if total_bytes > MAX_REPORT_DIR_BYTES:
                return f"Report directory exceeded {MAX_REPORT_DIR_BYTES} byte limit"
    if walk_errors:
        return walk_errors[0]
    return None


def _extract_case_outcome(tc: ET.Element) -> tuple[str, str | None]:
    failure = tc.find("failure")
    if failure is not None:
        msg = sanitize_utf8_text((failure.attrib.get("message") or (failure.text or "")).strip())
        return "failed", msg[:500] if msg else "Assertion failed"
    error = tc.find("error")
    if error is not None:
        msg = sanitize_utf8_text((error.attrib.get("message") or (error.text or "")).strip())
        return "error", msg[:500] if msg else "Test execution error"
    skipped = tc.find("skipped")
    if skipped is not None:
        msg = sanitize_utf8_text((skipped.attrib.get("message") or (skipped.text or "")).strip())
        return "skipped", msg[:500] if msg else "Skipped"
    return "passed", None


def parse_and_verify_junit(
    xml_path: Path,
    expected_names: list[str],
    canary_name: str,
    *,
    include_cases: bool,
) -> tuple[SuiteVerdict, int, int, list[TestCaseResult], str | None]:
    """Parse JUnit XML using defusedxml and verify canary plus expected test completeness."""
    total_expected = len(expected_names)
    try:
        raw_xml = _read_regular_file_bounded(xml_path, MAX_JUNIT_BYTES)
        root = ET.fromstring(raw_xml)
    except (OSError, DefusedXmlException, ET.ParseError, ValueError) as exc:
        return "SANDBOX_ERROR", 0, total_expected, [], f"Invalid or unsafe JUnit XML: {exc}"

    expected_counts = Counter(expected_names)
    seen_counts: Counter[str] = Counter()
    cases: list[TestCaseResult] = []
    collection_errors: list[TestCaseResult] = []
    canary_count = 0
    canary_ok = False
    passed = 0

    for tc in root.iter("testcase"):
        tc_name = tc.attrib.get("name", "")
        tc_cls = tc.attrib.get("classname", "")
        try:
            raw_time = float(tc.attrib.get("time", "0") or 0.0)
            if not math.isfinite(raw_time) or raw_time < 0:
                dur_ms = 0
            else:
                dur_ms = min(86_400_000, round(raw_time * 1000))
        except (ValueError, OverflowError):
            dur_ms = 0

        err_el = tc.find("error")
        if err_el is not None and "collection failure" in (
            err_el.attrib.get("message", "").lower()
        ):
            detail = sanitize_utf8_text(
                (err_el.text or err_el.attrib.get("message") or "Collection error").strip()
            )
            label = sanitize_utf8_text(
                f"{tc_name} (collection error)" if tc_name else "collection error"
            )
            collection_errors.append(
                TestCaseResult(
                    name=label,
                    status="error",
                    duration_ms=dur_ms,
                    message=detail[:500],
                )
            )
            continue

        if tc_name == canary_name:
            canary_count += 1
            canary_ok = (
                tc.find("failure") is None
                and tc.find("error") is None
                and tc.find("skipped") is None
            )
            continue

        cls_tail = tc_cls.split(".")[-1] if tc_cls else ""
        if cls_tail and f"{cls_tail}.{tc_name}" in expected_counts:
            matched_key = f"{cls_tail}.{tc_name}"
        elif tc_name in expected_counts:
            matched_key = tc_name
        else:
            reason = (
                f"Unexpected test case in JUnit report: {tc_cls}::{tc_name}"
                if include_cases
                else "Unexpected test case in hidden JUnit report"
            )
            return (
                "SANDBOX_ERROR",
                0,
                total_expected,
                [],
                reason,
            )

        seen_counts[matched_key] += 1
        status, msg = _extract_case_outcome(tc)
        if status == "passed":
            passed += 1
        if include_cases:
            cases.append(
                TestCaseResult(
                    name=matched_key,
                    status=status,
                    duration_ms=dur_ms,
                    message=msg,
                )
            )

    if canary_count != 1 or not canary_ok:
        return (
            "SANDBOX_ERROR",
            0,
            total_expected,
            [],
            "Canary test missing or failed in JUnit report",
        )

    if not collection_errors:
        if seen_counts != expected_counts:
            return (
                "SANDBOX_ERROR",
                0,
                total_expected,
                [],
                "Executed test set does not match expected test cases",
            )
    else:
        if seen_counts - expected_counts:
            return (
                "SANDBOX_ERROR",
                0,
                total_expected,
                [],
                "Duplicate or unexpected test cases alongside collection failure",
            )
        if include_cases:
            cases.extend(collection_errors)

    return "OK", passed, total_expected, cases if include_cases else [], None
