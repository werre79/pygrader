"""Parse the trusted live result stream emitted by the in-image pytest plugin.

The verdict for a suite is computed from this stream, not from the student-writable
``junit.xml``: events the host has already consumed cannot be revoked. The channel carries
one ``START`` (before the student module is imported), one ``CASE`` per terminal test event,
a ``COLLECT_ERROR`` per failed collection, and one ``END`` with the plugin's own ``CASE`` count.
See ``docs/.../2026-12-10-grader-report-integrity-design.md`` §5.1.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

# A healthy suite emits a few dozen short lines; anything past this is treated as tampering.
MAX_CHANNEL_BYTES = 1024 * 1024

_VALID_OUTCOMES = frozenset({"passed", "failed", "error", "skipped"})


@dataclass(slots=True)
class ChannelResult:
    """Verdict derived from the trusted event stream (``passed`` excludes the canary)."""

    ok: bool
    passed: int = 0
    total: int = 0
    error: str | None = None
    # Expected test key -> whether it passed (first terminal event). Empty when ``ok`` is False.
    outcomes: dict[str, bool] = field(default_factory=dict)


def _fail(reason: str) -> ChannelResult:
    return ChannelResult(ok=False, error=reason)


def _unquote(value: str) -> str:
    """Reverse the plugin's percent-encoding of ``%``, ``|``, CR and LF in a nodeid."""
    return (
        value.replace("%7C", "|")
        .replace("%0A", "\n")
        .replace("%0D", "\r")
        .replace("%25", "%")
    )


def _match_key(nodeid: str, expected_counts: Counter[str]) -> str | None:
    """Map a pytest nodeid to the expected-name key, mirroring ``parse_and_verify_junit``."""
    parts = nodeid.split("::")
    func = parts[-1]
    cls_tail = parts[-2] if len(parts) >= 3 else ""
    if cls_tail and f"{cls_tail}.{func}" in expected_counts:
        return f"{cls_tail}.{func}"
    if func in expected_counts:
        return func
    return None


def parse_report_channel(
    raw: bytes,
    expected_names: list[str],
    canary_name: str,
    token: str,
) -> ChannelResult:
    """Validate the event stream and return the trusted pass count for the suite.

    Rejects (``ok=False``) anything that is not a complete, single-authored run: no/duplicate
    ``START``/``END``, a wrong token, an unknown or duplicated ``nodeid``, a missing or failed
    canary, a missing expected case without a collection error, or an ``END`` count that does
    not match the ``CASE`` lines actually accepted (which catches injected events).
    """
    total = len(expected_names)
    if len(raw) > MAX_CHANNEL_BYTES:
        return _fail("Result channel exceeded size limit")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return _fail("Result channel is not valid UTF-8")

    expected_counts = Counter(expected_names)
    seen: Counter[str] = Counter()
    outcomes: dict[str, bool] = {}
    start_count = 0
    end_count = 0
    end_n: int | None = None
    case_count = 0  # CASE lines accepted, including the canary
    passed = 0
    canary_seen = 0
    canary_passed = False
    collect_errors = 0

    for line in text.split("\n"):
        if not line:
            continue
        fields = line.split("|")
        kind = fields[0]
        if kind == "START":
            if len(fields) != 2 or fields[1] != token:
                return _fail("Malformed or mistokened START event")
            start_count += 1
        elif kind == "END":
            if len(fields) != 3 or fields[1] != token:
                return _fail("Malformed or mistokened END event")
            try:
                end_n = int(fields[2])
            except ValueError:
                return _fail("END event carries a non-integer count")
            end_count += 1
        elif kind == "COLLECT_ERROR":
            if len(fields) != 3 or fields[1] != token:
                return _fail("Malformed or mistokened COLLECT_ERROR event")
            collect_errors += 1
        elif kind == "CASE":
            if len(fields) != 4 or fields[1] != token:
                return _fail("Malformed or mistokened CASE event")
            outcome = fields[3]
            if outcome not in _VALID_OUTCOMES:
                return _fail("CASE event carries an invalid outcome")
            nodeid = _unquote(fields[2])
            case_count += 1
            func = nodeid.split("::")[-1]
            if func == canary_name:
                canary_seen += 1
                canary_passed = outcome == "passed"
                continue
            key = _match_key(nodeid, expected_counts)
            if key is None:
                return _fail("CASE event for an unexpected test")
            seen[key] += 1
            if key not in outcomes:
                outcomes[key] = outcome == "passed"
            if outcome == "passed":
                passed += 1
        else:
            return _fail("Unknown event on result channel")

    if start_count != 1:
        return _fail("Result channel missing a single START event")
    if end_count != 1:
        return _fail("Result channel missing a single END event")
    if canary_seen != 1 or not canary_passed:
        return _fail("Canary test missing or failed on result channel")
    if end_n != case_count:
        return _fail("END count does not match accepted CASE events")
    if collect_errors == 0:
        if seen != expected_counts:
            return _fail("Executed test set does not match expected test cases")
    elif seen - expected_counts:
        return _fail("Unexpected test cases alongside a collection failure")

    return ChannelResult(ok=True, passed=passed, total=total, outcomes=outcomes)
