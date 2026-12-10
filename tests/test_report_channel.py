"""Unit tests for the trusted live result-channel parser (``report_channel``)."""

from __future__ import annotations

from pygrader.report_channel import parse_report_channel

TOKEN = "tok123cafe"
CANARY = "test_canary_deadbeef"


def _stream(lines: list[str]) -> bytes:
    return ("\n".join(lines) + "\n").encode("utf-8")


def _case(nodeid: str, outcome: str, token: str = TOKEN) -> str:
    return f"CASE|{token}|{nodeid}|{outcome}"


def _canary(outcome: str = "passed", token: str = TOKEN) -> str:
    return _case(f"test_z_canary_deadbeef.py::{CANARY}", outcome, token)


def test_valid_all_passed_counts_expected_without_canary():
    raw = _stream(
        [
            f"START|{TOKEN}",
            _case("test_vis.py::test_one", "passed"),
            _case("test_vis.py::test_two", "passed"),
            _canary(),
            f"END|{TOKEN}|3",
        ]
    )
    res = parse_report_channel(raw, ["test_one", "test_two"], CANARY, TOKEN)
    assert res.ok and res.error is None
    assert (res.passed, res.total) == (2, 2)


def test_failed_case_is_not_counted_as_passed():
    raw = _stream(
        [
            f"START|{TOKEN}",
            _case("test_vis.py::test_one", "passed"),
            _case("test_vis.py::test_two", "failed"),
            _canary(),
            f"END|{TOKEN}|3",
        ]
    )
    res = parse_report_channel(raw, ["test_one", "test_two"], CANARY, TOKEN)
    assert res.ok
    assert (res.passed, res.total) == (1, 2)


def test_class_method_nodeid_matches_expected_key():
    raw = _stream(
        [
            f"START|{TOKEN}",
            _case("test_vis.py::TestGrp::test_two", "passed"),
            _canary(),
            f"END|{TOKEN}|2",
        ]
    )
    res = parse_report_channel(raw, ["TestGrp.test_two"], CANARY, TOKEN)
    assert res.ok and res.passed == 1


def test_missing_start_is_rejected():
    raw = _stream([_case("test_vis.py::test_one", "passed"), _canary(), f"END|{TOKEN}|2"])
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok


def test_two_start_lines_rejected():
    raw = _stream(
        [f"START|{TOKEN}", f"START|{TOKEN}", _case("test_vis.py::test_one", "passed"), _canary(), f"END|{TOKEN}|2"]
    )
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok


def test_wrong_token_line_rejected():
    raw = _stream(
        [
            f"START|{TOKEN}",
            _case("test_vis.py::test_one", "passed", token="WRONG"),
            _canary(),
            f"END|{TOKEN}|2",
        ]
    )
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok


def test_unknown_nodeid_rejected():
    raw = _stream(
        [f"START|{TOKEN}", _case("test_vis.py::test_ghost", "passed"), _canary(), f"END|{TOKEN}|2"]
    )
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok


def test_duplicate_case_rejected():
    raw = _stream(
        [
            f"START|{TOKEN}",
            _case("test_vis.py::test_one", "passed"),
            _case("test_vis.py::test_one", "passed"),
            _canary(),
            f"END|{TOKEN}|3",
        ]
    )
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok


def test_missing_case_without_collect_error_rejected():
    raw = _stream(
        [f"START|{TOKEN}", _case("test_vis.py::test_one", "passed"), _canary(), f"END|{TOKEN}|2"]
    )
    res = parse_report_channel(raw, ["test_one", "test_two"], CANARY, TOKEN)
    assert not res.ok


def test_collect_error_relaxes_missing_cases():
    raw = _stream(
        [
            f"START|{TOKEN}",
            f"COLLECT_ERROR|{TOKEN}|test_vis.py",
            _canary(),
            f"END|{TOKEN}|1",
        ]
    )
    res = parse_report_channel(raw, ["test_one", "test_two"], CANARY, TOKEN)
    assert res.ok
    assert (res.passed, res.total) == (0, 2)


def test_injected_case_in_collect_error_path_breaks_end_count():
    # A student injects a passing CASE for an uncollected test; the plugin's END count
    # (1 = canary only) no longer equals the CASE lines the host accepted (2).
    raw = _stream(
        [
            f"START|{TOKEN}",
            f"COLLECT_ERROR|{TOKEN}|test_vis.py",
            _case("test_vis.py::test_one", "passed"),
            _canary(),
            f"END|{TOKEN}|1",
        ]
    )
    res = parse_report_channel(raw, ["test_one", "test_two"], CANARY, TOKEN)
    assert not res.ok


def test_end_count_mismatch_rejected():
    raw = _stream(
        [f"START|{TOKEN}", _case("test_vis.py::test_one", "passed"), _canary(), f"END|{TOKEN}|5"]
    )
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok


def test_missing_end_rejected():
    raw = _stream([f"START|{TOKEN}", _case("test_vis.py::test_one", "passed"), _canary()])
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok


def test_canary_failed_rejected():
    raw = _stream(
        [f"START|{TOKEN}", _case("test_vis.py::test_one", "passed"), _canary("failed"), f"END|{TOKEN}|2"]
    )
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok


def test_missing_canary_rejected():
    raw = _stream([f"START|{TOKEN}", _case("test_vis.py::test_one", "passed"), f"END|{TOKEN}|1"])
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok


def test_extra_case_after_end_rejected():
    raw = _stream(
        [
            f"START|{TOKEN}",
            _case("test_vis.py::test_one", "passed"),
            _canary(),
            f"END|{TOKEN}|2",
            _case("test_vis.py::test_one", "passed"),
        ]
    )
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok


def test_invalid_outcome_rejected():
    raw = _stream(
        [f"START|{TOKEN}", _case("test_vis.py::test_one", "awesome"), _canary(), f"END|{TOKEN}|2"]
    )
    res = parse_report_channel(raw, ["test_one"], CANARY, TOKEN)
    assert not res.ok
