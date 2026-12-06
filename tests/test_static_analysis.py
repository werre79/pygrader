import json
import subprocess

import pytest

from pygrader.ingest import InvalidSubmissionError
from pygrader.models import RuffRulesConfig
from pygrader.static_analysis import (
    InfraToolError,
    analyze_submission,
    check_syntax,
    run_ruff,
)


def test_syntax_valid_and_syntax_error(tmp_path):
    valid_dir = tmp_path / "valid"
    valid_dir.mkdir()
    (valid_dir / "solution.py").write_text("def solve():\n    return 42\n", encoding="utf-8")

    ok_res = analyze_submission(valid_dir, RuffRulesConfig())
    assert ok_res.syntax_valid is True
    assert ok_res.syntax_error is None

    bad_dir = tmp_path / "bad_syntax"
    bad_dir.mkdir()
    (bad_dir / "solution.py").write_text("def broken(:\n    return 1\n", encoding="utf-8")

    err_res = analyze_submission(bad_dir, RuffRulesConfig())
    assert err_res.syntax_valid is False
    assert err_res.syntax_error is not None
    assert err_res.syntax_error.filename == "solution.py"
    assert err_res.syntax_error.line == 1
    assert err_res.ruff_issues == []

    bad_enc_dir = tmp_path / "bad_enc"
    bad_enc_dir.mkdir()
    (bad_enc_dir / "solution.py").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(InvalidSubmissionError):
        check_syntax(bad_enc_dir)


def test_static_analysis_handles_recursion_and_bom(tmp_path):
    deep_dir = tmp_path / "deep"
    deep_dir.mkdir()
    deep_expr = "x = " + "+".join(["1"] * 100_000) + "\n"
    (deep_dir / "solution.py").write_text(deep_expr, encoding="utf-8")

    deep_res = analyze_submission(deep_dir, RuffRulesConfig())
    assert deep_res.syntax_valid is False
    assert deep_res.syntax_error is not None
    assert deep_res.syntax_error.filename == "solution.py"
    assert deep_res.ruff_issues == []

    bom_dir = tmp_path / "bom"
    bom_dir.mkdir()
    (bom_dir / "solution.py").write_bytes(
        "\ufeffdef ok() -> int:\n    return 1\n".encode("utf-8")
    )
    bom_res = analyze_submission(bom_dir, RuffRulesConfig())
    assert bom_res.syntax_valid is True
    assert bom_res.syntax_error is None
    assert bom_res.ruff_issues == []


def test_ruff_blocks_noqa_gitignore_and_build_dirs(tmp_path):
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    (sub_dir / ".gitignore").write_text("*.py\nbuild/\n", encoding="utf-8")
    (sub_dir / "solution.py").write_text(
        "# ruff: noqa\n"
        "import subprocess  # noqa: TID251\n\n\n"
        "def run_user():\n"
        "    return eval('1+1')  # noqa: S307\n",
        encoding="utf-8",
    )
    build_dir = sub_dir / "build"
    build_dir.mkdir()
    (build_dir / "helper.py").write_text(
        "def bad_helper():\n    unused_var = 1\n    return 2\n",
        encoding="utf-8",
    )

    res = analyze_submission(sub_dir, RuffRulesConfig())
    assert res.syntax_valid is True
    codes = {issue.code for issue in res.ruff_issues}
    filenames = {issue.filename for issue in res.ruff_issues}
    assert "TID251" in codes
    assert "S307" in codes
    assert "F841" in codes
    assert "build/helper.py" in filenames


def test_ruff_handles_null_locations_and_infra_error(tmp_path, monkeypatch):
    sub_dir = tmp_path / "mocked"
    sub_dir.mkdir()
    (sub_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")

    fake_payload = [
        {
            "code": "W291",
            "message": "Trailing whitespace",
            "filename": str(sub_dir / "solution.py"),
            "location": None,
            "end_location": None,
        }
    ]

    def fake_ok_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout=json.dumps(fake_payload),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_ok_run)
    issues = run_ruff(sub_dir, RuffRulesConfig(penalty_per_issue=2.0), ruff_bin="ruff")
    assert len(issues) == 1
    assert issues[0].location is None
    assert issues[0].end_location is None
    assert issues[0].filename == "solution.py"
    assert issues[0].penalty == 2.0

    def fake_err_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=2,
            stdout="",
            stderr="error: invalid config",
        )

    monkeypatch.setattr(subprocess, "run", fake_err_run)
    with pytest.raises(InfraToolError):
        run_ruff(sub_dir, RuffRulesConfig(), ruff_bin="ruff")

    def fake_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=30)

    monkeypatch.setattr(subprocess, "run", fake_timeout)
    with pytest.raises(InfraToolError):
        run_ruff(sub_dir, RuffRulesConfig(), ruff_bin="ruff")

    monkeypatch.undo()
    with pytest.raises(InfraToolError):
        run_ruff(sub_dir, RuffRulesConfig(), ruff_bin="/nonexistent/bin/ruff")


def test_check_syntax_skips_py_named_directories_and_catches_bad_coding_cookie(tmp_path):
    sub_dir = tmp_path / "py_dir"
    (sub_dir / "evil.py").mkdir(parents=True)
    (sub_dir / "evil.py" / "helper.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    (sub_dir / "solution.py").write_text("def solve():\n    return 42\n", encoding="utf-8")

    res = analyze_submission(sub_dir, RuffRulesConfig())
    assert res.syntax_valid is True
    assert res.syntax_error is None

    cookie_dir = tmp_path / "bad_cookie"
    cookie_dir.mkdir()
    (cookie_dir / "solution.py").write_text(
        "# -*- coding: bogus-enc -*-\nx = 1\n", encoding="utf-8"
    )
    cookie_res = analyze_submission(cookie_dir, RuffRulesConfig())
    assert cookie_res.syntax_valid is False
    assert cookie_res.syntax_error is not None
    assert "bogus-enc" in cookie_res.syntax_error.message

    ascii_dir = tmp_path / "ascii_cookie"
    ascii_dir.mkdir()
    (ascii_dir / "solution.py").write_text(
        "# -*- coding: ascii -*-\n# Привіт\nx = 1\n", encoding="utf-8"
    )
    ascii_res = analyze_submission(ascii_dir, RuffRulesConfig())
    assert ascii_res.syntax_valid is False
    assert ascii_res.syntax_error is not None


def test_check_syntax_rejects_symlink_and_ruff_caps_huge_outputs_preserving_penalty_and_blocked(
    tmp_path,
):
    sym_dir = tmp_path / "sym"
    sym_dir.mkdir()
    target = tmp_path / "outside.py"
    target.write_text("x = 1\n", encoding="utf-8")
    (sym_dir / "solution.py").symlink_to(target)
    with pytest.raises(InvalidSubmissionError):
        check_syntax(sym_dir)

    dense_dir = tmp_path / "dense"
    dense_dir.mkdir()
    # > 200 issues (2x E702 per line * 130 = 260) followed by trailing S307 (eval)
    lines = [f"v_{i}=1;w_{i}=2;z_{i}=3" for i in range(130)]
    lines.append("eval('1 + 1')")
    (dense_dir / "solution.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

    rules = RuffRulesConfig(penalty_per_issue=1.5)
    issues = run_ruff(dense_dir, rules)
    assert len(issues) == 200
    assert issues[-1].code == "TRUNCATED"
    assert any(issue.code == "S307" for issue in issues)
    # 130 * 2 E702 + 1 S307 = 261 findings -> sum of penalties stays exact
    assert sum(issue.penalty for issue in issues) == pytest.approx(261 * 1.5)


def test_ruff_policy_is_not_a_security_boundary_dynamic_bypasses_go_undetected(tmp_path):
    """Characterizes the documented limit: banned APIs reached dynamically pass Ruff unflagged."""
    (tmp_path / "solution.py").write_text(
        "import importlib\n"
        "\n"
        'proc = __import__("subprocess")\n'
        'sock = importlib.import_module("socket")\n'
        'ev = getattr(__builtins__, "ev" + "al")\n',
        encoding="utf-8",
    )
    codes = {issue.code for issue in run_ruff(tmp_path, RuffRulesConfig())}
    assert not codes & {"TID251", "S102", "S307"}

    (tmp_path / "solution.py").write_text(
        "import subprocess\n\nx = eval('1')\nprint(subprocess)\n", encoding="utf-8"
    )
    direct = {issue.code for issue in run_ruff(tmp_path, RuffRulesConfig())}
    assert {"TID251", "S307"} <= direct
