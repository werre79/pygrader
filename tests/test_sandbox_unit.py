import io
import os
import stat
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import pygrader.sandbox as sandbox_mod
from pygrader.models import HiddenSuiteResult, TaskLimits, VisibleSuiteResult
from pygrader.sandbox import (
    MAX_JUNIT_BYTES,
    check_docker_health,
    cleanup_orphan_containers,
    discover_expected_test_names,
    parse_and_verify_junit,
    run_sandboxed_pytest,
    stage_tests_with_canary,
)


def _write_test(tests_dir: Path, filename: str, code: str) -> None:
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / filename).write_text(code, encoding="utf-8")


def test_discover_expected_test_names_validation(tmp_path):
    ok_dir = tmp_path / "ok"
    _write_test(
        ok_dir,
        "test_visible.py",
        "def helper():\n    return 1\n\n"
        "def test_alpha():\n    assert helper() == 1\n\n"
        "class TestGroup:\n"
        "    def test_beta(self):\n"
        "        assert True\n",
    )
    assert discover_expected_test_names(ok_dir) == ["test_alpha", "TestGroup.test_beta"]

    empty_dir = tmp_path / "empty"
    _write_test(empty_dir, "test_empty.py", "def not_a_test():\n    pass\n")
    with pytest.raises(ValueError):
        discover_expected_test_names(empty_dir)

    param_dir = tmp_path / "param"
    _write_test(
        param_dir,
        "test_param.py",
        "import pytest\n"
        "@pytest.mark.parametrize('x', [1, 2])\n"
        "def test_p(x):\n    assert x > 0\n",
    )
    with pytest.raises(ValueError):
        discover_expected_test_names(param_dir)

    subtest_dir = tmp_path / "subtest"
    _write_test(
        subtest_dir,
        "test_sub.py",
        "def test_s(subtests):\n"
        "    with subtests.test():\n        assert True\n",
    )
    with pytest.raises(ValueError):
        discover_expected_test_names(subtest_dir)


def test_stage_tests_with_canary_and_permissions(tmp_path):
    src = tmp_path / "src_tests"
    _write_test(src, "test_one.py", "def test_one():\n    assert True\n")
    pycache = src / "__pycache__"
    pycache.mkdir()
    (pycache / "junk.pyc").write_bytes(b"123")

    staging = tmp_path / "staging"
    expected, canary_name = stage_tests_with_canary(src, staging)

    assert expected == ["test_one"]
    assert canary_name.startswith("test_canary_")
    assert len(canary_name) == len("test_canary_") + 8
    canary_files = list(staging.glob("test_z_canary_*.py"))
    assert len(canary_files) == 1
    assert not (staging / "__pycache__").exists()
    assert stat.S_IMODE(staging.stat().st_mode) == 0o755
    assert stat.S_IMODE(canary_files[0].stat().st_mode) == 0o644


def test_parse_and_verify_junit_integrity_and_security(tmp_path):
    canary = "test_canary_deadbeef"
    good_xml = tmp_path / "good.xml"
    good_xml.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        "<testsuites><testsuite name='pytest' tests='4'>"
        '<testcase classname="test_vis" name="test_one" time="0.010" />'
        '<testcase classname="test_vis.TestGrp" name="test_two" time="0.020">'
        '<failure message="assert False">boom</failure></testcase>'
        f'<testcase classname="test_z_canary_deadbeef" name="{canary}" time="0.001" />'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    verdict, passed, total, cases, reason = parse_and_verify_junit(
        good_xml, ["test_one", "TestGrp.test_two"], canary, include_cases=True
    )
    assert verdict == "OK" and reason is None
    assert (passed, total) == (1, 2)
    assert [c.name for c in cases] == ["test_one", "TestGrp.test_two"]
    assert [c.status for c in cases] == ["passed", "failed"]

    _, _, _, hidden_cases, _ = parse_and_verify_junit(
        good_xml, ["test_one", "TestGrp.test_two"], canary, include_cases=False
    )
    assert hidden_cases == []

    # Missing canary -> SANDBOX_ERROR
    no_canary = tmp_path / "no_canary.xml"
    no_canary.write_text(
        '<testsuite><testcase classname="t" name="test_one" time="0.0" /></testsuite>',
        encoding="utf-8",
    )
    v, _, _, _, _ = parse_and_verify_junit(no_canary, ["test_one"], canary, include_cases=True)
    assert v == "SANDBOX_ERROR"

    # Missing expected test without collection error -> SANDBOX_ERROR
    missing_test = tmp_path / "missing.xml"
    missing_test.write_text(
        f'<testsuite><testcase classname="t" name="{canary}" time="0.0" /></testsuite>',
        encoding="utf-8",
    )
    v, _, _, _, _ = parse_and_verify_junit(
        missing_test, ["test_one"], canary, include_cases=True
    )
    assert v == "SANDBOX_ERROR"

    # Collection error WITH passing canary -> OK (0/N) so ImportError doesn't mask student failure
    col_err = tmp_path / "collection_err.xml"
    col_err.write_text(
        "<testsuite>"
        '<testcase classname="" name="test_vis" time="0.0">'
        '<error message="collection failure">ImportError: cannot import solve</error></testcase>'
        f'<testcase classname="z" name="{canary}" time="0.001" />'
        "</testsuite>",
        encoding="utf-8",
    )
    v, passed, total, cases, _ = parse_and_verify_junit(
        col_err, ["test_one", "test_two"], canary, include_cases=True
    )
    assert v == "OK" and (passed, total) == (0, 2)
    assert len(cases) == 1 and cases[0].status == "error"

    # Symlink rejection
    sym_xml = tmp_path / "sym.xml"
    sym_xml.symlink_to(good_xml)
    v, _, _, _, _ = parse_and_verify_junit(
        sym_xml, ["test_one", "TestGrp.test_two"], canary, include_cases=True
    )
    assert v == "SANDBOX_ERROR"

    # FIFO rejection
    fifo_xml = tmp_path / "fifo.xml"
    os.mkfifo(fifo_xml)
    v, _, _, _, _ = parse_and_verify_junit(
        fifo_xml, ["test_one", "TestGrp.test_two"], canary, include_cases=True
    )
    assert v == "SANDBOX_ERROR"

    # DefusedXML entity expansion rejection
    xxe_xml = tmp_path / "xxe.xml"
    xxe_xml.write_text(
        '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
        "<testsuite><testcase name='&lol2;'/></testsuite>",
        encoding="utf-8",
    )
    v, _, _, _, _ = parse_and_verify_junit(xxe_xml, ["test_one"], canary, include_cases=True)
    assert v == "SANDBOX_ERROR"

    # Oversized XML rejection (> MAX_JUNIT_BYTES)
    big_xml = tmp_path / "big.xml"
    big_xml.write_bytes(b"a" * (MAX_JUNIT_BYTES + 10))
    v, _, _, _, _ = parse_and_verify_junit(big_xml, ["test_one"], canary, include_cases=True)
    assert v == "SANDBOX_ERROR"


def _extract_report_dir_from_cmd(cmd: list[str]) -> Path:
    for idx, tok in enumerate(cmd):
        if tok == "-v" and idx + 1 < len(cmd) and cmd[idx + 1].endswith(":/workspace/report:rw"):
            return Path(cmd[idx + 1].split(":", 1)[0])
    raise AssertionError("report volume flag not found")


def _extract_canary_from_cmd(cmd: list[str]) -> str:
    for idx, tok in enumerate(cmd):
        if tok == "-v" and idx + 1 < len(cmd) and cmd[idx + 1].endswith(":/workspace/tests:ro"):
            tdir = Path(cmd[idx + 1].split(":", 1)[0])
            cfile = next(tdir.glob("test_z_canary_*.py"))
            return "test_canary_" + cfile.stem.split("_")[-1]
    raise AssertionError("canary not found in staged tests")


def test_run_sandboxed_pytest_flags_timeout_oom_and_cleanup(tmp_path, monkeypatch):
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    (sub_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    _write_test(tests_dir, "test_vis.py", "def test_ok():\n    assert True\n")

    recorded_runs: list[list[str]] = []
    docker_calls: list[list[str]] = []

    def make_fake_popen(mode: str):
        def fake_popen(cmd, stdout=None, stderr=None, **kwargs):
            recorded_runs.append(list(cmd))
            report_dir = _extract_report_dir_from_cmd(cmd)
            canary = _extract_canary_from_cmd(cmd)
            if mode in ("ok", "oom"):
                (report_dir / "junit.xml").write_text(
                    "<testsuite>"
                    '<testcase classname="test_vis" name="test_ok" time="0.005" />'
                    f'<testcase classname="z" name="{canary}" time="0.001" />'
                    "</testsuite>",
                    encoding="utf-8",
                )
            elif mode == "flood":
                for i in range(101):
                    (report_dir / f"spam_{i}.txt").write_text("x", encoding="utf-8")
            proc = MagicMock()
            proc.stdout = io.BytesIO(b"pytest output\n")
            proc.stderr = io.BytesIO(b"")
            if mode == "timeout":
                proc.wait.side_effect = [subprocess.TimeoutExpired(cmd=cmd, timeout=5), 137]
                proc.returncode = 137
            else:
                proc.wait.return_value = 0 if mode == "ok" else 137
                proc.returncode = 0 if mode == "ok" else 137
            return proc

        return fake_popen

    def make_fake_subproc_run(oom_value: str):
        def fake_subproc_run(cmd, **kwargs):
            docker_calls.append(list(cmd))
            if len(cmd) >= 2 and cmd[1] == "inspect":
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout=oom_value + "\n", stderr=""
                )
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        return fake_subproc_run

    # 1) Normal run -> checks exact flags, no --rm, inspect before rm -f
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", make_fake_popen("ok"))
    monkeypatch.setattr(sandbox_mod.subprocess, "run", make_fake_subproc_run("false"))

    vis_res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True, owner="web"
    )
    assert isinstance(vis_res, VisibleSuiteResult)
    assert vis_res.verdict == "OK" and err is None
    assert (vis_res.passed, vis_res.total) == (1, 1)

    cmd = recorded_runs[-1]
    assert "--rm" not in cmd
    for required in (
        "--init",
        "--pull=never",
        "--log-driver=none",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--user",
        "1000:1000",
        "--memory=256m",
        "--memory-swap=256m",
        "--cpus=1.0",
        "--pids-limit=64",
        "fsize=10485760",
        "nofile=256:256",
        "--continue-on-collection-errors",
        "no:cacheprovider",
    ):
        assert required in cmd, f"missing flag {required} in {cmd}"
    assert docker_calls[0][1] == "inspect" and docker_calls[1][1:3] == ["rm", "-f"]

    # 2) OOMKilled detected via inspect before rm -f
    docker_calls.clear()
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", make_fake_popen("oom"))
    monkeypatch.setattr(sandbox_mod.subprocess, "run", make_fake_subproc_run("true"))
    hid_res, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=False
    )
    assert isinstance(hid_res, HiddenSuiteResult)
    assert hid_res.verdict == "OOM_KILLED"
    assert docker_calls[0][1] == "inspect" and docker_calls[1][1:3] == ["rm", "-f"]

    # 3) Timeout -> docker kill + docker rm -f -> TIMEOUT
    docker_calls.clear()
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", make_fake_popen("timeout"))
    monkeypatch.setattr(sandbox_mod.subprocess, "run", make_fake_subproc_run("false"))
    t_res, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
    )
    assert t_res.verdict == "TIMEOUT"
    assert any(c[1] == "kill" for c in docker_calls)
    assert any(c[1:3] == ["rm", "-f"] for c in docker_calls)

    # 4) Report directory flood (> 100 files) -> SANDBOX_ERROR + rm -f
    docker_calls.clear()
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", make_fake_popen("flood"))
    f_res, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert f_res.verdict == "SANDBOX_ERROR"
    assert any(c[1:3] == ["rm", "-f"] for c in docker_calls)

    # 5) Invalid tests (0 tests) -> INFRA_ERROR before calling Docker
    popen_mock = MagicMock()
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", popen_mock)
    bad_tests = tmp_path / "bad_tests"
    _write_test(bad_tests, "test_empty.py", "x = 1\n")
    inf_res, _ = run_sandboxed_pytest(
        sub_dir, bad_tests, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert inf_res.verdict == "INFRA_ERROR"
    popen_mock.assert_not_called()


def test_docker_health_and_cleanup_orphan_containers(monkeypatch):
    def fake_run(cmd, **kwargs):
        if cmd[1] == "info":
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="2\n", stderr="")
        if cmd[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="[]", stderr="")
        if cmd[1] == "ps":
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout="cid_1\ncid_2\n", stderr=""
            )
        if cmd[1:3] == ["rm", "-f"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        raise AssertionError(f"unexpected cmd {cmd}")

    monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run)
    health = check_docker_health("docker", "pygrader-cs1:latest")
    assert health.available is True
    assert health.image_present is True
    assert health.cgroup_version == "2"

    removed = cleanup_orphan_containers("docker", owner="web")
    assert removed == 2


def test_report_dir_rejects_unreadable_subdir(tmp_path):
    report_dir = tmp_path / "report"
    locked_dir = report_dir / "locked"
    locked_dir.mkdir(parents=True)
    (locked_dir / "hidden.txt").write_text("hidden", encoding="utf-8")
    os.chmod(locked_dir, 0o000)
    try:
        err = sandbox_mod._check_report_dir_limits(report_dir)
    finally:
        os.chmod(locked_dir, 0o755)

    assert err is not None
    assert "locked" in err or "unreadable" in err.lower()


@pytest.mark.integration
def test_docker_log_driver_none_smoke(tmp_path):
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    os.chmod(sub_dir, 0o755)
    sol = sub_dir / "solution.py"
    sol.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    os.chmod(sol, 0o644)

    tests_dir = tmp_path / "tests"
    _write_test(
        tests_dir,
        "test_visible.py",
        "from solution import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    )

    res, err = run_sandboxed_pytest(
        sub_dir,
        tests_dir,
        TaskLimits(timeout_s=10, memory_mb=256),
        "pygrader-cs1:latest",
        include_cases=True,
        owner="pytest-smoke",
    )
    assert isinstance(res, VisibleSuiteResult)
    assert err is None
    assert res.verdict == "OK"
    assert (res.passed, res.total) == (1, 1)
    assert len(res.cases) == 1 and res.cases[0].status == "passed"

    ps = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "label=pygrader.owner=pytest-smoke"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ps.stdout.strip() == ""
