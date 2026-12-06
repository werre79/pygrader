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
                proc.returncode = None
                proc.poll.side_effect = lambda: proc.returncode
                proc.wait.side_effect = lambda timeout=None: proc.returncode if proc.returncode is not None else 137
            else:
                proc.returncode = 0 if mode == "ok" else 137
                proc.poll.return_value = proc.returncode
                proc.wait.return_value = proc.returncode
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
        sandbox_mod.SANDBOX_USER,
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
    fake_t = {"now": 100.0}
    with monkeypatch.context() as mp:
        mp.setattr(sandbox_mod.time, "monotonic", lambda: fake_t["now"])
        mp.setattr(sandbox_mod.time, "sleep", lambda s: fake_t.__setitem__("now", fake_t["now"] + s))
        mp.setattr(sandbox_mod.subprocess, "Popen", make_fake_popen("timeout"))
        # The wall-clock limit starts once inspect reports the container as started.
        mp.setattr(
            sandbox_mod.subprocess, "run", make_fake_subproc_run("false|running||2026-12-06T10:00:00Z")
        )
        t_res, _ = run_sandboxed_pytest(
            sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
        )
    assert t_res.verdict == "TIMEOUT"
    assert any(c[1] == "kill" for c in docker_calls)
    assert any(c[1:3] == ["rm", "-f"] for c in docker_calls)

    # 4) Report directory flood (> 100 files) -> SANDBOX_ERROR + rm -f
    docker_calls.clear()
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", make_fake_popen("flood"))
    monkeypatch.setattr(sandbox_mod.subprocess, "run", make_fake_subproc_run("false"))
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


def test_sandbox_uid_differs_from_host_user_and_root():
    assert sandbox_mod.SANDBOX_UID == 10001
    assert sandbox_mod.SANDBOX_USER == "10001:10001"
    assert sandbox_mod.SANDBOX_UID not in (0, os.getuid())
    dockerfile = Path(__file__).resolve().parents[1] / "docker" / "cs1.Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    assert "GRADER_UID=10001" in text and "USER ${GRADER_UID}:${GRADER_UID}" in text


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


def test_live_watchdog_kills_active_run_and_recovers_chmod000(tmp_path, monkeypatch):
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    (sub_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    _write_test(tests_dir, "test_vis.py", "def test_ok():\n    assert True\n")

    docker_calls: list[list[str]] = []
    recorded_cmds: list[list[str]] = []
    created_tmp_roots: list[Path] = []

    class _ActiveReportFloodProc:
        def __init__(self, report_dir: Path, canary: str, mode: str) -> None:
            self.report_dir = report_dir
            self.canary = canary
            self.mode = mode
            self.returncode: int | None = None
            self._polls = 0
            if mode in ("exit_126", "exit_127"):
                self.stdout = io.BytesIO(b"")
                self.stderr = io.BytesIO(
                    b"[FATAL tini (7)] exec pytest failed: No such file or directory\n"
                )
            else:
                self.stdout = io.BytesIO(b"A" * (260 * 1024))
                self.stderr = io.BytesIO(b"")

        def poll(self):
            self._polls += 1
            if self.mode == "active_flood" and self._polls == 1:
                for i in range(105):
                    (self.report_dir / f"flood_{i}.txt").write_text("x", encoding="utf-8")
            elif self.mode == "chmod000" and self._polls == 1:
                locked = self.report_dir / "locked_subdir"
                locked.mkdir(exist_ok=True)
                (locked / "secret.txt").write_text("x", encoding="utf-8")
                os.chmod(locked, 0o000)
            elif self.mode == "stream_ok":
                (self.report_dir / "junit.xml").write_text(
                    "<testsuite>"
                    '<testcase classname="test_vis" name="test_ok" time="0.002" />'
                    f'<testcase classname="z" name="{self.canary}" time="0.001" />'
                    "</testsuite>",
                    encoding="utf-8",
                )
                self.returncode = 0
                return 0
            elif self.mode in ("exit_137_no_oom", "exit_126", "exit_127"):
                self.returncode = 137 if self.mode == "exit_137_no_oom" else int(self.mode.split("_")[1])
                return self.returncode
            return self.returncode

        def wait(self, timeout=None):
            if self.returncode is None:
                self.returncode = 137
            return self.returncode

        def kill(self):
            self.returncode = 137

    active_procs: list[_ActiveReportFloodProc] = []

    def fake_popen(cmd, stdout=None, stderr=None, **kwargs):
        recorded_cmds.append(list(cmd))
        report_dir = _extract_report_dir_from_cmd(cmd)
        created_tmp_roots.append(report_dir.parent)
        canary = _extract_canary_from_cmd(cmd)
        proc = _ActiveReportFloodProc(report_dir, canary, fake_popen.mode)
        active_procs.append(proc)
        return proc

    fake_popen.mode = "stream_ok"

    def fake_run(cmd, **kwargs):
        docker_calls.append(list(cmd))
        if len(cmd) >= 2 and cmd[1] == "kill" and active_procs:
            active_procs[-1].returncode = 137
        if len(cmd) >= 2 and cmd[1] == "inspect":
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="false\n", stderr="")
        if len(cmd) >= 2 and cmd[1] == "run" and "--version" in cmd:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=127,
                stdout="",
                stderr="[FATAL tini (7)] exec pytest failed: No such file or directory\n",
            )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run)

    # 1) Verify -e HOME=/tmp, /workspace/submission, -w /workspace, and 64 KiB stream cap
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=3), "pygrader-cs1:latest", include_cases=True
    )
    assert res.verdict == "OK" and err is None
    cmd = recorded_cmds[-1]
    assert "-e" in cmd and "HOME=/tmp" in cmd
    assert "PYTHONPATH=/workspace/submission" in cmd
    assert "-w" in cmd and cmd[cmd.index("-w") + 1] == "/workspace"
    assert any(tok.endswith(":/workspace/submission:ro") for tok in cmd)

    # 2) Live watchdog kills active run when >100 files appear BEFORE exit -> SANDBOX_ERROR
    docker_calls.clear()
    fake_popen.mode = "active_flood"
    flood_res, flood_err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
    )
    assert flood_res.verdict == "SANDBOX_ERROR"
    assert flood_err is not None and "100" in flood_err
    assert any(c[1] == "kill" for c in docker_calls)
    assert not created_tmp_roots[-1].exists()

    # 3) Live watchdog kills active run on chmod 000 subdir AND cleans up temp dir cleanly
    docker_calls.clear()
    fake_popen.mode = "chmod000"
    chmod_res, chmod_err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
    )
    assert chmod_res.verdict == "SANDBOX_ERROR"
    assert chmod_err is not None and "locked_subdir" in chmod_err
    assert any(c[1] == "kill" for c in docker_calls)
    assert not created_tmp_roots[-1].exists()

    # 4) Exit 137 with OOMKilled=false and missing junit.xml -> SANDBOX_ERROR (not OOM_KILLED)
    fake_popen.mode = "exit_137_no_oom"
    r137, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
    )
    assert r137.verdict == "SANDBOX_ERROR"

    # 5) Exit 126/127 without junit.xml -> INFRA_ERROR
    for bad_mode in ("exit_126", "exit_127"):
        fake_popen.mode = bad_mode
        r_inf, _ = run_sandboxed_pytest(
            sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
        )
        assert r_inf.verdict == "INFRA_ERROR"


def test_timeout_uses_timeout_plus_two_seconds_margin_after_container_start(tmp_path, monkeypatch):
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    (sub_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    _write_test(tests_dir, "test_vis.py", "def test_ok():\n    assert True\n")

    class _HangingProc:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode if self.returncode is not None else 137

        def kill(self):
            self.returncode = 137

    fake_clock = {"t": 100.0}
    sleep_calls: list[float] = []

    def fake_monotonic() -> float:
        return fake_clock["t"]

    def fake_sleep(sec: float) -> None:
        sleep_calls.append(sec)
        fake_clock["t"] += sec

    monkeypatch.setattr(sandbox_mod.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(sandbox_mod.time, "sleep", fake_sleep)
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", lambda *a, **kw: _HangingProc())
    monkeypatch.setattr(
        sandbox_mod.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="false|running||2026-12-06T10:00:00Z\n", stderr=""
        ),
    )

    res, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=3), "pygrader-cs1:latest", include_cases=True
    )
    assert res.verdict == "TIMEOUT"
    # Container is started at the first poll: deadline = timeout_s + TIMEOUT_MARGIN_S = 5.0 s
    assert sum(sleep_calls) >= 5.0


def test_cleanup_dir_uses_docker_fallback_when_host_chmod_fails(tmp_path, monkeypatch):
    locked = tmp_path / "locked_uid"
    report = locked / "report"
    target = report / "nested"
    target.mkdir(parents=True)
    (target / "f.txt").write_text("x", encoding="utf-8")

    docker_cmds: list[list[str]] = []
    real_rmtree = sandbox_mod.shutil.rmtree
    calls = {"count": 0}

    def flaky_rmtree(path, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] <= 4:
            raise PermissionError(13, "Permission denied", str(target))
        return real_rmtree(path, *args, **kwargs)

    def fake_run(cmd, **kwargs):
        docker_cmds.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(sandbox_mod.shutil, "rmtree", flaky_rmtree)
    monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run)

    sandbox_mod._cleanup_temp_dir(locked, "docker", "pygrader-cs1:latest")
    assert not locked.exists()
    assert any(
        cmd[:3] == ["docker", "run", "--rm"]
        and "--pull=never" in cmd
        and "--log-driver=none" in cmd
        and sandbox_mod.SANDBOX_USER in cmd
        and "--memory=64m" in cmd
        and "--pids-limit=16" in cmd
        and any("chmod -R u+rwx" in part and "-delete" in part for part in cmd)
        for cmd in docker_cmds
    )


def test_student_os_exit_125_126_127_junit_inf_time_hidden_privacy_and_dir_flood(
    tmp_path, monkeypatch
):
    # 1) Empty directory flood (> MAX_REPORT_FILES) must fail report dir limits
    flood_dir = tmp_path / "dir_flood"
    flood_dir.mkdir()
    for i in range(101):
        (flood_dir / f"empty_dir_{i}").mkdir()
    dir_err = sandbox_mod._check_report_dir_limits(flood_dir)
    assert dir_err is not None

    # 2) time="inf" / "nan" / "1e400" must not raise OverflowError
    canary = "test_canary_deadbeef"
    inf_xml = tmp_path / "inf.xml"
    inf_xml.write_text(
        "<testsuite>"
        '<testcase classname="test_vis" name="test_one" time="inf" />'
        '<testcase classname="test_vis" name="test_two" time="nan" />'
        '<testcase classname="test_vis" name="test_three" time="1e400" />'
        f'<testcase classname="z" name="{canary}" time="0.001" />'
        "</testsuite>",
        encoding="utf-8",
    )
    v, passed, total, cases, reason = parse_and_verify_junit(
        inf_xml, ["test_one", "test_two", "test_three"], canary, include_cases=True
    )
    assert v == "OK" and reason is None
    assert (passed, total) == (3, 3)
    assert [c.duration_ms for c in cases] == [0, 0, 0]

    # 3) Hidden suite must not leak unexpected testcase names in reason
    hidden_unexpected = tmp_path / "hidden_unexpected.xml"
    hidden_unexpected.write_text(
        "<testsuite>"
        '<testcase classname="test_hidden" name="secret_case_name" time="0.001" />'
        f'<testcase classname="z" name="{canary}" time="0.001" />'
        "</testsuite>",
        encoding="utf-8",
    )
    v_hid, _, _, _, r_hid = parse_and_verify_junit(
        hidden_unexpected, ["test_one"], canary, include_cases=False
    )
    assert v_hid == "SANDBOX_ERROR"
    assert r_hid is not None
    assert "secret_case_name" not in r_hid
    assert "test_hidden" not in r_hid

    # 4) Student os._exit(125/126/127) vs real Docker runtime 125/126/127 failure
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    (sub_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    _write_test(tests_dir, "test_vis.py", "def test_ok():\n    assert True\n")

    scenario = {"kind": "student_126"}

    class _MockExitProc:
        def __init__(self, rc: int, out: bytes, err: bytes) -> None:
            self.returncode = rc
            self.stdout = io.BytesIO(out)
            self.stderr = io.BytesIO(err)

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            pass

    def fake_popen(cmd, **kwargs):
        kind = scenario["kind"]
        if kind == "student_125":
            return _MockExitProc(125, b"=== test session starts ===\n", b"LEAK_SECRET\n")
        if kind == "student_126":
            return _MockExitProc(126, b"=== test session starts ===\n", b"LEAK_SECRET\n")
        if kind == "student_127":
            return _MockExitProc(127, b"=== test session starts ===\n", b"LEAK_SECRET\n")
        if kind in ("spoof_tini_126", "real_tini_126"):
            return _MockExitProc(126, b"", b"[FATAL tini (7)] exec pytest failed: LEAK_SPOOF\n")
        if kind == "docker_125":
            return _MockExitProc(125, b"", b"docker: Error response from daemon: No such image\n")
        return _MockExitProc(127, b"", b"docker: OCI runtime create failed\n")

    def fake_run(cmd, **kwargs):
        if len(cmd) >= 2 and cmd[1] == "run" and "--version" in cmd:
            if scenario["kind"] == "spoof_tini_126":
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="pytest 9.2.0\n", stderr="")
            return subprocess.CompletedProcess(
                args=cmd, returncode=127, stdout="", stderr="[FATAL tini (7)] exec pytest failed\n"
            )
        if len(cmd) >= 2 and cmd[1] == "inspect":
            kind = scenario["kind"]
            if kind in ("student_125", "student_126", "student_127", "spoof_tini_126", "real_tini_126"):
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout="false|exited||2026-12-03T21:00:00Z\n",
                    stderr="",
                )
            if kind == "docker_125":
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout="", stderr="No such object"
                )
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="false|created|exec pytest failed|0001-01-01T00:00:00Z\n",
                stderr="",
            )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run)

    for code_kind in ("student_125", "student_126", "student_127", "spoof_tini_126"):
        scenario["kind"] = code_kind
        res, err = run_sandboxed_pytest(
            sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=False
        )
        assert res.verdict == "SANDBOX_ERROR"
        assert err is not None and "LEAK_SECRET" not in err and "LEAK_SPOOF" not in err

    for infra_kind in ("docker_125", "docker_127", "real_tini_126"):
        scenario["kind"] = infra_kind
        res, err = run_sandboxed_pytest(
            sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
        )
        assert res.verdict == "INFRA_ERROR"

    from pygrader.utils import sanitize_display_filename

    assert sanitize_display_filename("evil\r\nname.py", "fallback.py") == "evilname.py"
    assert sanitize_display_filename("\n\t", "fallback.py") == "fallback.py"



@pytest.mark.integration
def test_container_runs_as_dedicated_non_host_uid(tmp_path):
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    os.chmod(sub_dir, 0o755)
    sol = sub_dir / "solution.py"
    sol.write_text("x = 1\n", encoding="utf-8")
    os.chmod(sol, 0o644)
    tests_dir = tmp_path / "tests"
    _write_test(
        tests_dir,
        "test_uid.py",
        "import os\n\n"
        "def test_uid():\n"
        f"    assert os.getuid() == 10001 and os.getgid() == 10001\n"
        f"    assert os.getuid() != {os.getuid()}\n",
    )
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert err is None and res.verdict == "OK"
    assert (res.passed, res.total) == (1, 1)


def _timeout_on_docker_run(calls: list[list[str]]):
    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 5))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    return fake_run


def _assert_managed_limited_helper(run_cmd: list[str], owner: str) -> str:
    for flag in (
        "pygrader.managed=1",
        f"pygrader.owner={owner}",
        "--read-only",
        "--network=none",
        "--cap-drop=ALL",
        "--memory=64m",
        "--pids-limit=16",
        sandbox_mod.SANDBOX_USER,
    ):
        assert flag in run_cmd, f"missing {flag} in {run_cmd}"
    name = run_cmd[run_cmd.index("--name") + 1]
    assert name.startswith("pygrader_")
    return name


def test_probe_helper_container_is_labeled_limited_and_removed_on_timeout(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(sandbox_mod.subprocess, "run", _timeout_on_docker_run(calls))

    assert sandbox_mod._probe_image_pytest("docker", "pygrader-cs1:latest", owner="web") is False
    name = _assert_managed_limited_helper(calls[0], "web")
    assert calls[-1] == ["docker", "rm", "-f", name]


def test_cleanup_helper_container_is_labeled_limited_and_removed_on_timeout(tmp_path, monkeypatch):
    locked = tmp_path / "locked"
    (locked / "report").mkdir(parents=True)
    calls: list[list[str]] = []
    real_rmtree = sandbox_mod.shutil.rmtree
    attempts = {"n": 0}

    def flaky_rmtree(path, *args, **kwargs):
        attempts["n"] += 1
        if attempts["n"] <= 4:
            raise PermissionError(13, "Permission denied", str(path))
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(sandbox_mod.shutil, "rmtree", flaky_rmtree)
    monkeypatch.setattr(sandbox_mod.subprocess, "run", _timeout_on_docker_run(calls))

    sandbox_mod._cleanup_temp_dir(locked, "docker", "pygrader-cs1:latest", owner="cli")
    run_cmd = next(c for c in calls if c[1] == "run")
    name = _assert_managed_limited_helper(run_cmd, "cli")
    assert ["docker", "rm", "-f", name] in calls
    assert not locked.exists()


def test_sandbox_workdir_is_private_to_host_user_while_container_runs(tmp_path, monkeypatch):
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    (sub_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    _write_test(tests_dir, "test_vis.py", "def test_ok():\n    assert True\n")
    modes: dict[str, int] = {}

    def fake_popen(cmd, stdout=None, stderr=None, **kwargs):
        report_dir = _extract_report_dir_from_cmd(cmd)
        modes["workdir"] = stat.S_IMODE(os.stat(report_dir.parent).st_mode)
        modes["report"] = stat.S_IMODE(os.stat(report_dir).st_mode)
        canary = _extract_canary_from_cmd(cmd)
        (report_dir / "junit.xml").write_text(
            '<testsuite><testcase classname="test_vis" name="test_ok" time="0.001" />'
            f'<testcase classname="z" name="{canary}" time="0.001" /></testsuite>',
            encoding="utf-8",
        )
        proc = MagicMock()
        proc.stdout = io.BytesIO(b"")
        proc.stderr = io.BytesIO(b"")
        proc.returncode = 0
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        return proc

    def fake_run(cmd, **kwargs):
        out = "false|exited||2026-12-06T10:00:00Z\n" if cmd[1] == "inspect" else ""
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run)
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert err is None and res.verdict == "OK"
    # Other host users cannot reach staged hidden tests or plant a junit.xml.
    assert modes["workdir"] == 0o700
    assert modes["report"] == 0o777


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _install_watchdog_fakes(monkeypatch, tmp_path, *, start_at, finish_at):
    """Fake Docker: the container starts at ``start_at`` (None = never) and exits at ``finish_at``."""
    clock = _FakeClock()
    kills: list[str] = []

    class _Proc:
        stdout = io.BytesIO(b"")
        stderr = io.BytesIO(b"")

        def poll(self):
            if kills or (finish_at is not None and clock.now >= finish_at):
                return 137 if kills else 0
            return None

        def wait(self, timeout=None):
            return self.poll() if self.poll() is not None else 0

        def kill(self):
            kills.append("proc")

    def fake_inspect(_bin, _name):
        started = start_at is not None and clock.now >= start_at
        return sandbox_mod._ContainerState(
            inspect_ok=True,
            has_state_details=True,
            status="running" if started else "created",
            started_at="2026-12-06T10:00:00Z" if started else "0001-01-01T00:00:00Z",
        )

    monkeypatch.setattr(sandbox_mod, "time", clock)
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", lambda *_a, **_kw: _Proc())
    monkeypatch.setattr(sandbox_mod, "_inspect_container_state", fake_inspect)
    monkeypatch.setattr(sandbox_mod, "_kill_container", lambda _b, name: kills.append(name))
    monkeypatch.setattr(sandbox_mod, "_force_remove_container", lambda *_a: None)
    monkeypatch.setattr(sandbox_mod, "_check_report_dir_limits", lambda _d: None)
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    return clock, kills, report_dir


def _run_watchdog(report_dir, timeout_s=3):
    return sandbox_mod._run_container_with_watchdog(
        ["docker", "run"],
        docker_bin="docker",
        container_name="pygrader_cli_x",
        report_dir=report_dir,
        timeout_s=timeout_s,
    )


def test_watchdog_does_not_charge_slow_container_start_to_the_student(monkeypatch, tmp_path):
    # Cold Docker: container needs 10 s to start, then the tests run 4 s (< 3 s + margin).
    _clock, kills, report_dir = _install_watchdog_fakes(
        monkeypatch, tmp_path, start_at=10.0, finish_at=14.0
    )
    outcome = _run_watchdog(report_dir, timeout_s=3)
    assert not isinstance(outcome, str)
    assert outcome.timed_out is False
    assert outcome.returncode == 0
    assert kills == []


def test_watchdog_times_out_relative_to_container_start(monkeypatch, tmp_path):
    clock, kills, report_dir = _install_watchdog_fakes(
        monkeypatch, tmp_path, start_at=10.0, finish_at=None
    )
    outcome = _run_watchdog(report_dir, timeout_s=3)
    assert not isinstance(outcome, str)
    assert outcome.timed_out is True
    assert kills[0] == "pygrader_cli_x"
    assert 10.0 + 3 <= clock.now <= 10.0 + 3 + sandbox_mod.TIMEOUT_MARGIN_S + 1.0


def test_watchdog_reports_infra_error_when_container_never_starts(monkeypatch, tmp_path):
    clock, kills, report_dir = _install_watchdog_fakes(
        monkeypatch, tmp_path, start_at=None, finish_at=None
    )
    outcome = _run_watchdog(report_dir, timeout_s=3)
    assert isinstance(outcome, str)
    assert "did not start" in outcome
    assert kills[0] == "pygrader_cli_x"
    assert clock.now >= sandbox_mod.CONTAINER_START_GRACE_S


@pytest.mark.parametrize(
    ("filename", "code", "reason"),
    [
        (
            "conftest.py",
            "import pytest\n\n@pytest.fixture(params=[1, 2])\ndef n(request):\n    return request.param\n",
            "Parametrized fixtures",
        ),
        (
            "test_gen.py",
            "def pytest_generate_tests(metafunc):\n    pass\n\ndef test_a():\n    assert True\n",
            "pytest_generate_tests",
        ),
        (
            "test_inherit.py",
            (
                "class TestBase:\n    def test_a(self):\n        assert True\n\n"
                "class TestChild(TestBase):\n    def test_b(self):\n        assert True\n"
            ),
            "inherit",
        ),
        (
            "test_mixin.py",
            "from helpers import Mixin\n\nclass TestX(Mixin):\n    def test_b(self):\n        assert True\n",
            "inherit",
        ),
        (
            "test_nested.py",
            "class TestOuter:\n    class TestInner:\n        def test_a(self):\n            assert True\n",
            "nested",
        ),
    ],
    ids=["fixture-params", "generate-tests", "inherited-class", "mixin-base", "nested-class"],
)
def test_discover_rejects_tests_it_cannot_enumerate_statically(tmp_path, filename, code, reason):
    tests_dir = tmp_path / "tests"
    _write_test(tests_dir, "test_plain.py", "def test_ok():\n    assert True\n")
    _write_test(tests_dir, filename, code)
    with pytest.raises(ValueError, match=reason):
        discover_expected_test_names(tests_dir)


def test_discover_allows_plain_and_unittest_test_classes(tmp_path):
    tests_dir = tmp_path / "tests"
    _write_test(
        tests_dir,
        "test_classes.py",
        "import unittest\nimport pytest\n\n"
        "@pytest.fixture\ndef value():\n    return 1\n\n"
        "class TestPlain(object):\n    def test_a(self, value):\n        assert value\n\n"
        "class TestUnit(unittest.TestCase):\n    def test_b(self):\n        self.assertTrue(True)\n\n"
        "class TestBare:\n    class Helper:\n        pass\n\n    def test_c(self):\n        assert True\n",
    )
    assert discover_expected_test_names(tests_dir) == [
        "TestPlain.test_a",
        "TestUnit.test_b",
        "TestBare.test_c",
    ]
