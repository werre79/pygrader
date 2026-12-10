import io
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from sandbox_fakes import (
    TINI_EXEC_FAILED,
    FakeClock,
    FakeProc,
    RunCtx,
    write_channel,
    write_junit,
    write_report,
)

import pygrader.sandbox as sandbox_mod
from pygrader.junit_report import (
    MAX_JUNIT_BYTES,
    check_report_dir_limits,
    parse_and_verify_junit,
)
from pygrader.models import HiddenSuiteResult, TaskLimits, VisibleSuiteResult
from pygrader.sandbox import (
    check_docker_health,
    cleanup_orphan_containers,
    cleanup_orphan_run_dirs,
    run_sandboxed_pytest,
)
from pygrader.suite_discovery import (
    discover_expected_test_names,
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


def _ok_junit(ctx: RunCtx) -> FakeProc:
    write_report(ctx, [("test_vis", "test_ok")])
    return FakeProc(0, stdout=b"pytest output\n")


def test_run_sandboxed_pytest_uses_hardened_docker_flags(staged_task, fake_docker):
    sub_dir, tests_dir = staged_task
    fake_docker.behavior = _ok_junit

    vis_res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True, owner="web"
    )
    assert isinstance(vis_res, VisibleSuiteResult)
    assert vis_res.verdict == "OK" and err is None
    assert (vis_res.passed, vis_res.total) == (1, 1)

    cmd = fake_docker.popen_cmds[-1]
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
    # Inspect (exit state, OOM flag) must happen before rm -f deletes the metadata (hence no --rm).
    assert fake_docker.verbs()[-2:] == ["inspect", "rm"]
    assert fake_docker.run_cmds[-1][1:3] == ["rm", "-f"]


def test_docker_cmd_wires_the_trusted_report_channel(staged_task, fake_docker):
    sub_dir, tests_dir = staged_task
    fake_docker.behavior = _ok_junit
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert res.verdict == "OK" and err is None
    cmd = fake_docker.popen_cmds[-1]
    # The plugin is loaded and the channel is a separate mount from the report dir.
    assert cmd[cmd.index("-p") + 1 : cmd.index("-p") + 2] or "pygrader_report_channel" in cmd
    assert "pygrader_report_channel" in cmd
    assert any(tok.endswith(":/workspace/channel:rw") for tok in cmd)
    assert any(tok.startswith("PYGRADER_CHANNEL_TOKEN=") for tok in cmd)
    # The channel must not live under the student-writable report dir.
    channel_mount = next(tok for tok in cmd if tok.endswith(":/workspace/channel:rw"))
    report_mount = next(tok for tok in cmd if tok.endswith(":/workspace/report:rw"))
    assert channel_mount.split(":", 1)[0] != report_mount.split(":", 1)[0]


def test_atexit_forged_junit_but_honest_channel_is_sandbox_error(staged_task, fake_docker):
    # Reproduces the crash-test exploit at the sandbox seam: the student rewrites junit.xml to
    # mark a failing test passed, but the trusted live stream already recorded the failure.
    sub_dir, tests_dir = staged_task

    def forge(ctx: RunCtx) -> FakeProc:
        # junit.xml: both tests "passed" (forged); channel: test_two really failed.
        write_report(ctx, [("test_vis", "test_ok")], failures=frozenset())
        write_junit(ctx.report_dir, ctx.canary, [("test_vis", "test_ok"), ("test_vis", "test_two")])
        write_channel(
            ctx.channel_dir,
            ctx.token,
            [("test_vis", "test_ok", "passed"), ("test_vis", "test_two", "failed")],
            ctx.canary,
        )
        return FakeProc(0)

    fake_docker.behavior = forge
    # The staged suite has one real test; align expectations by staging a second test file.
    (tests_dir / "test_more.py").write_text("def test_two():\n    assert True\n", encoding="utf-8")
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert res.verdict == "SANDBOX_ERROR"
    assert err is not None


def test_channel_duplicate_case_injection_is_sandbox_error(staged_task, fake_docker):
    sub_dir, tests_dir = staged_task

    def dup(ctx: RunCtx) -> FakeProc:
        write_junit(ctx.report_dir, ctx.canary, [("test_vis", "test_ok")])
        write_channel(
            ctx.channel_dir,
            ctx.token,
            [("test_vis", "test_ok", "passed")],
            ctx.canary,
            extra_lines=(f"CASE|{ctx.token}|test_vis.py::test_ok|passed",),
        )
        return FakeProc(0)

    fake_docker.behavior = dup
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert res.verdict == "SANDBOX_ERROR"
    assert err is not None


def test_missing_channel_stream_is_sandbox_error(staged_task, fake_docker):
    # An image without the plugin writes a valid junit.xml but never opens the channel.
    sub_dir, tests_dir = staged_task

    def no_channel(ctx: RunCtx) -> FakeProc:
        write_junit(ctx.report_dir, ctx.canary, [("test_vis", "test_ok")])
        return FakeProc(0)

    fake_docker.behavior = no_channel
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert res.verdict == "SANDBOX_ERROR"
    assert err is not None


def test_honest_failures_agree_between_channel_and_file(staged_task, fake_docker):
    sub_dir, tests_dir = staged_task
    (tests_dir / "test_more.py").write_text("def test_two():\n    assert True\n", encoding="utf-8")

    def honest(ctx: RunCtx) -> FakeProc:
        # Both channel and junit report test_two as failed: honest partial, no tamper verdict.
        (ctx.report_dir / "junit.xml").write_text(
            "<testsuite>"
            '<testcase classname="test_vis" name="test_ok" time="0.002" />'
            '<testcase classname="test_more" name="test_two" time="0.002">'
            '<failure message="boom">boom</failure></testcase>'
            f'<testcase classname="z" name="{ctx.canary}" time="0.001" />'
            "</testsuite>",
            encoding="utf-8",
        )
        write_channel(
            ctx.channel_dir,
            ctx.token,
            [("test_vis", "test_ok", "passed"), ("test_more", "test_two", "failed")],
            ctx.canary,
        )
        return FakeProc(0)

    fake_docker.behavior = honest
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert res.verdict == "OK" and err is None
    assert (res.passed, res.total) == (1, 2)


def test_run_sandboxed_pytest_sets_home_workdir_pythonpath_and_readonly_submission(
    staged_task, fake_docker
):
    sub_dir, tests_dir = staged_task
    fake_docker.behavior = _ok_junit
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=3), "pygrader-cs1:latest", include_cases=True
    )
    assert res.verdict == "OK" and err is None
    cmd = fake_docker.popen_cmds[-1]
    assert "-e" in cmd and "HOME=/tmp" in cmd
    assert "PYTHONPATH=/workspace/submission" in cmd
    assert "-w" in cmd and cmd[cmd.index("-w") + 1] == "/workspace"
    assert any(tok.endswith(":/workspace/submission:ro") for tok in cmd)


def test_run_sandboxed_pytest_detects_oom_kill_via_inspect(staged_task, fake_docker):
    sub_dir, tests_dir = staged_task

    def oom(ctx: RunCtx) -> FakeProc:
        write_junit(ctx.report_dir, ctx.canary, [("test_vis", "test_ok")])
        return FakeProc(137)

    fake_docker.behavior = oom
    fake_docker.inspect_stdout = "true"
    hid_res, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=False
    )
    assert isinstance(hid_res, HiddenSuiteResult)
    assert hid_res.verdict == "OOM_KILLED"
    assert fake_docker.verbs()[-2:] == ["inspect", "rm"]


def test_run_sandboxed_pytest_kills_and_removes_container_on_timeout(
    staged_task, fake_docker, fake_clock
):
    sub_dir, tests_dir = staged_task
    fake_docker.behavior = lambda _ctx: FakeProc(None)  # never exits on its own
    t_res, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
    )
    assert t_res.verdict == "TIMEOUT"
    assert "kill" in fake_docker.verbs()
    assert any(c[1:3] == ["rm", "-f"] for c in fake_docker.run_cmds)


def test_timeout_deadline_is_timeout_plus_margin_after_container_start(
    staged_task, fake_docker, fake_clock
):
    sub_dir, tests_dir = staged_task
    fake_docker.behavior = lambda _ctx: FakeProc(None)
    res, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=3), "pygrader-cs1:latest", include_cases=True
    )
    assert res.verdict == "TIMEOUT"
    # Container is started at the first poll: deadline = timeout_s + TIMEOUT_MARGIN_S = 5.0 s
    assert sum(fake_clock.slept) >= 3 + sandbox_mod.TIMEOUT_MARGIN_S


def test_report_dir_file_flood_after_exit_is_sandbox_error(staged_task, fake_docker):
    sub_dir, tests_dir = staged_task

    def flood(ctx: RunCtx) -> FakeProc:
        for i in range(101):
            (ctx.report_dir / f"spam_{i}.txt").write_text("x", encoding="utf-8")
        return FakeProc(137)

    fake_docker.behavior = flood
    f_res, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert f_res.verdict == "SANDBOX_ERROR"
    assert any(c[1:3] == ["rm", "-f"] for c in fake_docker.run_cmds)


def test_suite_without_tests_is_infra_error_before_docker(tmp_path, staged_task, fake_docker):
    sub_dir, _ = staged_task
    bad_tests = tmp_path / "bad_tests"
    _write_test(bad_tests, "test_empty.py", "x = 1\n")
    inf_res, _ = run_sandboxed_pytest(
        sub_dir, bad_tests, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert inf_res.verdict == "INFRA_ERROR"
    assert fake_docker.popen_cmds == []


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
        err = check_report_dir_limits(report_dir)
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


def test_live_watchdog_kills_run_when_report_dir_floods_before_exit(staged_task, fake_docker):
    sub_dir, tests_dir = staged_task

    def flood_on_first_poll(ctx: RunCtx) -> FakeProc:
        def on_poll(_proc: FakeProc, polls: int) -> None:
            if polls == 1:
                for i in range(105):
                    (ctx.report_dir / f"flood_{i}.txt").write_text("x", encoding="utf-8")

        return FakeProc(None, stdout=b"A" * (260 * 1024), on_poll=on_poll)

    fake_docker.behavior = flood_on_first_poll
    flood_res, flood_err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
    )
    assert flood_res.verdict == "SANDBOX_ERROR"
    assert flood_err is not None and "100" in flood_err
    assert "kill" in fake_docker.verbs()
    assert not fake_docker.report_dirs[-1].parent.exists()


def test_live_watchdog_kills_run_on_chmod000_subdir_and_cleans_up(staged_task, fake_docker):
    sub_dir, tests_dir = staged_task

    def lock_on_first_poll(ctx: RunCtx) -> FakeProc:
        def on_poll(_proc: FakeProc, polls: int) -> None:
            if polls == 1:
                locked = ctx.report_dir / "locked_subdir"
                locked.mkdir(exist_ok=True)
                (locked / "secret.txt").write_text("x", encoding="utf-8")
                os.chmod(locked, 0o000)

        return FakeProc(None, on_poll=on_poll)

    fake_docker.behavior = lock_on_first_poll
    chmod_res, chmod_err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
    )
    assert chmod_res.verdict == "SANDBOX_ERROR"
    assert chmod_err is not None and "locked_subdir" in chmod_err
    assert "kill" in fake_docker.verbs()
    assert not fake_docker.report_dirs[-1].parent.exists()


def test_exit_137_without_oom_and_without_junit_is_sandbox_error(staged_task, fake_docker):
    sub_dir, tests_dir = staged_task
    fake_docker.behavior = lambda _ctx: FakeProc(137)
    fake_docker.inspect_stdout = "false"
    r137, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
    )
    assert r137.verdict == "SANDBOX_ERROR"


@pytest.mark.parametrize("exit_code", [126, 127])
def test_tini_exec_failure_without_junit_is_infra_error(staged_task, fake_docker, exit_code):
    sub_dir, tests_dir = staged_task
    fake_docker.behavior = lambda _ctx: FakeProc(exit_code, stderr=TINI_EXEC_FAILED.encode())
    fake_docker.inspect_stdout = "false"
    r_inf, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(timeout_s=5), "pygrader-cs1:latest", include_cases=True
    )
    assert r_inf.verdict == "INFRA_ERROR"


def test_cleanup_dir_uses_docker_fallback_when_host_chmod_fails(tmp_path, monkeypatch):
    locked = tmp_path / "locked_uid"
    report = locked / "report"
    target = report / "nested"
    target.mkdir(parents=True)
    (target / "f.txt").write_text("x", encoding="utf-8")

    docker_cmds: list[list[str]] = []
    real_rmtree = shutil.rmtree
    calls = {"count": 0}

    def flaky_rmtree(path, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] <= 4:
            raise PermissionError(13, "Permission denied", str(target))
        return real_rmtree(path, *args, **kwargs)

    def fake_run(cmd, **kwargs):
        docker_cmds.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(shutil, "rmtree", flaky_rmtree)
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


def test_report_dir_flood_of_empty_directories_fails_limits(tmp_path):
    flood_dir = tmp_path / "dir_flood"
    flood_dir.mkdir()
    for i in range(101):
        (flood_dir / f"empty_dir_{i}").mkdir()
    assert check_report_dir_limits(flood_dir) is not None


def test_junit_inf_nan_and_huge_times_do_not_overflow(tmp_path):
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


def test_hidden_suite_reason_does_not_leak_unexpected_testcase_names(tmp_path):
    canary = "test_canary_deadbeef"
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


_PYTEST_OK_PROBE = subprocess.CompletedProcess(args=[], returncode=0, stdout="pytest 9.2.0\n", stderr="")


@pytest.mark.parametrize(
    ("exit_code", "stderr", "probe_ok"),
    [
        (125, b"LEAK_SECRET\n", False),
        (126, b"LEAK_SECRET\n", False),
        (127, b"LEAK_SECRET\n", False),
        # Student prints a fake tini banner, but the image probe proves pytest is runnable.
        (126, b"[FATAL tini (7)] exec pytest failed: LEAK_SPOOF\n", True),
    ],
    ids=["student-125", "student-126", "student-127", "spoofed-tini-126"],
)
def test_student_os_exit_125_126_127_is_sandbox_error_without_leaking_output(
    staged_task, fake_docker, exit_code, stderr, probe_ok
):
    sub_dir, tests_dir = staged_task
    fake_docker.behavior = lambda _ctx: FakeProc(
        exit_code, stdout=b"=== test session starts ===\n", stderr=stderr
    )
    fake_docker.inspect_stdout = "false|exited||2026-12-03T21:00:00Z"
    if probe_ok:
        fake_docker.probe = _PYTEST_OK_PROBE
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=False
    )
    assert res.verdict == "SANDBOX_ERROR"
    assert err is not None and "LEAK_SECRET" not in err and "LEAK_SPOOF" not in err


@pytest.mark.parametrize(
    ("exit_code", "stderr", "inspect_stdout"),
    [
        (125, b"docker: Error response from daemon: No such image\n", None),
        (127, b"docker: OCI runtime create failed\n", "false|created|exec pytest failed|0001-01-01T00:00:00Z"),
        (126, b"[FATAL tini (7)] exec pytest failed: LEAK_SPOOF\n", "false|exited||2026-12-03T21:00:00Z"),
    ],
    ids=["docker-125", "runtime-127", "real-tini-126"],
)
def test_docker_runtime_125_126_127_failures_are_infra_error(
    staged_task, fake_docker, exit_code, stderr, inspect_stdout
):
    sub_dir, tests_dir = staged_task
    fake_docker.behavior = lambda _ctx: FakeProc(exit_code, stderr=stderr)
    fake_docker.inspect_stdout = inspect_stdout
    res, _ = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert res.verdict == "INFRA_ERROR"


def test_sanitize_display_filename_strips_control_characters():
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
    real_rmtree = shutil.rmtree
    attempts = {"n": 0}

    def flaky_rmtree(path, *args, **kwargs):
        attempts["n"] += 1
        if attempts["n"] <= 4:
            raise PermissionError(13, "Permission denied", str(path))
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", flaky_rmtree)
    monkeypatch.setattr(sandbox_mod.subprocess, "run", _timeout_on_docker_run(calls))

    sandbox_mod._cleanup_temp_dir(locked, "docker", "pygrader-cs1:latest", owner="cli")
    run_cmd = next(c for c in calls if c[1] == "run")
    name = _assert_managed_limited_helper(run_cmd, "cli")
    assert ["docker", "rm", "-f", name] in calls
    assert not locked.exists()


def test_sandbox_workdir_is_private_to_host_user_while_container_runs(staged_task, fake_docker):
    sub_dir, tests_dir = staged_task
    modes: dict[str, int] = {}

    def record_modes(ctx: RunCtx) -> FakeProc:
        modes["workdir"] = stat.S_IMODE(os.stat(ctx.report_dir.parent).st_mode)
        modes["report"] = stat.S_IMODE(os.stat(ctx.report_dir).st_mode)
        return _ok_junit(ctx)

    fake_docker.behavior = record_modes
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )
    assert err is None and res.verdict == "OK"
    # Other host users cannot reach staged hidden tests or plant a junit.xml.
    assert modes["workdir"] == 0o700
    assert modes["report"] == 0o777


def _install_watchdog_fakes(monkeypatch, tmp_path, *, start_at, finish_at):
    """Fake Docker: the container starts at ``start_at`` (None = never) and exits at ``finish_at``."""
    clock = FakeClock()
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
    monkeypatch.setattr(sandbox_mod, "check_report_dir_limits", lambda _d: None)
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


def _pytest_collected_names(tests_dir: Path) -> list[str]:
    """Ask real pytest which tests it would run, in discover_expected_test_names' naming."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "."],
        cwd=tests_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    node_ids = [line for line in proc.stdout.splitlines() if "::" in line]
    return [".".join(node_id.split("::")[1:]) for node_id in node_ids]


@pytest.mark.parametrize(
    "code",
    [
        "def testcamel():\n    assert True\n",
        "import unittest\n\nclass CalcTests(unittest.TestCase):\n    def test_m(self):\n        pass\n",
        "import unittest\n\nclass TestUnit(unittest.TestCase):\n    def testCamel(self):\n        pass\n",
        "class TestWithInit:\n    def __init__(self):\n        pass\n\n    def test_x(self):\n        pass\n",
        "class TestMethods:\n    def testcamel(self):\n        pass\n\n    def helper(self):\n        pass\n",
        "class NotATest:\n    def test_x(self):\n        pass\n",
    ],
    ids=[
        "camelcase-function",
        "testcase-without-test-prefix",
        "testcase-camelcase-method",
        "class-with-init",
        "camelcase-method",
        "plain-class-without-test-prefix",
    ],
)
def test_discover_matches_what_pytest_collects(tmp_path, code):
    tests_dir = tmp_path / "tests"
    _write_test(tests_dir, "test_plain.py", "def test_ok():\n    assert True\n")
    _write_test(tests_dir, "test_case.py", code)
    assert sorted(discover_expected_test_names(tests_dir)) == sorted(
        _pytest_collected_names(tests_dir)
    )


def test_discover_rejects_testcase_inheriting_tests_from_local_class(tmp_path):
    tests_dir = tmp_path / "tests"
    _write_test(
        tests_dir,
        "test_inherit_unit.py",
        "import unittest\n\n"
        "class Base(unittest.TestCase):\n    def test_a(self):\n        pass\n\n"
        "class CalcTests(Base):\n    def test_b(self):\n        pass\n",
    )
    with pytest.raises(ValueError, match="inherit"):
        discover_expected_test_names(tests_dir)


def _make_run_dir(tmp_root: Path, name: str) -> Path:
    run_dir = tmp_root / name
    (run_dir / "tests").mkdir(parents=True)
    (run_dir / "tests" / "test_hidden.py").write_text("def test_x():\n    pass\n", encoding="utf-8")
    (run_dir / "report").mkdir()
    return run_dir


def test_cleanup_orphan_run_dirs_removes_dead_pid_dirs(tmp_path, monkeypatch, fake_docker):
    run_dir = _make_run_dir(tmp_path, "pygrader_run_p999999_abc")
    monkeypatch.setattr(sandbox_mod, "pid_is_alive", lambda _pid: False)

    assert cleanup_orphan_run_dirs("docker", "img", tmp_root=tmp_path) == 1
    assert not run_dir.exists()


def test_cleanup_orphan_run_dirs_keeps_live_pid_dirs(tmp_path, monkeypatch, fake_docker):
    # A concurrent `pygrader check` (live PID other than ours) still uses its run dir.
    assert os.getpid() != 999999
    run_dir = _make_run_dir(tmp_path, "pygrader_run_p999999_abc")
    monkeypatch.setattr(sandbox_mod, "pid_is_alive", lambda _pid: True)

    assert cleanup_orphan_run_dirs("docker", "img", tmp_root=tmp_path) == 0
    assert (run_dir / "tests" / "test_hidden.py").is_file()


def test_cleanup_orphan_run_dirs_removes_dirs_of_own_pid(tmp_path, monkeypatch, fake_docker):
    # Startup runs before this process grades anything: a dir with our PID belongs to a
    # dead process whose PID was recycled (same rule as storage._owner_is_gone).
    run_dir = _make_run_dir(tmp_path, f"pygrader_run_p{os.getpid()}_abc")
    monkeypatch.setattr(sandbox_mod, "pid_is_alive", lambda _pid: True)

    assert cleanup_orphan_run_dirs("docker", "img", tmp_root=tmp_path) == 1
    assert not run_dir.exists()


def test_cleanup_orphan_run_dirs_ignores_legacy_and_foreign_dirs(
    tmp_path, monkeypatch, fake_docker
):
    legacy = _make_run_dir(tmp_path, "pygrader_run_abc123")
    foreign = _make_run_dir(tmp_path, "other_dir")
    not_a_dir = tmp_path / "pygrader_run_p999999_file"
    not_a_dir.write_text("x", encoding="utf-8")
    monkeypatch.setattr(sandbox_mod, "pid_is_alive", lambda _pid: False)

    assert cleanup_orphan_run_dirs("docker", "img", tmp_root=tmp_path) == 0
    assert legacy.is_dir() and foreign.is_dir() and not_a_dir.is_file()


def test_cleanup_orphan_run_dirs_missing_tmp_root_returns_zero(tmp_path, fake_docker):
    assert cleanup_orphan_run_dirs("docker", "img", tmp_root=tmp_path / "missing") == 0


def test_run_dir_name_carries_pid(tmp_path, monkeypatch, fake_docker, fake_clock, staged_task):
    sub_dir, tests_dir = staged_task
    fake_docker.behavior = _ok_junit
    recorded_prefixes: list[str] = []
    real_mkdtemp = sandbox_mod.tempfile.mkdtemp

    def recording_mkdtemp(*, prefix: str) -> str:
        recorded_prefixes.append(prefix)
        return real_mkdtemp(prefix=prefix, dir=tmp_path)

    monkeypatch.setattr(sandbox_mod.tempfile, "mkdtemp", recording_mkdtemp)
    res, err = run_sandboxed_pytest(
        sub_dir, tests_dir, TaskLimits(), "pygrader-cs1:latest", include_cases=True
    )

    assert res.verdict == "OK" and err is None
    assert recorded_prefixes == [f"pygrader_run_p{os.getpid()}_"]
    assert sandbox_mod.RUN_DIR_PREFIX == "pygrader_run_p"


def test_cleanup_orphan_run_dirs_skips_symlinks_and_other_users_dirs(
    tmp_path, monkeypatch, fake_docker
):
    # /tmp is world-writable: another local user may plant a name matching our pattern.
    scan_root = tmp_path / "scan"
    scan_root.mkdir()
    victim = _make_run_dir(tmp_path, "victim")
    (scan_root / "pygrader_run_p999998_link").symlink_to(victim, target_is_directory=True)
    foreign_owner = _make_run_dir(scan_root, "pygrader_run_p999999_abc")
    monkeypatch.setattr(sandbox_mod, "pid_is_alive", lambda _pid: False)
    real_uid = os.getuid()
    monkeypatch.setattr(sandbox_mod.os, "getuid", lambda: real_uid + 1)

    assert cleanup_orphan_run_dirs("docker", "img", tmp_root=scan_root) == 0
    assert (victim / "tests" / "test_hidden.py").is_file()
    assert (foreign_owner / "tests" / "test_hidden.py").is_file()
    assert fake_docker.run_cmds == []
