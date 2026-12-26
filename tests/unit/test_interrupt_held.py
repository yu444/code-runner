"""T36 (UC-07 A2): Ctrl-C held down, and an interrupt that comes out as another error."""

import builtins
import contextlib
import json
import os
import signal
import subprocess
import sys

import pytest

from code_runner import chat, cli, gitops, halt, pipeline, preflight, uat
from code_runner.config import Config
from code_runner.halt import Halt, handle_halt
from code_runner.state import RunState
from tests.support.repo_factory import make_repo

RUN = ["run", "--prompt", "fix add", "--skip-uat", "--no-baseline"]
NOTHING = "interrupted: nothing was changed\n"
LINE = "HALT INTERRUPTED: stopped by Ctrl-C"
GROUP = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
         else {"start_new_session": True})
SIGNALS = [signal.SIGINT] + ([signal.SIGBREAK] if sys.platform == "win32" else [])


class SchemaError(Exception):
    pass


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for k in ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE"):
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    r = make_repo(tmp_path / "repo")
    monkeypatch.chdir(r)
    return r


@pytest.fixture
def server():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **GROUP)
    yield proc
    proc.kill()
    proc.wait(timeout=10)


def disk_pid(repo):
    return json.loads((repo / ".agent_run" / "run_meta.json").read_text("utf-8"))["server_pid"]


def note(pid):
    return f"note: the server (pid {pid}) is still running; run code-runner abort"


def fake_import(monkeypatch, during):
    """`import litellm` runs `during()`."""
    real = builtins.__import__

    def load(name, *a, **k):
        if name == "litellm":
            during()
        return real(name, *a, **k)

    monkeypatch.delitem(sys.modules, "litellm", raising=False)
    monkeypatch.setattr(builtins, "__import__", load)


def convert(sig):
    def during():
        try:
            signal.raise_signal(sig)
        except KeyboardInterrupt as err:
            raise SchemaError("KeyboardInterrupt:") from err
    return during


@pytest.mark.parametrize("sig", SIGNALS)
def test_interrupt_during_import_comes_out_as_another_error(repo, monkeypatch, capsys, sig):
    """TC-175 (a) An interrupt during the import that comes out as another error is still the interrupt."""
    fake_import(monkeypatch, convert(sig))
    assert cli.main(RUN) == 1
    assert capsys.readouterr() == (NOTHING, "")
    assert not (repo / ".agent_run").exists()


def test_import_error_without_interrupt_is_reported(repo, monkeypatch, capsys):
    """TC-175 (b) The same error without an interrupt is reported as before."""
    def during():
        raise SchemaError("broken library")

    fake_import(monkeypatch, during)
    halt.interrupted = True  # left by an earlier run in this process
    with pytest.raises(SchemaError, match="broken library"):
        cli.main(RUN)
    assert "interrupted" not in capsys.readouterr().out


def test_interrupt_hidden_by_import_still_stops(repo, monkeypatch, capsys):
    def check(*a):
        try:
            signal.raise_signal(signal.SIGINT)
        except KeyboardInterrupt:
            pass

    monkeypatch.setattr(preflight, "check", check)
    monkeypatch.setattr(pipeline, "run", lambda *a: pytest.fail("the run went on"))
    assert cli.main(RUN) == 1
    assert capsys.readouterr() == (NOTHING, "")


def test_precondition_error_with_interrupt(repo, monkeypatch, capsys):
    def check(*a):
        halt.interrupted = True
        raise halt.PreconditionError("x")

    monkeypatch.setattr(preflight, "check", check)
    assert cli.main(RUN) == 1
    assert capsys.readouterr() == (NOTHING, "")


@pytest.mark.parametrize("error", [SchemaError("x"), Halt("FAILED_PLAN", "src/x.py")])
def test_converted_interrupt_after_branch(repo, monkeypatch, capsys, error):
    def plan(*a):
        try:
            signal.raise_signal(signal.SIGINT)
        except KeyboardInterrupt:
            raise error from None

    monkeypatch.setattr(pipeline, "plan_phase", plan)
    assert cli.main(RUN) == 1
    out, err = capsys.readouterr()
    assert out.count(LINE) == 1 and "FAILED_PLAN" not in out and err == ""


def test_converted_interrupt_in_run_before_branch(repo, monkeypatch, capsys):
    monkeypatch.setattr(gitops, "create_branch", lambda *a: convert(signal.SIGINT)())
    assert cli.main(RUN) == 1
    assert capsys.readouterr() == (NOTHING, "")
    assert gitops.current_branch(repo) == "main"


def test_unexpected_error_without_interrupt_keeps_traceback(repo, monkeypatch, capsys):
    def plan(*a):
        raise SchemaError("boom")

    monkeypatch.setattr(pipeline, "plan_phase", plan)
    assert cli.main(RUN) == 1
    out, err = capsys.readouterr()
    assert "Traceback" in err and "boom" in err and "INTERRUPTED" not in out


def test_install_keeps_ignored_sigint(monkeypatch):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    halt.install_interrupt_handler()
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN


def test_chat_does_not_use_the_run_handler(monkeypatch):
    before = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(chat, "main", lambda args: 0)
    monkeypatch.setattr(halt, "install_interrupt_handler", lambda: pytest.fail("installed"))
    assert cli.main(["chat"]) == 0
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.parametrize("status", ["INTERRUPTED", "FAILED_UAT", "PORT_IN_USE"])
def test_halt_keeps_pid_of_a_server_that_did_not_end(repo, monkeypatch, capsys, server, status):
    """TC-175 (c) A halt keeps the pid of a server that did not end and prints the note."""
    monkeypatch.setattr(uat, "kill_tree", lambda *a: None)
    st = RunState(repo)
    st.meta = {"server_pid": server.pid, "branch_name": "agent/x"}
    st.save()
    assert handle_halt(repo, st, Halt(status, "d")) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [f"HALT {status}: d", note(server.pid)]
    assert disk_pid(repo) == server.pid


def test_unexpected_error_keeps_pid_of_a_live_server(repo, monkeypatch, capsys, server):
    monkeypatch.setattr(uat, "kill_tree", lambda *a: None)

    def plan(args, r, state, budget):
        state.meta["server_pid"] = server.pid
        state.save()
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "plan_phase", plan)
    assert cli.main(RUN) == 1
    assert note(server.pid) in capsys.readouterr().out
    assert disk_pid(repo) == server.pid


def test_server_stop_keeps_pid_until_gone(tmp_path, monkeypatch, server):
    st = RunState(tmp_path)
    st.meta = {"server_pid": server.pid}
    st.save()
    s = uat.Server("x", 1, "http://127.0.0.1:1/", 1, st)
    s.proc = server
    real = uat.kill_tree
    monkeypatch.setattr(uat, "kill_tree", lambda *a: None)
    s.stop()
    assert disk_pid(tmp_path) == server.pid and s.proc is server
    monkeypatch.setattr(uat, "kill_tree", real)
    s.stop()
    assert disk_pid(tmp_path) is None and s.proc is None and server.poll() is not None


def test_recover_orphan_ends_a_kept_pid(tmp_path, monkeypatch, capsys, server):
    st = RunState(tmp_path)
    st.meta = {"server_pid": server.pid}
    st.save()
    cfg = Config(server_start_cmd=f'"{sys.executable}" -c "import time; time.sleep(60)"')
    real = uat.kill_tree
    monkeypatch.setattr(uat, "kill_tree", lambda *a: None)
    uat.recover_orphan(st, cfg)
    assert capsys.readouterr().out == f"uat: could not end the server (pid {server.pid}); end it by hand\n"
    assert disk_pid(tmp_path) == server.pid
    monkeypatch.setattr(uat, "kill_tree", real)
    uat.recover_orphan(st, cfg)
    assert f"uat: ended orphan server tree (pid {server.pid})" in capsys.readouterr().out
    assert disk_pid(tmp_path) is None


def test_process_gone(server):
    assert uat.process_gone(server.pid) is False
    server.kill()
    assert uat.process_gone(server.pid) is True  # not reaped by Popen yet
    server.wait(timeout=10)
    assert uat.process_gone(server.pid) is True


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 error codes")
def test_process_gone_access_denied_is_not_gone():
    assert uat.process_gone(4) is False  # the System process


def _calls(monkeypatch, module):
    seen = []

    def run(*a, **k):
        seen.append(k)
        return subprocess.CompletedProcess(a, 0, stdout="main\n", stderr="")

    monkeypatch.setattr(module.subprocess, "run", run)
    return seen


def test_git_is_shielded_only_during_a_halt(tmp_path, monkeypatch):
    seen = _calls(monkeypatch, gitops)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    gitops.current_branch(tmp_path)
    halt.ignore_interrupts()
    gitops.current_branch(tmp_path)
    key, value = next(iter(halt.shielded().items()))
    assert key not in seen[0] and seen[1][key] == value


@pytest.mark.skipif(sys.platform != "win32", reason="taskkill is Windows only")
def test_taskkill_has_no_console(monkeypatch):
    seen = _calls(monkeypatch, uat)
    uat.kill_tree(1234)
    assert seen[0]["creationflags"] == subprocess.CREATE_NO_WINDOW


def test_uat_phase_ignores_interrupts_before_stop(repo, monkeypatch):
    from argparse import Namespace

    (repo / ".agent").mkdir()
    (repo / ".agent" / "config.toml").write_text(
        'server_start_cmd = "x"\nhealth_url = "http://127.0.0.1:1/h"\nport = 1\n', encoding="utf-8")
    monkeypatch.setenv("CODER_MODEL", "openai/fake-coder")
    seen = []

    class FakeServer:
        def __init__(self, *a):
            pass

        def start(self):
            raise KeyboardInterrupt

        def stop(self):
            seen.append(signal.getsignal(signal.SIGINT))

    monkeypatch.setattr(uat, "Server", FakeServer)
    monkeypatch.setattr(uat, "port_in_use", lambda p: False)
    st = RunState(repo)
    st.meta = {"server_pid": None}
    plan = {"TARGET_FILES": [], "TEST_FILES": []}
    with pytest.raises(KeyboardInterrupt):
        pipeline.uat_phase(Namespace(skip_uat=False), repo, st, None, plan)
    assert seen == [signal.SIG_IGN]


@pytest.mark.parametrize("sig", SIGNALS)
def test_handler_raises_on_every_press(sig):
    """If a library swallows the first press, the second one must still stop the program."""
    halt.interrupted = True  # left by an earlier run
    halt.install_interrupt_handler()
    assert halt.interrupted is False
    for _ in range(3):
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(sig)
        assert halt.interrupted is True


def test_precondition_error_without_interrupt_exits_2(repo, monkeypatch, capsys):
    def check(*a):
        raise halt.PreconditionError("x")

    monkeypatch.setattr(preflight, "check", check)
    assert cli.main(RUN) == 2
    assert capsys.readouterr() == ("", "error: x\n")


def test_swallowed_interrupt_counts_at_the_next_halt(repo, monkeypatch, capsys):
    """Guide T36, design concern 6."""
    def plan(*a):
        with contextlib.suppress(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)

    def code(*a):
        raise Halt("FAILED_UNIT_TESTS", "exit 1")

    monkeypatch.setattr(pipeline, "plan_phase", plan)
    monkeypatch.setattr(pipeline, "code_phase", code)
    assert cli.main(RUN) == 1
    out, err = capsys.readouterr()
    assert out.count(LINE) == 1 and "FAILED_UNIT_TESTS" not in out and err == ""


def test_error_inside_the_halt_is_not_reported_as_nothing_changed(repo, monkeypatch, capsys):
    def fail(*a):
        raise RuntimeError("disk full")

    monkeypatch.setattr(pipeline, "plan_phase", lambda *a: signal.raise_signal(signal.SIGINT))
    monkeypatch.setattr(halt, "handle_halt", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        cli.main(RUN)
    assert gitops.current_branch(repo) != "main"
    assert NOTHING not in capsys.readouterr().out


def test_halt_prints_no_note_when_the_server_ended(repo, capsys, server):
    st = RunState(repo)
    st.meta = {"server_pid": server.pid, "branch_name": "agent/x"}
    st.save()
    assert handle_halt(repo, st, Halt("INTERRUPTED", "stopped by Ctrl-C")) == 1
    assert capsys.readouterr().out.splitlines()[:2] == [LINE, "branch: agent/x"]
    assert disk_pid(repo) is None
    server.wait(timeout=10)


def test_abort_finishes_when_the_server_cannot_be_ended(repo, monkeypatch, capsys, server):
    """Guide T36, design concern 2: a stray process never blocks the repository."""
    def plan(args, r, state, budget):
        state.meta["server_pid"] = server.pid
        state.save()
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "plan_phase", plan)
    monkeypatch.setattr(uat, "kill_tree", lambda *a: None)
    base = gitops.head_sha(repo)
    assert cli.main(RUN) == 1
    assert note(server.pid) in capsys.readouterr().out
    monkeypatch.setattr(uat, "cmd_matches", lambda line, cmd: True)
    assert halt.abort_run(repo) == 0
    assert f"uat: could not end the server (pid {server.pid}); end it by hand" in capsys.readouterr().out
    assert gitops.current_branch(repo) == "main" and gitops.head_sha(repo) == base


@pytest.mark.skipif(os.name == "nt", reason="process groups exist on POSIX only")
def test_process_gone_waits_for_the_whole_group():
    code = "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])"
    parent = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    try:
        assert parent.wait(timeout=30) == 0
        assert uat.process_gone(parent.pid) is False  # the child still runs
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(parent.pid, signal.SIGKILL)


def test_process_cmdline_is_not_cut(monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "a" * 200, "end-mark"], **GROUP)
    try:
        assert uat.process_cmdline(proc.pid).endswith("end-mark")
    finally:
        proc.kill()
        proc.wait(timeout=10)
