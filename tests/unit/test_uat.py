import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

import pytest

from code_runner import uat
from code_runner.config import Config
from code_runner.halt import Halt
from code_runner.state import RunState

APP = str(Path(__file__).resolve().parents[1] / "support" / "app_server.py")
SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]
GROUP = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
         else {"start_new_session": True})


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def mkstate(tmp_path, pid=None):
    st = RunState(tmp_path)
    st.meta = {"server_pid": pid}
    st.save()
    return st


def disk_pid(tmp_path):
    return json.loads((tmp_path / ".agent_run" / "run_meta.json").read_text("utf-8"))["server_pid"]


def spawn(argv):
    return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, **GROUP)


def ensure_dead(proc):
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


def app_cmd(port):
    return f'"{sys.executable}" "{APP}" {port}' if os.name == "nt" else f"{sys.executable} {APP} {port}"


def test_port_in_use_true_for_listening_socket():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        assert uat.port_in_use(s.getsockname()[1]) is True


def test_port_in_use_false_for_free_port():
    assert uat.port_in_use(free_port()) is False


def test_cmd_matches_same_command():
    line = r"C:\py\python.exe tests/app.py 3212" if os.name == "nt" else "/usr/bin/python tests/app.py 3212"
    assert uat.cmd_matches(line, "python tests/app.py 3212") is True


def test_cmd_matches_other_script():
    assert uat.cmd_matches("python -c import time", "python tests/app.py 3212") is False


def test_cmd_matches_none_or_blank():
    assert uat.cmd_matches("python tests/app.py", None) is False
    assert uat.cmd_matches("python tests/app.py", "  ") is False


def test_process_cmdline_live_and_dead():
    proc = spawn(SLEEP)
    try:
        assert "time.sleep" in (uat.process_cmdline(proc.pid) or "")
    finally:
        ensure_dead(proc)
    assert uat.process_cmdline(proc.pid) is None


def test_process_cmdline_self_and_nonpositive():
    assert uat.process_cmdline(os.getpid()) is None
    assert uat.process_cmdline(0) is None
    assert uat.process_cmdline(-1) is None


def test_process_cmdline_listing_fails(monkeypatch):
    def boom(*a, **k):
        raise OSError("no")

    monkeypatch.setattr(uat.subprocess, "run", boom)
    assert uat.process_cmdline(12345) is None
    monkeypatch.setattr(uat.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 1, stdout="python x", stderr=""))
    assert uat.process_cmdline(12345) is None


def test_kill_tree_kills_parent_and_child():
    code = ("import subprocess, sys, time\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print(c.pid, flush=True)\n"
            "time.sleep(60)\n")
    proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            text=True, **GROUP)
    child = None
    try:
        child = int(proc.stdout.readline().strip())
        uat.kill_tree(proc.pid, proc)
        assert uat.process_cmdline(proc.pid) is None
        assert uat.process_cmdline(child) is None
    finally:
        ensure_dead(proc)
        proc.stdout.close()
        if child and uat.process_cmdline(child):
            uat.kill_tree(child)


def test_kill_tree_gone_pid_no_error():
    proc = spawn([sys.executable, "-c", "pass"])
    proc.wait(timeout=10)
    uat.kill_tree(proc.pid)


def test_server_start_saves_pid_before_health(tmp_path, monkeypatch):
    st = mkstate(tmp_path)
    seen = []

    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(url, timeout):
        seen.append(disk_pid(tmp_path))
        return Resp()

    monkeypatch.setattr(uat.urllib.request, "urlopen", fake_urlopen)
    server = uat.Server(sleeper_cmd(), 1, "http://127.0.0.1:1/health", 5, st)
    try:
        server.start()
        assert seen[0] == server.proc.pid
    finally:
        server.stop()


def test_server_start_ready_with_app_server(tmp_path):
    st = mkstate(tmp_path)
    port = free_port()
    server = uat.Server(app_cmd(port), port, f"http://127.0.0.1:{port}/health", 20, st)
    try:
        server.start()
        pid = server.proc.pid
    finally:
        server.stop()
    assert uat.process_cmdline(pid) is None
    assert st.meta["server_pid"] is None
    assert disk_pid(tmp_path) is None


def sleeper_cmd():
    if os.name == "nt":
        return subprocess.list2cmdline(SLEEP)
    return f"{sys.executable} -c 'import time; time.sleep(60)'"


def test_server_start_timeout_halts_and_kills(tmp_path, monkeypatch):
    st = mkstate(tmp_path)
    url = f"http://127.0.0.1:{free_port()}/health"
    server = uat.Server(sleeper_cmd(), 1, url, 1, st)
    pids = []
    real_save = st.save
    monkeypatch.setattr(st, "save", lambda: (pids.append(st.meta["server_pid"]), real_save()))
    t0 = time.monotonic()
    with pytest.raises(Halt) as e:
        server.start()
    elapsed = time.monotonic() - t0
    assert pids[0] and uat.process_cmdline(pids[0]) is None
    assert e.value.status == "FAILED_SERVER_START"
    assert e.value.detail == url
    assert elapsed < 5
    assert st.meta["server_pid"] is None
    assert disk_pid(tmp_path) is None


def test_server_health_http_500_not_ready(tmp_path, monkeypatch):
    st = mkstate(tmp_path)

    def fake_urlopen(url, timeout):
        raise urllib.error.HTTPError(url, 500, "err", None, None)

    monkeypatch.setattr(uat.urllib.request, "urlopen", fake_urlopen)
    server = uat.Server(sleeper_cmd(), 1, "http://127.0.0.1:1/health", 1, st)
    with pytest.raises(Halt) as e:
        server.start()
    assert e.value.status == "FAILED_SERVER_START"
    assert st.meta["server_pid"] is None


def test_server_start_bad_command_halts(tmp_path):
    st = mkstate(tmp_path)
    server = uat.Server("no-such-exe-xyz", 1, "http://127.0.0.1:1/health", 1, st)
    with pytest.raises(Halt) as e:
        server.start()
    assert e.value.status == "FAILED_SERVER_START"


def test_server_stop_twice(tmp_path):
    st = mkstate(tmp_path)
    server = uat.Server(sleeper_cmd(), 1, "http://127.0.0.1:1/health", 1, st)
    server.stop()
    server.stop()
    assert st.meta["server_pid"] is None


def test_recover_orphan_kills_matching(tmp_path, capsys):
    """TC-67 orphan server whose command line matches server_start_cmd is ended and server_pid cleared."""
    port = free_port()
    proc = spawn([sys.executable, APP, str(port)])
    try:
        st = mkstate(tmp_path, proc.pid)
        uat.recover_orphan(st, Config(server_start_cmd=app_cmd(port)))
        proc.wait(timeout=10)
        assert uat.process_cmdline(proc.pid) is None
        assert disk_pid(tmp_path) is None
        assert f"pid {proc.pid}" in capsys.readouterr().out
    finally:
        ensure_dead(proc)


def test_uat_phase_recovers_before_port_check(tmp_path, monkeypatch):
    """TC-67 orphan ended and `server_pid` null before the port check in uat_phase."""
    from argparse import Namespace

    from code_runner import pipeline
    from tests.support.repo_factory import make_repo

    repo = make_repo(tmp_path / "repo")
    cfg = repo / ".agent" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('server_start_cmd = "x"\nhealth_url = "http://127.0.0.1:1/h"\nport = 1\n', encoding="utf-8")
    monkeypatch.setenv("CODER_MODEL", "openai/fake-coder")
    order = []
    monkeypatch.setattr(uat, "recover_orphan", lambda s, c: order.append("recover"))
    monkeypatch.setattr(uat, "port_in_use", lambda p: order.append("port") or True)
    with pytest.raises(Halt) as e:
        pipeline.uat_phase(Namespace(skip_uat=False), repo, mkstate(repo), None, None)
    assert e.value.status == "PORT_IN_USE"
    assert order == ["recover", "port"]


def test_recover_orphan_leaves_other_process(tmp_path):
    """TC-67a a live process whose command line does not match is not touched; server_pid cleared."""
    proc = spawn(SLEEP)
    try:
        st = mkstate(tmp_path, proc.pid)
        uat.recover_orphan(st, Config(server_start_cmd=app_cmd(free_port())))
        assert proc.poll() is None
        assert disk_pid(tmp_path) is None
    finally:
        ensure_dead(proc)


def test_recover_orphan_no_pid(tmp_path, monkeypatch):
    st = mkstate(tmp_path)
    called = []
    monkeypatch.setattr(st, "save", lambda: called.append(1))
    uat.recover_orphan(st, Config(server_start_cmd="python x"))
    assert called == []


def test_recover_orphan_dead_pid(tmp_path, monkeypatch):
    proc = spawn([sys.executable, "-c", "pass"])
    proc.wait(timeout=10)
    kills = []
    monkeypatch.setattr(uat, "kill_tree", lambda *a, **k: kills.append(a))
    st = mkstate(tmp_path, proc.pid)
    uat.recover_orphan(st, Config(server_start_cmd=subprocess.list2cmdline([sys.executable, "-c", "pass"])))
    assert kills == []
    assert disk_pid(tmp_path) is None


def test_recover_orphan_none_cmd(tmp_path):
    proc = spawn(SLEEP)
    try:
        st = mkstate(tmp_path, proc.pid)
        uat.recover_orphan(st, Config(server_start_cmd=None))
        assert proc.poll() is None
        assert disk_pid(tmp_path) is None
    finally:
        ensure_dead(proc)


def test_uat_failure_keeps_assertion_drops_html():
    out = ("tests/uat/test_a.py F\n"
           "E   AssertionError: x\n"
           "E   <html><body>big</body></html>\n"
           "FAILED tests/uat/test_a.py::test_x - AssertionError: x\n")
    res = uat.uat_failure(out)
    assert "E   AssertionError: x" in res
    assert "FAILED tests/uat/test_a.py::test_x" in res
    assert "<html" not in res


def test_uat_failure_fallback_and_cap():
    out = "\n".join(f"line {i}" for i in range(50))
    res = uat.uat_failure(out)
    assert res.splitlines() == [f"line {i}" for i in range(30, 50)]
    assert len(uat.uat_failure("E " + "x" * 10000)) <= 2000
