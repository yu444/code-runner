"""T35 (UC-07 A2): Ctrl-C during `code-runner run`."""

import _thread
import csv
import json
import os
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import litellm
import pytest

from code_runner import cli, gitops, halt, llm, pipeline, preflight, uat
from code_runner.budget import Budget
from code_runner.halt import Halt, handle_halt
from code_runner.state import RunState
from tests.support.repo_factory import make_repo

RUN = ["run", "--prompt", "fix add", "--skip-uat", "--no-baseline"]
NOTHING = "interrupted: nothing was changed\n"
LINE = "HALT INTERRUPTED: stopped by Ctrl-C"


def interrupt(*a, **k):
    raise KeyboardInterrupt


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for k in ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE"):
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    r = make_repo(tmp_path / "repo")
    monkeypatch.chdir(r)
    return r


def refs(repo):
    return subprocess.run(["git", "for-each-ref"], cwd=repo, capture_output=True, text=True, check=True).stdout


def subject(repo):
    return gitops._git(repo, "log", "-1", "--format=%s").stdout.strip()


def test_interrupt_in_preflight(repo, monkeypatch, capsys):
    monkeypatch.setattr(preflight, "check", interrupt)
    assert cli.main(RUN) == 1
    assert capsys.readouterr() == (NOTHING, "")
    assert not (repo / ".agent_run").exists()


def test_interrupt_before_branch(repo, monkeypatch, capsys):
    before = refs(repo)
    monkeypatch.setattr(gitops, "create_branch", interrupt)
    assert cli.main(RUN) == 1
    assert capsys.readouterr() == (NOTHING, "")
    assert refs(repo) == before and gitops.current_branch(repo) == "main"


def test_interrupt_on_old_agent_branch(repo, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "plan_phase", interrupt)
    assert cli.main(RUN) == 1
    before = refs(repo)
    capsys.readouterr()
    monkeypatch.setattr(uat, "recover_orphan", interrupt)
    assert cli.main(RUN) == 1
    assert capsys.readouterr() == (NOTHING, "")
    assert refs(repo) == before


def test_interrupt_right_after_branch(repo, monkeypatch, capsys):
    real = gitops.create_branch

    def create(r, name):
        real(r, name)
        raise KeyboardInterrupt

    monkeypatch.setattr(gitops, "create_branch", create)
    assert cli.main(RUN) == 1
    assert LINE in capsys.readouterr().out


def test_interrupt_in_run(repo, monkeypatch, capsys):
    (repo / ".agent").mkdir()
    (repo / ".agent" / "pitfalls.md").write_bytes(b"old\n")
    gitops.checkpoint(repo, "pitfalls")
    base = gitops.head_sha(repo)

    def plan(*a):
        (repo / "src" / "calc.py").write_text("x = 1\n", encoding="utf-8")
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "plan_phase", plan)
    assert cli.main(RUN) == 1
    out, err = capsys.readouterr()
    branch = gitops.current_branch(repo)
    assert out.splitlines()[-4:] == [LINE, f"branch: {branch}", f"next: inspect the branch (git log {branch})",
                                     "next: or run code-runner abort to discard it"]
    assert "Traceback" not in err
    assert subject(repo) == "wip: halted INTERRUPTED"
    assert (repo / ".agent" / "pitfalls.md").read_bytes() == b"old\n"
    assert halt.abort_run(repo) == 0
    assert gitops.current_branch(repo) == "main" and gitops.head_sha(repo) == base
    assert not gitops.status_dirty(repo)


def test_interrupt_ends_server(repo, monkeypatch, capsys):
    extra = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
             else {"start_new_session": True})
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **extra)

    def phase(args, r, state, budget):
        state.meta["server_pid"] = proc.pid
        state.save()
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "plan_phase", phase)
    try:
        assert cli.main(RUN) == 1
        proc.wait(timeout=10)
    finally:
        proc.kill()
    assert json.loads((repo / ".agent_run" / "run_meta.json").read_text("utf-8"))["server_pid"] is None
    assert LINE in capsys.readouterr().out


def test_interrupt_checkpoint_fails(repo, monkeypatch, capsys):
    def plan(*a):
        (repo / "src" / "calc.py").write_text("x = 1\n", encoding="utf-8")
        (repo / ".git" / "index.lock").write_bytes(b"")
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "plan_phase", plan)
    assert cli.main(RUN) == 1
    out, err = capsys.readouterr()
    assert LINE in out and "note: uncommitted changes were not saved: git add -A failed" in out
    assert "code-runner abort" in out and err == ""


def test_other_halt_checkpoint_failure_still_raises(repo, monkeypatch):
    def fail(*a):
        raise gitops.GitError("no")

    monkeypatch.setattr(gitops, "checkpoint", fail)
    state = RunState(repo)
    with pytest.raises(gitops.GitError):
        handle_halt(repo, state, Halt("FAILED_PLAN", "x"))


@pytest.mark.parametrize("error", [KeyboardInterrupt(), Halt("FAILED_PLAN", "src/x.py (unresolved)")])
def test_second_press_during_halt_is_ignored(repo, monkeypatch, capsys, error):
    def plan(*a):
        raise error

    real = gitops.checkpoint

    def checkpoint(r, message):
        signal.raise_signal(signal.SIGINT)
        if sys.platform == "win32":
            signal.raise_signal(signal.SIGBREAK)
        return real(r, message)

    monkeypatch.setattr(pipeline, "plan_phase", plan)
    monkeypatch.setattr(gitops, "checkpoint", checkpoint)
    assert cli.main(RUN) == 1
    assert "next: or run code-runner abort" in capsys.readouterr().out
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN  # until the process ends


@pytest.mark.skipif(sys.platform != "win32", reason="Ctrl-Break exists on Windows only")
def test_ctrl_break_is_an_interrupt(repo, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "plan_phase", lambda *a: signal.raise_signal(signal.SIGBREAK))
    assert cli.main(RUN) == 1
    assert LINE in capsys.readouterr().out


@pytest.mark.skipif(sys.platform != "win32", reason="Ctrl-Break exists on Windows only")
def test_ctrl_break_in_preflight(repo, monkeypatch, capsys):
    monkeypatch.setattr(preflight, "check", lambda *a: signal.raise_signal(signal.SIGBREAK))
    assert cli.main(RUN) == 1
    assert capsys.readouterr() == (NOTHING, "")


@pytest.mark.parametrize("phase", ["code_phase", "test_phase", "uat_phase", "squash_phase"])
def test_interrupt_in_later_phase(repo, monkeypatch, capsys, phase):
    for name in ("plan_phase", "code_phase", "test_phase", "uat_phase", "squash_phase"):
        monkeypatch.setattr(pipeline, name, interrupt if name == phase else lambda *a: None)
    assert cli.main(RUN) == 1
    out, err = capsys.readouterr()
    assert out.count(LINE) == 1 and NOTHING not in out and err == ""


def test_interrupt_with_nothing_to_save(repo, monkeypatch, capsys):
    base = gitops.head_sha(repo)
    monkeypatch.setattr(pipeline, "plan_phase", interrupt)
    assert cli.main(RUN) == 1
    out = capsys.readouterr().out
    assert LINE in out and "note:" not in out
    assert gitops.head_sha(repo) == base  # no empty checkpoint
    assert not (repo / ".agent" / "pitfalls.md").exists()


@pytest.mark.parametrize("created", [True, False])
def test_interrupt_with_meta_of_an_older_run(repo, monkeypatch, capsys, created):
    """The older run's branch still exists, but the user is back on main."""
    names = iter(["agent/task-old", "agent/task-new"])
    monkeypatch.setattr(pipeline, "_branch_name", lambda: next(names))
    monkeypatch.setattr(pipeline, "plan_phase", interrupt)
    assert cli.main(RUN) == 1
    gitops.checkout(repo, "main")
    before = refs(repo)
    capsys.readouterr()
    if created:
        assert cli.main(RUN) == 1
        out = capsys.readouterr().out
        assert LINE in out and "branch: agent/task-new\n" in out
        assert gitops.current_branch(repo) == "agent/task-new"
    else:
        monkeypatch.setattr(gitops, "create_branch", interrupt)
        assert cli.main(RUN) == 1
        assert capsys.readouterr() == (NOTHING, "")
        assert refs(repo) == before and gitops.current_branch(repo) == "main"


def test_interrupt_during_model_call_of_a_run(repo, monkeypatch, capsys):
    release = threading.Event()

    def completion(**k):
        threading.Timer(0.3, _thread.interrupt_main).start()
        release.wait(30)

    monkeypatch.setattr(litellm, "completion", completion)
    try:
        assert cli.main(RUN) == 1
    finally:
        release.set()
    out, err = capsys.readouterr()
    assert LINE in out and "Traceback" not in err
    with open(repo / ".agent_run" / "run_log.csv", newline="", encoding="utf-8") as f:
        assert [(r["phase"], r["status"]) for r in csv.DictReader(f)] == [("plan", "error")]


def test_call_stops_waiting_on_interrupt(tmp_path, monkeypatch):
    release = threading.Event()
    seen = {}

    def completion(**k):
        seen["daemon"] = threading.current_thread().daemon
        threading.Timer(0.3, _thread.interrupt_main).start()
        release.wait(30)

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "token_counter", lambda **k: 42)
    monkeypatch.setattr(litellm, "cost_per_token", lambda **k: (0.0, 0.0))
    st = RunState(tmp_path)
    st.meta = {"total_tokens": 0, "total_cost_usd": 0.0}
    t0 = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            llm.call(Budget(100000, 10.0, st), "plan", "m", "S", "U", 10)
        assert time.monotonic() - t0 < 2.3
    finally:
        release.set()
    assert seen["daemon"] is True
    with open(st.dir / "run_log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["status"], r["prompt_tokens"], r["cost_usd"]) for r in rows] == [("error", "42", "")]
    assert st.meta["total_tokens"] == 0


def test_call_raises_base_exception_of_the_thread(tmp_path, monkeypatch):
    err = SystemExit(3)

    def completion(**k):
        raise err

    monkeypatch.setattr(litellm, "completion", completion)
    with pytest.raises(SystemExit) as e:
        llm._complete(model="m")
    assert e.value is err


def test_complete_returns_response(monkeypatch):
    answer = SimpleNamespace()
    monkeypatch.setattr(litellm, "completion", lambda **k: answer if k == {"model": "m", "max_tokens": 5} else None)
    assert llm._complete(model="m", max_tokens=5) is answer
