import json
import subprocess
from argparse import Namespace

import pytest

from code_runner import config, gitops, halt, pipeline, uat
from code_runner.config import Config
from code_runner.halt import Halt, abort_run, handle_halt
from code_runner.plan import Plan
from code_runner.state import RunState
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CFG = 'server_start_cmd = "python app.py"\nhealth_url = "http://127.0.0.1:1/health"\nport = 1\n'
FAILED = "FAILED tests/uat/test_a.py::test_x - assert 0"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setenv("PLANNER_MODEL", "openai/fake-planner")
    monkeypatch.setenv("CODER_MODEL", "openai/fake-coder")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    r = make_repo(tmp_path / "repo")
    (r / ".agent").mkdir(exist_ok=True)
    (r / ".agent" / "config.toml").write_text(CFG, encoding="utf-8")
    if not (r / "pyproject.toml").exists():
        (r / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.chdir(r)
    return r


def mkplan():
    return Plan(TARGET_FILES=[{"path": "src/calc.py", "new": False}], CONTEXT_FILES=[],
                TEST_FILES=["tests/unit/test_calc.py"], TEST_CLASSES=[], STEP_PLAN=["fix add"])


class World:
    def __init__(self, monkeypatch, repo, results, port_busy=False, apply_exc=None):
        self.events, self.results, self.llm_calls, self.log_seen = [], list(results), [], []
        self.state = RunState(repo)
        self.state.meta = {"server_pid": None, "retries": []}
        self.state.save()
        world = self

        class FakeServer:
            def __init__(self, *a):
                world.events.append("create")

            def start(self):
                world.events.append("start")

            def stop(self):
                world.events.append("stop")

        def fake_run(cmd, cwd):
            log = repo / ".agent_run" / "uat_errors.log"
            world.log_seen.append(log.read_text("utf-8"))
            n = len(world.log_seen)
            if n == 1:
                with open(log, "a", encoding="utf-8") as f:
                    f.write("FIRST-ATTEMPT")
            world.events.append("uat")
            return world.results[min(n, len(world.results)) - 1]

        def fake_call(budget, phase, model, system, user, max_tokens):
            world.events.append("llm")
            world.llm_calls.append((phase, user))
            return "patch"

        def fake_apply(*a):
            world.events.append("apply")
            if apply_exc:
                raise apply_exc

        monkeypatch.setattr(uat, "Server", FakeServer)
        monkeypatch.setattr(uat, "port_in_use", lambda p: port_busy)
        monkeypatch.setattr(uat, "recover_orphan", lambda s, c: None)
        monkeypatch.setattr(pipeline.runners, "run", fake_run)
        monkeypatch.setattr(pipeline.llm, "call", fake_call)
        monkeypatch.setattr(pipeline.patcher, "apply_with_retry", fake_apply)
        monkeypatch.setattr(pipeline, "unit_gate", lambda *a: world.events.append("unit_gate") or 0)
        monkeypatch.setattr(pipeline.gitops, "checkpoint", lambda r, m: world.events.append(f"commit:{m}"))

    def go(self, repo, skip=False):
        pipeline.uat_phase(Namespace(skip_uat=skip), repo, self.state, None, mkplan())


def test_skip_uat_does_nothing(repo, monkeypatch, capsys):
    w = World(monkeypatch, repo, [(0, "")])
    w.go(repo, skip=True)
    assert w.events == []
    assert "uat: skipped (--skip-uat)" in capsys.readouterr().out


def test_port_in_use_halts_before_start(repo, monkeypatch):
    w = World(monkeypatch, repo, [(0, "")], port_busy=True)
    with pytest.raises(Halt) as e:
        w.go(repo)
    assert e.value.status == "PORT_IN_USE"
    assert "start" not in w.events


def test_pass_first_try_commits_and_stops(repo, monkeypatch, capsys):
    w = World(monkeypatch, repo, [(0, "")])
    w.go(repo)
    assert w.events == ["create", "start", "uat", "commit:wip: phase-4 uat passing", "stop"]
    assert w.llm_calls == []
    assert "uat: passing (0 retries)" in capsys.readouterr().out


def test_log_emptied_before_each_attempt(repo, monkeypatch):
    (repo / ".agent_run").mkdir(exist_ok=True)
    (repo / ".agent_run" / "uat_errors.log").write_text("FIRST", encoding="utf-8")
    w = World(monkeypatch, repo, [(1, FAILED), (0, "")])
    w.go(repo)
    assert w.log_seen == ["", ""]


def test_fail_then_pass_one_retry(repo, monkeypatch):
    w = World(monkeypatch, repo, [(1, FAILED), (0, "")])
    w.go(repo)
    assert [c[0] for c in w.llm_calls] == ["uat"]
    assert w.events.count("unit_gate") == 1
    i = w.events.index("llm")
    assert w.events[i - 1] == "stop"
    assert w.events[i + 1:i + 4] == ["apply", "unit_gate", "start"]
    assert w.state.meta["retries"][-1]["phase"] == "uat"
    assert "## UAT failure" in w.llm_calls[0][1]


def test_fail_three_times_halts_failed_uat(repo, monkeypatch):
    w = World(monkeypatch, repo, [(1, FAILED)])
    with pytest.raises(Halt) as e:
        w.go(repo)
    assert (e.value.status, e.value.detail) == ("FAILED_UAT", "tests/uat/test_a.py::test_x")
    assert len(w.llm_calls) == 2
    assert w.events[-2:] == ["uat", "stop"]


def test_failed_uat_detail_exit_code(repo, monkeypatch):
    w = World(monkeypatch, repo, [(1, "boom")])
    with pytest.raises(Halt) as e:
        w.go(repo)
    assert (e.value.status, e.value.detail) == ("FAILED_UAT", "exit 1")


def test_exit_5_halts_no_tests(repo, monkeypatch):
    w = World(monkeypatch, repo, [(5, "")])
    with pytest.raises(Halt) as e:
        w.go(repo)
    assert (e.value.status, e.value.detail) == ("FAILED_NO_TESTS", "exit 5")
    assert w.events[-1] == "stop"


def test_exit_4_halts_test_runner(repo, monkeypatch):
    w = World(monkeypatch, repo, [(4, "")])
    with pytest.raises(Halt) as e:
        w.go(repo)
    assert (e.value.status, e.value.detail) == ("FAILED_TEST_RUNNER", "exit 4")
    assert w.events[-1] == "stop"


def test_patch_rejected_twice_halts(repo, monkeypatch):
    w = World(monkeypatch, repo, [(1, FAILED)], apply_exc=Halt("FAILED_PATCH", "bad"))
    with pytest.raises(Halt) as e:
        w.go(repo)
    assert e.value.status == "FAILED_PATCH"
    assert w.events[-1] == "stop"


def test_uat_message_has_no_html(repo):
    failure = uat.uat_failure("E   AssertionError: x\nE   <html><body>x</body></html>\n" + FAILED)
    msg = pipeline.uat_message(failure, "console error: x", mkplan(), repo)
    assert "## UAT failure" in msg
    assert "## uat_errors.log (truncated)\nconsole error: x" in msg
    assert "<html" not in msg
    assert "(empty)" in pipeline.uat_message(failure, "", mkplan(), repo)


def _halt_state(repo, pid):
    st = RunState(repo)
    st.meta = {"server_pid": pid, "branch_name": "agent/x"}
    st.save()
    return st


def _disk_pid(repo):
    return json.loads((repo / ".agent_run" / "run_meta.json").read_text("utf-8"))["server_pid"]


def test_handle_halt_kills_server_before_commit(repo, monkeypatch):
    order = []
    monkeypatch.setattr(uat, "kill_tree", lambda pid, proc=None: order.append("kill"))
    monkeypatch.setattr(uat, "process_gone", lambda pid: True)
    monkeypatch.setattr(gitops, "checkpoint", lambda r, m: order.append("commit"))
    st = _halt_state(repo, 1234)
    assert handle_halt(repo, st, Halt("FAILED_UAT", "x")) == 1
    assert order == ["kill", "commit"]
    assert _disk_pid(repo) is None


def test_handle_halt_refusal_with_pid_no_commit(repo, monkeypatch):
    order = []
    monkeypatch.setattr(uat, "kill_tree", lambda pid, proc=None: order.append("kill"))
    monkeypatch.setattr(uat, "process_gone", lambda pid: True)
    monkeypatch.setattr(gitops, "checkpoint", lambda r, m: order.append("commit"))
    st = _halt_state(repo, 1234)
    assert handle_halt(repo, st, Halt("PORT_IN_USE", "port 1 is already in use")) == 1
    assert order == ["kill"]
    assert not (repo / ".agent" / "pitfalls.md").exists()


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


def test_run_recovers_before_run_in_progress(repo, monkeypatch, capsys):
    base = gitops.head_sha(repo)
    gitops.ensure_excluded(repo)
    gitops.create_branch(repo, "agent/x")
    _halt_state(repo, 4321).meta.update(base_commit_sha=base)
    order = []

    def fake_recover(state, cfg):
        order.append("recover")
        state.meta["server_pid"] = None
        state.save()

    monkeypatch.setattr(uat, "recover_orphan", fake_recover)
    monkeypatch.setattr(uat, "kill_tree", lambda *a, **k: order.append("kill"))
    real = halt.handle_halt
    monkeypatch.setattr(halt, "handle_halt", lambda r, s, h: order.append(h.status) or real(r, s, h))
    from code_runner.cli import parse_args
    args = parse_args(["run", "--no-baseline", "--skip-uat", "--prompt", "x"])
    assert pipeline.run(args, repo) == 1
    assert order == ["recover", "RUN_IN_PROGRESS"]
    assert gitops.current_branch(repo) == "agent/x"


def _halted_run(repo):
    base = gitops.head_sha(repo)
    gitops.ensure_excluded(repo)
    gitops.create_branch(repo, "agent/x")
    st = RunState(repo)
    st.meta = {"base_commit_sha": base, "original_branch": "main", "branch_name": "agent/x", "server_pid": 999}
    st.save()


def test_abort_recovers_before_reset(repo, monkeypatch):
    _halted_run(repo)
    order = []

    def fake_recover(state, cfg):
        order.append("recover")
        state.meta["server_pid"] = None
        state.save()

    real_reset = gitops.reset_hard_and_clean
    monkeypatch.setattr(uat, "recover_orphan", fake_recover)
    monkeypatch.setattr(gitops, "reset_hard_and_clean", lambda r, b: order.append("reset") or real_reset(r, b))
    assert abort_run(repo) == 0
    assert order == ["recover", "reset"]


def test_abort_invalid_config_still_aborts(repo, monkeypatch):
    _halted_run(repo)
    (repo / ".agent" / "config.toml").write_text("bogus_key = 1\n", encoding="utf-8")
    with pytest.raises(halt.PreconditionError):
        config.load_config(repo)
    got = []
    monkeypatch.setattr(uat, "recover_orphan", lambda s, c: got.append(c))
    assert abort_run(repo) == 0
    assert got == [Config()]


def test_unexpected_exception_kills_server(repo, monkeypatch):
    from code_runner.cli import parse_args

    kills = []
    monkeypatch.setattr(pipeline, "init_run", lambda a, r, s: s.meta.update(server_pid=555, branch_name="b"))
    monkeypatch.setattr(pipeline, "plan_phase", lambda *a: mkplan())
    monkeypatch.setattr(pipeline, "code_phase", lambda *a: None)
    monkeypatch.setattr(pipeline, "test_phase", lambda *a: None)

    def boom(*a):
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "uat_phase", boom)
    monkeypatch.setattr(uat, "kill_tree", lambda pid, proc=None: kills.append(pid))
    monkeypatch.setattr(uat, "process_gone", lambda pid: True)
    monkeypatch.setattr(gitops, "checkpoint", lambda r, m: None)
    args = parse_args(["run", "--no-baseline", "--prompt", "x"])
    assert pipeline.run(args, repo) == 1
    assert kills == [555]
