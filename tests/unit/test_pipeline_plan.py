import json
import os
import subprocess

import litellm
import pytest

from code_runner import gitops, pipeline, plan, preflight, prompts
from code_runner.budget import Budget
from code_runner.cli import parse_args
from code_runner.halt import Halt
from code_runner.state import RunState
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
VALID = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
         '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}')
NOPE = VALID.replace("src/calc.py", "src/nope.py")
GOOD_BLOCK = "src/calc.py\n<<<<<<< SEARCH\n    return a - b\n\n\ndef sub\n=======\n    return a + b\n\n\ndef sub\n>>>>>>> REPLACE\n"


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=True).stdout


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "change")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setenv("PLANNER_MODEL", "openai/fake-planner")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = make_repo(tmp_path / "repo")
    monkeypatch.chdir(r)
    return r


class Fake:
    def __init__(self, answer=VALID, exc=None, before=None):
        self.answer, self.exc, self.before, self.calls = answer, exc, before, []

    def __call__(self, budget, phase, model, system, user, max_tokens):
        self.calls.append({"phase": phase, "model": model, "system": system, "user": user,
                           "max_tokens": max_tokens})
        if self.before:
            self.before()
        if self.exc:
            raise self.exc
        if isinstance(self.answer, list):
            return self.answer[len(self.calls) - 1]
        return self.answer


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    monkeypatch.setattr(pipeline.llm, "call", f)
    return f


def init(repo, *extra):
    args = parse_args(["run", "--no-baseline", "--skip-uat", "--prompt", "fix add", *extra])
    preflight.check(args, repo)
    state = RunState(repo)
    pipeline.init_run(args, repo, state)
    return args, state, Budget(args.max_tokens, args.max_cost, state)


def phase(repo, *extra):
    args, state, budget = init(repo, *extra)
    return pipeline.plan_phase(args, repo, state, budget)


def go(repo):
    args = parse_args(["run", "--no-baseline", "--skip-uat", "--prompt", "fix add"])
    preflight.check(args, repo)
    return pipeline.run(args, repo)


def pitfalls_file(repo, n):
    write(repo / ".agent" / "pitfalls.md", "".join(f"rule {i}\n" for i in range(1, n + 1)))
    commit(repo)


def test_user_message_sections():
    assert pipeline.planner_user_message("S", ["p1", "p2"], "MAP") == (
        "## Task\nS\n\n## Pitfalls (last 30 lines of .agent/pitfalls.md)\np1\np2\n\n## Repo map\nMAP")


def test_user_message_no_pitfalls():
    msg = pipeline.planner_user_message("S", [], "MAP")
    assert "## Pitfalls (last 30 lines of .agent/pitfalls.md)\n(none)\n\n" in msg


def test_plan_phase_writes_plan_json(repo, fake):
    result = phase(repo)
    path = repo / ".agent_run" / "plan.json"
    data = json.loads(path.read_text("utf-8"))
    assert data == dict(result)
    assert set(data) == set(plan.KEYS)
    assert data["TARGET_FILES"][0]["path"] == "src/calc.py"
    assert not list((repo / ".agent_run").glob("*.tmp"))
    assert git(repo, "status", "--porcelain") == ""


def test_plan_phase_call_arguments(repo, fake):
    phase(repo)
    c = fake.calls[0]
    assert c["phase"] == "plan"
    assert c["model"] == "openai/fake-planner"
    assert c["system"] == prompts.PLANNER_SYSTEM
    assert c["max_tokens"] == pipeline.PLANNER_MAX_TOKENS
    assert "fix add" in c["user"]
    assert "src/calc.py" in c["user"]


def test_plan_phase_last_30_pitfalls(repo, fake):
    pitfalls_file(repo, 40)
    phase(repo)
    user = fake.calls[0]["user"]
    assert "rule 11\n" in user
    assert "rule 40" in user
    assert "rule 10\n" not in user
    assert sum(1 for ln in user.splitlines() if ln.startswith("rule ")) == 30


@pytest.mark.parametrize("n", [30, 3])
def test_plan_phase_exactly_30_and_fewer(repo, fake, n):
    pitfalls_file(repo, n)
    phase(repo)
    lines = fake.calls[0]["user"].splitlines()
    for i in range(1, n + 1):
        assert f"rule {i}" in lines
    assert sum(1 for ln in lines if ln.startswith("rule ")) == n


def test_plan_phase_no_pitfalls_file(repo, fake):
    phase(repo)
    assert "(none)" in fake.calls[0]["user"]


def test_plan_phase_ignored_file_not_in_map(repo, fake):
    write(repo / ".agentignore", "legacy/\n")
    write(repo / "legacy" / "old.py", "x = 1\n")
    commit(repo)
    phase(repo)
    assert "legacy/old.py" not in fake.calls[0]["user"]


def test_plan_phase_scope_passed(repo, fake):
    write(repo / "lib" / "other.py", "x = 1\n")
    commit(repo)
    phase(repo, "--scope", "src")
    user = fake.calls[0]["user"]
    assert "src/calc.py" in user
    assert "lib/other.py" not in user


def test_plan_phase_unresolved_path(repo, fake):
    fake.answer = NOPE
    with pytest.raises(Halt) as e:
        phase(repo)
    assert e.value.status == "FAILED_PLAN"
    assert e.value.detail == "src/nope.py (unresolved)"
    assert not (repo / ".agent_run" / "plan.json").exists()


def test_plan_phase_bad_json(repo, fake):
    fake.answer = "not json"
    with pytest.raises(Halt) as e:
        phase(repo)
    assert e.value.status == "FAILED_PLAN"
    assert not (repo / ".agent_run" / "plan.json").exists()


def test_plan_phase_budget_before_send(repo, monkeypatch):
    def no_send(*a, **k):
        raise AssertionError("completion called")
    monkeypatch.setattr(litellm, "completion", no_send)
    args, state, _ = init(repo)
    budget = Budget(1, args.max_cost, state)
    with pytest.raises(Halt) as e:
        pipeline.plan_phase(args, repo, state, budget)
    assert e.value.status == "BUDGET_EXCEEDED"
    assert e.value.detail == "plan tokens"
    assert len((repo / ".agent_run" / "run_log.csv").read_bytes().splitlines()) == 1


def test_run_plan_failure_full_handling(repo, fake):
    fake.answer = NOPE
    calc = (repo / "src" / "calc.py").read_bytes()
    assert go(repo) == 1
    meta = json.loads((repo / ".agent_run" / "run_meta.json").read_text("utf-8"))
    assert gitops.head_sha(repo) == meta["base_commit_sha"]
    assert gitops.current_branch(repo) == meta["branch_name"]
    lines = (repo / ".agent" / "pitfalls.md").read_text("utf-8").splitlines()
    assert lines[-1] == "FAILED_PLAN: src/nope.py (unresolved)"
    assert (repo / "src" / "calc.py").read_bytes() == calc


GEN_BLOCK = ("tests/unit/test_calc.py\n<<<<<<< SEARCH\nfrom calc import sub  # noqa: E402\n=======\n"
             "from calc import add, sub  # noqa: E402\n>>>>>>> REPLACE\n\n"
             "tests/unit/test_calc.py\n<<<<<<< SEARCH\n    assert sub(5, 3) == 2\n=======\n"
             "    assert sub(5, 3) == 2\n\n\ndef test_add():\n    assert add(2, 3) == 5\n>>>>>>> REPLACE\n")


def test_run_happy_path_exits_zero(repo, fake, capsys, monkeypatch):
    monkeypatch.setenv("CODER_MODEL", "openai/fake-coder")
    fake.answer = [VALID, GOOD_BLOCK, GEN_BLOCK]
    base = gitops.head_sha(repo)
    assert go(repo) == 0
    out, err = capsys.readouterr()
    assert "not implemented" not in err
    assert "uat: skipped (--skip-uat)" in out
    assert git(repo, "log", "--format=%s", f"{base}..HEAD").splitlines() == ["feat: fix add"]
    assert not any(s.startswith("wip") for s in git(repo, "log", "--format=%s").splitlines())
    run_dir = repo / ".agent_run"
    archived = list((run_dir / "archive").iterdir())
    assert len(archived) == 1 and (archived[0] / "run_meta.json").is_file()
    assert not (run_dir / "run_meta.json").exists()
    assert "| total tokens |" in out
    assert "HALT" not in out
    assert not (repo / ".agent" / "pitfalls.md").exists()


def test_run_unexpected_exception(repo, fake, capsys):
    fake.exc = RuntimeError("boom")
    fake.before = lambda: write(repo / "src" / "y.py", "y = 1\n")
    assert go(repo) == 1
    err = capsys.readouterr().err
    assert "Traceback" in err
    assert "boom" in err
    assert git(repo, "log", "-1", "--format=%s").strip() == "wip: halted error"
    assert not (repo / ".agent" / "pitfalls.md").exists()


def test_run_in_progress_still_prints(repo, fake, capsys):
    git(repo, "checkout", "-b", "agent/x")
    log = git(repo, "log", "--all", "--oneline")
    assert go(repo) == 1
    out = capsys.readouterr().out
    assert "HALT RUN_IN_PROGRESS" in out
    assert "branch: agent/x" in out
    assert "code-runner abort" in out
    assert not (repo / ".agent" / "pitfalls.md").exists()
    assert git(repo, "log", "--all", "--oneline") == log
    assert fake.calls == []
