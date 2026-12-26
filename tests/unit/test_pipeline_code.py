import json
import os
import subprocess
from types import SimpleNamespace

import litellm
import pytest

from code_runner import gitops, pipeline, preflight, prompts
from code_runner.budget import Budget
from code_runner.cli import parse_args
from code_runner.halt import Halt
from code_runner.plan import Plan
from code_runner.state import RunState
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
VALID = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
         '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}')
GOOD = ("src/calc.py\n<<<<<<< SEARCH\ndef add(a, b):\n    return a - b\n=======\n"
        "def add(a, b):\n    return a + b\n>>>>>>> REPLACE\n")
BAD = "src/calc.py\n<<<<<<< SEARCH\nnot in the file\n=======\nx = 1\n>>>>>>> REPLACE\n"


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=True).stdout


def write(path, text, newline="\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline=newline) as f:
        f.write(text)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setenv("PLANNER_MODEL", "openai/fake-planner")
    monkeypatch.setenv("CODER_MODEL", "openai/fake-coder")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = make_repo(tmp_path / "repo")
    monkeypatch.chdir(r)
    return r


class Script:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, budget, phase, model, system, user, max_tokens):
        self.calls.append({"phase": phase, "model": model, "system": system, "user": user,
                           "max_tokens": max_tokens})
        return self.answers[len(self.calls) - 1]


def script(monkeypatch, *answers):
    s = Script(answers)
    monkeypatch.setattr(pipeline.llm, "call", s)
    return s


def mkplan(targets=(("src/calc.py", False),), context=(), steps=("fix add",)):
    return Plan(TARGET_FILES=[{"path": p, "new": n} for p, n in targets], CONTEXT_FILES=list(context),
                TEST_FILES=["tests/unit/test_calc.py"], TEST_CLASSES=[], STEP_PLAN=list(steps))


def init(repo, max_tokens=None):
    args = parse_args(["run", "--no-baseline", "--skip-uat", "--prompt", "fix add"])
    preflight.check(args, repo)
    state = RunState(repo)
    pipeline.init_run(args, repo, state)
    return args, state, Budget(max_tokens or args.max_tokens, args.max_cost, state)


def meta(repo):
    return json.loads((repo / ".agent_run" / "run_meta.json").read_text("utf-8"))


def code(repo, plan_obj, max_tokens=None):
    args, state, budget = init(repo, max_tokens)
    pipeline.code_phase(args, repo, state, budget, plan_obj)


def test_user_message_sections(repo):
    write(repo / "src" / "util.py", "UTIL_MARKER_123 = 1\n")
    msg = pipeline.coder_user_message(mkplan(context=["src/util.py"], steps=["a", "b"]), repo)
    order = ["## Plan", "1. a", "2. b", "## Read-only files", "### src/util.py", "UTIL_MARKER_123",
             "## Editable files", "### src/calc.py", "return a - b"]
    idx = [msg.index(s) for s in order]
    assert idx == sorted(idx)


def test_user_message_only_plan_files(repo):
    write(repo / "src" / "other.py", "OTHER_MARKER_987 = 1\n")
    assert "OTHER_MARKER_987" not in pipeline.coder_user_message(mkplan(), repo)


def test_user_message_no_context(repo):
    msg = pipeline.coder_user_message(mkplan(), repo)
    assert "## Read-only files (do not change)\n(none)" in msg


def test_user_message_new_target(repo):
    msg = pipeline.coder_user_message(mkplan(targets=[("src/new.py", True)]), repo)
    assert "### src/new.py\n(new file: does not exist yet; return its full content)" in msg


def test_user_message_crlf_shown_as_lf(repo):
    write(repo / "src" / "calc.py", "a = 1\nb = 2\n", newline="\r\n")
    assert b"\r\n" in (repo / "src" / "calc.py").read_bytes()
    msg = pipeline.coder_user_message(mkplan(), repo)
    assert "\r" not in msg
    assert "a = 1\nb = 2\n" in msg


def test_file_section_refuses_outside(repo):
    with pytest.raises(ValueError):
        pipeline._file_section(repo, "../outside.py")


def test_code_phase_applies_and_checkpoints(repo, monkeypatch):
    s = script(monkeypatch, GOOD)
    code(repo, mkplan())
    assert "return a + b" in (repo / "src" / "calc.py").read_text("utf-8")
    assert git(repo, "log", "-1", "--format=%s").strip() == "wip: phase-2 code generation"
    assert len(s.calls) == 1
    c = s.calls[0]
    assert (c["phase"], c["system"], c["max_tokens"]) == ("code", prompts.CODER_SYSTEM, pipeline.CODER_MAX_TOKENS)
    assert c["model"] == "openai/fake-coder"
    assert meta(repo)["retries"] == []


def test_code_phase_new_file(repo, monkeypatch):
    script(monkeypatch, "src/new.py\n```\nNEW = 1\n```\n")
    code(repo, mkplan(targets=[("src/new.py", True)]))
    assert (repo / "src" / "new.py").read_text("utf-8") == "NEW = 1\n"
    assert git(repo, "log", "-1", "--format=%s").strip() == "wip: phase-2 code generation"
    assert git(repo, "ls-files", "src/new.py").strip() == "src/new.py"


def test_retry_with_block_message(repo, monkeypatch):
    s = script(monkeypatch, BAD, GOOD)
    current = (repo / "src" / "calc.py").read_text("utf-8")
    code(repo, mkplan())
    assert len(s.calls) == 2
    assert s.calls[1]["system"] == prompts.RETRY_SYSTEM
    user = s.calls[1]["user"]
    assert user.index("## Plan") < user.index("## Rejected patch")
    assert "SEARCH matched 0 times" in user
    assert "## Rejected block" in user
    assert "not in the file" in user
    assert "## Current content" in user
    assert current in user
    retries = meta(repo)["retries"]
    assert len(retries) == 1
    assert retries[0]["phase"] == "code"
    assert retries[0]["failure"] == "SEARCH matched 0 times"
    assert retries[0]["diff"]


def test_retry_without_block_message(repo, monkeypatch):
    s = script(monkeypatch, "z" * 3000, GOOD)
    current = (repo / "src" / "calc.py").read_text("utf-8")
    code(repo, mkplan())
    user = s.calls[1]["user"]
    assert user.index("## Plan") < user.index("## Rejected patch")
    assert "no parsable block" in user
    prev = user.split("## Previous output (truncated)\n", 1)[1].split("\n\n## Editable files", 1)[0]
    assert 0 < len(prev) <= 2000
    assert current in user
    assert "## Rejected block" not in user


def test_second_rejection_halts_failed_patch(repo, monkeypatch):
    script(monkeypatch, BAD, BAD)
    before = (repo / "src" / "calc.py").read_bytes()
    args, state, budget = init(repo)
    head = gitops.head_sha(repo)
    with pytest.raises(Halt) as e:
        pipeline.code_phase(args, repo, state, budget, mkplan())
    assert (e.value.status, e.value.detail) == ("FAILED_PATCH", "src/calc.py")
    assert (repo / "src" / "calc.py").read_bytes() == before
    assert gitops.head_sha(repo) == head == meta(repo)["base_commit_sha"]
    assert meta(repo)["retries"] == []


def test_editable_set_excludes_context(repo, monkeypatch):
    write(repo / "src" / "util.py", "u = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "util")
    block = "src/util.py\n<<<<<<< SEARCH\nu = 1\n=======\nu = 2\n>>>>>>> REPLACE\n"
    s = script(monkeypatch, block, block)
    with pytest.raises(Halt) as e:
        code(repo, mkplan(context=["src/util.py"]))
    assert (e.value.status, e.value.detail) == ("FAILED_PATCH", "src/util.py")
    assert (repo / "src" / "util.py").read_text("utf-8") == "u = 1\n"
    user = s.calls[1]["user"]
    assert "outside editable set" in user
    assert "## Current content" not in user
    assert "## Rejected block" not in user


def no_completion(*a, **k):
    raise AssertionError("completion called")


def test_budget_halts_before_coder(repo, monkeypatch):
    monkeypatch.setattr(litellm, "completion", no_completion)
    with pytest.raises(Halt) as e:
        code(repo, mkplan(), max_tokens=pipeline.CODER_MAX_TOKENS - 1)
    assert (e.value.status, e.value.detail) == ("BUDGET_EXCEEDED", "code tokens")


def test_retry_budget_halts(repo, monkeypatch):
    calls = []

    def completion(**k):
        calls.append(k)
        if len(calls) > 1:
            raise AssertionError("second completion called")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=BAD))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20))

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "completion_cost", lambda **k: 0.0, raising=False)
    args, state, _ = init(repo)
    plan_obj = mkplan()
    prompt = litellm.token_counter(model="openai/fake-coder", messages=[
        {"role": "system", "content": prompts.CODER_SYSTEM},
        {"role": "user", "content": pipeline.coder_user_message(plan_obj, repo)}])
    budget = Budget(prompt + pipeline.CODER_MAX_TOKENS, args.max_cost, state)
    with pytest.raises(Halt) as e:
        pipeline.code_phase(args, repo, state, budget, plan_obj)
    assert (e.value.status, e.value.detail) == ("BUDGET_EXCEEDED", "code tokens")
    assert len(calls) == 1
    assert meta(repo)["retries"] == []


def test_run_failed_patch_full_handling(repo, monkeypatch):
    script(monkeypatch, VALID, BAD, BAD)
    args = parse_args(["run", "--no-baseline", "--skip-uat", "--prompt", "fix add"])
    preflight.check(args, repo)
    assert pipeline.run(args, repo) == 1
    lines = (repo / ".agent" / "pitfalls.md").read_text("utf-8").splitlines()
    assert lines[-1] == "FAILED_PATCH: src/calc.py (unresolved)"
    assert gitops.head_sha(repo) == meta(repo)["base_commit_sha"]
    assert git(repo, "status", "--porcelain", "--", "src", "tests") == ""
    assert "wip: halted" not in git(repo, "reflog")


def test_code_phase_prints_file_count(repo, monkeypatch, capsys):
    script(monkeypatch, GOOD)
    code(repo, mkplan())
    assert "code: patch applied (1 file(s))" in capsys.readouterr().out


@pytest.mark.parametrize("path", [".env", "../outside.py", "src/util.py"])
def test_retry_message_non_target_path_uses_form2(repo, path):
    write(repo / ".env", "SECRET_MARKER_987=1\n")
    write(repo / "src" / "util.py", "UTIL_MARKER_555 = 1\n")
    rej = pipeline.patcher.PatchRejected("outside editable set", path, "BLOCK_TEXT_XYZ")
    msg = pipeline.coder_retry_message(rej, "previous output", mkplan(context=["src/util.py"]), repo)
    assert msg.startswith("## Plan")
    assert "## Rejected block" not in msg and "## Current content" not in msg
    assert "SECRET_MARKER_987" not in msg and "UTIL_MARKER_555" not in msg
    assert "## Previous output (truncated)" in msg and "### src/calc.py" in msg


def test_retry_message_new_target_form1(repo):
    rej = pipeline.patcher.PatchRejected("bad block", "src/new.py", "BLOCK_TEXT_XYZ")
    msg = pipeline.coder_retry_message(rej, "prev", mkplan(targets=(("src/new.py", True),)), repo)
    assert "## Rejected block\nBLOCK_TEXT_XYZ" in msg
    assert msg.index("## Current content") < msg.index("(new file: does not exist yet; return its full content)")


def test_retry_message_no_path_uses_form2(repo):
    rej = pipeline.patcher.PatchRejected("no parsable block", None, None)
    msg = pipeline.coder_retry_message(rej, "x" * 5000, mkplan(), repo)
    assert "## Rejected block" not in msg
    assert "Reason: no parsable block" in msg
    assert "def add(a, b):" in msg
