import json
import os
import subprocess

import pytest

from code_runner import gitops, pipeline, prompts
from code_runner.budget import Budget
from code_runner.halt import Halt
from code_runner.state import RunState
from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
RETRY = {"phase": "test", "failure": "B", "diff": "+fix"}


def git(repo, *args, check=True):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=check)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for k in ENV_KEYS:
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setenv("CODER_MODEL", "openai/fake-coder")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = make_repo(tmp_path / "repo")
    monkeypatch.chdir(r)
    return r


class Recorder:
    def __init__(self, answer="", exc=None):
        self.answer, self.exc, self.calls = answer, exc, []

    def __call__(self, budget, phase, model, system, user, max_tokens):
        self.calls.append({"phase": phase, "model": model, "system": system, "user": user,
                           "max_tokens": max_tokens})
        if self.exc:
            raise self.exc
        return self.answer


@pytest.fixture
def rec(monkeypatch):
    r = Recorder()
    monkeypatch.setattr(pipeline.llm, "call", r)
    return r


def setup_state(repo, retries=(), tokens=0, cost=0.0, spec="fix add", base=None):
    gitops.ensure_excluded(repo)
    state = RunState(repo)
    state.meta = {"base_commit_sha": base or gitops.head_sha(repo), "branch_name": "agent/task-x",
                  "retries": list(retries), "total_tokens": tokens, "total_cost_usd": cost}
    state.dir.mkdir(parents=True, exist_ok=True)
    (state.dir / "task_spec.md").write_bytes(spec.encode("utf-8"))
    state.save()
    return state


def squash(repo, state):
    pipeline.squash_phase(None, repo, state, Budget(None, None, state))


def change(repo):
    write(repo / "src" / "calc.py", "def add(a, b):\n    return a + b\n")


def porcelain(repo):
    return git(repo, "status", "--porcelain", "--untracked-files=all").stdout


# --- pure helpers -------------------------------------------------------------

def test_subject_cut_to_72():
    s = pipeline.commit_subject("a" * 100 + "\nrest\n")
    assert s == "feat: " + "a" * 66 and len(s) == 72


def test_subject_exactly_72_unchanged():
    assert pipeline.commit_subject("b" * 66) == "feat: " + "b" * 66


def test_subject_short():
    assert pipeline.commit_subject("fix add") == "feat: fix add"


def test_subject_crlf_and_bom():
    assert pipeline.commit_subject("﻿fix add\r\nmore") == "feat: fix add"


def test_subject_cut_lands_on_space():
    s = pipeline.commit_subject("a" * 65 + " " + "b" * 10)
    assert s == "feat: " + "a" * 65 and len(s) == 71


def test_subject_empty_spec():
    assert pipeline.commit_subject("") == "feat:"


def test_subject_non_ascii_counts_chars():
    assert pipeline.commit_subject("é" * 100) == "feat: " + "é" * 66


def test_first_line_skips_blank():
    assert pipeline.first_line("\n  \n  Root -> Fix  \nsecond") == "Root -> Fix"


def test_first_line_empty():
    assert pipeline.first_line("") is None
    assert pipeline.first_line("  \n\n\t") is None


def test_pitfall_message():
    msg = pipeline.pitfall_message({"phase": "test", "failure": "F" * 3000, "diff": "+x"})
    assert msg.startswith("## Failure (truncated)\n")
    failure = msg.split("\n", 1)[1].split("\n\n## Diff applied by the retry\n")[0]
    assert len(failure) <= 2000
    assert "## Diff applied by the retry\n+x" in msg
    for diff in ("", None):
        m = pipeline.pitfall_message({"phase": "test", "failure": "F", "diff": diff})
        assert "## Diff applied by the retry\n(empty)" in m


def test_summary_table_known():
    assert pipeline.summary_table(2, 3, 75, 0.0000136) == (
        "| item | value |\n|---|---|\n| files changed | 2 |\n| tests passed | 3 |\n"
        "| total tokens | 75 |\n| total USD | 0.000014 |")


def test_summary_table_unknown():
    t = pipeline.summary_table(0, None, 0, None)
    assert "| tests passed | unknown |" in t
    assert "| total USD | unknown |" in t


# --- squash_phase -------------------------------------------------------------

def test_squash_phase_one_commit_with_untracked(repo, rec, capsys):
    base = gitops.head_sha(repo)
    change(repo)
    gitops.checkpoint(repo, "wip: one")
    write(repo / "src" / "more.py", "x = 1\n")
    gitops.checkpoint(repo, "wip: two")
    write(repo / "src" / "new.py", "y = 2\n")
    state = setup_state(repo, base=base)
    squash(repo, state)
    assert git(repo, "log", "--format=%s", f"{base}..HEAD").stdout.splitlines() == ["feat: fix add"]
    assert "src/new.py" in git(repo, "ls-tree", "-r", "--name-only", "HEAD").stdout
    assert porcelain(repo) == ""
    assert rec.calls == []
    assert "pitfall: no retries" in capsys.readouterr().out


def test_squash_phase_pitfall_uses_last_retry(repo, rec):
    rec.answer = "\nRoot -> Fix\nmore"
    change(repo)
    state = setup_state(repo, retries=[{"phase": "code", "failure": "A", "diff": "+aaa"}, RETRY])
    squash(repo, state)
    assert len(rec.calls) == 1
    c = rec.calls[0]
    assert c["max_tokens"] == 100 and c["phase"] == "pitfall"
    assert c["system"] == prompts.PITFALL_SYSTEM and c["model"] == "openai/fake-coder"
    assert "B" in c["user"] and "+fix" in c["user"] and "+aaa" not in c["user"]
    assert "\nA\n" not in c["user"]
    lines = (repo / ".agent" / "pitfalls.md").read_text("utf-8").splitlines()
    assert lines[-1] == "Root -> Fix"
    assert ".agent/" in porcelain(repo)


def test_squash_phase_appends_after_existing(repo, rec):
    write(repo / ".agent" / "pitfalls.md", "old")
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "pitfalls")
    rec.answer = "R -> F"
    change(repo)
    state = setup_state(repo, retries=[RETRY])
    squash(repo, state)
    assert (repo / ".agent" / "pitfalls.md").read_text("utf-8").splitlines() == ["old", "R -> F"]
    assert ".agent/pitfalls.md" not in git(repo, "show", "--name-only", "--format=", "HEAD").stdout


def test_squash_phase_empty_answer(repo, rec, capsys):
    rec.answer = "  \n"
    change(repo)
    squash(repo, setup_state(repo, retries=[RETRY]))
    assert "pitfall: empty answer dropped" in capsys.readouterr().out
    assert not (repo / ".agent" / "pitfalls.md").exists()


def test_tc182_cut_pitfall_reply_is_dropped(repo, monkeypatch, capsys):
    """TC-182 a cut pitfall reply is dropped and the run still ends with its commit."""
    base = gitops.head_sha(repo)
    change(repo)
    state = setup_state(repo, retries=[RETRY])
    with FakeLLM([{"text": "half a li", "finish_reason": "length"}]) as fake:
        monkeypatch.setenv("OPENAI_API_BASE", fake.url)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        pipeline.squash_phase(None, repo, state, Budget(300000, 5.0, state))
    assert [r["max_tokens"] for r in fake.requests] == [100]
    assert "pitfall: empty answer dropped" in capsys.readouterr().out
    assert not (repo / ".agent" / "pitfalls.md").exists()
    assert git(repo, "log", "--format=%s", f"{base}..HEAD").stdout.splitlines() == ["feat: fix add"]


def test_squash_phase_budget_skip(repo, rec, capsys):
    rec.exc = Halt("BUDGET_EXCEEDED", "pitfall tokens")
    base = gitops.head_sha(repo)
    change(repo)
    squash(repo, setup_state(repo, retries=[RETRY]))
    assert "pitfall: skipped, no budget left (pitfall tokens)" in capsys.readouterr().out
    assert git(repo, "log", "--format=%s", f"{base}..HEAD").stdout.splitlines() == ["feat: fix add"]
    assert not (repo / ".agent" / "pitfalls.md").exists()


def test_squash_phase_other_halt_reraised(repo, rec):
    rec.exc = Halt("FAILED_PATCH", "x")
    change(repo)
    with pytest.raises(Halt) as e:
        squash(repo, setup_state(repo, retries=[RETRY]))
    assert e.value.status == "FAILED_PATCH"


def test_squash_phase_hook_failure(repo, rec):
    hook = repo / ".git" / "hooks" / "pre-commit"
    write(hook, "#!/bin/sh\nexit 1\n")
    os.chmod(hook, 0o755)
    base = gitops.head_sha(repo)
    change(repo)
    state = setup_state(repo, retries=[RETRY])
    with pytest.raises(Halt) as e:
        squash(repo, state)
    assert e.value.status == "FAILED_COMMIT_HOOK" and e.value.detail == "feat: fix add"
    assert gitops.head_sha(repo) == base
    assert git(repo, "diff", "--cached", "--quiet", check=False).returncode == 1
    assert rec.calls == []
    assert (repo / ".agent_run" / "run_meta.json").is_file()


def test_squash_phase_archive_and_summary_agree(repo, rec, capsys):
    change(repo)
    state = setup_state(repo, tokens=75, cost=None)
    state.tests_passed = 2
    squash(repo, state)
    out = capsys.readouterr().out
    assert "| total tokens | 75 |" in out
    assert "| total USD | unknown |" in out
    assert "| tests passed | 2 |" in out
    archived = list((repo / ".agent_run" / "archive").iterdir())
    assert len(archived) == 1
    assert json.loads((archived[0] / "run_meta.json").read_text("utf-8"))["total_tokens"] == 75
    assert not (repo / ".agent_run" / "run_meta.json").exists()


def test_squash_phase_nothing_to_commit(repo, rec, capsys):
    base = gitops.head_sha(repo)
    squash(repo, setup_state(repo))
    out = capsys.readouterr().out
    assert "squash: nothing to commit" in out
    assert gitops.head_sha(repo) == base
    assert "| files changed | 0 |" in out
