import pytest

from code_runner.halt import STATUSES, Halt, PreconditionError

EXPECTED = [
    "RUN_IN_PROGRESS", "FAILED_PLAN", "FAILED_PATCH", "FAILED_NO_TESTS", "FAILED_TEST_RUNNER",
    "FAILED_MISSING_DEPENDENCY", "FAILED_UNIT_TESTS", "FAILED_REGRESSION", "PORT_IN_USE",
    "FAILED_SERVER_START", "FAILED_UAT", "INTERRUPTED", "FAILED_COMMIT_HOOK", "BUDGET_EXCEEDED",
    "REPLY_CUT_OFF",
]


def test_halt_fields():
    h = Halt("FAILED_PLAN", "invalid plan")
    assert h.status == "FAILED_PLAN"
    assert h.detail == "invalid plan"
    assert str(h) == "FAILED_PLAN: invalid plan"
    assert isinstance(h, Exception)


def test_halt_all_15_statuses():
    assert len(STATUSES) == 15
    assert list(STATUSES) == EXPECTED
    for s in STATUSES:
        assert Halt(s, "d").status == s


def test_halt_unknown_status():
    with pytest.raises(ValueError):
        Halt("FAILED", "x")
    with pytest.raises(ValueError):
        Halt("failed_plan", "x")


def test_precondition_error():
    e = PreconditionError("not a Git repository")
    assert str(e) == "not a Git repository"
    assert e.message == "not a Git repository"
    assert not isinstance(e, Halt)


# --- T07: automatic halt handler -------------------------------------------------------------

import os
import subprocess
import sys
from pathlib import Path

from code_runner.halt import append_pitfall, handle_halt, pitfall_line
from code_runner.state import RunState
from tests.support.repo_factory import make_repo

ROOT = Path(__file__).resolve().parents[2]


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=True).stdout


@pytest.mark.parametrize("halt, expected", [
    (Halt("FAILED_PLAN", "src/nope.py (unresolved)"), "FAILED_PLAN: src/nope.py (unresolved)"),
    (Halt("FAILED_PLAN", "plan is not valid JSON"), "FAILED_PLAN: invalid plan (unresolved)"),
    (Halt("BUDGET_EXCEEDED", "plan tokens"), "BUDGET_EXCEEDED: plan tokens (unresolved)"),
    (Halt("FAILED_UAT", "a\nb"), "FAILED_UAT: a (unresolved)"),
    (Halt("FAILED_PLAN", "src/x.py (unresolved)\nsecond line"), "FAILED_PLAN: src/x.py (unresolved)"),
    (Halt("REPLY_CUT_OFF", "plan reply cut off at 8000 tokens"),
     "REPLY_CUT_OFF: plan reply cut off at 8000 tokens (unresolved)"),
], ids=["test_pitfall_line_plan_path", "test_pitfall_line_plan_invalid", "test_pitfall_line_other_status",
        "test_pitfall_line_multiline_detail", "test_pitfall_line_plan_multiline_cut_first",
        "test_pitfall_line_reply_cut_off"])
def test_pitfall_line(halt, expected):
    assert pitfall_line(halt) == expected


def test_append_pitfall_creates_file(tmp_path):
    append_pitfall(tmp_path, "line")
    assert (tmp_path / ".agent" / "pitfalls.md").read_bytes() == b"line\n"


def test_append_pitfall_adds_newline(tmp_path):
    p = tmp_path / ".agent" / "pitfalls.md"
    p.parent.mkdir()
    p.write_bytes(b"old")
    append_pitfall(tmp_path, "new")
    assert p.read_bytes() == b"old\nnew\n"


def test_append_pitfall_keeps_crlf_bytes(tmp_path):
    p = tmp_path / ".agent" / "pitfalls.md"
    p.parent.mkdir()
    p.write_bytes(b"a\r\nb\r\n")
    append_pitfall(tmp_path, "new")
    assert p.read_bytes() == b"a\r\nb\r\nnew\n"


def test_append_pitfall_empty_existing_file(tmp_path):
    p = tmp_path / ".agent" / "pitfalls.md"
    p.parent.mkdir()
    p.write_bytes(b"")
    append_pitfall(tmp_path, "new")
    assert p.read_bytes() == b"new\n"


def test_append_pitfall_twice_appends_in_order(tmp_path):
    append_pitfall(tmp_path, "one")
    append_pitfall(tmp_path, "two")
    assert (tmp_path / ".agent" / "pitfalls.md").read_bytes() == b"one\ntwo\n"


def _state(repo, branch):
    git(repo, "checkout", "-b", branch)
    s = RunState(repo)
    s.meta = {"branch_name": branch}
    return s


def _pitfalls(repo):
    return (repo / ".agent" / "pitfalls.md").read_text("utf-8").splitlines()


def test_handle_halt_commits_wip(tmp_path, capsys):
    repo = make_repo(tmp_path / "repo")
    state = _state(repo, "agent/task-1")
    (repo / "src" / "x.py").write_text("x = 1\n", encoding="utf-8")
    assert handle_halt(repo, state, Halt("FAILED_UNIT_TESTS", "tests/unit/test_calc.py::test_sub")) == 1
    assert git(repo, "log", "-1", "--format=%s").strip() == "wip: halted FAILED_UNIT_TESTS"
    files = git(repo, "show", "--name-only", "--format=", "HEAD").split()
    assert "src/x.py" in files
    assert ".agent/pitfalls.md" not in files
    assert _pitfalls(repo)[-1] == "FAILED_UNIT_TESTS: tests/unit/test_calc.py::test_sub (unresolved)"
    out = capsys.readouterr().out
    assert "HALT FAILED_UNIT_TESTS:" in out
    assert "branch: agent/task-1" in out
    assert "git log" in out
    assert "code-runner abort" in out


def test_handle_halt_clean_tree_no_commit(tmp_path):
    repo = make_repo(tmp_path / "repo")
    state = _state(repo, "agent/task-1")
    head = git(repo, "rev-parse", "HEAD")
    assert handle_halt(repo, state, Halt("FAILED_PLAN", "src/nope.py (unresolved)")) == 1
    assert git(repo, "rev-parse", "HEAD") == head
    assert _pitfalls(repo)[-1] == "FAILED_PLAN: src/nope.py (unresolved)"


def test_handle_halt_commit_hook_keeps_staged(tmp_path):
    repo = make_repo(tmp_path / "repo")
    state = _state(repo, "agent/task-1")
    head = git(repo, "rev-parse", "HEAD")
    with open(repo / "src" / "calc.py", "a", encoding="utf-8", newline="\n") as f:
        f.write("# x\n")
    git(repo, "add", "src/calc.py")
    assert handle_halt(repo, state, Halt("FAILED_COMMIT_HOOK", "feat: x")) == 1
    assert git(repo, "rev-parse", "HEAD") == head
    assert "src/calc.py" in git(repo, "diff", "--cached", "--name-only").split()
    assert _pitfalls(repo)[-1] == "FAILED_COMMIT_HOOK: feat: x (unresolved)"


@pytest.mark.parametrize("status", ["RUN_IN_PROGRESS", "PORT_IN_USE"])
def test_handle_halt_preflight_refusals(tmp_path, capsys, status):
    repo = make_repo(tmp_path / "repo")
    state = RunState(repo)
    (repo / "src" / "y.py").write_text("y = 1\n", encoding="utf-8")
    head = git(repo, "rev-parse", "HEAD")
    assert handle_halt(repo, state, Halt(status, "refused")) == 1
    assert git(repo, "rev-parse", "HEAD") == head
    assert not (repo / ".agent" / "pitfalls.md").exists()
    out = capsys.readouterr().out
    assert status in out
    assert "code-runner abort" in out


@pytest.mark.parametrize("module", ["code_runner.halt", "code_runner.gitops", "code_runner.plan"])
def test_halt_imports_without_cycle(module):
    r = subprocess.run([sys.executable, "-c", f"import {module}"], cwd=ROOT, capture_output=True, text=True,
                       check=False)
    assert r.returncode == 0, r.stderr
