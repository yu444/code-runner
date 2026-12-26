import json
import subprocess

import pytest

from code_runner import gitops
from code_runner.halt import abort_run
from code_runner.state import RunState
from tests.support.repo_factory import make_repo

BRANCH = "agent/task-x"
MAIN_CALC = "def add(a, b):\n    return a - b\n\n\ndef sub(a, b):\n    return a - b\n"


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    return make_repo(tmp_path / "repo")


def _snapshot(repo):
    return (_git(repo, "log", "--all", "--format=%H"), _git(repo, "branch"), _git(repo, "status", "--porcelain"))


def _halted(repo):
    base = gitops.head_sha(repo)
    gitops.ensure_excluded(repo)
    gitops.create_branch(repo, BRANCH)
    state = RunState(repo)
    state.meta = {"base_commit_sha": base, "original_branch": "main", "branch_name": BRANCH, "server_pid": None}
    state.save()
    (state.dir / "task_spec.md").write_text("spec\n", encoding="utf-8")
    state.log_call("plan", "m", 1, 1, None, "ok")
    (repo / "src" / "calc.py").write_text("changed\n", encoding="utf-8")
    _git(repo, "commit", "-am", "agent change")
    (repo / "src" / "new.py").write_text("x = 1\n", encoding="utf-8")
    return base


def _archives(repo):
    root = repo / ".agent_run" / "archive"
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def _branches(repo):
    return _git(repo, "branch", "--list", BRANCH).strip()


def test_nothing_to_abort(repo, capsys):
    before = _snapshot(repo)
    assert abort_run(repo) == 0
    assert "nothing to abort" in capsys.readouterr().out
    assert not (repo / ".agent_run").exists()
    assert _snapshot(repo) == before


def test_nothing_to_abort_empty_run_dir(repo, capsys):
    old = repo / ".agent_run" / "archive" / "old"
    old.mkdir(parents=True)
    assert abort_run(repo) == 0
    assert "nothing to abort" in capsys.readouterr().out
    assert old.is_dir()
    assert _archives(repo) == [old]


def test_abort_on_agent_branch(repo, capsys):
    base = _halted(repo)
    assert abort_run(repo) == 0
    assert gitops.current_branch(repo) == "main"
    assert gitops.head_sha(repo) == base
    assert (repo / "src" / "calc.py").read_text(encoding="utf-8") == MAIN_CALC
    assert not (repo / "src" / "new.py").exists()
    assert _branches(repo) == ""
    run = repo / ".agent_run"
    for name in ("run_meta.json", "task_spec.md", "run_log.csv"):
        assert not (run / name).exists()
    arch = _archives(repo)
    assert len(arch) == 1
    assert sorted(p.name for p in arch[0].iterdir()) == ["run_log.csv", "run_meta.json", "task_spec.md"]
    out = capsys.readouterr().out
    assert f"on main at {base[:7]}" in out
    assert f"deleted branch {BRANCH}" in out
    assert "archived to .agent_run/archive/" in out


def test_abort_keeps_ignored_files(repo):
    (repo / ".gitignore").write_text(".env\n*.log\n", encoding="utf-8")
    _git(repo, "commit", "-am", "ignore logs")
    _halted(repo)
    (repo / ".env").write_text("X=1\n", encoding="utf-8")
    (repo / "build.log").write_text("log\n", encoding="utf-8")
    assert abort_run(repo) == 0
    assert (repo / ".env").read_text(encoding="utf-8") == "X=1\n"
    assert (repo / "build.log").read_text(encoding="utf-8") == "log\n"


def test_abort_does_not_clean_original_branch(repo):
    _halted(repo)
    (repo / "src" / "new.py").unlink()
    _git(repo, "checkout", "main")
    (repo / "notes.txt").write_text("n\n", encoding="utf-8")
    assert abort_run(repo) == 0
    assert (repo / "notes.txt").exists()
    assert _branches(repo) == ""
    assert len(_archives(repo)) == 1


def test_abort_rerun_after_reset_before_checkout(repo):
    base = _halted(repo)
    gitops.reset_hard_and_clean(repo, base)
    assert abort_run(repo) == 0
    assert gitops.current_branch(repo) == "main"
    assert _branches(repo) == ""
    assert len(_archives(repo)) == 1


def test_abort_rerun_branch_already_deleted(repo, capsys):
    _halted(repo)
    (repo / "src" / "new.py").unlink()
    _git(repo, "checkout", "main")
    _git(repo, "branch", "-D", BRANCH)
    assert abort_run(repo) == 0
    assert len(_archives(repo)) == 1
    assert capsys.readouterr().err == ""


def test_abort_twice(repo, capsys):
    _halted(repo)
    assert abort_run(repo) == 0
    capsys.readouterr()
    assert abort_run(repo) == 0
    assert "nothing to abort" in capsys.readouterr().out
    assert len(_archives(repo)) == 1


def test_abort_leftover_tmp_removed(repo):
    _halted(repo)
    tmp = repo / ".agent_run" / "archive" / "20200101T000000Z.tmp"
    tmp.mkdir(parents=True)
    (tmp / "junk.txt").write_text("j", encoding="utf-8")
    assert abort_run(repo) == 0
    assert not tmp.exists()
    arch = _archives(repo)
    assert len(arch) == 1 and not arch[0].name.endswith(".tmp")
    assert (arch[0] / "run_meta.json").is_file()


def test_abort_after_archive_rename(repo):
    _halted(repo)
    (repo / "src" / "new.py").unlink()
    _git(repo, "checkout", "main")
    _git(repo, "branch", "-D", BRANCH)
    run = repo / ".agent_run"
    old = run / "archive" / "20200101T000000Z"
    old.mkdir(parents=True)
    for name in ("task_spec.md", "run_log.csv"):
        (old / name).write_bytes((run / name).read_bytes())
        (run / name).unlink()
    assert abort_run(repo) == 0
    assert not (run / "run_meta.json").exists()
    assert sorted(p.name for p in old.iterdir()) == ["run_log.csv", "task_spec.md"]
    others = [p for p in _archives(repo) if p != old]
    assert len(others) == 1
    assert [p.name for p in others[0].iterdir()] == ["run_meta.json"]


def _assert_refused(repo, head, capsys, prefix):
    assert abort_run(repo) == 1
    assert capsys.readouterr().err.startswith(prefix)
    assert _branches(repo) != ""
    assert (repo / ".agent_run" / "run_meta.json").is_file()
    assert _archives(repo) == []
    assert gitops.head_sha(repo) == head


def test_abort_refuses_other_branch(repo, capsys):
    _halted(repo)
    _git(repo, "checkout", "-b", "feature")
    _assert_refused(repo, gitops.head_sha(repo), capsys, "error: on branch feature")


def test_abort_refuses_detached_head(repo, capsys):
    _halted(repo)
    _git(repo, "checkout", "--detach")
    head = gitops.head_sha(repo)
    assert (repo / "src" / "new.py").exists()
    _assert_refused(repo, head, capsys, "error: on branch HEAD")
    assert (repo / "src" / "new.py").exists()


def test_abort_bad_meta_raises(repo):
    run = repo / ".agent_run"
    run.mkdir()
    (run / "run_meta.json").write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        abort_run(repo)
    assert (run / "run_meta.json").is_file()


def test_abort_missing_key_raises(repo):
    run = repo / ".agent_run"
    run.mkdir()
    (run / "run_meta.json").write_text("{}", encoding="utf-8")
    before = _snapshot(repo)
    with pytest.raises(KeyError):
        abort_run(repo)
    assert (run / "run_meta.json").is_file()
    assert _snapshot(repo) == before
