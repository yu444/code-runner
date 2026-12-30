import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import litellm
import pytest

from code_runner import chat_llm, chat_snap, gitops
from code_runner.chat import Session
from code_runner.chat_llm import TurnResult
from code_runner.config import Config
from tests.support.repo_factory import make_repo

CALC = "src/calc.py"
TEST = "tests/unit/test_calc.py"


@pytest.fixture
def crepo(tmp_path):
    root = make_repo(tmp_path / "r", chat=True)
    gitops.ensure_excluded(root)
    git(root, "config", "core.autocrlf", "false")
    return root


def session(root, answers=(), **cfg):
    s = Session(root, "openai/fake-coder", Config(**cfg), None, None, 5.0, 100000)
    queue = list(answers)

    def read_line(prompt):
        if not queue:
            raise AssertionError("read_line called with no answer queued")
        return queue.pop(0)

    s.read_line = read_line
    return s


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=True).stdout


def begin(s, text="req"):
    """What run_request plus the first edit do: a new request number and its snapshot entry."""
    s.request_no += 1
    s.current_request_text = text
    s.snapshots.append({"request": s.request_no, "text": text, "sha": chat_snap.take_snapshot(s.root)})


def write(root, rel, data: bytes):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def test_restore_modified_created_deleted(crepo):
    calc0 = (crepo / CALC).read_bytes()
    test0 = (crepo / TEST).read_bytes()
    sha = chat_snap.take_snapshot(crepo)
    write(crepo, CALC, b"changed\n")
    write(crepo, "src/new/deep.py", b"x = 1\n")
    (crepo / TEST).unlink()
    assert chat_snap.restore_snapshot(crepo, sha) == (2, 1)
    assert (crepo / CALC).read_bytes() == calc0
    assert (crepo / TEST).read_bytes() == test0
    assert not (crepo / "src" / "new").exists()


@pytest.mark.parametrize("autocrlf", ["false", "true"])
def test_restore_keeps_crlf(crepo, autocrlf):
    git(crepo, "config", "core.autocrlf", "false")
    write(crepo, "crlf.txt", b"x\r\ny\r\n")
    git(crepo, "add", "crlf.txt")
    git(crepo, "commit", "-m", "crlf")
    git(crepo, "config", "core.autocrlf", autocrlf)
    sha = chat_snap.take_snapshot(crepo)
    write(crepo, "crlf.txt", b"a\nb\n")
    chat_snap.restore_snapshot(crepo, sha)
    assert (crepo / "crlf.txt").read_bytes() == b"x\r\ny\r\n"


def test_restore_read_only(crepo):
    p = crepo / CALC
    calc0 = p.read_bytes()
    os.chmod(p, stat.S_IREAD)
    sha = chat_snap.take_snapshot(crepo)
    os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
    p.write_bytes(b"changed\n")
    os.chmod(p, stat.S_IREAD)
    created = crepo / "src" / "ro.py"
    created.write_bytes(b"x\n")
    os.chmod(created, stat.S_IREAD)
    try:
        chat_snap.restore_snapshot(crepo, sha)
        assert p.read_bytes() == calc0
        assert not os.access(p, os.W_OK)
        assert not created.exists()
    finally:
        os.chmod(p, stat.S_IWRITE | stat.S_IREAD)


def test_restore_never_touches_ignored_or_agent_run(crepo):
    sha = chat_snap.take_snapshot(crepo)
    write(crepo, ".env", b"SECRET=1\n")
    write(crepo, ".agent_run/x.json", b"{}")
    chat_snap.restore_snapshot(crepo, sha)
    assert (crepo / ".env").read_bytes() == b"SECRET=1\n"
    assert (crepo / ".agent_run" / "x.json").read_bytes() == b"{}"


def test_undo_nothing(crepo, capsys):
    before = git(crepo, "status", "--porcelain")
    chat_snap.undo(session(crepo))
    assert "nothing to undo" in capsys.readouterr().out
    assert git(crepo, "status", "--porcelain") == before


def test_undo_two_requests(crepo):
    calc0 = (crepo / CALC).read_bytes()
    test0 = (crepo / TEST).read_bytes()
    s = session(crepo)
    begin(s, "one")
    write(crepo, CALC, b"r1\n")
    (crepo / TEST).unlink()
    chat_snap.record_after(s)
    begin(s, "two")
    write(crepo, "src/new.py", b"n\n")
    write(crepo, CALC, b"r2\n")
    chat_snap.record_after(s)
    chat_snap.undo(s)
    assert (crepo / CALC).read_bytes() == b"r1\n"
    assert not (crepo / "src" / "new.py").exists()
    assert not (crepo / TEST).exists()
    chat_snap.undo(s)
    assert (crepo / CALC).read_bytes() == calc0
    assert (crepo / TEST).read_bytes() == test0
    assert "request 2 was undone" in s.messages[-2]["content"]
    assert "request 1 was undone" in s.messages[-1]["content"]
    assert s.snapshots == []


def test_undo_outside_change_n_then_y(crepo, capsys):
    calc0 = (crepo / CALC).read_bytes()
    for answer in ("n", None):
        s = session(crepo, [answer])
        begin(s)
        write(crepo, CALC, b"session\n")
        chat_snap.record_after(s)
        write(crepo, CALC, b"outside\n")
        chat_snap.undo(s)
        out = capsys.readouterr().out
        assert "src/calc.py" in out and "undo cancelled" in out
        assert (crepo / CALC).read_bytes() == b"outside\n"
        assert len(s.snapshots) == 1
        write(crepo, CALC, calc0)
    s = session(crepo, ["y"])
    begin(s)
    write(crepo, CALC, b"session\n")
    chat_snap.record_after(s)
    write(crepo, CALC, b"outside\n")
    chat_snap.undo(s)
    assert (crepo / CALC).read_bytes() == calc0
    assert s.snapshots == []


def test_undo_entry_without_sha(crepo, capsys):
    s = session(crepo)
    s.snapshots.append({"request": 1, "text": "x", "sha": None})
    write(crepo, CALC, b"keep\n")
    chat_snap.undo(s)
    assert "has no snapshot" in capsys.readouterr().out
    assert (crepo / CALC).read_bytes() == b"keep\n"
    assert len(s.snapshots) == 1


def test_undo_entry_without_after_asks_nothing(crepo):
    calc0 = (crepo / CALC).read_bytes()
    s = session(crepo, [])
    begin(s)
    write(crepo, CALC, b"edit\n")
    chat_snap.undo(s)
    assert (crepo / CALC).read_bytes() == calc0


def test_record_after_only_current_request(crepo):
    s = session(crepo)
    begin(s)
    s.request_no = 2
    chat_snap.record_after(s)
    assert "after" not in s.snapshots[-1]
    s.request_no = 1
    write(crepo, CALC, b"x\n")
    chat_snap.record_after(s)
    assert s.snapshots[-1]["after"] == gitops.worktree_tree(crepo)


def test_session_diff_includes_untracked_and_excludes_predirty(crepo):
    write(crepo, "requirements.txt", b"pytest\nDIRTYMARK\n")
    s = session(crepo)
    begin(s)
    write(crepo, CALC, b"def add(a, b):\n    return a + b\n")
    write(crepo, "src/new.py", b"NEWLINE = 1\n")
    diff = chat_snap.session_diff(s)
    assert "diff --git a/src/calc.py" in diff
    assert "+NEWLINE = 1" in diff
    assert "DIRTYMARK" not in diff
    assert "requirements.txt" not in diff


def hook(root, body):
    p = Path(root) / ".git" / "hooks" / "pre-commit"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write("#!/bin/sh\n" + body + "\n")
    if os.name != "nt":
        os.chmod(p, 0o755)


def test_commit_only_session_files_and_hooks_run(crepo, capsys):
    write(crepo, "notes.txt", b"notes\n")
    write(crepo, "other.txt", b"other\n")
    git(crepo, "add", "other.txt")
    with open(crepo / ".git" / "info" / "exclude", "a", encoding="utf-8", newline="\n") as f:
        f.write("hook.txt\n")
    hook(crepo, "echo hook-ran > hook.txt\nexit 0")
    s = session(crepo)
    begin(s)
    write(crepo, CALC, b"def add(a, b):\n    return a + b\n")
    chat_snap.commit_session(s, "fix add")
    out = capsys.readouterr().out
    head = git(crepo, "rev-parse", "HEAD").strip()
    assert re.search(r"committed [0-9a-f]{40}", out) and f"committed {head}" in out
    assert git(crepo, "show", "--name-only", "--format=", "HEAD").split() == [CALC]
    assert git(crepo, "diff", "--cached", "--name-only").split() == ["other.txt"]
    assert "?? notes.txt" in git(crepo, "status", "--porcelain")
    assert (crepo / "hook.txt").exists()


def test_commit_hook_fails_keeps_staged(crepo, capsys):
    hook(crepo, "echo nope\nexit 1")
    head0 = git(crepo, "rev-parse", "HEAD")
    s = session(crepo)
    begin(s)
    write(crepo, CALC, b"changed\n")
    chat_snap.commit_session(s, "fix add")
    out = capsys.readouterr().out
    assert "nope" in out and "commit failed" in out
    assert git(crepo, "rev-parse", "HEAD") == head0
    assert CALC in git(crepo, "diff", "--cached", "--name-only").split()


def test_commit_nothing(crepo, capsys):
    s = session(crepo)
    chat_snap.commit_session(s, "x")
    assert "nothing to commit" in capsys.readouterr().out
    begin(s)
    write(crepo, CALC, b"changed\n")
    chat_snap.commit_session(s, "first")
    assert "committed" in capsys.readouterr().out
    chat_snap.commit_session(s, "x")
    assert "nothing to commit" in capsys.readouterr().out


def test_commit_generate(crepo, capsys, monkeypatch):
    calls = []
    reply = {"value": TurnResult("Fix add\nmore", [], {})}

    def fake(sess, messages, tools):
        calls.append(messages)
        if isinstance(reply["value"], Exception):
            raise reply["value"]
        return reply["value"]

    monkeypatch.setattr(chat_llm, "stream_turn", fake)
    s = session(crepo, ["g", "y"])
    begin(s)
    write(crepo, CALC, b"changed\n")
    chat_snap.commit_session(s, "")
    assert len(calls) == 1 and "src/calc.py" in calls[0][1]["content"]
    assert git(crepo, "log", "-1", "--format=%s").strip() == "Fix add"

    def again(answers, value=None):
        if value is not None:
            reply["value"] = value
        head0 = git(crepo, "rev-parse", "HEAD")
        s = session(crepo, answers)
        begin(s)
        write(crepo, CALC, os.urandom(8).hex().encode() + b"\n")
        chat_snap.commit_session(s, "")
        out = capsys.readouterr().out
        return out, git(crepo, "rev-parse", "HEAD") != head0

    capsys.readouterr()
    out, moved = again(["g", "n"])
    assert "commit cancelled" in out and not moved
    out, moved = again([""])
    assert "commit cancelled" in out and not moved
    out, moved = again(["   "])
    assert "commit cancelled" in out and not moved
    out, moved = again([" G ", "Y"])
    assert moved and git(crepo, "log", "-1", "--format=%s").strip() == "Fix add"
    out, moved = again(["g"], RuntimeError("boom"))
    assert "error: boom" in out and "commit cancelled" in out and not moved
    out, moved = again(["g"], TurnResult("", [], {}))
    assert "commit cancelled" in out and not moved


@pytest.mark.parametrize("text", ["Fix the ad", ""])
def test_commit_generate_cut_reply(crepo, capsys, monkeypatch, text):
    calls = []

    def fake(sess, messages, tools):
        calls.append(messages)
        print(text, end="", flush=True)  # like the real one: no final newline
        return TurnResult(text, [], {}, True)

    monkeypatch.setattr(chat_llm, "stream_turn", fake)
    head0 = git(crepo, "rev-parse", "HEAD")
    s = session(crepo, ["g"])
    begin(s)
    write(crepo, CALC, b"changed\n")
    chat_snap.commit_session(s, "")
    out = capsys.readouterr().out
    lines = out.splitlines()
    at = lines.index(f"error: the reply was cut off at {chat_llm.MAX_REPLY_TOKENS} tokens")
    assert lines[at + 1] == "commit cancelled" and "proposed:" not in out
    assert git(crepo, "rev-parse", "HEAD") == head0 and git(crepo, "diff", "--cached") == ""
    assert (crepo / CALC).read_bytes() == b"changed\n" and len(calls) == 1


def test_commit_with_deleted_file(crepo):
    s = session(crepo)
    begin(s)
    (crepo / TEST).unlink()
    chat_snap.commit_session(s, "drop test")
    assert TEST not in git(crepo, "ls-tree", "-r", "--name-only", "HEAD").split()


def make_dirty(root):
    """The developer's own work from before the session: one tracked edit and one untracked file."""
    with open(Path(root) / "requirements.txt", "ab") as f:
        f.write(b"# DIRTYMARK\n")
    write(root, "notes.txt", b"NOTESMARK\n")


def state(root):
    files = [Path(root) / name for name in ("requirements.txt", "notes.txt")]
    return (git(root, "rev-parse", "HEAD"), git(root, "diff", "--cached"), git(root, "status", "--porcelain"),
            [p.read_bytes() if p.exists() else None for p in files])


@pytest.mark.parametrize("dirty", [False, True], ids=["clean", "dirty"])
def test_no_snapshot_means_no_changes(crepo, capsys, dirty):
    if dirty:
        make_dirty(crepo)
    before = state(crepo)
    s = session(crepo)
    capsys.readouterr()
    for line in ("/diff", "/commit mine", "/commit", "/undo"):
        s.handle_line(line)
    out = capsys.readouterr().out
    assert out.count("no changes in this session") == 1
    assert out.count("nothing to commit") == 2
    assert out.count("nothing to undo") == 1
    assert "MARK" not in out
    assert s.start_head and chat_snap.base_sha(s) == ""
    assert state(crepo) == before


def test_resumed_without_snapshot_ignores_start_head(crepo):
    make_dirty(crepo)
    s = session(crepo)
    data = s.to_dict()
    s.reset(data)
    assert s.start_head == git(crepo, "rev-parse", "HEAD").strip()
    assert chat_snap.session_diff(s) == ""
    assert chat_snap.session_files(s) == []


def test_new_session_ignores_old_session_edits(crepo, capsys):
    make_dirty(crepo)
    head0 = git(crepo, "rev-parse", "HEAD")
    s = session(crepo)
    begin(s)
    write(crepo, CALC, b"old session\n")
    chat_snap.record_after(s)
    s.handle_line("/new")
    capsys.readouterr()
    s.handle_line("/diff")
    assert "no changes in this session" in capsys.readouterr().out
    s.handle_line("/commit mine")
    assert "nothing to commit" in capsys.readouterr().out
    assert git(crepo, "rev-parse", "HEAD") == head0
    assert (crepo / CALC).read_bytes() == b"old session\n"


def test_dirty_start_with_change_diff_and_commit(crepo):
    make_dirty(crepo)
    s = session(crepo)
    begin(s)
    write(crepo, CALC, b"changed\n")
    write(crepo, "src/new.py", b"n = 1\n")
    diff = chat_snap.session_diff(s)
    assert "diff --git a/src/calc.py" in diff and "diff --git a/src/new.py" in diff
    assert "MARK" not in diff
    chat_snap.commit_session(s, "mine")
    assert git(crepo, "log", "-1", "--format=%s").strip() == "mine"
    assert sorted(git(crepo, "show", "--name-only", "--format=", "HEAD").split()) == [CALC, "src/new.py"]
    assert git(crepo, "status", "--porcelain").splitlines() == [" M requirements.txt", "?? notes.txt"]


def test_dirty_start_undo_restores_dirty_content(crepo, capsys):
    make_dirty(crepo)
    calc0 = (crepo / CALC).read_bytes()
    before = state(crepo)
    s = session(crepo)
    begin(s)
    write(crepo, "requirements.txt", b"overwritten\n")
    write(crepo, CALC, b"changed\n")
    chat_snap.record_after(s)
    chat_snap.undo(s)
    assert (crepo / CALC).read_bytes() == calc0
    assert b"# DIRTYMARK" in (crepo / "requirements.txt").read_bytes()
    assert state(crepo) == before
    capsys.readouterr()
    s.handle_line("/diff")
    assert "no changes in this session" in capsys.readouterr().out
    s.handle_line("/commit mine")
    assert "nothing to commit" in capsys.readouterr().out
    assert state(crepo) == before


def test_null_sha_entries_are_no_base(crepo):
    make_dirty(crepo)
    s = session(crepo)
    s.request_no = 1
    s.snapshots.append({"request": 1, "text": "x", "sha": None})
    write(crepo, CALC, b"changed\n")
    assert chat_snap.session_diff(s) == ""
    assert chat_snap.session_files(s) == []
    begin(s)
    write(crepo, "src/new.py", b"n = 1\n")
    assert chat_snap.session_files(s) == ["src/new.py"]


@pytest.mark.parametrize("snapshots", [[], [{"request": 1, "text": "x", "sha": None}]], ids=["none", "null-sha"])
def test_commit_without_base_returns_early_and_keeps_index(crepo, capsys, monkeypatch, snapshots):
    def no_model(*args):
        raise AssertionError("the model was called")

    monkeypatch.setattr(chat_llm, "stream_turn", no_model)
    make_dirty(crepo)
    git(crepo, "add", "requirements.txt")
    before = state(crepo)
    assert "DIRTYMARK" in before[1]
    s = session(crepo)
    s.snapshots.extend(snapshots)
    capsys.readouterr()
    s.handle_line("/commit")
    s.handle_line("/commit mine")
    assert capsys.readouterr().out.splitlines() == ["nothing to commit"] * 2
    assert state(crepo) == before


@pytest.mark.skipif(os.name == "nt", reason="exec bits are POSIX only")
def test_restore_exec_bit_posix(crepo):
    p = crepo / "run.sh"
    p.write_bytes(b"echo hi\n")
    os.chmod(p, 0o755)
    git(crepo, "add", "run.sh")
    git(crepo, "commit", "-m", "exec")
    sha = chat_snap.take_snapshot(crepo)
    os.chmod(p, 0o644)
    chat_snap.restore_snapshot(crepo, sha)
    assert os.stat(p).st_mode & 0o111


def test_restore_skips_symlink(crepo, capsys, monkeypatch):
    monkeypatch.setattr(gitops, "name_status", lambda *a: [("M", "link")])
    monkeypatch.setattr(gitops, "tree_modes", lambda *a: {"link": "120000"})
    assert chat_snap.restore_snapshot(crepo, "HEAD") == (0, 0)
    assert "skipped symlink link" in capsys.readouterr().out


# T27: requests that change nothing, and what a command can leave behind

def saved_snapshots(root):
    return json.loads((root / ".agent_run" / "chat" / "session.json").read_text("utf-8"))["snapshots"]


def nested_commit(sub, name):
    """Commit one new file in the repository `sub`, creating the repository when needed."""
    sub.mkdir(exist_ok=True)
    if not (sub / ".git").exists():
        git(sub, "init", "-b", "main")
    write(sub, name, b"x\n")
    git(sub, "add", "-A")
    git(sub, "-c", "user.name=Test User", "-c", "user.email=test@example.com", "commit", "-m", name)


@pytest.mark.parametrize("action", ["nothing", "ignored", "put-back"])
def test_record_after_drops_unchanged(crepo, action):
    s = session(crepo)
    s.messages.append({"role": "user", "content": "x"})
    begin(s)
    s.save()
    assert len(saved_snapshots(crepo)) == 1
    if action == "ignored":
        write(crepo, ".env", b"SECRET=1\n")
    elif action == "put-back":
        calc0 = (crepo / CALC).read_bytes()
        write(crepo, CALC, b"changed\n")
        write(crepo, CALC, calc0)
    chat_snap.record_after(s)
    assert s.snapshots == [] and saved_snapshots(crepo) == []


def test_record_after_drop_keeps_earlier_request(crepo):
    calc0 = (crepo / CALC).read_bytes()
    s = session(crepo)
    begin(s, "one")
    write(crepo, CALC, b"changed\n")
    chat_snap.record_after(s)
    begin(s, "two")
    chat_snap.record_after(s)
    assert [e["request"] for e in s.snapshots] == [1]
    chat_snap.undo(s)
    assert (crepo / CALC).read_bytes() == calc0 and s.snapshots == []


def test_record_after_keeps_entry_on_git_error(crepo, monkeypatch):
    def boom(root):
        raise gitops.GitError("boom")

    s = session(crepo)
    begin(s)
    monkeypatch.setattr(gitops, "worktree_tree", boom)
    chat_snap.record_after(s)
    assert len(s.snapshots) == 1 and "after" not in s.snapshots[0]


def test_record_after_keeps_null_sha(crepo):
    s = session(crepo)
    s.request_no = 1
    entry = {"request": 1, "text": "x", "sha": None}
    s.snapshots.append(dict(entry))
    chat_snap.record_after(s)
    assert s.snapshots == [entry]


def test_undo_keeps_file_ignored_before_request(crepo, capsys):
    env0 = (crepo / ".env").read_bytes()
    ignore0 = (crepo / ".gitignore").read_bytes()
    s = session(crepo)
    begin(s)
    write(crepo, ".gitignore", b"")
    write(crepo, "made.txt", b"made\n")
    chat_snap.record_after(s)
    chat_snap.undo(s)
    out = capsys.readouterr().out
    assert "kept .env (ignored by git)" in out and "restored 1 file(s), deleted 1 file(s)" in out
    assert (crepo / ".env").read_bytes() == env0
    assert (crepo / ".gitignore").read_bytes() == ignore0
    assert not (crepo / "made.txt").exists() and s.snapshots == []


def test_restore_without_gitignore_change_skips_ignore_check(crepo, monkeypatch):
    def boom(*args):
        raise AssertionError("is_ignored was called")

    monkeypatch.setattr(gitops, "is_ignored", boom)
    sha = chat_snap.take_snapshot(crepo)
    write(crepo, "made.txt", b"made\n")
    assert chat_snap.restore_snapshot(crepo, sha) == (0, 1)
    assert not (crepo / "made.txt").exists()


def test_undo_keeps_new_nested_repo(crepo, capsys):
    s = session(crepo)
    begin(s)
    nested_commit(crepo / "sub", "a.txt")
    write(crepo, "zz.txt", b"z\n")
    chat_snap.record_after(s)
    chat_snap.undo(s)
    assert "kept sub (nested repository)" in capsys.readouterr().out
    assert (crepo / "sub" / ".git").exists() and (crepo / "sub" / "a.txt").exists()
    assert not (crepo / "zz.txt").exists() and s.snapshots == []


def test_undo_keeps_changed_nested_repo(crepo, capsys):
    calc0 = (crepo / CALC).read_bytes()
    sub = crepo / "sub"
    nested_commit(sub, "a.txt")
    s = session(crepo)
    begin(s)
    nested_commit(sub, "b.txt")
    second = git(sub, "rev-parse", "HEAD")
    write(crepo, CALC, b"changed\n")
    chat_snap.record_after(s)
    chat_snap.undo(s)
    assert "kept sub (nested repository)" in capsys.readouterr().out
    assert git(sub, "rev-parse", "HEAD") == second
    assert (crepo / CALC).read_bytes() == calc0


def test_restore_file_and_folder_swapped(crepo):
    calc0 = (crepo / CALC).read_bytes()
    req0 = (crepo / "requirements.txt").read_bytes()
    sha = chat_snap.take_snapshot(crepo)
    (crepo / "requirements.txt").unlink()
    write(crepo, "requirements.txt/base.txt", b"x\n")
    shutil.rmtree(crepo / "src")
    write(crepo, "src", b"now a file\n")
    assert chat_snap.restore_snapshot(crepo, sha) == (2, 2)
    assert (crepo / CALC).read_bytes() == calc0
    assert (crepo / "requirements.txt").read_bytes() == req0


@pytest.mark.parametrize("content", ["empty", "ignored"])
def test_restore_file_replaced_by_unlisted_folder(crepo, content):
    req = crepo / "requirements.txt"
    req0 = req.read_bytes()
    sha = chat_snap.take_snapshot(crepo)
    req.unlink()
    req.mkdir()
    if content == "empty":
        assert chat_snap.restore_snapshot(crepo, sha) == (1, 0)
        assert req.read_bytes() == req0
        return
    write(crepo, "requirements.txt/.env", b"KEY=1\n")
    with pytest.raises(OSError):
        chat_snap.restore_snapshot(crepo, sha)
    assert (req / ".env").read_bytes() == b"KEY=1\n"


@pytest.mark.parametrize("folder", ["", "src/"], ids=["root", "nested"])
def test_undo_deleted_gitignore_keeps_hidden_file(crepo, capsys, folder):
    write(crepo, folder + ".gitignore", b"hidden.txt\n")
    write(crepo, folder + "hidden.txt", b"mine\n")
    s = session(crepo)
    begin(s)
    (crepo / (folder + ".gitignore")).unlink()
    chat_snap.record_after(s)
    chat_snap.undo(s)
    assert f"kept {folder}hidden.txt (ignored by git)" in capsys.readouterr().out
    assert (crepo / (folder + "hidden.txt")).read_bytes() == b"mine\n"
    assert (crepo / (folder + ".gitignore")).read_bytes() == b"hidden.txt\n"


def test_undo_again_after_folder_in_the_way_is_moved(crepo, tmp_path):
    req = crepo / "requirements.txt"
    req0 = req.read_bytes()
    s = session(crepo)
    begin(s)
    req.unlink()
    write(crepo, "requirements.txt/.env", b"KEY=1\n")
    chat_snap.record_after(s)
    with pytest.raises(OSError):
        chat_snap.undo(s)
    assert len(s.snapshots) == 1
    req.rename(tmp_path / "moved")
    chat_snap.undo(s)
    assert req.read_bytes() == req0 and s.snapshots == []
    assert (tmp_path / "moved" / ".env").read_bytes() == b"KEY=1\n"


# ---- T28: /commit after deletions (DEF-3) ----

def head_changes(root):
    """{path: letter} of the last commit."""
    lines = git(root, "show", "--name-status", "--no-renames", "--format=", "HEAD").splitlines()
    return {path: letter for letter, path in (line.split("\t") for line in lines)}


@pytest.mark.parametrize("kind", ["modified", "new", "deleted-tracked", "deleted-untracked"])
def test_commit_twice_after_change(crepo, capsys, kind):
    write(crepo, "notes.txt", b"notes\n")
    s = session(crepo)
    begin(s)
    expected = {CALC: "M"}
    if kind == "modified":
        write(crepo, TEST, b"changed\n")
        expected[TEST] = "M"
    elif kind == "new":
        write(crepo, "src/new.py", b"n = 1\n")
        expected["src/new.py"] = "A"
    elif kind == "deleted-tracked":
        (crepo / TEST).unlink()
        expected[TEST] = "D"
    else:
        (crepo / "notes.txt").unlink()
    write(crepo, CALC, b"one\n")
    chat_snap.commit_session(s, "first")
    assert head_changes(crepo) == expected
    write(crepo, CALC, b"two\n")
    chat_snap.commit_session(s, "second")
    assert head_changes(crepo) == {CALC: "M"}
    assert git(crepo, "log", "-2", "--format=%s").split() == ["second", "first"]
    assert capsys.readouterr().out.count("committed ") == 2


def test_commit_only_deleted_untracked(crepo, capsys):
    write(crepo, "notes.txt", b"notes\n")
    head0 = git(crepo, "rev-parse", "HEAD")
    s = session(crepo)
    begin(s)
    (crepo / "notes.txt").unlink()
    chat_snap.commit_session(s, "x")
    assert "nothing to commit" in capsys.readouterr().out
    assert git(crepo, "rev-parse", "HEAD") == head0


def test_commit_after_git_rm(crepo):
    s = session(crepo)
    begin(s)
    git(crepo, "rm", "-q", TEST)
    chat_snap.commit_session(s, "x")
    assert head_changes(crepo) == {TEST: "D"}


def test_commit_deletion_after_failed_hook(crepo, capsys):
    hook(crepo, "exit 1")
    head0 = git(crepo, "rev-parse", "HEAD")
    s = session(crepo)
    begin(s)
    (crepo / TEST).unlink()
    chat_snap.commit_session(s, "x")
    assert "commit failed" in capsys.readouterr().out and git(crepo, "rev-parse", "HEAD") == head0
    hook(crepo, "exit 0")
    chat_snap.commit_session(s, "x")
    assert head_changes(crepo) == {TEST: "D"}


def test_commit_added_then_deleted(crepo):
    s = session(crepo)
    begin(s)
    write(crepo, "new.txt", b"n\n")
    git(crepo, "add", "new.txt")
    (crepo / "new.txt").unlink()
    write(crepo, CALC, b"changed\n")
    chat_snap.commit_session(s, "x")
    assert head_changes(crepo) == {CALC: "M"}


def test_commit_newly_ignored_untracked(crepo):
    write(crepo, "x.log", b"x\n")
    s = session(crepo)
    begin(s)
    write(crepo, ".gitignore", b".env\n*.log\n")
    chat_snap.commit_session(s, "x")
    assert head_changes(crepo) == {".gitignore": "M"}


def test_commit_literal_names(crepo):
    write(crepo, "i.txt", b"developer\n")
    s = session(crepo)
    begin(s)
    write(crepo, "[i].txt", b"session\n")
    chat_snap.commit_session(s, "x")
    assert head_changes(crepo) == {"[i].txt": "A"}


# ---- T28: files that were ignored before the request (DEF-4) ----

def added_paths(s):
    entry = s.snapshots[-1]
    return {p for c, p in gitops.name_status(s.root, entry["sha"], entry["after"]) if c == "A"}


@pytest.mark.parametrize("how", ["added", "changed", "deleted"])
@pytest.mark.parametrize("folder", ["", "sub/"], ids=["root", "nested"])
def test_ignore_rule_change_keeps_developer_file(crepo, how, folder):
    own, rules = folder + "own.txt", crepo / (folder + ".gitignore")
    write(crepo, own, b"DEVMARK\n")
    if how == "added":
        write(crepo, ".git/info/exclude", b".agent_run/\n.env\nown.txt\n")
        if not folder:
            rules.unlink()
    else:
        write(crepo, folder + ".gitignore", b".env\nown.txt\n")
    before = rules.read_bytes() if rules.exists() else None
    s = session(crepo)
    begin(s)
    if how == "deleted":
        rules.unlink()
    else:
        rules.write_bytes(b"!own.txt\n" if how == "added" else b".env\n")
    write(crepo, "sub/new.txt", b"new\n")
    chat_snap.record_after(s)
    assert own in added_paths(s)
    diff = chat_snap.session_diff(s)
    assert "DEVMARK" not in diff and "sub/new.txt" in diff
    files = chat_snap.session_files(s)
    assert own not in files and "sub/new.txt" in files
    chat_snap.undo(s)
    assert (crepo / own).read_bytes() == b"DEVMARK\n"
    assert not (crepo / "sub" / "new.txt").exists()
    assert (rules.read_bytes() if rules.exists() else None) == before


def test_hidden_folder_entry(crepo):
    write(crepo, ".gitignore", b".env\nnode_modules/\n")
    git(crepo, "commit", "-am", "rules")
    write(crepo, "node_modules/a.js", b"DEVMARK\n")
    hidden = gitops.hidden_now(crepo)
    assert "node_modules/" in hidden and "node_modules/a.js" not in hidden
    s = session(crepo)
    begin(s)
    write(crepo, ".gitignore", b".env\n")
    write(crepo, "new.txt", b"n\n")
    chat_snap.record_after(s)
    assert "node_modules/a.js" in added_paths(s)
    assert "DEVMARK" not in chat_snap.session_diff(s)
    assert sorted(chat_snap.session_files(s)) == [".gitignore", "new.txt"]
    chat_snap.undo(s)
    assert (crepo / "node_modules" / "a.js").read_bytes() == b"DEVMARK\n"
    assert not (crepo / "new.txt").exists()
    assert (crepo / ".gitignore").read_bytes() == b".env\nnode_modules/\n"


def test_hidden_by_exclude_or_self_ignored(crepo):
    write(crepo, ".git/info/exclude", b".agent_run/\npriv.txt\n")
    write(crepo, "priv.txt", b"mine\n")
    write(crepo, "cache/.gitignore", b"*\n")
    write(crepo, "cache/data.txt", b"data\n")
    s = session(crepo)
    begin(s)
    write(crepo, ".git/info/exclude", b".agent_run/\n")
    (crepo / "cache" / ".gitignore").unlink()
    write(crepo, "new.txt", b"n\n")
    chat_snap.record_after(s)
    assert added_paths(s) == {"priv.txt", "cache/data.txt", "new.txt"}
    assert chat_snap.session_files(s) == ["new.txt"]
    chat_snap.undo(s)
    assert (crepo / "priv.txt").read_bytes() == b"mine\n"
    assert (crepo / "cache" / "data.txt").read_bytes() == b"data\n"
    assert not (crepo / "new.txt").exists()


def test_hidden_tracked_ignored_file(crepo):
    write(crepo, "sub/.env", b"DEVMARK\n")
    git(crepo, "add", "-f", "sub/.env")
    git(crepo, "commit", "-m", "forced")
    s = session(crepo)
    begin(s)
    write(crepo, "sub/.gitignore", b"!.env\n")
    chat_snap.record_after(s)
    assert added_paths(s) == {"sub/.gitignore"}
    assert chat_snap.session_files(s) == ["sub/.gitignore"]
    chat_snap.undo(s)
    assert (crepo / "sub" / ".env").read_bytes() == b"DEVMARK\n"
    assert not (crepo / "sub" / ".gitignore").exists()


def test_hidden_between_requests(crepo):
    s = session(crepo)
    begin(s, "one")
    write(crepo, CALC, b"changed\n")
    chat_snap.record_after(s)
    write(crepo, "sub/.env", b"DEVMARK\n")
    begin(s, "two")
    write(crepo, "sub/.gitignore", b"!.env\n")
    chat_snap.record_after(s)
    diff = chat_snap.session_diff(s)
    assert "DEVMARK" not in diff and "sub/.env" not in diff
    assert sorted(chat_snap.session_files(s)) == [CALC, "sub/.gitignore"]
    chat_snap.undo(s)
    assert (crepo / "sub" / ".env").read_bytes() == b"DEVMARK\n"


def test_old_snapshot_without_list(crepo, capsys):
    write(crepo, "sub/.env", b"DEVMARK\n")
    s = session(crepo)
    s.request_no = 1
    sha = gitops.commit_tree(crepo, gitops.worktree_tree(crepo), "code-runner snapshot")
    s.snapshots.append({"request": 1, "text": "x", "sha": sha})
    write(crepo, "sub/.gitignore", b"!.env\n")
    chat_snap.record_after(s)
    chat_snap.undo(s)
    assert "kept sub/.env (ignored by git)" in capsys.readouterr().out
    assert (crepo / "sub" / ".env").read_bytes() == b"DEVMARK\n"
    assert not (crepo / "sub" / ".gitignore").exists()


def test_undo_checks_ignore_once(crepo, capsys, monkeypatch):
    calls = []
    real = gitops.ignored_among

    def counted(root, paths):
        calls.append(paths)
        return real(root, paths)

    monkeypatch.setattr(gitops, "ignored_among", counted)
    s = session(crepo)
    begin(s)
    write(crepo, "sub/.gitignore", b"*.log\n")
    for i in range(5):
        write(crepo, f"sub/f{i}.txt", b"x\n")
    chat_snap.record_after(s)
    chat_snap.undo(s)
    assert [len(paths) for paths in calls] == [5]
    assert "deleted 6 file(s)" in capsys.readouterr().out and not (crepo / "sub").exists()


def test_undo_hidden_file_edited_later_asks_nothing(crepo):
    write(crepo, "sub/.env", b"old\n")
    s = session(crepo)
    begin(s)
    write(crepo, "sub/.gitignore", b"!.env\n")
    chat_snap.record_after(s)
    write(crepo, "sub/.env", b"edited\n")
    chat_snap.undo(s)
    assert (crepo / "sub" / ".env").read_bytes() == b"edited\n" and s.snapshots == []


@pytest.mark.parametrize("answer,content", [("n", b"edited\n"), ("y", b"old\n")])
def test_undo_asks_before_overwriting_newly_ignored(crepo, capsys, answer, content):
    write(crepo, "x.log", b"old\n")
    s = session(crepo, [answer])
    begin(s)
    write(crepo, ".gitignore", b".env\n*.log\n")
    chat_snap.record_after(s)
    write(crepo, "x.log", b"edited\n")
    chat_snap.undo(s)
    assert "  M x.log" in capsys.readouterr().out.splitlines()
    assert (crepo / "x.log").read_bytes() == content
    assert len(s.snapshots) == (1 if answer == "n" else 0)


def test_undo_newly_ignored_unchanged_asks_nothing(crepo):
    write(crepo, "x.log", b"old\n")
    s = session(crepo)
    begin(s)
    write(crepo, ".gitignore", b".env\n*.log\n")
    chat_snap.record_after(s)
    chat_snap.undo(s)
    assert (crepo / "x.log").read_bytes() == b"old\n" and s.snapshots == []
    assert (crepo / ".gitignore").read_bytes() == b".env\n"


# ---- T28: no ignored text to the model (DEF-5) ----

IGNORED = ("README.md", "SECRETS.txt", "secrets.json")


@pytest.fixture
def secret_repo(crepo):
    for name in IGNORED:
        write(crepo, name, b"OLDMARK\n")
    write(crepo, ".agentignore", b"README.md\n")
    git(crepo, "add", "-A")
    git(crepo, "commit", "-m", "secrets")
    return crepo


@pytest.fixture
def model_calls(monkeypatch):
    calls = []

    def fake(sess, messages, tools):
        calls.append(json.dumps(messages))
        return TurnResult("Subject", [], {})

    monkeypatch.setattr(chat_llm, "stream_turn", fake)
    return calls


def test_generate_leaves_out_ignored(secret_repo, model_calls, capsys):
    s = session(secret_repo, ["g", "y"])
    begin(s)
    for name in (*IGNORED, CALC):
        write(secret_repo, name, b"NEWMARK\n" if name != CALC else b"changed\n")
    chat_snap.commit_session(s, "")
    assert len(model_calls) == 1 and CALC in model_calls[0]
    for text in ("OLDMARK", "NEWMARK", *IGNORED):
        assert text not in model_calls[0]
    assert "not sent to the model (ignored): README.md, SECRETS.txt, secrets.json" in capsys.readouterr().out
    assert head_changes(secret_repo) == dict.fromkeys((*IGNORED, CALC), "M")


def test_generate_leaves_out_deleted_ignored(secret_repo, model_calls):
    s = session(secret_repo, ["g", "y"])
    begin(s)
    (secret_repo / "secrets.json").unlink()
    write(secret_repo, CALC, b"changed\n")
    chat_snap.commit_session(s, "")
    assert len(model_calls) == 1 and CALC in model_calls[0] and "OLDMARK" not in model_calls[0]
    assert head_changes(secret_repo) == {CALC: "M", "secrets.json": "D"}


def test_generate_only_ignored_changes(secret_repo, model_calls, capsys):
    head0 = git(secret_repo, "rev-parse", "HEAD")
    s = session(secret_repo, ["g"])
    begin(s)
    write(secret_repo, "secrets.json", b"NEWMARK\n")
    chat_snap.commit_session(s, "")
    assert model_calls == [] and "commit cancelled" in capsys.readouterr().out
    assert git(secret_repo, "rev-parse", "HEAD") == head0


# ---- T28: edge cases ----

def test_commit_new_nested_repository(crepo):
    """`git ls-files` lists it as "sub/", its tree path is "sub"."""
    s = session(crepo)
    begin(s)
    nested_commit(crepo / "sub", "a.txt")
    write(crepo, CALC, b"changed\n")
    chat_snap.commit_session(s, "x")
    assert head_changes(crepo) == {CALC: "M", "sub": "A"}


def test_commit_hook_does_not_inherit_literal_pathspecs(crepo):
    with open(crepo / ".git" / "info" / "exclude", "a", encoding="utf-8", newline="\n") as f:
        f.write("hook.txt\n")
    hook(crepo, 'echo "[$GIT_LITERAL_PATHSPECS]" > hook.txt')
    s = session(crepo)
    begin(s)
    write(crepo, CALC, b"changed\n")
    chat_snap.commit_session(s, "x")
    assert head_changes(crepo) == {CALC: "M"}
    assert (crepo / "hook.txt").read_text("utf-8").strip() == "[]"


def test_was_hidden_paths_and_other_commits(crepo):
    """Folder entries hide their content only; a normal commit adds nothing, whatever its body holds."""
    def commit(message):
        return gitops.commit_tree(crepo, gitops.worktree_tree(crepo), message)

    body = json.dumps(["build/", "a/é x.txt"])
    hidden = chat_snap.was_hidden(crepo, [commit(f"{chat_snap.SNAPSHOT_SUBJECT}\n\n{body}\n")])
    assert hidden("build/deep/x.o") and hidden("build") and hidden("a/é x.txt")
    assert not hidden("builder/x.o") and not hidden("src/build/x.o") and not hidden("a/other.txt")
    for message in (f"other subject\n\n{body}\n", chat_snap.SNAPSHOT_SUBJECT):
        assert not chat_snap.was_hidden(crepo, [commit(message)])("build/x.o")
    assert not chat_snap.was_hidden(crepo, [])("build/x.o")


def test_take_snapshot_fails_when_ignored_paths_are_unknown(crepo, monkeypatch):
    def boom(root):
        raise gitops.GitError("status failed")

    monkeypatch.setattr(gitops, "hidden_now", boom)
    with pytest.raises(gitops.GitError):
        chat_snap.take_snapshot(crepo)


def test_undo_keeps_hidden_gitignore(crepo, capsys):
    """A .gitignore that was itself ignored becomes visible: it is the developer's file."""
    write(crepo, ".git/info/exclude", b".agent_run/\nsub/.gitignore\n")
    write(crepo, "sub/.gitignore", b"*.tmp\n")
    s = session(crepo)
    begin(s)
    write(crepo, ".git/info/exclude", b".agent_run/\n")
    write(crepo, "new.txt", b"n\n")
    chat_snap.record_after(s)
    assert "sub/.gitignore" in added_paths(s)
    chat_snap.undo(s)
    assert "kept sub/.gitignore (ignored by git)" in capsys.readouterr().out
    assert (crepo / "sub" / ".gitignore").read_bytes() == b"*.tmp\n"
    assert not (crepo / "new.txt").exists()


def test_undo_restores_newly_ignored_file_deleted_later(crepo):
    """The file is gone from the disk, so there is no edit to ask about."""
    write(crepo, "x.log", b"old\n")
    s = session(crepo)
    begin(s)
    write(crepo, ".gitignore", b".env\n*.log\n")
    chat_snap.record_after(s)
    (crepo / "x.log").unlink()
    chat_snap.undo(s)
    assert (crepo / "x.log").read_bytes() == b"old\n" and s.snapshots == []


def test_session_diff_shows_ignored_changes_to_the_developer(secret_repo):
    s = session(secret_repo)
    begin(s)
    write(secret_repo, "secrets.json", b"NEWMARK\n")
    assert "NEWMARK" in chat_snap.session_diff(s)
    assert chat_snap.model_diff(s) == ("", ["secrets.json"])
    assert chat_snap.model_diff(session(secret_repo)) == ("", [])


def test_typed_message_after_only_ignored_changes(secret_repo, model_calls):
    s = session(secret_repo, ["typed"])
    begin(s)
    write(secret_repo, "secrets.json", b"NEWMARK\n")
    chat_snap.commit_session(s, "")
    assert model_calls == [] and head_changes(secret_repo) == {"secrets.json": "M"}


# ---- T30: tracked files that match an ignore rule (DEF-6) ----

RULES = b".env\n*.cfg\nbuild/\n"
TRACKED_IGNORED = ("app.cfg", "build/keep.txt", "é x.cfg")


def request(s, change):
    begin(s)
    change()
    chat_snap.record_after(s)


def commit_rules(root, *tracked):
    """Commit RULES and each tracked file, which the rules match."""
    write(root, ".gitignore", RULES)
    git(root, "add", ".gitignore")
    for name in tracked:
        write(root, name, b"ONE\n")
        git(root, "add", "-f", name)
    git(root, "commit", "-m", "rules")


def edit_or_delete(root, name, change):
    if change == "edited":
        write(root, name, b"ONE\nTWO\n")
    else:
        (root / name).unlink()


@pytest.mark.parametrize("change", ["edited", "deleted"])
@pytest.mark.parametrize("name", TRACKED_IGNORED)
def test_tracked_ignored_file_in_session(crepo, name, change):
    commit_rules(crepo, name)
    write(crepo, "own.cfg", b"DEVMARK\n")
    write(crepo, "build/x.o", b"DEVMARK\n")
    s = session(crepo)
    request(s, lambda: edit_or_delete(crepo, name, change))
    assert s._files_changed() == 1
    diff = chat_snap.session_diff(s)
    assert diff.count("diff --git ") == 1 and "DEVMARK" not in diff
    assert chat_snap.session_files(s) == [name]
    chat_snap.undo(s)
    assert (crepo / name).read_bytes() == b"ONE\n"
    assert git(crepo, "status", "--porcelain") == ""


@pytest.mark.parametrize("change", ["edited", "deleted"])
@pytest.mark.parametrize("name", TRACKED_IGNORED)
def test_commit_tracked_ignored_file(crepo, name, change):
    commit_rules(crepo, name)
    s = session(crepo)
    request(s, lambda: edit_or_delete(crepo, name, change))
    s.handle_line("/commit x")
    letter = "M" if change == "edited" else "D"
    assert gitops.name_status(crepo, "HEAD~1", "HEAD") == [(letter, name)]
    assert git(crepo, "status", "--porcelain") == ""


def test_undo_tracked_ignored_with_normal_file(crepo):
    commit_rules(crepo, "app.cfg")
    calc0 = (crepo / CALC).read_bytes()
    s = session(crepo)
    request(s, lambda: (write(crepo, "app.cfg", b"TWO\n"), write(crepo, CALC, b"changed\n")))
    chat_snap.undo(s)
    assert (crepo / "app.cfg").read_bytes() == b"ONE\n" and (crepo / CALC).read_bytes() == calc0


def test_request_force_adds_developer_file(crepo):
    commit_rules(crepo)
    write(crepo, "own.cfg", b"DEVMARK\n")
    s = session(crepo)
    request(s, lambda: git(crepo, "add", "-f", "own.cfg"))
    assert "DEVMARK" not in chat_snap.session_diff(s)
    assert chat_snap.session_files(s) == []
    chat_snap.undo(s)
    assert (crepo / "own.cfg").read_bytes() == b"DEVMARK\n"


def test_hidden_file_committed_by_request(crepo):
    commit_rules(crepo)
    write(crepo, "own.cfg", b"DEVMARK\n")

    def change():
        git(crepo, "add", "-f", "own.cfg")
        git(crepo, "commit", "-m", "by the request")
        write(crepo, CALC, b"changed\n")

    s = session(crepo)
    request(s, change)
    write(crepo, "own.cfg", b"edited by the developer\n")
    assert chat_snap.session_files(s) == [CALC]


def test_hidden_file_made_visible_again(crepo):
    write(crepo, "x.log", b"DEVMARK\n")
    s = session(crepo)
    request(s, lambda: write(crepo, ".gitignore", b".env\n*.log\n"))
    request(s, lambda: (write(crepo, ".gitignore", b".env\n"), write(crepo, CALC, b"changed\n")))
    assert chat_snap.session_files(s) == [CALC]


def test_force_added_new_file_stays_in_session(crepo):
    commit_rules(crepo)
    s = session(crepo)
    request(s, lambda: (write(crepo, "new.cfg", b"n\n"), git(crepo, "add", "-f", "new.cfg")))
    request(s, lambda: write(crepo, CALC, b"changed\n"))
    assert chat_snap.session_files(s) == ["new.cfg", CALC]
    chat_snap.commit_session(s, "x")
    assert head_changes(crepo) == {"new.cfg": "A", CALC: "M"}


# ---- T30: a commit that takes an earlier one back (DEF-7) ----

@pytest.mark.parametrize("finished", [True, False], ids=["after", "no-after"])
@pytest.mark.parametrize("kind", ["create-delete", "edit-back", "delete-restore"])
def test_commit_takes_earlier_commit_back(crepo, capsys, kind, finished):
    write(crepo, "notes.txt", b"notes\n")
    name = {"create-delete": "n.txt", "edit-back": CALC, "delete-restore": TEST}[kind]
    path = crepo / name
    old = path.read_bytes() if path.exists() else None
    s = session(crepo)
    request(s, path.unlink if kind == "delete-restore" else lambda: path.write_bytes(b"changed\n"))
    s.handle_line("/commit one")
    assert git(crepo, "status", "--porcelain") == "?? notes.txt\n"
    begin(s)
    if old is None:
        path.unlink()
    else:
        path.write_bytes(old)
    if finished:
        chat_snap.record_after(s)
    s.handle_line("/commit two")
    assert git(crepo, "status", "--porcelain") == "?? notes.txt\n"
    assert git(crepo, "log", "-2", "--format=%s").split() == ["two", "one"]
    assert chat_snap.session_files(s) == []
    s.handle_line("/commit three")
    assert capsys.readouterr().out.splitlines()[-1] == "nothing to commit"


def test_commit_after_hand_edit_back(crepo):
    calc0 = (crepo / CALC).read_bytes()
    s = session(crepo)
    request(s, lambda: write(crepo, CALC, b"changed\n"))
    chat_snap.commit_session(s, "one")
    write(crepo, CALC, calc0)
    assert chat_snap.session_files(s) == [CALC]


def test_commit_back_leaves_untouched_dirty_files(crepo):
    make_dirty(crepo)
    calc0 = (crepo / CALC).read_bytes()
    s = session(crepo)
    request(s, lambda: write(crepo, CALC, b"changed\n"))
    chat_snap.commit_session(s, "one")
    request(s, lambda: write(crepo, CALC, calc0))
    assert chat_snap.session_files(s) == [CALC]


def test_unfinished_request_ends_at_next_snapshot(crepo):
    s = session(crepo)
    begin(s)
    write(crepo, "n.txt", b"n\n")
    request(s, lambda: write(crepo, CALC, b"changed\n"))
    assert "after" not in s.snapshots[0]
    assert chat_snap.session_files(s) == ["n.txt", CALC]


def test_generate_for_taken_back_change(crepo, model_calls):
    s = session(crepo, ["g", "y"])
    request(s, lambda: write(crepo, "n.txt", b"n\n"))
    chat_snap.commit_session(s, "one")
    request(s, (crepo / "n.txt").unlink)
    chat_snap.commit_session(s, "")
    assert len(model_calls) == 1 and "deleted file" in model_calls[0]
    assert head_changes(crepo) == {"n.txt": "D"}


def test_diff_is_empty_after_taken_back_change(crepo):
    """/diff compares with the session start, /commit with HEAD."""
    calc0 = (crepo / CALC).read_bytes()
    s = session(crepo)
    request(s, lambda: write(crepo, CALC, b"changed\n"))
    chat_snap.commit_session(s, "one")
    request(s, lambda: write(crepo, CALC, calc0))
    assert chat_snap.session_diff(s) == ""
    diff, left_out = chat_snap.model_diff(s)
    assert "-changed" in diff.splitlines() and left_out == []


def test_generate_taken_back_ignored_file_not_sent(secret_repo, model_calls, capsys):
    old = (secret_repo / "secrets.json").read_bytes()
    s = session(secret_repo, ["g"])
    request(s, lambda: write(secret_repo, "secrets.json", b"NEWMARK\n"))
    chat_snap.commit_session(s, "one")
    request(s, lambda: write(secret_repo, "secrets.json", old))
    assert chat_snap.model_diff(s) == ("", ["secrets.json"])
    chat_snap.commit_session(s, "")
    assert model_calls == [] and "commit cancelled" in capsys.readouterr().out


def test_generate_provider_error_is_plain(crepo, monkeypatch, tmp_path, capsys):
    for k in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(k, str(tmp_path / "home"))

    def fake(sess, messages, tools):
        raise litellm.RateLimitError("RateLimitError: OpenAIException - quota used up", "openai", "openai/fake-coder")

    monkeypatch.setattr(chat_llm, "stream_turn", fake)
    s = session(crepo, ["g"])
    request(s, lambda: write(crepo, CALC, b"changed\n"))
    s.handle_line("/commit")
    out = capsys.readouterr().out
    assert "error: rate limit reached (quota used up); wait a moment, then type /commit" in out.splitlines()
    assert "litellm" not in out and "Exception" not in out and "RateLimitError" not in out
    assert "commit cancelled" in out


def test_generate_crlf_file_sends_changed_line_only(crepo):
    write(crepo, "w.txt", b"a\r\nb\r\nc\r\n")
    git(crepo, "add", "w.txt")
    git(crepo, "commit", "-m", "crlf")
    git(crepo, "config", "core.autocrlf", "true")
    s = session(crepo)
    request(s, lambda: write(crepo, "w.txt", b"a\r\nB\r\nc\r\n"))
    lines = chat_snap.model_diff(s)[0].splitlines()
    assert sum(x.startswith("-") and not x.startswith("---") for x in lines) == 1
    assert sum(x.startswith("+") and not x.startswith("+++") for x in lines) == 1


def test_commit_in_repository_without_commit(tmp_path):
    root = tmp_path / "new"
    root.mkdir()
    git(root, "init", "-b", "main")
    git(root, "config", "user.name", "Test User")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "core.autocrlf", "false")
    gitops.ensure_excluded(root)
    write(root, "dev.txt", b"dev\n")
    s = session(root)
    request(s, lambda: write(root, "a.txt", b"a\n"))
    assert chat_snap.session_files(s) == ["a.txt"]
    assert "+a" in chat_snap.model_diff(s)[0].splitlines()
    chat_snap.commit_session(s, "first")
    assert git(root, "ls-tree", "-r", "--name-only", "HEAD").split() == ["a.txt"]


# ---- T33: /commit after /undo of a committed request (DEF-8) ----

def status(root):
    return git(root, "status", "--porcelain")


def run_lines(s, *lines):
    for line in lines:
        s.handle_line(line)


def saved_undone_paths(root):
    return json.loads((root / ".agent_run" / "chat" / "session.json").read_text("utf-8"))["undone_paths"]


@pytest.mark.parametrize("finished", [True, False], ids=["after", "no-after"])
@pytest.mark.parametrize("others", [False, True], ids=["only", "with-other"])
@pytest.mark.parametrize("kind,name,letter", [("edit", TEST, "M"), ("create", "n.txt", "D"), ("delete", TEST, "A")])
def test_commit_after_undo_of_committed_request(crepo, capsys, kind, name, letter, others, finished):
    s = session(crepo)
    if others:
        request(s, lambda: write(crepo, CALC, b"one\n"))
    begin(s)
    if kind == "delete":
        (crepo / name).unlink()
    else:
        write(crepo, name, b"two\n")
    if finished:
        chat_snap.record_after(s)
    s.handle_line("/commit one")
    assert status(crepo) == ""
    s.handle_line("/undo")
    assert chat_snap.session_files(s) == [name]
    s.handle_line("/commit two")
    assert status(crepo) == ""
    assert head_changes(crepo) == {name: letter}
    assert s.undone_paths == []
    s.handle_line("/commit three")
    assert capsys.readouterr().out.splitlines()[-1] == "nothing to commit"


def test_commit_after_every_request_undone(crepo, capsys):
    s = session(crepo)
    request(s, lambda: write(crepo, CALC, b"one\n"))
    request(s, lambda: write(crepo, TEST, b"two\n"))
    run_lines(s, "/commit one", "/undo", "/undo")
    capsys.readouterr()
    s.handle_line("/diff")
    assert capsys.readouterr().out.splitlines() == ["no changes in this session"]
    s.handle_line("/commit two")
    assert head_changes(crepo) == {CALC: "M", TEST: "M"}
    assert status(crepo) == "" and git(crepo, "diff", "HEAD~2", "HEAD") == ""


def test_commit_undo_repeated(crepo):
    s = session(crepo)
    request(s, lambda: write(crepo, CALC, b"one\n"))
    request(s, lambda: write(crepo, CALC, b"two\n"))
    s.handle_line("/commit a")
    assert status(crepo) == ""
    for line in ("/commit b", "/commit c"):
        run_lines(s, "/undo", line)
        assert status(crepo) == ""
    assert git(crepo, "log", "-3", "--format=%s").split() == ["c", "b", "a"]
    assert git(crepo, "diff", "HEAD~3", "HEAD") == ""


def test_undo_uncommitted_keeps_developer_changes_out(crepo, capsys):
    make_dirty(crepo)
    before = state(crepo)
    s = session(crepo)
    request(s, lambda: (write(crepo, "requirements.txt", b"x\n"), write(crepo, "notes.txt", b"y\n")))
    s.handle_line("/undo")
    assert s.undone_paths == [] and chat_snap.session_files(s) == []
    s.handle_line("/commit mine")
    assert capsys.readouterr().out.splitlines()[-1] == "nothing to commit"
    assert state(crepo) == before


def test_undo_uncommitted_after_other_commit(crepo):
    make_dirty(crepo)
    s = session(crepo)
    request(s, lambda: write(crepo, CALC, b"one\n"))
    s.handle_line("/commit one")
    request(s, lambda: write(crepo, "requirements.txt", b"x\n"))
    run_lines(s, "/undo", "/commit two")
    assert git(crepo, "log", "-1", "--format=%s").strip() == "one"
    assert status(crepo).splitlines() == [" M requirements.txt", "?? notes.txt"]


def test_undone_paths_follow_the_session(crepo, capsys):
    s = session(crepo, ["1"])
    request(s, lambda: write(crepo, CALC, b"one\n"))
    request(s, lambda: write(crepo, TEST, b"two\n"))
    run_lines(s, "/commit one", "/undo")
    assert saved_undone_paths(crepo) == [TEST]
    s.handle_line("/new")
    assert s.undone_paths == [] and chat_snap.session_files(s) == []
    s.handle_line("/commit x")
    assert capsys.readouterr().out.splitlines()[-1] == "nothing to commit"
    s.handle_line("/resume")
    assert chat_snap.session_files(s) == [TEST]
    s.handle_line("/commit two")
    assert head_changes(crepo) == {TEST: "M"} and status(crepo) == ""


def test_undone_paths_missing_in_old_session_file(crepo):
    s = session(crepo)
    data = s.to_dict()
    del data["undone_paths"]
    s.reset(data)
    assert s.undone_paths == [] and chat_snap.session_files(s) == []


def test_undone_paths_kept_when_commit_fails(crepo, capsys):
    s = session(crepo)
    s.messages.append({"role": "user", "content": "x"})
    request(s, lambda: write(crepo, CALC, b"one\n"))
    run_lines(s, "/commit one", "/undo")
    hook(crepo, "exit 1")
    s.handle_line("/commit two")
    assert "commit failed" in capsys.readouterr().out
    assert s.undone_paths == [CALC] and saved_undone_paths(crepo) == [CALC]
    hook(crepo, "exit 0")
    s.handle_line("/commit two")
    assert head_changes(crepo) == {CALC: "M"} and git(crepo, "log", "-1", "--format=%s").strip() == "two"
    assert s.undone_paths == [] and saved_undone_paths(crepo) == []


def test_undone_paths_kept_when_commit_cancelled(crepo, capsys):
    s = session(crepo, [""])
    request(s, lambda: write(crepo, CALC, b"one\n"))
    run_lines(s, "/commit one", "/undo", "/commit")
    assert capsys.readouterr().out.splitlines()[-1] == "commit cancelled"
    assert s.undone_paths == [CALC]


def test_cancelled_undo_records_nothing(crepo, capsys):
    s = session(crepo, ["n"])
    request(s, lambda: write(crepo, CALC, b"one\n"))
    s.handle_line("/commit one")
    write(crepo, CALC, b"by hand\n")
    s.handle_line("/undo")
    assert "undo cancelled" in capsys.readouterr().out
    assert s.undone_paths == [] and len(s.snapshots) == 1


def test_failed_restore_records_nothing(crepo, monkeypatch):
    calls = []

    def boom(*args):
        calls.append(args)
        raise OSError("boom")

    s = session(crepo)
    request(s, lambda: write(crepo, CALC, b"one\n"))
    s.handle_line("/commit one")
    monkeypatch.setattr(chat_snap, "restore_snapshot", boom)
    s.handle_line("/undo")
    assert len(calls) == 1
    assert s.undone_paths == [] and len(s.snapshots) == 1


def test_hand_edit_after_take_back_not_listed(crepo):
    s = session(crepo)
    request(s, lambda: write(crepo, CALC, b"one\n"))
    run_lines(s, "/commit one", "/undo", "/commit two")
    assert status(crepo) == ""
    write(crepo, CALC, b"by hand\n")
    assert chat_snap.session_files(s) == []


def test_undone_hidden_file_not_listed(crepo):
    commit_rules(crepo)
    write(crepo, "own.cfg", b"DEVMARK\n")

    def change():
        git(crepo, "add", "-f", "own.cfg")
        git(crepo, "commit", "-m", "by the request")
        write(crepo, CALC, b"changed\n")

    s = session(crepo)
    request(s, change)
    s.handle_line("/undo")
    assert s.snapshots == []
    write(crepo, "own.cfg", b"edited by the developer\n")
    assert s.undone_paths == [] and chat_snap.session_files(s) == []


def test_undo_first_commit_of_repository(tmp_path):
    root = tmp_path / "new"
    root.mkdir()
    git(root, "init", "-b", "main")
    git(root, "config", "user.name", "Test User")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "core.autocrlf", "false")
    gitops.ensure_excluded(root)
    s = session(root)
    request(s, lambda: (write(root, "a.txt", b"a\n"), write(root, "b.txt", b"b\n")))
    run_lines(s, "/commit one", "/undo")
    assert s.undone_paths == ["a.txt", "b.txt"]
    s.handle_line("/commit two")
    assert git(root, "ls-files") == ""


def test_generate_after_undo(crepo, model_calls):
    s = session(crepo, ["g", "y"])
    request(s, lambda: write(crepo, "n.txt", b"n\n"))
    run_lines(s, "/commit one", "/undo", "/commit")
    assert len(model_calls) == 1 and "deleted file" in model_calls[0]
    assert head_changes(crepo) == {"n.txt": "D"}


def test_generate_after_undo_leaves_out_ignored(secret_repo, model_calls, capsys):
    s = session(secret_repo, ["g"])
    request(s, lambda: write(secret_repo, "secrets.json", b"NEWMARK\n"))
    run_lines(s, "/commit one", "/undo")
    assert chat_snap.model_diff(s) == ("", ["secrets.json"])
    s.handle_line("/commit")
    assert model_calls == [] and capsys.readouterr().out.splitlines()[-1] == "commit cancelled"


def test_undo_partly_committed_request_records_committed_paths_only(crepo):
    """The request commits one file itself and also edits the developer's dirty file, which stays the developer's."""
    make_dirty(crepo)

    def change():
        write(crepo, CALC, b"one\n")
        git(crepo, "commit", "-m", "by the request", "--", CALC)
        write(crepo, "requirements.txt", b"x\n")

    s = session(crepo)
    request(s, change)
    s.handle_line("/undo")
    assert s.undone_paths == [CALC] and chat_snap.session_files(s) == [CALC]
    s.handle_line("/commit two")
    assert head_changes(crepo) == {CALC: "M"}
    assert status(crepo).splitlines() == [" M requirements.txt", "?? notes.txt"]


def test_undone_paths_kept_when_nothing_to_commit(crepo, capsys):
    """A new request makes the undone change again, so the file equals HEAD; undoing that one brings it back."""
    s = session(crepo)
    request(s, lambda: write(crepo, CALC, b"one\n"))
    run_lines(s, "/commit one", "/undo")
    request(s, lambda: write(crepo, CALC, b"one\n"))
    s.handle_line("/commit two")
    assert capsys.readouterr().out.splitlines()[-1] == "nothing to commit"
    assert s.undone_paths == [CALC]
    run_lines(s, "/undo", "/commit three")
    assert head_changes(crepo) == {CALC: "M"} and status(crepo) == ""
    assert git(crepo, "diff", "HEAD~2", "HEAD") == ""
