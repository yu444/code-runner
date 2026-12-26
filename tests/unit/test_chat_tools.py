import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from code_runner import chat_perm, chat_snap, chat_store, chat_tools, gitops, runners
from code_runner.chat import Session
from code_runner.chat_tools import ToolError, check_path, edit_file, read_file, run_tool
from code_runner.config import Config
from tests.support.repo_factory import make_repo


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=True).stdout


@pytest.fixture
def crepo(tmp_path):
    return make_repo(tmp_path / "r", chat=True)


def session(root, answers=()):
    s = Session(root, "openai/fake-coder", Config(), None, None, 5.0, 100000)
    queue = list(answers)
    s.read_line = lambda prompt: queue.pop(0) if queue else None
    s.request_no = 1
    s.current_request_text = "fix"
    return s


def state(repo):
    return (git(repo, "status", "--porcelain"), git(repo, "diff", "--cached"), git(repo, "rev-parse", "HEAD"),
            git(repo, "for-each-ref"))


# gitops / snapshot / diff

def test_worktree_tree_ignores_and_no_side_effects(crepo):
    (crepo / ".agent_run" / "chat").mkdir(parents=True)
    (crepo / ".agent_run" / "chat" / "x.json").write_text("{}", encoding="utf-8")
    (crepo / "notes.txt").write_text("n\n", encoding="utf-8")
    before = state(crepo)
    git_files = sorted(p.name for p in (crepo / ".git").iterdir())
    tree = gitops.worktree_tree(crepo)
    names = git(crepo, "ls-tree", "-r", "--name-only", tree).split()
    assert "notes.txt" in names and ".env" not in names
    assert not any(n.startswith(".agent_run") for n in names)
    assert state(crepo) == before
    assert sorted(p.name for p in (crepo / ".git").iterdir()) == git_files
    assert not list(crepo.rglob("index")) or all(".git" in p.parts for p in crepo.rglob("index"))


def test_worktree_tree_after_ensure_excluded(crepo):
    # TC-94 attempt 1: with .agent_run/ in .git/info/exclude an explicit exclude pathspec made git add exit 1.
    gitops.ensure_excluded(crepo)
    (crepo / ".agent_run" / "chat").mkdir(parents=True, exist_ok=True)
    (crepo / ".agent_run" / "chat" / "session.json").write_text("{}", encoding="utf-8")
    (crepo / "notes.txt").write_text("n\n", encoding="utf-8")
    names = git(crepo, "ls-tree", "-r", "--name-only", chat_snap.take_snapshot(crepo))
    assert "notes.txt" in names
    assert ".agent_run" not in names


def test_worktree_tree_agent_run_not_ignored(crepo):
    (crepo / ".agent_run").mkdir(exist_ok=True)
    (crepo / ".agent_run" / "y.json").write_text("{}", encoding="utf-8")
    names = git(crepo, "ls-tree", "-r", "--name-only", gitops.worktree_tree(crepo))
    assert ".agent_run" not in names


def test_take_snapshot_no_ref(crepo):
    refs = git(crepo, "for-each-ref")
    sha = chat_snap.take_snapshot(crepo)
    assert re.fullmatch(r"[0-9a-f]{40}", sha)
    assert git(crepo, "rev-parse", f"{sha}^{{tree}}").strip() == gitops.worktree_tree(crepo)
    assert git(crepo, "for-each-ref") == refs


def test_take_snapshot_no_head(tmp_path):
    repo = tmp_path / "e"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Test User")
    git(repo, "config", "user.email", "test@example.com")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    assert re.fullmatch(r"[0-9a-f]{40}", chat_snap.take_snapshot(repo))


def test_session_diff_only_session_changes(crepo):
    with open(crepo / "tests" / "unit" / "test_calc.py", "a", encoding="utf-8") as f:
        f.write("# extra\n")
    (crepo / "notes.txt").write_text("n\n", encoding="utf-8")
    s = session(crepo)
    s.snapshots.append({"request": 1, "text": "x", "sha": chat_snap.take_snapshot(crepo)})
    (crepo / "src" / "calc.py").write_text("x = 1\n", encoding="utf-8")
    diff = chat_snap.session_diff(s)
    assert "src/calc.py" in diff and "test_calc.py" not in diff and "notes.txt" not in diff


def test_session_diff_no_snapshot(crepo):
    assert chat_snap.session_diff(session(crepo)) == ""


# check_path / read_file / edit_file

def test_check_path_ok(crepo):
    assert check_path(crepo, "src/calc.py") == "src/calc.py"
    assert check_path(crepo, "src\\calc.py") == "src/calc.py"


@pytest.mark.parametrize("path", ["../outside.txt", ".git/config", ".env", "secrets.json", "keys/server.pem",
                                  "server.key", "node_modules/x.js", ".venv/x", "bin/x", "obj/x", ""])
def test_check_path_refusals(crepo, path):
    with pytest.raises(ToolError):
        check_path(crepo, path)


def test_check_path_absolute_outside(crepo, tmp_path):
    with pytest.raises(ToolError):
        check_path(crepo, str(tmp_path / "other.txt"))


def test_check_path_symlink_outside(crepo, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "f.txt").write_text("x", encoding="utf-8")
    try:
        os.symlink(outside, crepo / "link", target_is_directory=True)
    except OSError as err:
        pytest.skip(f"OS refused to create a symlink: {err}")
    with pytest.raises(ToolError):
        check_path(crepo, "link/f.txt")


def test_read_file_numbers_lines(crepo):
    assert read_file(session(crepo), "src/calc.py").splitlines()[0] == "    1 | def add(a, b):"


def test_read_file_range_and_cap(crepo):
    (crepo / "big.txt").write_text("".join(f"line {i}\n" for i in range(1, 1001)), encoding="utf-8")
    s = session(crepo)
    lines = read_file(s, "big.txt").splitlines()
    assert len(lines) == 401 and lines[-1] == "... (600 more lines; read again with start=401)"
    assert lines[399].endswith("line 400")
    assert read_file(s, "big.txt", 10, 12).splitlines() == ["   10 | line 10", "   11 | line 11", "   12 | line 12"]


def test_read_file_missing(crepo):
    assert read_file(session(crepo), "nope.py") == "error: file not found: nope.py"


SEARCH = "def add(a, b):\n    return a - b"
REPLACE = "def add(a, b):\n    return a + b"


def test_edit_file_yes_applies(crepo):
    s = session(crepo, ["y"])
    assert edit_file(s, "src/calc.py", SEARCH, REPLACE) == "edited src/calc.py"
    text = (crepo / "src" / "calc.py").read_text("utf-8")
    assert "def add(a, b):\n    return a + b" in text and "def sub(a, b):\n    return a - b" in text
    assert len(s.snapshots) == 1 and s.snapshots[0]["request"] == s.request_no
    assert "return a + b" not in git(crepo, "show", f"{s.snapshots[0]['sha']}:src/calc.py")


def test_edit_file_second_edit_same_request_no_new_snapshot(crepo):
    s = session(crepo, ["y", "y"])
    edit_file(s, "src/calc.py", SEARCH, REPLACE)
    assert edit_file(s, "src/calc.py", "def sub(a, b):\n    return a - b", "def sub(a, b):\n    return b") \
        == "edited src/calc.py"
    assert len(s.snapshots) == 1


def test_edit_file_no_denied(crepo):
    s = session(crepo, ["n"])
    before = (crepo / "src" / "calc.py").read_bytes()
    assert edit_file(s, "src/calc.py", SEARCH, REPLACE) == "denied by the developer"
    assert (crepo / "src" / "calc.py").read_bytes() == before and s.snapshots == []


def test_edit_file_eof_denied(crepo, capsys):
    s = session(crepo)
    before = (crepo / "src" / "calc.py").read_bytes()
    assert edit_file(s, "src/calc.py", SEARCH, REPLACE) == "denied by the developer"
    assert (crepo / "src" / "calc.py").read_bytes() == before
    assert chat_perm.QUESTION in capsys.readouterr().out


def test_edit_file_match_counts(crepo, capsys):
    s = session(crepo, ["y"])
    before = (crepo / "src" / "calc.py").read_bytes()
    assert edit_file(s, "src/calc.py", "a - b", "x") == "error: search text matched 2 times in src/calc.py"
    assert edit_file(s, "src/calc.py", "zzz", "x") == "error: search text matched 0 times in src/calc.py"
    assert (crepo / "src" / "calc.py").read_bytes() == before
    assert "Allow?" not in capsys.readouterr().out


def test_edit_file_keeps_crlf(crepo):
    p = crepo / "src" / "calc.py"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert edit_file(session(crepo, ["y"]), "src/calc.py", SEARCH, REPLACE) == "edited src/calc.py"
    data = p.read_bytes()
    assert b"return a + b\r\n" in data and b"\n" not in data.replace(b"\r\n", b"")


def test_edit_file_refused_path(crepo, capsys):
    s = session(crepo, ["y"])
    with pytest.raises(ToolError):
        edit_file(s, ".env", "a", "b")
    out = run_tool(s, "edit_file", '{"path": ".env", "search": "a", "replace": "b"}')
    assert out.startswith("error: path is ignored")
    assert "Allow?" not in capsys.readouterr().out


def test_run_tool_errors(crepo):
    s = session(crepo)
    assert run_tool(s, "nope", "{}") == "error: unknown tool nope"
    for args in ("{bad", '["x"]', '{"pathx": "a"}', '{"path": 1}', '{"path": "a", "start": true}'):
        assert run_tool(s, "read_file", args) == "error: invalid arguments for read_file"
    assert run_tool(s, "edit_file", '{"path": "src", "search": null, "replace": "x"}') \
        == "error: invalid arguments for edit_file"


def test_tool_schemas_modes():
    schemas = chat_tools.tool_schemas("ask")
    assert [s["function"]["name"] for s in schemas] == [
        "read_file", "list_files", "search", "edit_file", "write_file", "run_command", "run_tests"]
    assert [s["function"]["name"] for s in chat_tools.tool_schemas("plan")] == [
        "read_file", "list_files", "search", "run_tests"]
    assert len(chat_tools.tool_schemas("accept-edits")) == 7
    for s in schemas:
        assert s["type"] == "function" and "parameters" in s["function"]
    edit = next(s for s in schemas if s["function"]["name"] == "edit_file")
    assert set(edit["function"]["parameters"]["required"]) == {"path", "search", "replace"}


@pytest.mark.parametrize("answer,expected", [("y", "y"), ("Y", "y"), (" yes ", "y"), ("n", "n"), ("", "n"),
                                             ("x", "n"), (None, "n")])
def test_ask_permission_answers(crepo, answer, expected):
    s = session(crepo)
    s.read_line = lambda prompt: answer
    assert chat_perm.ask_permission(s, "edit", "preview") == expected


# chat_store

def test_save_load_roundtrip(crepo):
    s = session(crepo)
    s.messages.append({"role": "user", "content": "你好，世界"})
    s.snapshots.append({"request": 1, "text": "t", "sha": "a" * 40})
    s.meta["total_tokens"] = 42
    s.save()
    path = crepo / ".agent_run" / "chat" / "session.json"
    data = chat_store.load(path)
    assert data["messages"] == s.messages and data["id"] == s.id
    assert data["total_tokens"] == 42 and data["total_cost_usd"] == 0.0 and data["snapshots"] == s.snapshots
    assert not list(path.parent.glob("*.tmp"))


def test_save_retries_permission_error(crepo, monkeypatch):
    real = os.replace
    calls = []

    def flaky(a, b):
        calls.append(a)
        if len(calls) <= 2:
            raise PermissionError("busy")
        return real(a, b)

    monkeypatch.setattr(os, "replace", flaky)
    s = session(crepo)
    s.messages.append({"role": "user", "content": "x"})
    s.save()
    assert (crepo / ".agent_run" / "chat" / "session.json").is_file() and len(calls) == 3


@pytest.mark.parametrize("text", ["{bad", "[1]", '{"id": "x", "model": "m"}'])
def test_load_invalid(tmp_path, text):
    p = tmp_path / "s.json"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        chat_store.load(p)


def test_archive_current(crepo):
    d = crepo / ".agent_run" / "chat"
    d.mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({"id": "OLD-1", "model": "m", "messages": []}), encoding="utf-8")
    chat_store.archive_current(crepo)
    assert (d / "sessions" / "OLD-1.json").is_file() and not (d / "session.json").exists()
    (d / "session.json").write_text("{bad", encoding="utf-8")
    chat_store.archive_current(crepo)
    assert not (d / "session.json").exists()
    names = [p.name for p in (d / "sessions").iterdir()]
    assert len(names) == 2 and any(re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{4}\.json", n) for n in names)


def test_new_id_format():
    a, b = chat_store.new_id(), chat_store.new_id()
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{4}", a) and a != b


def test_no_temp_index_left(crepo):
    gitops.worktree_tree(crepo)
    assert not any(p.name.startswith("code_runner_idx_") for p in Path(crepo).rglob("*"))


# edge cases implied by the guide

def test_check_path_nested_escape_and_whitespace(crepo):
    for bad in ("src/../../outside.txt", "   ", "src\\..\\..\\x"):
        with pytest.raises(ToolError):
            check_path(crepo, bad)
    assert check_path(crepo, "src/../src/calc.py") == "src/calc.py"


def test_read_file_range_past_end_and_crlf(crepo):
    (crepo / "w.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
    s = session(crepo)
    out = read_file(s, "w.txt", start=2, end=99)
    assert out.splitlines() == ["    2 | two", "    3 | three"]
    assert "\r" not in out
    assert read_file(s, "w.txt", start=5) == ""


def test_edit_file_empty_search_refused(crepo):
    s = session(crepo, ["y"])
    before = (crepo / "src" / "calc.py").read_bytes()
    assert edit_file(s, "src/calc.py", "", "x") == "error: search text matched 0 times in src/calc.py"
    assert (crepo / "src" / "calc.py").read_bytes() == before
    assert s.snapshots == []


def test_run_tool_bool_for_int_refused(crepo):
    s = session(crepo)
    assert run_tool(s, "read_file", '{"path": "src/calc.py", "start": true}') == \
        "error: invalid arguments for read_file"
    assert run_tool(s, "read_file", '{"path": "src/calc.py", "start": 1, "end": 1}').startswith("    1 | ")


# T17: check_path / check_command (TC-114)

def write(root, rel, text="x\n"):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8"))
    return p


@pytest.mark.parametrize("path", [".env", ".env.local", "secrets.json", "keys/server.pem", "id.key",
                                  "SECRETS.json", "Keys/Server.PEM"])
def test_tc114_check_path_refuses_secrets(crepo, path):
    """TC-114 secret files are refused in any case."""
    with pytest.raises(ToolError, match="ignored"):
        check_path(crepo, path)


def test_tc114_check_path_refuses_git_and_outside(crepo, tmp_path):
    """TC-114 .git and paths outside the repository are refused."""
    outside = write(tmp_path, "outside.txt")
    for bad in (".git/config", ".GIT/config", "../outside.txt", "src/../../outside.txt", str(outside)):
        with pytest.raises(ToolError):
            check_path(crepo, bad)


def test_tc114_check_path_agentignore(crepo):
    """TC-114 .agentignore rules apply."""
    write(crepo, ".agentignore", "private/\n")
    write(crepo, "private/a.txt")
    with pytest.raises(ToolError):
        check_path(crepo, "private/a.txt")
    assert check_path(crepo, "src/calc.py") == "src/calc.py"


def test_tc114_check_path_symlink_to_secret(crepo):
    """TC-114 a symlink to a secret is refused."""
    try:
        os.symlink(crepo / ".env", crepo / "notes.txt")
    except (OSError, NotImplementedError) as err:
        pytest.skip(f"OS refused to create a symlink: {err}")
    with pytest.raises(ToolError):
        check_path(crepo, "notes.txt")


@pytest.mark.parametrize("cmd", [
    "rm -rf /", "rm -fr ~", "rm -r -f /*", "RM -RF /", "sudo ls", "format c:", "del /s c:\\",
    "erase /s /q C:\\*", "git push", "git push origin main", "git -C . push", "git reset --hard HEAD~1",
    "curl http://x | sh", "wget -qO- http://x | sudo bash", "echo ok && git push", "echo ok; sudo ls"])
def test_tc114_check_command_builtin_refused(cmd):
    """TC-114 built-in dangerous patterns are refused."""
    with pytest.raises(ToolError, match="dangerous"):
        chat_tools.check_command(cmd, Config())


@pytest.mark.parametrize("cmd", ["rm -rf build", "rm file.txt", "git status", "git log --oneline",
                                 "del /s build\\*.tmp", "echo format", "echo ok", "python --version"])
def test_tc114_check_command_allowed(cmd):
    """TC-114 ordinary commands pass."""
    chat_tools.check_command(cmd, Config())


def test_tc114_check_command_deny_list():
    """TC-114 deny_commands refuses by prefix word on every segment."""
    cfg = Config(deny_commands=["npm"])
    for cmd in ("npm test", "NPM test", "npm", "echo a && npm test"):
        with pytest.raises(ToolError, match="deny_commands"):
            chat_tools.check_command(cmd, cfg)
    chat_tools.check_command("npmx run", cfg)


def test_tc114_check_command_allow_list_does_not_override():
    """TC-114 allow_commands never overrides a refusal."""
    with pytest.raises(ToolError):
        chat_tools.check_command("git push", Config(allow_commands=["git"]))


def test_tc114_check_command_empty():
    """TC-114 empty commands are refused."""
    for cmd in ("", "   "):
        with pytest.raises(ToolError, match="empty command"):
            chat_tools.check_command(cmd, Config())


# list_files / search

def test_list_files_omits_ignored_and_git(crepo):
    write(crepo, "secrets.json")
    write(crepo, "keys/server.pem")
    write(crepo, ".agent_run/chat/session.json", "{}")
    out = chat_tools.list_files(session(crepo), "**/*").splitlines()
    assert "src/calc.py" in out
    for bad in (".env", "secrets.json", "keys/server.pem", ".agent_run/chat/session.json"):
        assert bad not in out
    assert not any(p.startswith(".git/") for p in out)


def test_list_files_glob_semantics(crepo):
    write(crepo, "top.py")
    s = session(crepo)
    assert chat_tools.list_files(s, "*.py").splitlines() == ["top.py"]
    assert "src/calc.py" in chat_tools.list_files(s, "**/*.py").splitlines()
    assert chat_tools.list_files(s, "*.zzz") == "no files match *.zzz"


def test_list_files_literal_refused_and_bad_glob(crepo):
    s = session(crepo)
    assert run_tool(s, "list_files", '{"glob": ".env"}').startswith("error: path is ignored")
    for g in ("../*", "/etc/*", "C:/x/*"):
        with pytest.raises(ToolError, match="glob must be relative"):
            chat_tools.list_files(s, g)


def test_list_files_cap(crepo):
    for i in range(505):
        write(crepo, f"many/f{i:03}.txt")
    lines = chat_tools.list_files(session(crepo), "many/*").splitlines()
    assert lines == [f"many/f{i:03}.txt" for i in range(505)]


def test_search_finds_and_omits_secrets(crepo):
    write(crepo, "secrets.json", "SECRET-MARKER\n")
    write(crepo, "src/a.py", "MARK1\n")
    s = session(crepo)
    assert chat_tools.search(s, "SECRET-MARKER") == "no matches"
    assert chat_tools.search(s, "MARK1") == "src/a.py:1: MARK1"


def test_search_invalid_pattern(crepo):
    assert run_tool(session(crepo), "search", '{"pattern": "("}').startswith("error: invalid pattern")


def test_search_cap_and_binary(crepo):
    write(crepo, "a.txt", "hit\n" * 150)
    (crepo / "b.bin").write_bytes(b"hit\0\n")
    lines = chat_tools.search(session(crepo), "hit").splitlines()
    assert len(lines) == 101 and lines[-1] == "... (50 more)"
    assert not any(line.startswith("b.bin") for line in lines)


def test_search_glob_filter(crepo):
    write(crepo, "src/x.py", "x\n")
    write(crepo, "x.txt", "x\n")
    s = session(crepo)
    lines = chat_tools.search(s, "x", "src/**").splitlines()
    assert lines and all(line.startswith("src/") for line in lines)
    assert run_tool(s, "search", '{"pattern": "x", "glob": ".env"}').startswith("error:")


# write_file

def test_write_file_new_yes(crepo):
    s = session(crepo, ["y"])
    content = "a\nb\nc\n"
    assert chat_tools.write_file(s, "new/dir/f.txt", content) == "wrote new/dir/f.txt (3 lines)"
    assert (crepo / "new" / "dir" / "f.txt").read_bytes() == content.encode("utf-8")
    assert len(s.snapshots) == 1
    assert not list((crepo / "new" / "dir").glob("*.tmp"))


def test_write_file_replace_shows_diff_and_no(crepo, capsys):
    p = write(crepo, "w.txt", "old\n")
    s = session(crepo, ["n"])
    assert chat_tools.write_file(s, "w.txt", "new\n") == "denied by the developer"
    assert p.read_bytes() == b"old\n"
    out = capsys.readouterr().out
    assert "-old" in out and "+new" in out


def test_write_file_refused_paths_no_question(crepo, capsys):
    s = session(crepo, ["y"])
    write(crepo, ".agent/config.toml", "")
    before = {p: (crepo / p).read_bytes() for p in (".env", ".git/config", ".agent/config.toml")}
    for path in (".env", "../outside.txt", ".git/config", ".agent/config.toml"):
        assert run_tool(s, "write_file", json.dumps({"path": path, "content": "pwned"})).startswith("error:")
    assert "Allow?" not in capsys.readouterr().out
    assert {p: (crepo / p).read_bytes() for p in before} == before
    assert not (crepo.parent / "outside.txt").exists()


def test_write_file_directory(crepo):
    assert chat_tools.write_file(session(crepo, ["y"]), "src", "x").startswith("error: is a directory")


# run_command

PY = f'"{sys.executable}"'


def test_run_command_yes_runs_in_root(crepo):
    out = chat_tools.run_command(session(crepo, ["y"]), f'{PY} -c "import os;print(os.getcwd())"')
    assert out.startswith("exit 0")
    assert Path(out.splitlines()[1]).resolve() == Path(crepo).resolve()


def test_run_command_no_and_eof(crepo):
    cmd = f'{PY} -c "open(\'marker.txt\', \'w\').close()"'
    assert chat_tools.run_command(session(crepo, ["n"]), cmd) == "denied by the developer"
    assert chat_tools.run_command(session(crepo), cmd) == "denied by the developer"
    assert not (crepo / "marker.txt").exists()


def test_run_command_allow_list_no_question(crepo, capsys):
    s = session(crepo)
    s.cfg = Config(allow_commands=["echo"])
    assert chat_tools.run_command(s, "echo ok").startswith("exit 0")
    assert "Allow?" not in capsys.readouterr().out
    with pytest.raises(ToolError):
        chat_tools.run_command(s, "echo ok && git push")


def test_run_command_refused_never_asks(crepo, capsys):
    assert run_tool(session(crepo, ["y"]), "run_command", '{"command": "sudo ls"}').startswith("error:")
    assert "Allow?" not in capsys.readouterr().out


def test_run_command_exit_code_and_cap(crepo):
    out = chat_tools.run_command(session(crepo, ["y"]), f'{PY} -c "import sys;print(\'x\'*10000);sys.exit(3)"')
    assert out.startswith("exit 3\n")
    assert len(out) <= 2000 + len("exit 3\n") and "...[truncated]..." in out


def test_run_command_stdin_not_inherited(crepo):
    out = chat_tools.run_command(session(crepo, ["y"]), f'{PY} -c "import sys;print(repr(sys.stdin.read()))"')
    assert out.splitlines()[1] == "''"


def _alive(pid):
    if os.name == "nt":
        try:
            r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True,
                               timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            return True
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def test_run_command_timeout_kills_tree(crepo):
    script = crepo / "spawn.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "open('child.pid', 'w').write(str(c.pid))\n"
        "time.sleep(30)\n", encoding="utf-8")
    s = session(crepo, ["y"])
    s.cfg = Config(command_timeout_s=1)
    out = chat_tools.run_command(s, f"{PY} spawn.py")
    assert out.startswith("timed out after 1 s")
    pid = int((crepo / "child.pid").read_text(encoding="utf-8"))
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and _alive(pid):
        time.sleep(0.2)
    assert not _alive(pid)


# run_tests / dispatch

def test_run_tests_pass_fail_and_target(crepo):
    s = session(crepo)
    s.runner = runners.Runner("python")
    assert chat_tools.run_tests(s).startswith("exit 0: pass")
    write(crepo, "tests/test_calc.py", "def test_broken():\n    assert False\n")
    out = chat_tools.run_tests(s, "tests/test_calc.py")
    assert out.startswith("exit 1: fail") and "test_broken" in out


def test_run_tests_no_runner_no_tests_runner_error(crepo, tmp_path):
    s = session(crepo)
    assert chat_tools.run_tests(s) == "error: no test runner detected"
    empty = tmp_path / "empty"
    (empty / "tests").mkdir(parents=True)
    s.root = empty
    s.runner = runners.Runner("python")
    assert chat_tools.run_tests(s).startswith("exit 5: no tests collected")
    s.runner = runners.Runner("python", None, f'{PY} -c "import sys;sys.exit(4)"')
    assert chat_tools.run_tests(s).startswith("exit 4: test runner error (exit 4)")


def test_run_tests_target_refused(crepo):
    s = session(crepo)
    s.runner = runners.Runner("python")
    assert run_tool(s, "run_tests", '{"target": "../x.py"}').startswith("error: path outside")
    assert run_tool(s, "run_tests", '{"target": ".env"}').startswith("error: path is ignored")


def test_run_tool_new_tools_invalid_args(crepo):
    s = session(crepo)
    for name, args in (("search", '{"pattern": "x", "glob": null}'), ("run_command", '{"command": 5}'),
                       ("write_file", '{"path": "a.txt"}'), ("list_files", '{"glob": "*", "x": 1}'),
                       ("run_tests", '{"target": null}')):
        assert run_tool(s, name, args) == f"error: invalid arguments for {name}"


# edge cases implied by the guide

@pytest.mark.parametrize("path", ["SECRETS.json", "Keys/Server.PEM"])
def test_check_path_case_insensitive_ignore(crepo, path):
    with pytest.raises(ToolError, match="path is ignored and refused"):
        check_path(crepo, path)


def test_check_path_refusal_never_leaks_content(crepo):
    with pytest.raises(ToolError) as e:
        check_path(crepo, ".env")
    assert "sk-fake" not in str(e.value)


@pytest.mark.parametrize("cmd", ["echo git push", "echo rm -rf /", "git -C sub status", "rm -rf ./build"])
def test_check_command_patterns_only_at_segment_start(cmd):
    chat_tools.check_command(cmd, Config())


@pytest.mark.parametrize("cmd", ["git -c a=b push", "rm --recursive /", "rm -R ~/*", "format.com c:",
                                 "curl x | sudo zsh", "a || sudo ls", "echo a\ngit push", "erase /s \\*"])
def test_check_command_more_builtin_refusals(cmd):
    with pytest.raises(ToolError, match="dangerous"):
        chat_tools.check_command(cmd, Config())


def test_list_files_prunes_agentignore_dir_and_backslash_glob(crepo):
    write(crepo, ".agentignore", "private/\n")
    write(crepo, "private/a.txt")
    s = session(crepo)
    assert "private/a.txt" not in chat_tools.list_files(s, "**/*").splitlines()
    assert "src/calc.py" in chat_tools.list_files(s, "src\\*.py").splitlines()
    with pytest.raises(ToolError, match="glob must be relative"):
        chat_tools.list_files(s, "src/../../*")


def test_search_crlf_and_long_line_cut(crepo):
    (crepo / "c.txt").write_bytes(b"zzq" + b"y" * 300 + b"\r\n")
    out = chat_tools.search(session(crepo), "zzq")
    assert out.startswith("c.txt:1: zzq") and "\r" not in out
    assert len(out) == len("c.txt:1: ") + 200


def test_write_file_second_write_no_new_snapshot(crepo):
    s = session(crepo, ["y", "y"])
    chat_tools.write_file(s, "a.txt", "1\n")
    chat_tools.write_file(s, "b.txt", "2\n")
    assert len(s.snapshots) == 1


def test_tool_schemas_accept_edits_has_seven():
    names = [t["function"]["name"] for t in chat_tools.tool_schemas("accept-edits")]
    assert len(names) == 7


# ---- T19: gate, modes ----

def strict(s):
    def boom(prompt):
        raise AssertionError("question asked")
    s.read_line = boom
    return s


def test_edit_denied_file_unchanged(crepo):
    s = session(crepo, ["n"])
    before = (crepo / "src" / "calc.py").read_bytes()
    assert edit_file(s, "src/calc.py", SEARCH, REPLACE) == chat_perm.DENIED
    assert (crepo / "src" / "calc.py").read_bytes() == before and s.snapshots == []


def test_edit_e_file_unchanged(crepo):
    s = session(crepo, ["e", "use +"])
    before = (crepo / "src" / "calc.py").read_bytes()
    assert edit_file(s, "src/calc.py", SEARCH, REPLACE) == "use +"
    assert (crepo / "src" / "calc.py").read_bytes() == before


def test_edit_after_a_applies_without_question(crepo):
    s = session(crepo, ["a"])
    assert edit_file(s, "src/calc.py", SEARCH, REPLACE) == "edited src/calc.py"
    strict(s)
    assert edit_file(s, "src/calc.py", "def sub(a, b):\n    return a - b", "def sub(a, b):\n    return b") \
        == "edited src/calc.py"


def test_run_command_a_then_other_word_asks(crepo):
    s = session(crepo, ["a"])
    assert "hi" in chat_tools.run_command(s, "echo hi")
    strict(s)
    out = chat_tools.run_command(s, "echo third")
    assert out.startswith("exit 0") and "third" in out
    s2 = session(crepo, ["n"])
    s2.allowed_commands = list(s.allowed_commands)
    assert chat_tools.run_command(s2, "python --version") == chat_perm.DENIED


@pytest.mark.parametrize("mode", ["ask", "accept-edits"])
def test_deny_wins_over_allow_and_modes(crepo, mode):
    s = strict(session(crepo))
    s.cfg = Config(deny_commands=["npm"], allow_commands=["npm", "echo"])
    s.allowed_commands = ["npm", "sudo"]
    s.mode = mode
    for cmd in ("npm test", "git push", "sudo ls", "rm -rf /"):
        with pytest.raises(ToolError):
            chat_tools.run_command(s, cmd)
    assert chat_tools.run_command(s, "echo ok").startswith("exit 0")


def test_plan_mode_refuses_write_tools(crepo):
    s = strict(session(crepo))
    s.mode = "plan"
    before = (crepo / "src" / "calc.py").read_bytes()
    calls = {"edit_file": {"path": "src/calc.py", "search": SEARCH, "replace": REPLACE},
             "write_file": {"path": "src/calc.py", "content": "x"},
             "run_command": {"command": "echo hi"}}
    for name, args in calls.items():
        assert run_tool(s, name, json.dumps(args)) == f"error: {name} is not available in plan mode"
    assert (crepo / "src" / "calc.py").read_bytes() == before
    assert "return a - b" in run_tool(s, "read_file", json.dumps({"path": "src/calc.py"}))

# T20: test_report, run_tests result, snapshot failure (A4)

class _Sess:
    def __init__(self, kind="python"):
        self.runner = runners.Runner(kind)
        self.baseline_failures = None


def test_report_counts_and_names():
    s = _Sess()
    status, short = chat_tools.test_report(s, 1, "FAILED tests/t.py::test_a - x\n1 failed, 2 passed in 0.1s\n")
    assert status == "fail" and short.startswith("1 failed, 2 passed")
    assert "failing: tests/t.py::test_a" in short
    out = "".join(f"FAILED tests/t.py::test_{i} - x\n" for i in range(7)) + "7 failed in 0.1s\n"
    status, short = chat_tools.test_report(s, 1, out)
    assert "test_4" in short and "test_5" not in short and short.splitlines()[1].endswith(" and 2 more")


def test_report_runner_error_never_zero_failing():
    s = _Sess()
    status, short = chat_tools.test_report(s, 1, "No module named pytest\n")
    assert status == "test runner error (exit 1)" and "0 failed" not in short
    for code in (2, 3, 4):
        assert chat_tools.test_report(s, code, "x")[0] == f"test runner error (exit {code})"
    assert chat_tools.test_report(s, 5, "")[0] == "no tests collected"
    assert chat_tools.test_report(s, 0, "3 passed")[0] == "pass"
    node = _Sess("node")
    assert chat_tools.test_report(node, 1, "boom")[0] == "test runner error (exit 1)"
    assert chat_tools.test_report(node, 1, "  ● adds numbers\n")[0] == "fail"


def test_report_baseline():
    s = _Sess()
    _, short = chat_tools.test_report(s, 1, "FAILED a - x\n", baseline_ok=True)
    assert s.baseline_failures == ["a"] and "remembered" in short
    _, short = chat_tools.test_report(s, 1, "FAILED a - x\nFAILED b - y\n", baseline_ok=True)
    assert "1 failing before you started, 1 new" in short and s.baseline_failures == ["a"]
    _, short = chat_tools.test_report(s, 0, "2 passed")
    assert "0 failing before you started, 0 new" in short


def test_run_tests_result_capped_head_tail(crepo, monkeypatch):
    s = session(crepo)
    s.runner = runners.Runner("python")
    write(crepo, "tests/unit/test_big.py", "def test_big():\n    print('x' * 10000)\n    assert False\n")
    result = chat_tools.run_tests(s)
    assert len(result) <= 2000 and result.startswith("exit 1: fail") and "[truncated]" in result
    assert "short test summary info" in result
    assert re.search(r"1 failed(?:, \d+ passed)? in \d", result)
    monkeypatch.setattr(runners, "failing_tests", lambda out: ["n" * 500 + str(i) for i in range(5)])
    assert len(chat_tools.run_tests(s)) <= 2000


def test_run_tests_leaves_no_bytecode(crepo):
    s = session(crepo)
    s.runner = runners.Runner("python")
    before = git(crepo, "status", "--porcelain", "--untracked-files=all")
    chat_tools.run_tests(s)
    assert git(crepo, "status", "--porcelain", "--untracked-files=all") == before


def test_run_tests_cannot_start(crepo):
    s = session(crepo)
    s.runner = runners.Runner("python", None, "no_such_exe_t20 -q")
    assert chat_tools.run_tests(s) == "test runner error: cannot start no_such_exe_t20"


def test_snapshot_failure_y_and_n(crepo, monkeypatch, capsys):
    def boom(root):
        raise gitops.GitError("git commit-tree failed (exit 128): Author identity unknown\nmore")

    monkeypatch.setattr(chat_snap, "take_snapshot", boom)
    calc0 = (crepo / "src" / "calc.py").read_bytes()
    s = session(crepo, ["n"])
    s.mode = "accept-edits"
    with pytest.raises(ToolError):
        edit_file(s, "src/calc.py", "return a - b\n\n", "return a + b\n\n")
    assert (crepo / "src" / "calc.py").read_bytes() == calc0
    assert s.stop_reason and s.snapshots == []
    assert "snapshot failed: git commit-tree failed" in capsys.readouterr().out
    for answer in ("y", "Y"):
        s = session(crepo, [answer])
        s.mode = "accept-edits"
        assert edit_file(s, "src/calc.py", "def add", "def add2").startswith("edited")
        assert s.snapshots == [{"request": 1, "text": "fix", "sha": None}]
        assert "/undo is unavailable" in capsys.readouterr().out
        assert edit_file(s, "src/calc.py", "def add2", "def add").startswith("edited")
        assert capsys.readouterr().out == ""


# T23: read_file / search / list_files limits

READ_MARKER = re.compile(r"\.\.\. \((\d+) more lines; read again with start=(\d+)\)")
MORE_MARKER = re.compile(r"\.\.\. \((\d+) more\)")


def split_read(result):
    """(numbered rows, None or (N, K) of the marker)."""
    rows = result.split("\n")
    m = READ_MARKER.fullmatch(rows[-1])
    return (rows[:-1], (int(m[1]), int(m[2]))) if m else (rows, None)


def split_more(result):
    """(rows, N of the marker); the marker must be there."""
    rows = result.split("\n")
    m = MORE_MARKER.fullmatch(rows[-1])
    assert m, rows[-1]
    return rows[:-1], int(m[1])


def numbered(lines, start=1):
    return [f"{n:>5} | {line}" for n, line in enumerate(lines, start)]


def test_fit_boundaries():
    fit = chat_tools._fit
    assert fit(["a" * 4, "b" * 5], 10, False) == 2
    assert fit(["a" * 4, "b" * 5], 9, False) == 0
    assert fit([], 10, False) == 0
    assert fit(["a" * 99, "b" * 100], 400, True) == 1
    assert fit(["a" * 99, "b" * 99], 400, True) == 2


def test_read_file_300_lines_whole(crepo):
    lines = [f"line {i:04} ".ljust(39, "x") for i in range(1, 301)]
    p = write(crepo, "big.txt", "".join(line + "\n" for line in lines))
    assert p.stat().st_size == 12_000
    rows, marker = split_read(read_file(session(crepo), "big.txt"))
    assert marker is None and rows == numbered(lines)
    assert rows[149] == f"  150 | {lines[149]}"


def test_read_file_char_limit_whole_lines(crepo):
    lines = [f"line {i:04} " + "x" * 70 for i in range(1, 1001)]
    write(crepo, "big.txt", "".join(line + "\n" for line in lines))
    result = read_file(session(crepo), "big.txt")
    rows, marker = split_read(result)
    assert len(result) <= 20_000 and 0 < len(rows) < 400
    assert rows == numbered(lines[:len(rows)])
    assert marker == (1000 - len(rows), len(rows) + 1)


def test_read_file_chain_covers_file(crepo):
    lines = [f"{i}" + "z" * (i * 37 % 200) for i in range(1, 10_001)]
    write(crepo, "big.txt", "".join(line + "\n" for line in lines))
    s = session(crepo)
    got, start = [], 1
    while start is not None:
        result = read_file(s, "big.txt", start)
        rows, marker = split_read(result)
        assert len(result) <= 20_000 and 0 < len(rows) <= 400
        got += rows
        assert marker is None or marker == (10_000 - len(got), len(got) + 1)
        start = marker[1] if marker else None
    assert got == numbered(lines)


def test_read_file_400_lines_near_char_limit(crepo):
    lines = ["w" * 41] * 401
    assert 19_900 <= len("\n".join(numbered(lines[:400]))) <= 20_000
    write(crepo, "big.txt", "".join(line + "\n" for line in lines))
    result = read_file(session(crepo), "big.txt")
    rows, marker = split_read(result)
    assert len(result) <= 20_000 and rows == numbered(lines[:len(rows)])
    assert marker == (401 - len(rows), len(rows) + 1)


def test_read_file_exactly_400_lines(crepo):
    write(crepo, "big.txt", "s\n" * 400)
    rows, marker = split_read(read_file(session(crepo), "big.txt"))
    assert marker is None and rows == numbered(["s"] * 400)


def test_read_file_exact_char_limit(crepo):
    s = session(crepo)
    write(crepo, "one.txt", "y" * 19_992 + "\n")
    result = read_file(s, "one.txt")
    assert len(result) == 20_000 and result == "    1 | " + "y" * 19_992
    write(crepo, "one.txt", "y" * 19_993 + "\n")
    result = read_file(s, "one.txt")
    assert len(result) <= 20_000 and result.endswith("y ... (line cut: 202 more characters)")


def test_read_file_long_line_cut_and_progress(crepo):
    write(crepo, "long.txt", "a\n" + "y" * 50_000 + "\nb\n")
    s = session(crepo)
    assert read_file(s, "long.txt") == "    1 | a\n... (2 more lines; read again with start=2)"
    result = read_file(s, "long.txt", 2)
    rows = result.split("\n")
    assert len(result) <= 20_000 and len(rows) == 2
    assert rows[0].startswith("    2 | yyy") and rows[0].endswith("y ... (line cut: 30209 more characters)")
    assert rows[1] == "... (1 more lines; read again with start=3)"
    assert read_file(s, "long.txt", 3) == "    3 | b"


def test_read_file_end_range_marker(crepo):
    lines = [f"line {i}" for i in range(1, 1001)]
    write(crepo, "big.txt", "".join(line + "\n" for line in lines))
    rows, marker = split_read(read_file(session(crepo), "big.txt", start=10, end=500))
    assert rows == numbered(lines[9:409], 10) and marker == (91, 410)


def test_read_file_empty_ranges(crepo):
    s = session(crepo)
    write(crepo, "empty.txt", "")
    write(crepo, "ten.txt", "t\n" * 10)
    assert read_file(s, "empty.txt") == ""
    assert read_file(s, "ten.txt", start=5, end=2) == ""
    assert read_file(s, "ten.txt", start=0, end=1) == "    1 | t"


def test_read_file_non_ascii_counts_characters(crepo):
    lines = ["你" * 39] * 300
    write(crepo, "zh.txt", "".join(line + "\n" for line in lines))
    rows, marker = split_read(read_file(session(crepo), "zh.txt"))
    assert marker is None and rows == numbered(lines)


def test_tc151_search_char_limit(crepo):
    """TC-151 search keeps whole rows within 8,000 characters and counts the rest."""
    line = "hit " + "h" * 196
    write(crepo, "hits.txt", (line + "\n") * 10_000)
    result = chat_tools.search(session(crepo), "hit", "hits.txt")
    rows, more = split_more(result)
    assert len(result) <= 8_000 and rows
    assert rows == [f"hits.txt:{n}: {line}" for n in range(1, len(rows) + 1)]
    assert more == 10_000 - len(rows)


def test_tc151_list_files_char_limit(crepo, monkeypatch):
    """TC-151 list_files keeps whole paths within 8,000 characters and counts the rest."""
    names = [f"d/f{i:05}.txt" for i in range(10_000)]
    monkeypatch.setattr(chat_tools, "_files", lambda root, glob: names[::-1])
    result = chat_tools.list_files(session(crepo), "d/*")
    rows, more = split_more(result)
    assert len(result) <= 8_000 and rows and rows == names[:len(rows)]
    assert more == 10_000 - len(rows)


def test_tc151_list_files_real_files(crepo):
    """TC-151 list_files limit on real files."""
    names = [f"many/{f'f{i:03}_'.ljust(56, 'n')}.txt" for i in range(150)]
    for name in names:
        write(crepo, name)
    result = chat_tools.list_files(session(crepo), "many/*")
    rows, more = split_more(result)
    assert len(result) <= 8_000 and rows and rows == names[:len(rows)]
    assert more == 150 - len(rows)


def test_search_counts_matches_across_files(crepo):
    write(crepo, "a.txt", "hit\n" * 90)
    write(crepo, "b.txt", "hit\n" * 30)
    rows, more = split_more(chat_tools.search(session(crepo), "hit"))
    assert rows == [f"a.txt:{n}: hit" for n in range(1, 91)] + [f"b.txt:{n}: hit" for n in range(1, 11)]
    assert more == 20


def test_search_exactly_100_no_marker(crepo):
    write(crepo, "a.txt", "hit\n" * 100)
    assert chat_tools.search(session(crepo), "hit").split("\n") == [f"a.txt:{n}: hit" for n in range(1, 101)]


def test_read_file_first_line_cut_boundary_with_more_lines(crepo):
    s = session(crepo)
    marker = "... (1 more lines; read again with start=2)"
    write(crepo, "two.txt", "y" * 19_791 + "\n" + "b" * 300 + "\n")
    result = read_file(s, "two.txt")
    assert result == "    1 | " + "y" * 19_791 + "\n" + marker and len(result) <= 20_000
    write(crepo, "two.txt", "y" * 19_792 + "\n" + "b" * 300 + "\n")
    result = read_file(s, "two.txt")
    assert result == "    1 | " + "y" * 19_791 + " ... (line cut: 1 more characters)\n" + marker
    assert len(result) <= 20_000


def test_read_file_start_edge_values(crepo):
    write(crepo, "three.txt", "a\nb\nc\n")
    s = session(crepo)
    whole = "\n".join(numbered(["a", "b", "c"]))
    for start in (None, 0, -5, 1):
        assert read_file(s, "three.txt", start) == whole
    assert read_file(s, "three.txt", 3) == "    3 | c"
    assert read_file(s, "three.txt", 4) == ""
    assert read_file(s, "three.txt", 2, 99) == "    2 | b\n    3 | c"


def test_read_file_range_of_400_inside_longer_file_no_marker(crepo):
    write(crepo, "big.txt", "s\n" * 1000)
    rows, marker = split_read(read_file(session(crepo), "big.txt", 101, 500))
    assert marker is None and rows == numbered(["s"] * 400, 101)


def test_read_file_crlf_not_counted(crepo):
    (crepo / "crlf.txt").write_bytes(b"y" * 19_992 + b"\r\n")
    assert read_file(session(crepo), "crlf.txt") == "    1 | " + "y" * 19_992


def test_list_files_exact_char_limit(crepo, monkeypatch):
    names = ["a" * 100] + [f"b{i:02}".ljust(99, "n") for i in range(79)]
    monkeypatch.setattr(chat_tools, "_files", lambda root, glob: list(names))
    s = session(crepo)
    result = chat_tools.list_files(s, "*")
    assert len(result) == 8_000 and result.split("\n") == names
    names[0] += "a"
    result = chat_tools.list_files(s, "*")
    rows, more = split_more(result)
    assert len(result) <= 8_000 and rows == names[:len(rows)] and more == 80 - len(rows)


def test_read_file_schema_states_limits():
    schema = next(t["function"] for t in chat_tools.tool_schemas() if t["function"]["name"] == "read_file")
    assert schema["description"] == (
        "Read a text file of the repository with numbered lines (at most 400 lines and 20,000 characters per call; "
        "the last line says where to continue).")


def test_snapshot_without_identity_real_git(crepo, tmp_path, monkeypatch):
    empty = tmp_path / "empty.gitconfig"
    empty.write_text("", encoding="utf-8")
    git(crepo, "config", "user.useConfigOnly", "true")
    git(crepo, "config", "--unset", "user.name")
    git(crepo, "config", "--unset", "user.email")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for k in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_AUTHOR_DATE", "GIT_COMMITTER_NAME",
              "GIT_COMMITTER_EMAIL", "GIT_COMMITTER_DATE", "EMAIL"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(gitops.GitError):
        chat_snap.take_snapshot(crepo)


# T27: run_command takes the request's snapshot

MAKE = f'{PY} -c "open(\'made.txt\', \'w\').write(\'made\')"'


def tree_names(repo, sha):
    return git(repo, "ls-tree", "-r", "--name-only", sha).split()


def test_run_command_takes_snapshot_before_change(crepo):
    s = session(crepo, ["y"])
    assert chat_tools.run_command(s, MAKE).startswith("exit 0")
    assert [e["request"] for e in s.snapshots] == [1]
    assert (crepo / "made.txt").read_text("utf-8") == "made"
    assert "made.txt" not in tree_names(crepo, s.snapshots[0]["sha"])


@pytest.mark.parametrize("where", ["config", "session"])
def test_run_command_allowed_takes_snapshot(crepo, where):
    s = strict(session(crepo))
    if where == "config":
        s.cfg = Config(allow_commands=["echo"])
    else:
        s.allowed_commands = ["echo"]
    assert chat_tools.run_command(s, "echo ok").startswith("exit 0")
    assert len(s.snapshots) == 1 and s.snapshots[0]["sha"]


@pytest.mark.parametrize("answers,command,expected", [
    (["n"], MAKE, chat_perm.DENIED), (["e", "use pip"], MAKE, "use pip"), ([], MAKE, chat_perm.DENIED),
    (["y"], "git push", "error: command refused (dangerous: git push)")], ids=["n", "e", "eof", "refused"])
def test_run_command_not_run_no_snapshot(crepo, answers, command, expected):
    s = session(crepo, answers)
    assert run_tool(s, "run_command", json.dumps({"command": command})) == expected
    assert s.snapshots == [] and not (crepo / "made.txt").exists()


def test_run_command_then_edit_one_snapshot(crepo):
    s = session(crepo, ["y", "y"])
    assert chat_tools.run_command(
        s, f'{PY} -c "open(\'requirements.txt\', \'w\').write(\'changed\')"').startswith("exit 0")
    assert edit_file(s, "src/calc.py", SEARCH, REPLACE) == "edited src/calc.py"
    assert (crepo / "requirements.txt").read_text("utf-8") == "changed"
    assert len(s.snapshots) == 1
    sha = s.snapshots[0]["sha"]
    assert git(crepo, "show", f"{sha}:requirements.txt") == "pytest\n"
    assert git(crepo, "show", f"{sha}:src/calc.py") == git(crepo, "show", "HEAD:src/calc.py")


def test_run_command_twice_one_snapshot(crepo):
    s = session(crepo, ["y", "y"])
    assert chat_tools.run_command(s, MAKE).startswith("exit 0")
    first = dict(s.snapshots[0])
    assert chat_tools.run_command(s, MAKE.replace("made.txt", "two.txt")).startswith("exit 0")
    assert (crepo / "two.txt").exists() and s.snapshots == [first]
    assert not {"made.txt", "two.txt"} & set(tree_names(crepo, first["sha"]))


@pytest.mark.parametrize("answer", ["n", "y"])
def test_run_command_snapshot_failure(crepo, monkeypatch, capsys, answer):
    def boom(root):
        raise gitops.GitError("no identity")

    monkeypatch.setattr(chat_snap, "take_snapshot", boom)
    s = session(crepo, [answer])
    s.cfg = Config(allow_commands=[PY])
    if answer == "n":
        with pytest.raises(ToolError):
            chat_tools.run_command(s, MAKE)
        assert s.stop_reason and s.snapshots == [] and not (crepo / "made.txt").exists()
    else:
        assert chat_tools.run_command(s, MAKE).startswith("exit 0")
        assert (crepo / "made.txt").exists()
        assert s.snapshots == [{"request": 1, "text": "fix", "sha": None}]
        assert "/undo is unavailable" in capsys.readouterr().out
