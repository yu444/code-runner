"""UAT of UC-12 snapshots, /diff, /undo and /commit in the interactive session."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "CHAT_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")

READ_CALC = {"tool_calls": [{"name": "read_file", "args": {"path": "src/calc.py"}}]}
EDIT_ADD = {
    "tool_calls": [{
        "name": "edit_file",
        "args": {
            "path": "src/calc.py",
            "search": "def add(a, b):\n    return a - b",
            "replace": "def add(a, b):\n    return a + b",
        },
    }]
}
EDIT_SUB_AGAIN = {
    "tool_calls": [{
        "name": "edit_file",
        "args": {
            "path": "src/calc.py",
            "search": "def sub(a, b):\n    return a - b",
            "replace": "def sub(a, b):\n    return a - b  # again",
        },
    }]
}
WRITE_NEW = {
    "tool_calls": [{
        "name": "write_file",
        "args": {"path": "src/new.py", "content": "NEW_VALUE = 42\n"},
    }]
}
DELETE_TEST_CMD = f'"{sys.executable}" -c "import os; os.remove(\'tests/unit/test_calc.py\')"'


def _console_script() -> str:
    directory = Path(sys.executable).parent
    for name in ("code-runner.exe", "code-runner"):
        candidate = directory / name
        if candidate.exists():
            return str(candidate)
    found = shutil.which("code-runner")
    assert found, "code-runner console script is not installed"
    return found


def _env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ENV_KEYS and not k.upper().startswith(CLEAR_PREFIXES)
    }
    for key in list(env):
        up = key.upper()
        if up.startswith(("GIT_AUTHOR_", "GIT_COMMITTER_")) or up in (
                "EMAIL", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"):
            env.pop(key, None)
    env.pop("PYTHONIOENCODING", None)
    env.update({
        "FORCE_COLOR": "0",
        "NO_COLOR": "1",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    })
    env.update(extra or {})
    return env


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _config(repo: Path, text: str) -> None:
    _write(repo / ".agent" / "config.toml", text)


def _git_env() -> dict[str, str]:
    return {**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=_git_env(), check=False,
    )


def _git_ok(repo: Path, *args: str) -> str:
    result = _git(repo, *args)
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"
    return result.stdout


def _run(cwd: Path, env: dict[str, str], stdin: str, args: list[str] | None = None,
         timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_console_script(), *(args or ["chat"])],
        cwd=cwd,
        env=env,
        input=stdin,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _repo(root: Path, url: str) -> Path:
    repo = make_repo(root, chat=True, llm_base_url=url)
    _git_ok(repo, "config", "core.autocrlf", "false")
    return repo


def _session_json(repo: Path) -> dict:
    return json.loads((repo / ".agent_run" / "chat" / "session.json").read_text("utf-8"))


def _write_hook(repo: Path, body: str) -> None:
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True, exist_ok=True)
    with open(hook, "w", encoding="utf-8", newline="\n") as f:
        f.write("#!/bin/sh\n" + body + "\n")
    if os.name != "nt":
        os.chmod(hook, 0o755)


def _tool_results(request: dict) -> list[tuple[str, dict, str]]:
    calls: dict[str, tuple[str, dict]] = {}
    for msg in request["messages"]:
        if msg.get("role") == "assistant":
            for call in msg.get("tool_calls") or []:
                raw = call["function"]["arguments"]
                calls[call["id"]] = (call["function"]["name"], json.loads(raw or "{}"))
    out: list[tuple[str, dict, str]] = []
    for msg in request["messages"]:
        if msg.get("role") == "tool":
            name, args = calls.get(msg.get("tool_call_id"), ("", {}))
            out.append((name, args, str(msg.get("content", ""))))
    return out


def test_tc125_snapshot_only_for_edit_request_before_change(tmp_path):
    """TC-125 one snapshot entry for the edit request only; HEAD, branch, index and refs unchanged."""
    fake = FakeLLM([EDIT_ADD, "ok", READ_CALC, "read only"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        head = _git_ok(repo, "rev-parse", "HEAD").strip()
        head_tree = _git_ok(repo, "rev-parse", "HEAD^{tree}").strip()
        branch = _git_ok(repo, "rev-parse", "--abbrev-ref", "HEAD").strip()
        staged = _git_ok(repo, "diff", "--cached")
        refs = _git_ok(repo, "for-each-ref")
        result = _run(repo, _env(tmp_path), stdin="edit add\ny\nread calc\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        snaps = _session_json(repo)["snapshots"]
        assert len(snaps) == 1, snaps
        assert snaps[0]["request"] == 1, snaps
        snap_tree = _git_ok(repo, "rev-parse", f"{snaps[0]['sha']}^{{tree}}").strip()
        assert snap_tree == head_tree, (snap_tree, head_tree)
        assert _git_ok(repo, "rev-parse", "HEAD").strip() == head
        assert _git_ok(repo, "rev-parse", "--abbrev-ref", "HEAD").strip() == branch
        assert _git_ok(repo, "diff", "--cached") == staged
        assert _git_ok(repo, "for-each-ref") == refs
    finally:
        fake.stop()


def test_tc126_session_diff_shows_edit_and_new_untracked_file(tmp_path):
    """TC-126 /diff shows the edited file and the new untracked file with its added lines."""
    calls = {"tool_calls": [EDIT_ADD["tool_calls"][0], WRITE_NEW["tool_calls"][0]]}
    fake = FakeLLM([calls, "ok"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        result = _run(repo, _env(tmp_path), stdin="edit and create\ny\ny\n/diff\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "diff --git a/src/calc.py" in result.stdout, result.stdout
        assert "diff --git a/src/new.py" in result.stdout, result.stdout
        assert "+NEW_VALUE = 42" in result.stdout, result.stdout
        assert "-    return a - b" in result.stdout, result.stdout
        assert "+    return a + b" in result.stdout, result.stdout
    finally:
        fake.stop()


def test_tc127_undo_two_requests_and_note_in_next_request(tmp_path):
    """TC-127 /undo steps back one request at a time and the next request carries the undo note."""
    calls1 = {"tool_calls": [
        EDIT_ADD["tool_calls"][0],
        {"name": "run_command", "args": {"command": DELETE_TEST_CMD}},
    ]}
    calls2 = {"tool_calls": [WRITE_NEW["tool_calls"][0], EDIT_SUB_AGAIN["tool_calls"][0]]}
    fake = FakeLLM([calls1, "ok1", calls2, "ok2", "third answer"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        env = _env(tmp_path)
        start_calc = (repo / "src" / "calc.py").read_bytes()
        start_test = (repo / "tests" / "unit" / "test_calc.py").read_bytes()
        result1 = _run(repo, env, stdin="req one\ny\ny\nreq two\ny\ny\n/undo\n/exit\n")
        assert result1.returncode == 0, f"{result1.returncode} {result1.stdout!r} {result1.stderr!r}"
        assert "undone: request 2" in result1.stdout, result1.stdout
        assert not (repo / "src" / "new.py").exists(), "src/new.py survived the first /undo"
        after_req1 = (repo / "src" / "calc.py").read_text("utf-8")
        assert "return a + b" in after_req1 and "# again" not in after_req1, after_req1
        assert not (repo / "tests" / "unit" / "test_calc.py").exists()

        result2 = _run(repo, env, stdin="/undo\nreq three\n/exit\n", args=["chat", "--continue"])
        assert result2.returncode == 0, f"{result2.returncode} {result2.stdout!r} {result2.stderr!r}"
        assert "undone: request 1" in result2.stdout, result2.stdout
        assert (repo / "src" / "calc.py").read_bytes() == start_calc
        assert (repo / "tests" / "unit" / "test_calc.py").read_bytes() == start_test
        assert not (repo / "src" / "new.py").exists()
        assert len(fake.requests) == 5, len(fake.requests)
        users = [str(m.get("content") or "") for m in fake.requests[-1]["messages"] if m.get("role") == "user"]
        assert any("request 2 was undone" in u for u in users), users
    finally:
        fake.stop()


def test_tc128_undo_reports_outside_change_and_keeps_or_restores(tmp_path):
    """TC-128 /undo names an outside edit and n keeps it; y restores the snapshot."""
    fake = FakeLLM([EDIT_ADD, "ok"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        env = _env(tmp_path)
        original = (repo / "src" / "calc.py").read_bytes()
        r1 = _run(repo, env, stdin="edit add\ny\n/exit\n")
        assert r1.returncode == 0, f"{r1.returncode} {r1.stdout!r} {r1.stderr!r}"
        outside = b"# edited outside the session\n"
        (repo / "src" / "calc.py").write_bytes(outside)

        r2 = _run(repo, env, stdin="/undo\nn\n/exit\n", args=["chat", "--continue"])
        assert r2.returncode == 0, f"{r2.returncode} {r2.stdout!r} {r2.stderr!r}"
        assert "changed outside the session since request 1:" in r2.stdout, r2.stdout
        assert "src/calc.py" in r2.stdout, r2.stdout
        assert "undo cancelled; nothing changed" in r2.stdout, r2.stdout
        assert (repo / "src" / "calc.py").read_bytes() == outside

        r3 = _run(repo, env, stdin="/undo\ny\n/exit\n", args=["chat", "--continue"])
        assert r3.returncode == 0, f"{r3.returncode} {r3.stdout!r} {r3.stderr!r}"
        assert (repo / "src" / "calc.py").read_bytes() == original
    finally:
        fake.stop()


def test_tc129_undo_with_no_snapshots_says_nothing_to_undo(tmp_path):
    """TC-129 /undo with no request changing files prints nothing to undo and changes no file."""
    fake = FakeLLM([]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        before = _git_ok(repo, "status", "--porcelain")
        result = _run(repo, _env(tmp_path), stdin="/undo\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "nothing to undo" in result.stdout, result.stdout
        assert _git_ok(repo, "status", "--porcelain") == before
    finally:
        fake.stop()


def test_tc130_commit_only_session_files_and_hooks_run(tmp_path):
    """TC-130 /commit commits only session files with hooks run; a failing hook keeps changes staged."""
    fake = FakeLLM([EDIT_ADD, "ok"]).start()
    try:
        repo = _repo(tmp_path / "a", fake.url)
        _write(repo / "notes.txt", "keep me\n")
        _write_hook(repo, "echo hook-ran > hook.txt\nexit 0")
        with open(repo / ".git" / "info" / "exclude", "a", encoding="utf-8", newline="\n") as f:
            f.write("hook.txt\n")
        result = _run(repo, _env(tmp_path), stdin="edit add\ny\n/commit fix add\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        head = _git_ok(repo, "rev-parse", "HEAD").strip()
        assert f"committed {head}" in result.stdout, result.stdout
        shown = [line for line in _git_ok(repo, "show", "--name-only", "--format=", "HEAD").splitlines()
                 if line.strip()]
        assert shown == ["src/calc.py"], shown
        assert (repo / "hook.txt").is_file(), "the pre-commit hook did not run"
        assert (repo / "hook.txt").read_text("utf-8").strip() == "hook-ran"
        assert "?? notes.txt" in _git_ok(repo, "status", "--porcelain")
    finally:
        fake.stop()

    fake = FakeLLM([EDIT_ADD, "ok"]).start()
    try:
        repo = _repo(tmp_path / "b", fake.url)
        _write_hook(repo, 'echo "hook says no"\nexit 1')
        base = _git_ok(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, _env(tmp_path), stdin="edit add\ny\n/commit fix add\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "hook says no" in result.stdout, result.stdout
        assert "commit failed; the changes stay staged" in result.stdout, result.stdout
        assert _git_ok(repo, "rev-parse", "HEAD").strip() == base
        staged = [line for line in _git_ok(repo, "diff", "--cached", "--name-only").splitlines() if line.strip()]
        assert "src/calc.py" in staged, staged
        after = result.stdout[result.stdout.index("commit failed"):]
        assert "> " in after, result.stdout
    finally:
        fake.stop()


def test_tc131_commit_nothing_and_generated_message(tmp_path):
    """TC-131 /commit with no changes says nothing to commit; /commit g commits the generated subject."""
    fake = FakeLLM([]).start()
    try:
        repo = _repo(tmp_path / "a", fake.url)
        result = _run(repo, _env(tmp_path), stdin="/commit\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "nothing to commit" in result.stdout, result.stdout
        assert fake.requests == [], fake.requests
    finally:
        fake.stop()

    fake = FakeLLM([EDIT_ADD, "Fix add operator", "Fix add operator"]).start()
    try:
        repo = _repo(tmp_path / "b", fake.url)
        result = _run(repo, _env(tmp_path), stdin="edit add\ny\n/commit\ng\ny\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 3, len(fake.requests)
        after = fake.requests[2:]
        assert len(after) == 1, after
        text = "\n".join(str(m.get("content") or "") for m in after[0]["messages"])
        assert "src/calc.py" in text, text
        assert "-    return a - b" in text and "+    return a + b" in text, text
        assert "proposed: Fix add operator" in result.stdout, result.stdout
        assert "committed " in result.stdout, result.stdout
        assert _git_ok(repo, "log", "-1", "--format=%s").strip() == "Fix add operator"
    finally:
        fake.stop()


def test_tc153_diff_and_commit_ignore_changes_made_before_session(tmp_path):
    """TC-153 /diff and /commit ignore uncommitted and untracked changes made before the session."""
    fake = FakeLLM(["an answer"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        with open(repo / "requirements.txt", "a", encoding="utf-8", newline="\n") as f:
            f.write("# DIRTYMARK\n")
        _write(repo / "notes.txt", "NOTESMARK\n")
        head = _git_ok(repo, "rev-parse", "HEAD").strip()
        staged = _git_ok(repo, "diff", "--cached")
        status = _git_ok(repo, "status", "--porcelain")
        req_bytes = (repo / "requirements.txt").read_bytes()
        notes_bytes = (repo / "notes.txt").read_bytes()

        result = _run(repo, _env(tmp_path),
                      stdin="/diff\n/commit mine\nwhat is this?\n/diff\n/commit mine\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        out = result.stdout
        assert out.count("no changes in this session") == 2, out
        assert out.count("nothing to commit") == 2, out
        first_diff = out.index("no changes in this session")
        first_commit = out.index("nothing to commit")
        second_diff = out.index("no changes in this session", first_diff + 1)
        second_commit = out.index("nothing to commit", first_commit + 1)
        assert first_diff < first_commit < second_diff < second_commit, out
        assert "DIRTYMARK" not in out, out
        assert "NOTESMARK" not in out, out
        assert "committed " not in out, out
        assert _git_ok(repo, "rev-parse", "HEAD").strip() == head
        assert _git_ok(repo, "diff", "--cached") == staged
        assert _git_ok(repo, "status", "--porcelain") == status
        assert (repo / "requirements.txt").read_bytes() == req_bytes
        assert (repo / "notes.txt").read_bytes() == notes_bytes
        assert len(fake.requests) == 1, len(fake.requests)
        assert _session_json(repo)["snapshots"] == []
    finally:
        fake.stop()


def test_tc132_git_push_refused_even_after_session_allow(tmp_path):
    """TC-132 git push stays refused after allowing git; the remote gets no new commit."""
    remote = tmp_path / "remote.git"
    init = subprocess.run(
        ["git", "init", "--bare", str(remote)], capture_output=True, text=True, encoding="utf-8",
        errors="replace", env=_git_env(), check=False,
    )
    assert init.returncode == 0, init.stderr
    fake = FakeLLM([
        {"tool_calls": [{"name": "run_command", "args": {"command": "git status"}}]},
        {"tool_calls": [{"name": "run_command", "args": {"command": "git push origin main"}}]},
        "done",
    ]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        _git_ok(repo, "remote", "add", "origin", str(remote))
        _git_ok(repo, "push", "origin", "main")
        before = _git_ok(repo, "ls-remote", "origin")
        result = _run(repo, _env(tmp_path), stdin="push it\na\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert result.stdout.count("Allow?") == 1, result.stdout
        results = _tool_results(fake.requests[-1])
        assert [name for name, _, _ in results] == ["run_command", "run_command"], results
        assert results[0][2].startswith("exit 0"), results[0]
        assert results[1][2].startswith("error: command refused"), results[1]
        assert _git_ok(repo, "ls-remote", "origin") == before
    finally:
        fake.stop()


def test_tc155_command_changes_belong_to_session(tmp_path):
    """TC-155 a run_command that creates and changes files is in /diff and /undo; a no-op command in a
    second session reports nothing to undo."""
    create_cmd = (
        f'"{sys.executable}" -c "'
        "open('made.txt', 'w').write('MADEMARK\\n'); "
        "open('src/calc.py', 'a').write('# CMDLINE\\n')"
        '"'
    )
    fake = FakeLLM([
        {"tool_calls": [{"name": "run_command", "args": {"command": create_cmd}}]},
        "ok",
        {"tool_calls": [{"name": "run_command", "args": {"command": "echo hi"}}]},
        "ok",
    ]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        env = _env(tmp_path)
        head = _git_ok(repo, "rev-parse", "HEAD").strip()
        staged = _git_ok(repo, "diff", "--cached")
        status = _git_ok(repo, "status", "--porcelain")
        orig_calc = (repo / "src" / "calc.py").read_bytes()

        r1 = _run(repo, env, stdin="do it\ny\n/diff\n/undo\n/exit\n")
        assert r1.returncode == 0, f"{r1.returncode} {r1.stdout!r} {r1.stderr!r}"
        out1 = r1.stdout
        assert "files changed 2" in out1, out1
        assert "diff --git a/made.txt" in out1, out1
        assert "+MADEMARK" in out1, out1
        assert "diff --git a/src/calc.py" in out1, out1
        assert "undone: request 1" in out1, out1
        assert not (repo / "made.txt").exists(), "made.txt survived /undo"
        assert (repo / "src" / "calc.py").read_bytes() == orig_calc
        assert _git_ok(repo, "rev-parse", "HEAD").strip() == head
        assert _git_ok(repo, "diff", "--cached") == staged
        assert _git_ok(repo, "status", "--porcelain") == status
        assert _session_json(repo)["snapshots"] == []

        r2 = _run(repo, env, stdin="say hi\ny\n/undo\n/exit\n")
        assert r2.returncode == 0, f"{r2.returncode} {r2.stdout!r} {r2.stderr!r}"
        out2 = r2.stdout
        assert "files changed 0" in out2, out2
        assert "nothing to undo" in out2, out2
        assert "undone:" not in out2, out2
        assert _git_ok(repo, "status", "--porcelain") == status
        assert _session_json(repo)["snapshots"] == []
    finally:
        fake.stop()


def test_tc133_snapshot_failure_no_stops_and_yes_runs_without_snapshot(tmp_path):
    """TC-133 when the snapshot fails, n changes nothing and y runs with a no-snapshot warning."""
    fake = FakeLLM([EDIT_ADD, EDIT_ADD, "ok"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        _git_ok(repo, "config", "user.useConfigOnly", "true")
        _git_ok(repo, "config", "--unset", "user.name")
        _git_ok(repo, "config", "--unset", "user.email")
        empty_global = tmp_path / "empty.gitconfig"
        _write(empty_global, "")
        env = _env(tmp_path, extra={
            "GIT_CONFIG_GLOBAL": str(empty_global),
            "GIT_CONFIG_NOSYSTEM": "1",
        })
        _config(repo, 'permission_mode = "accept-edits"\n')
        before = (repo / "src" / "calc.py").read_bytes()

        r1 = _run(repo, env, stdin="edit add\nn\n/exit\n")
        assert r1.returncode == 0, f"{r1.returncode} {r1.stdout!r} {r1.stderr!r}"
        assert "snapshot failed:" in r1.stdout, r1.stdout
        assert "request stopped: no snapshot was taken" in r1.stdout, r1.stdout
        assert (repo / "src" / "calc.py").read_bytes() == before

        r2 = _run(repo, env, stdin="edit add\ny\n/exit\n")
        assert r2.returncode == 0, f"{r2.returncode} {r2.stdout!r} {r2.stderr!r}"
        assert "/undo is unavailable" in r2.stdout, r2.stdout
        assert "return a + b" in (repo / "src" / "calc.py").read_text("utf-8")
        snaps = _session_json(repo)["snapshots"]
        assert len(snaps) == 1 and snaps[0]["request"] == 1 and snaps[0]["sha"] is None, snaps
    finally:
        fake.stop()


def _show_name_status(repo: Path, rev: str) -> list[tuple[str, str]]:
    out = _git_ok(repo, "show", "--name-status", "--no-renames", "--format=", rev)
    pairs = []
    for line in out.splitlines():
        if line.strip():
            letter, path = line.split("\t", 1)
            pairs.append((letter, path))
    return sorted(pairs)


def _request_text(request: dict) -> str:
    return "\n".join(str(m.get("content") or "") for m in request["messages"])


def test_tc156_commit_after_deletions_and_edit(tmp_path):
    """TC-156 /commit succeeds after a request deletes a tracked and an untracked file; two commits
    hold exactly the session's changes."""
    delete_cmd = (
        f'"{sys.executable}" -c "'
        "import os; os.remove('tests/unit/test_calc.py'); os.remove('notes.txt'); "
        "open('src/calc.py', 'ab').write(b'# REQ1\\n')"
        '"'
    )
    fake = FakeLLM([
        {"tool_calls": [{"name": "run_command", "args": {"command": delete_cmd}}]},
        "ok",
        EDIT_SUB_AGAIN,
        "ok",
    ]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        _write(repo / "notes.txt", "untracked notes\n")
        result = _run(repo, _env(tmp_path), stdin="one\ny\n/commit a\ntwo\ny\n/commit b\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        out = result.stdout
        assert out.count("committed ") == 2, out
        assert "pathspec" not in out, out
        first = _show_name_status(repo, "HEAD~1")
        assert first == [("D", "tests/unit/test_calc.py"), ("M", "src/calc.py")], first
        second = _show_name_status(repo, "HEAD")
        assert second == [("M", "src/calc.py")], second
        assert _git_ok(repo, "log", "-2", "--format=%s").splitlines() == ["b", "a"]
        assert not (repo / "tests" / "unit" / "test_calc.py").exists()
        assert not (repo / "notes.txt").exists()
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "# REQ1" in calc and "# again" in calc, calc
    finally:
        fake.stop()


def test_tc157_diff_and_undo_keep_developer_ignored_file(tmp_path):
    """TC-157 /diff and /undo keep the developer's ignored sub/.env when a request adds
    sub/.gitignore; the two created files are removed."""
    create_cmd = (
        f'"{sys.executable}" -c "'
        "import os; os.makedirs('sub', exist_ok=True); "
        "open('sub/.gitignore', 'wb').write(b'!.env\\n'); "
        "open('sub/new.txt', 'wb').write(b'NEW\\n')"
        '"'
    )
    fake = FakeLLM([
        {"tool_calls": [{"name": "run_command", "args": {"command": create_cmd}}]},
        "ok",
    ]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        env_bytes = b"ENVMARK\n"
        (repo / "sub").mkdir(parents=True, exist_ok=True)
        with open(repo / "sub" / ".env", "wb") as f:
            f.write(env_bytes)
        result = _run(repo, _env(tmp_path), stdin="go\ny\n/diff\n/undo\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        out = result.stdout
        assert "files changed 2" in out, out
        assert "diff --git a/sub/.gitignore" in out, out
        assert "diff --git a/sub/new.txt" in out, out
        assert "a/sub/.env" not in out, out
        assert "ENVMARK" not in out, out
        assert "undone: request 1" in out, out
        names = sorted(p.name for p in (repo / "sub").iterdir())
        assert names == [".env"], names
        assert (repo / "sub" / ".env").read_bytes() == env_bytes
    finally:
        fake.stop()


def _py_cmd(code: str) -> dict:
    return {"tool_calls": [{
        "name": "run_command",
        "args": {"command": f'"{sys.executable}" -c "{code}"'},
    }]}


def test_tc162_tracked_ignored_file_in_diff_and_undo(tmp_path):
    """TC-162 a committed file that .gitignore also matches is edited by a request: files changed 1,
    /diff shows it and /undo restores its bytes; status is clean afterwards."""
    fake = FakeLLM([_py_cmd("open('app.cfg','ab').write(b'TWO\\n')"), "ok"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        _write(repo / ".gitignore", ".env\n*.cfg\n")
        _write(repo / "app.cfg", "ONE\n")
        _git_ok(repo, "add", "-A")
        _git_ok(repo, "add", "-f", "app.cfg")
        _git_ok(repo, "commit", "-m", "force add")
        result = _run(repo, _env(tmp_path), stdin="go\ny\n/diff\n/undo\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        out = result.stdout
        assert "files changed 1" in out, out
        assert "diff --git a/app.cfg" in out, out
        assert "+TWO" in out, out
        assert "undone: request 1" in out, out
        assert (repo / "app.cfg").read_bytes() == b"ONE\n"
        assert _git_ok(repo, "status", "--porcelain") == ""
    finally:
        fake.stop()


def test_tc163_commits_take_back_earlier_commits(tmp_path):
    """TC-163 a session creates n.txt, commits, deletes it, commits, then edits src/calc.py twice
    (back to its first state); every commit succeeds and leaves a clean status with only the expected file."""
    codes = [
        "open('n.txt','wb').write(b'N\\n')",
        "import os; os.remove('n.txt')",
        "open('src/calc.py','ab').write(b'# X\\n')",
        "p='src/calc.py'; d=open(p,'rb').read(); open(p,'wb').write(d.replace(b'# X\\n', b''))",
    ]
    fake = FakeLLM([x for code in codes for x in (_py_cmd(code), "ok")]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        expected = [("A", "n.txt"), ("D", "n.txt"), ("M", "src/calc.py"), ("M", "src/calc.py")]
        for i, name in enumerate(("one", "two", "three", "four")):
            args = ["chat", "--continue"] if i else ["chat"]
            result = _run(repo, _env(tmp_path), stdin=f"go\ny\n/commit {name}\n/exit\n", args=args)
            assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
            assert result.stdout.count("committed ") == 1, result.stdout
            assert _git_ok(repo, "status", "--porcelain") == "", _git_ok(repo, "status", "--porcelain")
            assert _show_name_status(repo, "HEAD") == [expected[i]]
        assert _git_ok(repo, "diff", "HEAD~4", "HEAD") == ""
    finally:
        fake.stop()


def test_tc171_commit_after_undo_of_committed_request(tmp_path):
    """TC-171 /commit after /undo of a committed request commits the undone file; in a new session an
    uncommitted request's /undo leaves the developer's own dirty file uncommitted."""
    codes = [
        "open('src/calc.py','ab').write(b'# ONE\\n')",
        "open('requirements.txt','ab').write(b'# TWO\\n')",
        "open('src/calc.py','ab').write(b'# THREE\\n')",
    ]
    fake = FakeLLM([x for code in codes for x in (_py_cmd(code), "ok")]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        env = _env(tmp_path)
        r1 = _run(repo, env, stdin="one\ny\ntwo\ny\n/commit one\n/undo\n/commit two\n/exit\n")
        assert r1.returncode == 0, f"{r1.returncode} {r1.stdout!r} {r1.stderr!r}"
        assert r1.stdout.count("committed ") == 2, r1.stdout
        assert "nothing to commit" not in r1.stdout, r1.stdout
        assert _git_ok(repo, "status", "--porcelain") == ""
        assert _show_name_status(repo, "HEAD~1") == [("M", "requirements.txt"), ("M", "src/calc.py")]
        assert _show_name_status(repo, "HEAD") == [("M", "requirements.txt")]
        assert _git_ok(repo, "diff", "--name-only", "HEAD~2", "HEAD").split() == ["src/calc.py"]

        head = _git_ok(repo, "rev-parse", "HEAD").strip()
        with open(repo / "requirements.txt", "ab") as f:
            f.write(b"# DEV\\n")
        dirty = _git_ok(repo, "status", "--porcelain")
        r2 = _run(repo, env, stdin="three\ny\n/undo\n/commit mine\n/exit\n")
        assert r2.returncode == 0, f"{r2.returncode} {r2.stdout!r} {r2.stderr!r}"
        assert "undone: request 1" in r2.stdout, r2.stdout
        assert "nothing to commit" in r2.stdout, r2.stdout
        assert "committed " not in r2.stdout, r2.stdout
        assert _git_ok(repo, "rev-parse", "HEAD").strip() == head
        assert _git_ok(repo, "status", "--porcelain") == dirty == " M requirements.txt\n"
        assert _session_json(repo)["undone_paths"] == []
    finally:
        fake.stop()


def test_tc158_commit_generate_and_init_send_no_ignored_text(tmp_path):
    """TC-158 /commit with g and /init send no ignored file text to the model; the commit holds
    the files the developer confirms."""
    double_cmd = (
        f'"{sys.executable}" -c "'
        "p='secrets.json'; d=open(p, 'rb').read(); open(p, 'ab').write(d); "
        "p='README.md'; d=open(p, 'rb').read(); open(p, 'ab').write(d); "
        "open('src/calc.py', 'ab').write(b'# one\\n')"
        '"'
    )
    fake = FakeLLM([
        {"tool_calls": [{"name": "run_command", "args": {"command": double_cmd}}]},
        "ok",
        "Update three files",
        "# Rules",
    ]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        _write(repo / "secrets.json", "SECRET-MARKER\n")
        _write(repo / "README.md", "README-MARKER\n")
        _write(repo / ".agentignore", "README.md\n")
        _git_ok(repo, "add", "-A")
        _git_ok(repo, "commit", "-m", "add ignored files")
        base = _git_ok(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, _env(tmp_path), stdin="go\ny\n/commit\ng\ny\n/init\nn\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        out = result.stdout
        assert len(fake.requests) == 4, len(fake.requests)
        sent = json.dumps(fake.requests)
        assert "SECRET-MARKER" not in sent, sent
        assert "README-MARKER" not in sent, sent
        third = _request_text(fake.requests[2])
        assert "diff --git a/src/calc.py" in third, third
        assert "a/secrets.json" not in third, third
        assert "a/README.md" not in third, third
        assert "not sent to the model (ignored): README.md, secrets.json" in out, out
        assert "committed " in out, out
        shown = _show_name_status(repo, "HEAD")
        assert shown == [("M", "README.md"), ("M", "secrets.json"), ("M", "src/calc.py")], shown
        assert _git_ok(repo, "rev-parse", "HEAD~1").strip() == base
        assert not (repo / "AGENT.md").exists()
        assert (repo / "secrets.json").read_text("utf-8").count("SECRET-MARKER") == 2
        assert (repo / "README.md").read_text("utf-8").count("README-MARKER") == 2
        assert "# one" in (repo / "src" / "calc.py").read_text("utf-8")
    finally:
        fake.stop()
