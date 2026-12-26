"""UAT of UC-09 request flow: streaming tool loop, interrupt, limits, @file and ! commands."""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "CHAT_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")
READ_CALC = {"tool_calls": [{"name": "read_file", "args": {"path": "src/calc.py"}}]}
READ_MARKER = re.compile(r"\.\.\. \((\d+) more lines; read again with start=(\d+)\)$")
SEEN_LINE = "... (seen earlier, not resent; read again only the lines you need)"
TEST_NOISY = (
    "def test_noisy():\n"
    "    print(\"x\" * 10000)\n"
    "    assert False\n"
)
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


def _console_script() -> str:
    directory = Path(sys.executable).parent
    for name in ("code-runner.exe", "code-runner"):
        candidate = directory / name
        if candidate.exists():
            return str(candidate)
    found = shutil.which("code-runner")
    assert found, "code-runner console script is not installed"
    return found


def _env(tmp_path: Path) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ENV_KEYS and not k.upper().startswith(CLEAR_PREFIXES)
    }
    env.pop("PYTHONIOENCODING", None)
    env.update({
        "FORCE_COLOR": "0",
        "NO_COLOR": "1",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    })
    return env


def _run(cwd: Path, args: list[str], env: dict[str, str], stdin: str = "",
         timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_console_script(), *args],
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


def _fake_for(answers: list) -> FakeLLM:
    return FakeLLM(answers).start()


def _git_ok(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
        errors="replace", env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=False,
    )
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"
    return result.stdout


def _lines(stdout: str) -> list[str]:
    return [line.strip() for line in stdout.splitlines()]


def _session_json(repo: Path) -> dict:
    return json.loads((repo / ".agent_run" / "chat" / "session.json").read_text("utf-8"))


def test_tc99_two_requests_summary_and_history(tmp_path):
    """TC-99 two text requests print the summary line and the second request holds the first exchange."""
    fake = _fake_for(["A1", "A2"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="q one\nq two\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        done = [line for line in _lines(result.stdout) if line.startswith("done: files changed 0")]
        assert len(done) == 2, result.stdout
        for line in done:
            assert "tokens " in line and "cost " in line, line
        assert len(fake.requests) == 2, len(fake.requests)
        messages = fake.requests[1]["messages"]
        assert any(m.get("role") == "user" and m.get("content") == "q one" for m in messages), messages
        assert any(m.get("role") == "assistant" and m.get("content") == "A1" for m in messages), messages
        assert _session_json(repo)["snapshots"] == []
    finally:
        fake.stop()


def test_tc100_tool_lines_and_edit(tmp_path):
    """TC-100 read and edit tool calls print one line each, fix the file and pass results back."""
    fake = _fake_for([READ_CALC, EDIT_ADD, "fixed"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="fix add\ny\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        lines = _lines(result.stdout)
        assert lines.count("read src/calc.py") == 1, result.stdout
        assert lines.count("edit src/calc.py") == 1, result.stdout
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "def add(a, b):\n    return a + b" in calc, calc
        assert len(fake.requests) == 3, len(fake.requests)
        r1_tool = fake.requests[1]["messages"][-1]
        assert r1_tool["role"] == "tool" and "def add" in r1_tool["content"], r1_tool
        call_ids = [
            c["id"] for m in fake.requests[1]["messages"] if m.get("role") == "assistant"
            for c in (m.get("tool_calls") or [])
        ]
        assert r1_tool["tool_call_id"] in call_ids, (r1_tool, call_ids)
        r2_tool = fake.requests[2]["messages"][-1]
        assert r2_tool["role"] == "tool" and "edited src/calc.py" in r2_tool["content"], r2_tool
        call_ids2 = [
            c["id"] for m in fake.requests[2]["messages"] if m.get("role") == "assistant"
            for c in (m.get("tool_calls") or [])
        ]
        assert r2_tool["tool_call_id"] in call_ids2, (r2_tool, call_ids2)
        assert "fixed" in result.stdout, result.stdout
    finally:
        fake.stop()


def test_tc101_at_mention_attaches_and_missing_is_refused(tmp_path):
    """TC-101 @path attaches numbered file text; a missing file prints an error and sends no request."""
    fake = _fake_for(["ok"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="explain @src/calc.py\nexplain @nope.py\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 1, len(fake.requests)
        user = [
            m for m in fake.requests[0]["messages"]
            if m.get("role") == "user" and "explain @src/calc.py" in str(m.get("content", ""))
        ]
        assert user, fake.requests[0]["messages"]
        content = str(user[0]["content"])
        assert "    1 | " in content and "def add" in content, content
        assert "error: cannot attach @nope.py" in result.stdout, result.stdout
    finally:
        fake.stop()


def test_tc102_bang_runs_command_and_refuses_dangerous(tmp_path):
    """TC-102 ! runs an allowed command with no model call and refuses a deny-listed command."""
    fake = _fake_for([])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="!git status --short\n!git push\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "exit 0" in result.stdout, result.stdout
        assert "error: command refused" in result.stdout, result.stdout
        assert fake.requests == [], fake.requests
    finally:
        fake.stop()


def test_tc103_backslash_joins_lines(tmp_path):
    """TC-103 a line ending in a backslash joins the next line into one user message."""
    fake = _fake_for(["ok"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="first line\\\nsecond line\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 1, len(fake.requests)
        users = [m for m in fake.requests[0]["messages"] if m.get("role") == "user"]
        assert users, fake.requests[0]["messages"]
        assert users[-1]["content"] == "first line\nsecond line", users
    finally:
        fake.stop()


def test_tc104_ctrl_break_interrupts_and_keeps_edit(tmp_path):
    """TC-104 Ctrl-C/Ctrl-Break during a stalled answer keeps the edit; the next request notes it."""
    fake = _fake_for([EDIT_ADD, {"stall": 60}, "answer two"])
    proc = None
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        proc = subprocess.Popen(
            [_console_script(), "chat"],
            cwd=repo,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
        assert proc.stdin is not None
        proc.stdin.write("fix add\ny\nsecond\n/exit\n")
        proc.stdin.flush()
        deadline = time.monotonic() + 60
        while len(fake.requests) < 2:
            assert time.monotonic() < deadline, f"second request not reached: {fake.requests}"
            time.sleep(0.1)
        time.sleep(1)
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            # On Windows the console signal is queued until the main thread runs Python code
            # while it is blocked in a socket read; end the fake's stall so it can be delivered.
            deadline = time.monotonic() + 2
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            fake.release.set()
        else:
            proc.send_signal(signal.SIGINT)
        stdout, _ = proc.communicate(timeout=60)
        assert proc.returncode == 0, f"{proc.returncode} {stdout!r}"
        assert "interrupted" in stdout, stdout
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "def add(a, b):\n    return a + b" in calc, calc
        assert "answer two" in stdout, stdout
        assert len(fake.requests) >= 3, len(fake.requests)
        next_messages = fake.requests[2]["messages"]
        assert any("interrupted" in str(m.get("content", "")) for m in next_messages), next_messages
    finally:
        fake.release.set()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    fake.stop()


def test_tc105_edit_no_match_continues(tmp_path):
    """TC-105 an edit whose search text matches nothing returns an error and the request continues."""
    bad_edit = {"tool_calls": [{
        "name": "edit_file",
        "args": {"path": "src/calc.py", "search": "NOT-THERE", "replace": "x"},
    }]}
    fake = _fake_for([bad_edit, "done"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        before = (repo / "src" / "calc.py").read_bytes()
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="go\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 2, len(fake.requests)
        tool = [m for m in fake.requests[1]["messages"] if m.get("role") == "tool"]
        assert tool and "matched 0 times" in str(tool[-1].get("content", "")), tool
        assert (repo / "src" / "calc.py").read_bytes() == before
        assert "done" in result.stdout, result.stdout
        assert "Allow?" not in result.stdout, result.stdout
    finally:
        fake.stop()


def test_tc106_three_invalid_calls_stop(tmp_path):
    """TC-106 three unknown tool calls in a row stop the request; the prompt returns and /exit is 0."""
    bad = {"tool_calls": [{"name": "nope_tool", "args": {}}]}
    fake = _fake_for([bad, bad, bad])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="go\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 3, len(fake.requests)
        tool = [m for m in fake.requests[1]["messages"] if m.get("role") == "tool"]
        assert tool and tool[-1]["content"] == "error: unknown tool nope_tool", tool
        assert "request stopped: 3 invalid tool calls" in result.stdout, result.stdout
    finally:
        fake.stop()


def test_tc107_http_error_then_retry(tmp_path):
    """TC-107 HTTP 500 prints an error with no retry; /retry resends the request once and succeeds."""
    fake = _fake_for([{"status": 500, "error": "boom"}, "ok after retry"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="go\n/retry\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "error:" in result.stdout, result.stdout
        assert result.stdout.index("error:") < result.stdout.index("ok after retry"), result.stdout
        assert len(fake.requests) == 2, len(fake.requests)
        user_go = [
            m for m in fake.requests[1]["messages"]
            if m.get("role") == "user" and m.get("content") == "go"
        ]
        assert len(user_go) == 1, fake.requests[1]["messages"]
    finally:
        fake.stop()


def test_tc108_forty_tool_calls_stop(tmp_path):
    """TC-108 a request stops after 40 tool calls with a message and the prompt returns."""
    fake = _fake_for([READ_CALC] * 41)
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="go\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "request stopped: 40 tool calls" in result.stdout, result.stdout
        assert _lines(result.stdout).count("read src/calc.py") == 40, result.stdout
        assert len(fake.requests) == 40, len(fake.requests)
    finally:
        fake.stop()


def test_tc109_token_limit_and_raise(tmp_path):
    """TC-109 the token limit stops the second request; /limit raises it and /retry completes."""
    fake = _fake_for([
        {"text": "A1", "usage": {"prompt_tokens": 800, "completion_tokens": 100}},
        "A2",
    ])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(
            repo, ["chat", "--max-tokens", "1000"], env,
            stdin="q one\nq two\n/limit tokens 100000\n/retry\n/exit\n",
        )
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "limit reached: session token limit 1000" in result.stdout, result.stdout
        assert result.stdout.index("limit reached: session token limit 1000") < result.stdout.index("A2"), (
            result.stdout
        )
        assert len(fake.requests) == 2, len(fake.requests)
    finally:
        fake.stop()


def test_tc110_kill_after_tool_result_saves_session(tmp_path):
    """TC-110 killing the process after the first tool result leaves session.json holding it."""
    fake = _fake_for([READ_CALC, {"stall": 60}])
    proc = None
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        proc = subprocess.Popen(
            [_console_script(), "chat"],
            cwd=repo,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdin is not None
        proc.stdin.write("go\n")
        proc.stdin.flush()
        deadline = time.monotonic() + 60
        while len(fake.requests) < 2:
            assert time.monotonic() < deadline, f"second request not reached: {fake.requests}"
            time.sleep(0.1)
        proc.kill()
        proc.wait(timeout=10)
        proc = None

        path = repo / ".agent_run" / "chat" / "session.json"
        data = None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                data = json.loads(path.read_text("utf-8"))
                break
            except (OSError, ValueError):
                time.sleep(0.1)
        assert data is not None, "session.json could not be read"
        messages = data["messages"]
        assert any(m.get("role") == "user" and m.get("content") == "go" for m in messages), messages
        assert any(
            m.get("role") == "tool" and "def add" in str(m.get("content", "")) for m in messages
        ), messages
    finally:
        fake.release.set()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        if proc is not None and proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
    fake.stop()


def _read_big(start: int | None = None) -> dict:
    args: dict = {"path": "big.txt"}
    if start is not None:
        args["start"] = start
    return {"tool_calls": [{"name": "read_file", "args": args}]}


def _write_big(repo: Path, lines: list[str]) -> None:
    with open(repo / "big.txt", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(line + "\n" for line in lines)


def _numbered_rows(content: str) -> tuple[list[str], str | None]:
    rows = content.split("\n")
    if rows and rows[-1].startswith("... ("):
        return rows[:-1], rows[-1]
    return rows, None


def _row_number(row: str) -> int:
    return int(row.split(" | ", 1)[0].strip())


def test_tc149_read_file_300_lines_whole(tmp_path):
    """TC-149 a 300-line 12,000-character file is returned whole in the tool result."""
    lines = [f"line {i:03d} " + "w" * 30 for i in range(1, 301)]
    assert all(len(line) == 39 for line in lines) and len(set(lines)) == 300
    fake = _fake_for([_read_big(), "done"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _write_big(repo, lines)
        assert (repo / "big.txt").stat().st_size == 12_000
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="go\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 2, len(fake.requests)
        tools = [m for m in fake.requests[1]["messages"] if m.get("role") == "tool"]
        assert len(tools) == 1, tools
        content = tools[0]["content"]
        assert "[truncated]" not in content and "more lines" not in content, content[-200:]
        rows, marker = _numbered_rows(content)
        assert marker is None, marker
        assert len(rows) == 300, len(rows)
        for n, line in enumerate(lines, 1):
            assert rows[n - 1] == f"{n:>5} | {line}", (n, rows[n - 1])
    finally:
        fake.stop()


def test_tc150_read_file_char_limit_and_continue(tmp_path):
    """TC-150 a file over 20,000 characters is read in whole-line chunks that continue with start=K."""
    lines = [f"line {i:04} " + "x" * 70 for i in range(1, 1001)]
    assert all(len(line) == 80 for line in lines)
    fake1 = _fake_for([_read_big(), "done"])
    try:
        repo1 = make_repo(tmp_path / "crepo1", chat=True, llm_base_url=fake1.url)
        _write_big(repo1, lines)
        assert (repo1 / "big.txt").stat().st_size == 81_000
        env = _env(tmp_path)
        result1 = _run(repo1, ["chat"], env, stdin="go\n/exit\n")
        assert result1.returncode == 0, f"{result1.returncode} {result1.stdout!r} {result1.stderr!r}"
        assert len(fake1.requests) == 2, len(fake1.requests)
        tools1 = [m for m in fake1.requests[1]["messages"] if m.get("role") == "tool"]
        assert len(tools1) == 1, tools1
        content1 = tools1[0]["content"]
        assert len(content1) <= 20_000, len(content1)
        assert "[truncated]" not in content1 and "line cut" not in content1
        rows1, marker1 = _numbered_rows(content1)
        assert marker1 is not None
        match1 = READ_MARKER.search(marker1)
        assert match1, marker1
        k = int(match1.group(2))
        assert k == len(rows1) + 1, (k, len(rows1))
        assert int(match1.group(1)) == 1000 - (k - 1), marker1
        numbers1 = [_row_number(row) for row in rows1]
        assert numbers1 == list(range(1, k)), (numbers1[:3], numbers1[-3:], k)
        for row in rows1:
            n = _row_number(row)
            assert row == f"{n:>5} | {lines[n - 1]}", (n, row)
    finally:
        fake1.stop()

    fake2 = _fake_for([_read_big(), _read_big(start=k), "done"])
    try:
        repo2 = make_repo(tmp_path / "crepo2", chat=True, llm_base_url=fake2.url)
        _write_big(repo2, lines)
        env = _env(tmp_path)
        result2 = _run(repo2, ["chat"], env, stdin="go\n/exit\n")
        assert result2.returncode == 0, f"{result2.returncode} {result2.stdout!r} {result2.stderr!r}"
        assert len(fake2.requests) == 3, len(fake2.requests)
        tools_first = [m for m in fake2.requests[1]["messages"] if m.get("role") == "tool"]
        assert len(tools_first) == 1, tools_first
        content_a = tools_first[0]["content"]
        tools_second = [m for m in fake2.requests[2]["messages"] if m.get("role") == "tool"]
        assert len(tools_second) == 2, tools_second
        content_b = tools_second[-1]["content"]
        assert len(content_a) <= 20_000 and len(content_b) <= 20_000, (
            len(content_a), len(content_b))
        for content in (content_a, content_b):
            assert "[truncated]" not in content and "line cut" not in content
        rows_a, marker_a = _numbered_rows(content_a)
        rows_b, marker_b = _numbered_rows(content_b)
        assert marker_a == marker1, (marker_a, marker1)
        assert marker_b is not None
        match_b = READ_MARKER.search(marker_b)
        assert match_b, marker_b
        assert int(match_b.group(2)) == k + len(rows_b), marker_b
        assert int(match_b.group(1)) == 1000 - k + 1 - len(rows_b), marker_b
        assert int(match_b.group(1)) > 0, marker_b
        numbers_a = [_row_number(row) for row in rows_a]
        numbers_b = [_row_number(row) for row in rows_b]
        assert numbers_a == list(range(1, k))
        assert numbers_b and numbers_b[0] == k, numbers_b[:3]
        assert numbers_b == list(range(k, k + len(rows_b)))
        assert numbers_a + numbers_b == list(range(1, len(rows_a) + len(rows_b) + 1))
        for row in rows_a + rows_b:
            n = _row_number(row)
            assert row == f"{n:>5} | {lines[n - 1]}", (n, row)
    finally:
        fake2.stop()


def test_tc160_failed_tool_line_and_model_error(tmp_path):
    """TC-160 a failed edit prints failed: under the tool line and the model receives the same error."""
    bad_edit = {"tool_calls": [{
        "name": "edit_file",
        "args": {"path": "src/calc.py", "search": "NOT-THERE", "replace": "x"},
    }]}
    fake = _fake_for([bad_edit, "done"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        before = (repo / "src" / "calc.py").read_bytes()
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="go\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        lines = _lines(result.stdout)
        tool_indexes = [i for i, line in enumerate(lines) if line == "edit src/calc.py"]
        assert len(tool_indexes) == 1, result.stdout
        reason = "search text matched 0 times in src/calc.py"
        assert lines[tool_indexes[0] + 1] == f"failed: {reason}", result.stdout
        assert len(fake.requests) == 2, len(fake.requests)
        last = fake.requests[1]["messages"][-1]
        assert last["role"] == "tool", last
        assert last["content"] == f"error: {reason}", last
        assert (repo / "src" / "calc.py").read_bytes() == before
    finally:
        fake.stop()


def test_tc154_long_read_result_not_resent_whole(tmp_path):
    """TC-154 a long read result is sent whole once, then cut; other tools and session.json keep full results."""
    lines = [f"line {i:03d} " + "w" * 30 for i in range(200)]
    assert all(len(line) == 39 for line in lines) and len(set(lines)) == 200
    list_src = {"tool_calls": [{"name": "list_files", "args": {"glob": "src/*"}}]}
    run_noisy = {"tool_calls": [{
        "name": "run_tests", "args": {"target": "tests/unit/test_noisy.py"},
    }]}
    fake = _fake_for([_read_big(), list_src, "A1", run_noisy, list_src, "A2"])

    def tool_results(request: dict) -> dict[str, list[str]]:
        calls = {}
        for m in request["messages"]:
            for call in m.get("tool_calls") or []:
                calls[call["id"]] = call["function"]["name"]
        found: dict[str, list[str]] = {}
        for m in request["messages"]:
            if m.get("role") == "tool":
                found.setdefault(calls.get(m["tool_call_id"], "?"), []).append(m["content"])
        return found

    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _write_big(repo, lines)
        assert (repo / "big.txt").stat().st_size == 8_000
        noisy = repo / "tests" / "unit" / "test_noisy.py"
        with open(noisy, "w", encoding="utf-8", newline="\n") as f:
            f.write(TEST_NOISY)
        _git_ok(repo, "add", "tests/unit/test_noisy.py")
        _git_ok(repo, "commit", "-m", "add a noisy failing test")
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="one\ntwo\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 6, len(fake.requests)

        r2 = tool_results(fake.requests[1])
        assert set(r2) == {"read_file"}, r2
        whole = r2["read_file"][0]
        rows2, marker2 = _numbered_rows(whole)
        assert marker2 is None, marker2
        assert len(rows2) == 200, len(rows2)
        for n, line in enumerate(lines, 1):
            assert rows2[n - 1] == f"{n:>5} | {line}", (n, rows2[n - 1])
        cut = whole[:300] + "\n" + SEEN_LINE

        for index in (2, 3):
            r = tool_results(fake.requests[index])
            assert r["read_file"] == [cut], (index, r["read_file"][0][:400])
            assert r["list_files"] == ["src/calc.py"], (index, r["list_files"])

        r5 = tool_results(fake.requests[4])
        assert r5["read_file"] == [cut], r5["read_file"][0][:400]
        tests_result = r5["run_tests"][0]
        assert 1_000 < len(tests_result) <= 2_000, len(tests_result)
        assert "seen earlier" not in tests_result, tests_result[:400]

        r6 = tool_results(fake.requests[5])
        assert r6["read_file"] == [cut], r6["read_file"][0][:400]
        assert r6["run_tests"] == [tests_result], r6["run_tests"]

        saved = _session_json(repo)["messages"]
        calls = {}
        for m in saved:
            for call in m.get("tool_calls") or []:
                calls[call["id"]] = call["function"]["name"]
        by_name: dict[str, list[str]] = {}
        for m in saved:
            if m.get("role") == "tool":
                by_name.setdefault(calls.get(m["tool_call_id"], "?"), []).append(m["content"])
        assert by_name["read_file"] == [whole], by_name["read_file"][0][:400]
        assert by_name["run_tests"] == [tests_result], by_name["run_tests"][0][:400]
    finally:
        fake.stop()
