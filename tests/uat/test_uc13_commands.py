"""UAT of UC-13 slash commands, AGENT.md, /init, resume, compact and exit in the interactive session."""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "CHAT_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")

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
WRITE_NEW = {
    "tool_calls": [{
        "name": "write_file",
        "args": {"path": "src/new.py", "content": "NEW_VALUE = 42\n"},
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


def _set_env(repo: Path, **values: str) -> None:
    lines = (repo / ".env").read_text("utf-8").splitlines()
    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line else ""
        if key in values:
            out.append(f"{key}={values[key]}")
            seen.add(key)
        else:
            out.append(line)
    for key, value in values.items():
        if key not in seen:
            out.append(f"{key}={value}")
    _write(repo / ".env", "\n".join(out) + "\n")


def _run(cwd: Path, env: dict[str, str], stdin: str, args: list[str] | None = None,
         timeout: int = 240) -> subprocess.CompletedProcess[str]:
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
    subprocess.run(
        ["git", "config", "core.autocrlf", "false"], cwd=repo, check=True, capture_output=True,
        env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"},
    )
    return repo


def _session(repo: Path) -> dict:
    return json.loads((repo / ".agent_run" / "chat" / "session.json").read_text("utf-8"))


def _sessions(repo: Path) -> list[Path]:
    return sorted((repo / ".agent_run" / "chat" / "sessions").glob("*.json"))


def _clean_lines(stdout: str) -> list[str]:
    """Split output into stripped lines, removing the interactive "> " prompt prefix."""
    out: list[str] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        while line.startswith(">"):
            rest = line[1:].strip()
            line = rest
            if not rest:
                break
        out.append(line)
    return out


def _cost_blocks(stdout: str) -> list[list[str]]:
    lines = _clean_lines(stdout)
    cost = [line for line in lines
            if line.startswith(("session ", "program run: ", "last request: ", "remaining: "))]
    return [cost[i:i + 4] for i in range(0, len(cost) - len(cost) % 4, 4)]


def test_tc134_help_and_unknown_command(tmp_path):
    """TC-134 help and unknown command: /help lists every command and prefix; /nope sends no request."""
    fake = FakeLLM([]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        result = _run(repo, _env(tmp_path), stdin="/help\n/nope\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        lines = _clean_lines(result.stdout)
        for name in ("/help", "/exit", "/quit", "/new", "/clear", "/compact", "/model", "/cost",
                     "/limit", "/retry", "/diff", "/undo", "/test", "/commit", "/plan",
                     "/permissions", "/init", "/resume"):
            assert any(line.startswith(name) for line in lines), (name, result.stdout)
        assert any(line.startswith("@path") for line in lines), result.stdout
        assert any(line.startswith("!command") for line in lines), result.stdout
        assert "unknown command, try /help" in result.stdout, result.stdout
        assert fake.requests == [], fake.requests
    finally:
        fake.stop()


def test_tc135_cost_and_limit(tmp_path):
    """TC-135 cost and limit: /cost shows totals, last request and remaining; /limit changes remaining."""
    fake = FakeLLM([
        {"text": "priced answer", "usage": {"prompt_tokens": 10000, "completion_tokens": 5000}},
        "unpriced answer",
    ]).start()
    try:
        repo = _repo(tmp_path / "priced", fake.url)
        _set_env(repo, CODER_MODEL="openai/gpt-4o-mini")
        result = _run(repo, _env(tmp_path),
                      stdin="hello\n/cost\n/limit cost 1.00\n/cost\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        blocks = _cost_blocks(result.stdout)
        assert len(blocks) >= 2, result.stdout
        first, second = blocks[0], blocks[1]
        spent = _session(repo)["total_cost_usd"]
        assert spent is not None and spent > 0.001, spent
        assert first[0].startswith("session ") and first[0].endswith(f"cost ${spent:.4f}"), first
        assert "tokens 15000" in first[0], first
        assert "$" in first[1] and "$" in first[2] and "$" in first[3], first
        assert first[2].startswith("last request: tokens 15000, cost $"), first
        assert first[3] == f"remaining: tokens 1985000, cost ${5.0 - spent:.4f}", first
        assert "cost limit set to $1.00" in result.stdout, result.stdout
        assert second[3] == f"remaining: tokens 1985000, cost ${1.0 - spent:.4f}", second
        assert second[3] != first[3], (first, second)

        unpriced = _repo(tmp_path / "unpriced", fake.url)
        result2 = _run(unpriced, _env(tmp_path), stdin="hello\n/cost\n/exit\n")
        assert result2.returncode == 0, f"{result2.returncode} {result2.stdout!r} {result2.stderr!r}"
        blocks2 = _cost_blocks(result2.stdout)
        assert len(blocks2) >= 1, result2.stdout
        b = blocks2[0]
        assert "session " in b[0] and "tokens 15, cost unknown" in b[0], b
        assert b[1].startswith("program run: tokens 15, cost unknown"), b
        assert b[2] == "last request: tokens 15, cost unknown", b
        assert b[3] == "remaining: tokens 1999985, cost unknown", b
        assert "unknown" in result2.stdout, result2.stdout
    finally:
        fake.stop()


def test_tc136_model_switch(tmp_path):
    """TC-136 model switch: a missing key leaves the model unchanged; a valid change reaches the fake."""
    fake = FakeLLM(["other answer"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        result = _run(
            repo, _env(tmp_path),
            stdin="/model\n/model anthropic/claude-x\n/model\n/model openai/other-model\n/model\nhello\n/exit\n",
        )
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        lines = _clean_lines(result.stdout)
        assert lines.count("model: openai/fake-coder") >= 3, result.stdout
        assert lines.count("model: openai/other-model") == 2, result.stdout
        error_lines = [line for line in lines if line.startswith("error:")]
        assert any("API key missing" in line and "model unchanged" in line for line in error_lines), error_lines
        assert _session(repo)["model"] == "openai/other-model"
        assert len(fake.requests) == 1, len(fake.requests)
        assert fake.requests[0]["model"] == "other-model", fake.requests[0].get("model")
        last = fake.requests[0]["messages"][-1]
        assert last["role"] == "user" and last["content"] == "hello", last
    finally:
        fake.stop()


def test_tc137_compact_manual(tmp_path):
    """TC-137 manual compact keeps the last six messages and a summary and prints tokens before and after."""
    answers = [f"answer {i}" for i in range(1, 11)] + ["SUMMARY-OF-EARLIER"]
    fake = FakeLLM(answers).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        stdin = "".join(f"request {i}\n" for i in range(1, 11)) + "/compact\n/exit\n"
        result = _run(repo, _env(tmp_path), stdin=stdin)
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        marker = "compacted: tokens before "
        assert marker in result.stdout, result.stdout
        line = next(line for line in result.stdout.splitlines() if line.strip().startswith(marker))
        before_part, after_part = line.split("tokens before ", 1)[1].split(", after ", 1)
        assert int(before_part) > 0 and int(after_part) > 0, line
        msgs = _session(repo)["messages"]
        assert len(msgs) == 8, msgs
        assert msgs[0]["role"] == "system", msgs[0]
        assert msgs[1]["role"] == "user", msgs[1]
        assert msgs[1]["content"].startswith("(note: summary of the earlier conversation)\n"), msgs[1]
        assert "SUMMARY-OF-EARLIER" in msgs[1]["content"], msgs[1]
        tail: list[dict] = []
        for i in range(8, 11):
            tail.append({"role": "user", "content": f"request {i}"})
            tail.append({"role": "assistant", "content": f"answer {i}"})
        assert msgs[2:] == tail, msgs[2:]
        assert len(fake.requests) == 11, len(fake.requests)
        summary_req = fake.requests[10]
        assert "Summarise the conversation transcript" in str(summary_req["messages"][0]["content"])
        transcript = str(summary_req["messages"][1]["content"])
        assert "user: request 1" in transcript and "assistant: answer 7" in transcript, transcript
        assert "request 8" not in transcript, transcript
    finally:
        fake.stop()


def test_tc137_compact_automatic(tmp_path):
    """TC-137 automatic compaction at 80% of a 1,000-token window prints a notice and stores the summary."""
    site = tmp_path / "site"
    _write(
        site / "sitecustomize.py",
        "import litellm\n"
        'litellm.register_model({"openai/tiny-window": {\n'
        '    "max_input_tokens": 1000, "max_tokens": 1000, "litellm_provider": "openai",\n'
        '    "mode": "chat", "input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06}})\n',
    )
    answers = ["reply 1", "reply 2", "reply 3", "reply 4", "TINY-SUMMARY", "big reply"]
    fake = FakeLLM(answers).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        _set_env(repo, CODER_MODEL="openai/tiny-window")
        big = " ".join(["word"] * 700)
        stdin = "".join(f"short {i}\n" for i in range(1, 5)) + big + "\n/exit\n"
        env = _env(tmp_path, extra={"PYTHONPATH": str(site)})
        result = _run(repo, env, stdin=stdin)
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "notice:" in result.stdout and "compacting" in result.stdout, result.stdout
        assert "compacted: tokens before " in result.stdout, result.stdout
        assert "TINY-SUMMARY" in result.stdout, result.stdout
        assert len(fake.requests) == 6, len(fake.requests)
        summary_req, answer_req = fake.requests[4], fake.requests[5]
        assert "Summarise the conversation transcript" in str(summary_req["messages"][0]["content"])
        assert "user: short 1" in str(summary_req["messages"][1]["content"])
        answer_msgs = answer_req["messages"]
        assert any(
            str(m.get("content", "")).startswith("(note: summary of the earlier conversation)")
            and "TINY-SUMMARY" in str(m.get("content", ""))
            for m in answer_msgs
        ), answer_msgs
        assert answer_msgs[-1]["role"] == "user" and answer_msgs[-1]["content"] == big, answer_msgs[-1]
        data_msgs = _session(repo)["messages"]
        assert any(
            str(m.get("content", "")).startswith("(note: summary of the earlier conversation)")
            and "TINY-SUMMARY" in str(m.get("content", ""))
            for m in data_msgs
        ), data_msgs
    finally:
        fake.stop()


def test_tc138_new_and_clear(tmp_path):
    """TC-138 /new and /clear archive the old session and start a fresh conversation with its own totals."""
    fake = FakeLLM([EDIT_ADD, "ok", "after new", EDIT_ADD, "ok", "after clear"]).start()
    try:
        for command in ("/new", "/clear"):
            repo = _repo(tmp_path / command.strip("/"), fake.url)
            result = _run(
                repo, _env(tmp_path),
                stdin=f"edit add\ny\n{command}\nsecond request\n/cost\n/exit\n",
            )
            assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
            files = _sessions(repo)
            assert len(files) == 1, files
            old = json.loads(files[0].read_text("utf-8"))
            current = _session(repo)
            assert old["id"] != current["id"], (old["id"], current["id"])
            assert files[0].name == f"{old['id']}.json", files[0].name
            assert any(m.get("role") == "user" and m.get("content") == "edit add"
                       for m in old["messages"]), old["messages"]
            assert any(m.get("role") == "assistant" and m.get("content") == "ok"
                       for m in old["messages"]), old["messages"]
            assert "new session " in result.stdout, result.stdout
            last_req = fake.requests[-1]
            assert [m["role"] for m in last_req["messages"]] == ["system", "user"], last_req["messages"]
            assert last_req["messages"][1]["content"] == "second request", last_req["messages"]
            old_tokens = old["total_tokens"]
            new_tokens = current["total_tokens"]
            assert old_tokens > 0 and new_tokens == 15, (old_tokens, new_tokens)
            assert f"session {current['id']}: tokens {new_tokens}, cost unknown" in result.stdout, result.stdout
            assert f"program run: tokens {old_tokens + new_tokens}, cost unknown" in result.stdout, result.stdout
    finally:
        fake.stop()


def test_tc139_init(tmp_path):
    """TC-139 /init asks before writing AGENT.md: n writes nothing, y writes the reply, existing file stays."""
    fake = FakeLLM(["# First rules\n", "# Second rules\nUse pytest.\n", "# Third rules\n"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        env = _env(tmp_path)
        r1 = _run(repo, env, stdin="/init\nn\n/init\ny\n/exit\n")
        assert r1.returncode == 0, f"{r1.returncode} {r1.stdout!r} {r1.stderr!r}"
        assert "Write AGENT.md? [y/n]" in r1.stdout, r1.stdout
        assert "AGENT.md not written" in r1.stdout, r1.stdout
        assert "AGENT.md written (used from the next session or /new)" in r1.stdout, r1.stdout
        agent = repo / "AGENT.md"
        assert agent.is_file()
        assert agent.read_text("utf-8") == "# Second rules\nUse pytest.\n", agent.read_text("utf-8")

        _write(agent, "old\n")
        r2 = _run(repo, env, stdin="/init\nn\n/exit\n")
        assert r2.returncode == 0, f"{r2.returncode} {r2.stdout!r} {r2.stderr!r}"
        assert "AGENT.md exists; overwrite it? [y/n]" in r2.stdout, r2.stdout
        assert "AGENT.md not written" in r2.stdout, r2.stdout
        assert agent.read_text("utf-8") == "old\n", agent.read_text("utf-8")
        assert len(fake.requests) == 3, len(fake.requests)
        context = str(fake.requests[0]["messages"][1]["content"])
        assert "## requirements.txt" in context and "pytest" in context, context
        assert "## layout" in context and "src" in context, context
    finally:
        fake.stop()


def _saved_session(sid: str, started: str, first: str, tokens: int, cost: float) -> dict:
    return {
        "id": sid, "started_at": started, "start_head": "", "model": "openai/fake-coder",
        "mode": "ask", "allowed_commands": [], "allow_all_edits": False,
        "total_tokens": tokens, "total_cost_usd": cost,
        "messages": [
            {"role": "system", "content": "saved system prompt"},
            {"role": "user", "content": first},
            {"role": "assistant", "content": f"answer to {first}"},
        ],
        "max_cost": 5.0, "max_tokens": 2000000, "snapshots": [],
    }


def test_tc140_resume_list_and_bad_file(tmp_path):
    """TC-140 /resume lists saved sessions, renames a corrupt file to *.bad and loads the chosen one."""
    fake = FakeLLM(["current answer"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        folder = repo / ".agent_run" / "chat" / "sessions"
        folder.mkdir(parents=True, exist_ok=True)
        a_id, a_started = "saved-a", "2026-01-01T00:00:00+00:00"
        b_id, b_started = "saved-b", "2026-01-02T00:00:00+00:00"
        data_a = _saved_session(a_id, a_started, "first request alpha", 111, 0.0111)
        data_b = _saved_session(b_id, b_started, "first request beta", 222, 0.0222)
        _write(folder / "saved-a.json", json.dumps(data_a))
        _write(folder / "saved-b.json", json.dumps(data_b))
        _write(folder / "broken.json", "{ not valid json")
        base = time.time() + 100
        os.utime(folder / "saved-a.json", (base, base))
        os.utime(folder / "saved-b.json", (base + 100, base + 100))
        os.utime(folder / "broken.json", (base + 200, base + 200))

        result = _run(repo, _env(tmp_path), stdin="current question\n/resume\n2\n/cost\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        out = result.stdout
        assert "warning: session file broken.json is unreadable; renamed to broken.json.bad" in out, out
        assert (folder / "broken.json.bad").is_file()
        assert not (folder / "broken.json").exists()
        from datetime import datetime
        b_time = datetime.fromisoformat(b_started).astimezone().strftime("%Y-%m-%d %H:%M")
        a_time = datetime.fromisoformat(a_started).astimezone().strftime("%Y-%m-%d %H:%M")
        assert f"1. {b_id}  {b_time}  first request beta" in out, out
        assert f"2. {a_id}  {a_time}  first request alpha" in out, out
        assert f"resumed session {a_id} (3 messages, tokens 111, cost $0.0111)" in out, out
        assert f"session {a_id}: tokens 111, cost $0.0111" in out, out
        assert "last request: none" in out, out
        assert "remaining: tokens 1999889, cost $4.9889" in out, out

        copies = [p for p in _sessions(repo) if json.loads(p.read_text("utf-8"))["id"] not in (a_id, b_id)]
        assert len(copies) == 1, copies
        current_copy = json.loads(copies[0].read_text("utf-8"))
        assert any(m.get("role") == "user" and m.get("content") == "current question"
                   for m in current_copy["messages"]), current_copy["messages"]
        assert any(m.get("role") == "assistant" and m.get("content") == "current answer"
                   for m in current_copy["messages"]), current_copy["messages"]

        saved = _session(repo)
        assert saved["id"] == a_id, saved["id"]
        assert saved["messages"] == data_a["messages"], saved["messages"]
        assert saved["total_tokens"] == 111 and saved["total_cost_usd"] == 0.0111
    finally:
        fake.stop()


def test_tc148_resume_then_undo_per_session(tmp_path):
    """TC-148 after resuming a session, /undo restores only that session's request paths."""
    fake = FakeLLM([EDIT_ADD, "ok", WRITE_NEW, "ok"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        env = _env(tmp_path)
        original_calc = (repo / "src" / "calc.py").read_bytes()
        r1 = _run(
            repo, env,
            stdin="edit add\ny\n/new\nwrite new\ny\n/resume\n2\n/undo\n/exit\n",
        )
        assert r1.returncode == 0, f"{r1.returncode} {r1.stdout!r} {r1.stderr!r}"
        assert "new session " in r1.stdout, r1.stdout
        assert "undone: request 1" in r1.stdout, r1.stdout
        assert (repo / "src" / "calc.py").read_bytes() == original_calc
        assert (repo / "src" / "new.py").is_file(), "session B's new file was touched by session A's undo"
        session_a = _session(repo)
        assert "resumed session " in r1.stdout, r1.stdout
        files = _sessions(repo)
        ids = {}
        for path in files:
            data = json.loads(path.read_text("utf-8"))
            first = next((m["content"] for m in data["messages"]
                          if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
            ids[first] = data["id"]
        assert "edit add" in ids and "write new" in ids, ids
        assert session_a["id"] == ids["edit add"]
        b_id = ids["write new"]

        r2 = _run(repo, env, stdin="/resume\n2\n/undo\n/exit\n", args=["chat", "--continue"])
        assert r2.returncode == 0, f"{r2.returncode} {r2.stdout!r} {r2.stderr!r}"
        assert f"resumed session {b_id}" in r2.stdout, r2.stdout
        assert "undone: request 1" in r2.stdout, r2.stdout
        assert not (repo / "src" / "new.py").exists(), "session B's file survived its undo"
        assert (repo / "src" / "calc.py").read_bytes() == original_calc
        assert _session(repo)["id"] == b_id, _session(repo)["id"]
        assert len(fake.requests) == 4, len(fake.requests)
    finally:
        fake.stop()


def test_tc164_unknown_model_refused(tmp_path):
    """TC-164 /model with an unknown name prints one error line and leaves the model unchanged;
    starting with an unknown name from --model or .env exits 2 with one error line and writes nothing;
    --model openai/any-name starts normally."""
    fake = FakeLLM([]).start()
    try:
        repo = _repo(tmp_path / "cmd", fake.url)
        result = _run(repo, _env(tmp_path), stdin="/model gpt-nope-unknown\n/model\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        lines = _clean_lines(result.stdout)
        errors = [line for line in lines if line.startswith("error: unknown model: gpt-nope-unknown")]
        assert len(errors) == 1 and "model unchanged" in errors[0], lines
        err_index = lines.index(errors[0])
        assert "model: openai/fake-coder" in lines[err_index + 1:], lines

        for key, label, setup in (
            ("arg", "arg", lambda r: None),
            ("env", "env", lambda r: _set_env(r, CODER_MODEL="gpt-nope-unknown")),
        ):
            fresh = _repo(tmp_path / label, fake.url)
            setup(fresh)
            args = ["chat", "--model", "gpt-nope-unknown"] if key == "arg" else ["chat"]
            r = _run(fresh, _env(tmp_path), stdin="/exit\n", args=args)
            assert r.returncode == 2, f"{r.returncode} {r.stdout!r} {r.stderr!r}"
            err_lines = [line for line in r.stderr.splitlines() if line.strip()]
            assert len(err_lines) == 1, r.stderr
            assert err_lines[0].startswith("error: unknown model"), r.stderr
            assert "Provider List" not in r.stdout + r.stderr
            assert not (fresh / ".agent_run").exists()

        ok_repo = _repo(tmp_path / "ok", fake.url)
        r = _run(ok_repo, _env(tmp_path), stdin="/exit\n", args=["chat", "--model", "openai/any-name"])
        assert r.returncode == 0, f"{r.returncode} {r.stdout!r} {r.stderr!r}"
        assert fake.requests == [], fake.requests
    finally:
        fake.stop()


# Loaded by the child as sitecustomize: one line on stderr the moment a signal has arrived (P-128).
_SIGNAL_REPORTER = """
import os, signal, socket, threading
_reader, _writer = socket.socketpair()
_writer.setblocking(False)
signal.set_wakeup_fd(_writer.fileno())
def _report():
    while _reader.recv(1):
        os.write(2, b"<signal received>")
threading.Thread(target=_report, daemon=True).start()
"""
_SIGNAL_MARK = "<signal received>"


def _double_ctrl_c(repo: Path, env: dict[str, str]) -> tuple[str, int]:
    hook = repo.parent / "signal_hook"
    hook.mkdir(exist_ok=True)
    (hook / "sitecustomize.py").write_text(_SIGNAL_REPORTER, encoding="utf-8")
    env = {**env, "PYTHONPATH": os.pathsep.join(filter(None, [str(hook), env.get("PYTHONPATH")]))}
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(
        [_console_script(), "chat"], cwd=repo, env=env, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=flags,
    )
    buf: list[bytes] = []

    def reader() -> None:
        while True:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            buf.append(chunk)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    def output() -> str:
        return b"".join(buf).decode("utf-8", "replace")

    def wait_for(text: str, seconds: float = 30.0) -> bool:
        deadline = time.time() + seconds
        while time.time() < deadline:
            if text in output():
                return True
            if proc.poll() is not None:
                return text in output()
            time.sleep(0.02)
        return text in output()

    def send_interrupt() -> None:
        seen = output().count(_SIGNAL_MARK)
        proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        if os.name == "nt":
            # A signal does not wake a blocked pipe read, so the newline that wakes it must come after
            # the signal has arrived; a newline read first leaves the handler waiting for ever.
            deadline = time.time() + 30
            while output().count(_SIGNAL_MARK) == seen and time.time() < deadline:
                time.sleep(0.01)
            assert output().count(_SIGNAL_MARK) > seen, f"the signal did not arrive: {output()!r}"
            proc.stdin.write(b"\n")
            proc.stdin.flush()

    try:
        # Cold start: the banner waits for the import of litellm, 30 s and more on a busy PC (P-118).
        assert wait_for("type /help for commands, /exit to leave", 120), output()
        deadline = time.time() + 10
        while time.time() < deadline and not output().endswith("> "):
            assert proc.poll() is None, output()
            time.sleep(0.02)
        assert output().endswith("> "), output()
        send_interrupt()
        assert wait_for("(press Ctrl-C again to exit)", 10), output()
        send_interrupt()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise AssertionError(f"process did not exit after two interrupts: {output()!r}")
        thread.join(timeout=5)
        return output().replace(_SIGNAL_MARK, ""), proc.returncode
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        try:
            proc.stdin.close()
        except OSError:
            pass


def test_tc141_exit_and_double_ctrl_c(tmp_path):
    """TC-141 /exit prints the cost summary and saves; Ctrl-C twice at the prompt saves and exits 0."""
    fake = FakeLLM(["answer text"]).start()
    try:
        repo = _repo(tmp_path / "crepo", fake.url)
        result = _run(repo, _env(tmp_path), stdin="hello\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        data = _session(repo)
        assert any(m.get("role") == "user" and m.get("content") == "hello" for m in data["messages"])
        assert any(m.get("role") == "assistant" and m.get("content") == "answer text"
                   for m in data["messages"])
        assert f"session {data['id']}:" in result.stdout, result.stdout
        assert "program run:" in result.stdout, result.stdout
        assert f"session saved: {data['id']}" in result.stdout, result.stdout

        repo2 = _repo(tmp_path / "crepo2", fake.url)
        out, rc = _double_ctrl_c(repo2, _env(tmp_path))
        assert rc == 0, f"{rc} {out!r}"
        assert out.count("(press Ctrl-C again to exit)") == 1, out
        assert "no requests; session not saved" in out, out
        assert not (repo2 / ".agent_run" / "chat" / "session.json").exists()
        assert len(fake.requests) == 1, len(fake.requests)
    finally:
        fake.stop()
