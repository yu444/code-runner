"""UAT of UC-10 permissions, modes, plan mode and command timeout."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "CHAT_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")
ALL_TOOLS = {"read_file", "list_files", "search", "run_tests", "edit_file", "write_file", "run_command"}
READ_ONLY_TOOLS = {"read_file", "list_files", "search", "run_tests"}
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
EDIT_SUB = {
    "tool_calls": [{
        "name": "edit_file",
        "args": {
            "path": "src/calc.py",
            "search": "def sub(a, b):\n    return a - b",
            "replace": "def sub(a, b):\n    return a - b  # fixed",
        },
    }]
}
DENIED = "denied by the developer"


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


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _config(repo: Path, text: str) -> None:
    _write(repo / ".agent" / "config.toml", text)


def _run(cwd: Path, env: dict[str, str], stdin: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_console_script(), "chat"],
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


def _command_call(command: str) -> dict:
    return {"name": "run_command", "args": {"command": command}}


def _tool_results(request: dict) -> list[tuple[str, dict, str]]:
    """(tool name, parsed args, content) for every tool message of a request body, in order."""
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


def _tool_names(request: dict) -> set[str]:
    return {t["function"]["name"] for t in request.get("tools") or []}


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, check=False, timeout=10,
        )
        return str(pid) in result.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_tc111_deny_then_always_then_no_question(tmp_path):
    """TC-111 n denies with a diff preview, a allows all edits this session, later edits ask nothing."""
    fake = FakeLLM([EDIT_ADD, "ok1", EDIT_ADD, "ok2", EDIT_SUB, "ok3"]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, env, stdin="req1\nn\nreq2\na\nreq3\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert result.stdout.count("Allow?") == 2, result.stdout
        assert "--- a/src/calc.py" in result.stdout and "+++ b/src/calc.py" in result.stdout, result.stdout
        assert len(fake.requests) == 6, len(fake.requests)
        assert _tool_results(fake.requests[1])[-1][2] == DENIED, fake.requests[1]["messages"]
        assert _tool_results(fake.requests[3])[-1][2] == "edited src/calc.py", fake.requests[3]["messages"]
        assert _tool_results(fake.requests[5])[-1][2] == "edited src/calc.py", fake.requests[5]["messages"]
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "return a + b" in calc and "return a - b  # fixed" in calc, calc
    finally:
        fake.stop()


def test_tc112_session_always_is_first_word_only(tmp_path):
    """TC-112 a remembers only the first word; echo repeats run silent, another first word still asks."""
    calls1 = {"tool_calls": [_command_call("echo hi")]}
    calls2 = {
        "tool_calls": [
            _command_call("echo again"),
            _command_call("echo third"),
            _command_call("python --version"),
        ]}
    fake = FakeLLM([calls1, "done1", calls2, "done2"]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, env, stdin="req1\ny\nreq2\na\nn\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        parts = result.stdout.split("Allow?")
        assert len(parts) == 4, result.stdout
        assert parts[0].rstrip().endswith("$ echo hi"), parts[0]
        assert parts[1].rstrip().endswith("$ echo again"), parts[1]
        assert parts[2].rstrip().endswith("$ python --version"), parts[2]
        results = _tool_results(fake.requests[-1])
        by_command = {args.get("command"): content for _, args, content in results}
        for command, word in (("echo hi", "hi"), ("echo again", "again"), ("echo third", "third")):
            content = by_command[command]
            assert content.startswith("exit 0") and word in content, (command, content)
        assert by_command["python --version"] == DENIED, by_command
    finally:
        fake.stop()


def test_tc113_edit_instruction_is_tool_result(tmp_path):
    """TC-113 e reads an instruction; the edit is not applied and the model gets the sentence."""
    fake = FakeLLM([EDIT_ADD, "ok"]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        before = (repo / "src" / "calc.py").read_bytes()
        env = _env(tmp_path)
        result = _run(repo, env, stdin="req\ne\nuse +, not -\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "Instruction:" in result.stdout, result.stdout
        assert len(fake.requests) == 2, len(fake.requests)
        assert _tool_results(fake.requests[1])[-1][2] == "use +, not -", fake.requests[1]["messages"]
        assert (repo / "src" / "calc.py").read_bytes() == before
    finally:
        fake.stop()


def test_tc115_deny_list_and_patterns_win_in_every_mode(tmp_path):
    """TC-115 deny list, dangerous patterns and session allows never bypass refusal; echo ok runs silent."""
    commands = ["npm test", "git push", "sudo ls", "rm -rf /", "echo ok"]
    calls = {"tool_calls": [_command_call(c) for c in commands]}
    base_config = 'deny_commands = ["npm"]\nallow_commands = ["echo"]\n'
    runs = [
        ("ask", base_config, "req\n/exit\n"),
        ("accept-edits", 'permission_mode = "accept-edits"\n' + base_config, "req\n/exit\n"),
        ("session-allows", base_config, "/permissions allow npm\n/permissions allow sudo\nreq\n/exit\n"),
    ]
    for i, (label, cfg_text, stdin) in enumerate(runs):
        fake = FakeLLM([calls, "done"]).start()
        try:
            repo = make_repo(tmp_path / f"crepo{i}", chat=True, llm_base_url=fake.url)
            _config(repo, cfg_text)
            env = _env(tmp_path)
            result = _run(repo, env, stdin=stdin)
            assert result.returncode == 0, (label, result.returncode, result.stdout, result.stderr)
            assert "Allow?" not in result.stdout, (label, result.stdout)
            assert len(fake.requests) == 2, (label, len(fake.requests))
            results = _tool_results(fake.requests[1])
            assert [args.get("command") for _, args, _ in results] == commands, (label, results)
            for (_, _, content) in results[:4]:
                assert content.startswith("error: command refused"), (label, content)
            ok = results[4][2]
            assert ok.startswith("exit 0") and "ok" in ok, (label, ok)
        finally:
            fake.stop()


def test_tc116_accept_edits_skips_edit_question_not_command(tmp_path):
    """TC-116 accept-edits applies the edit without asking and still asks for the command."""
    calls = {"tool_calls": [
        EDIT_ADD["tool_calls"][0],
        _command_call("python --version"),
    ]}
    fake = FakeLLM([calls, "done"]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _config(repo, 'permission_mode = "accept-edits"\n')
        env = _env(tmp_path)
        result = _run(repo, env, stdin="req\ny\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        parts = result.stdout.split("Allow?")
        assert len(parts) == 2, result.stdout
        assert parts[0].rstrip().endswith("$ python --version"), parts[0]
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "return a + b" in calc, calc
        results = _tool_results(fake.requests[1])
        assert [name for name, _, _ in results] == ["edit_file", "run_command"], results
        assert results[0][2] == "edited src/calc.py", results
        assert results[1][2].startswith("exit "), results
    finally:
        fake.stop()


def test_tc117_plan_mode_tools_then_go_implements(tmp_path):
    """TC-117 /plan sends only read-only tools and a plan note; go restores all tools with implement text."""
    fake = FakeLLM(["plan text", "done"]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, env, stdin="/plan\nmake a plan\ngo\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "plan mode on" in result.stdout, result.stdout
        assert "plan mode off (mode: ask); implementing the plan" in result.stdout, result.stdout
        assert len(fake.requests) == 2, len(fake.requests)
        assert _tool_names(fake.requests[0]) == READ_ONLY_TOOLS, _tool_names(fake.requests[0])
        assert _tool_names(fake.requests[1]) == ALL_TOOLS, _tool_names(fake.requests[1])
        users = [m for m in fake.requests[1]["messages"] if m.get("role") == "user"]
        assert users[-1]["content"] == "implement the plan", users
        first_user = [m for m in fake.requests[0]["messages"] if m.get("role") == "user"][-1]
        assert str(first_user["content"]).startswith("make a plan"), first_user
        assert "plan mode:" in str(first_user["content"]), first_user
    finally:
        fake.stop()


def test_tc118_command_timeout_kills_process_tree(tmp_path):
    """TC-118 command_timeout_s ends the command and its child soon after the timeout with no survivor."""
    sleeper = (
        "import subprocess\n"
        "import sys\n"
        "import time\n\n"
        "child = subprocess.Popen([sys.executable, \"-c\", \"import time; time.sleep(30)\"])\n"
        "with open(\"child.pid\", \"w\", encoding=\"utf-8\") as f:\n"
        "    f.write(str(child.pid))\n"
        "time.sleep(30)\n"
    )
    command = f'"{sys.executable}" sleeper.py'
    fake = FakeLLM([{"tool_calls": [_command_call(command)]}, "done"]).start()
    pid = None
    proc = None
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _write(repo / "sleeper.py", sleeper)
        _config(repo, "command_timeout_s = 2\n")
        env = _env(tmp_path)
        _write(tmp_path / "stdin.txt", "req\ny\n/exit\n")
        out_path, err_path = tmp_path / "stdout.txt", tmp_path / "stderr.txt"
        with (
            open(tmp_path / "stdin.txt", "rb") as stdin,
            open(out_path, "wb") as out,
            open(err_path, "wb") as err,
        ):
            launched = time.monotonic()
            proc = subprocess.Popen(
                [_console_script(), "chat"], cwd=repo, env=env, stdin=stdin, stdout=out, stderr=err,
            )

        # The 20 s limit starts when the command is running (it wrote child.pid), not at program start-up.
        deadline = launched + 60  # the whole program still gets at most 60 s
        while pid is None and proc.poll() is None and time.monotonic() < deadline:
            try:
                pid = int((repo / "child.pid").read_text("utf-8").strip())
            except (OSError, ValueError):
                time.sleep(0.1)
        started = time.monotonic()
        if pid is None:
            # The program may have ended between two reads.
            try:
                pid = int((repo / "child.pid").read_text("utf-8").strip())
            except (OSError, ValueError):
                pass
        output = (out_path.read_text("utf-8", "replace"), err_path.read_text("utf-8", "replace"))
        assert pid is not None, f"child.pid was not written {proc.poll()} {output}"

        returncode = proc.wait(timeout=max(0, min(20, launched + 60 - started)))
        elapsed = time.monotonic() - started
        output = (out_path.read_text("utf-8", "replace"), err_path.read_text("utf-8", "replace"))
        assert returncode == 0, f"{returncode} {output}"
        assert elapsed < 20, f"code-runner took {elapsed:.1f} s after the command started"
        assert len(fake.requests) == 2, len(fake.requests)
        timeout_result = _tool_results(fake.requests[1])[-1][2]
        assert timeout_result.startswith("timed out after 2 s"), timeout_result

        deadline = time.monotonic() + 10
        alive = True
        while time.monotonic() < deadline:
            try:
                alive = _pid_alive(pid)
            except (OSError, subprocess.SubprocessError):
                alive = True
            if not alive:
                break
            time.sleep(0.1)
        assert not alive, f"child process {pid} is still alive"
    finally:
        fake.stop()
        if proc is not None and proc.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
            proc.kill()
            proc.wait()
        if pid is not None and os.name == "nt":
            try:
                if _pid_alive(pid):
                    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
            except (OSError, subprocess.SubprocessError):
                pass


def test_tc119_three_denials_stop_request(tmp_path):
    """TC-119 three n answers in a row stop the request, print the stop line and return to the prompt."""
    fake = FakeLLM([EDIT_ADD, EDIT_ADD, EDIT_ADD, EDIT_ADD, EDIT_ADD]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, env, stdin="req\nn\nn\nn\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert result.stdout.count("Allow?") == 3, result.stdout
        stop = "request stopped: denied 3 times in a row. What should I do instead?"
        assert stop in result.stdout, result.stdout
        after = result.stdout[result.stdout.index(stop) + len(stop):]
        assert "> " in after, result.stdout
        assert "session saved:" in after, result.stdout
        assert len(fake.requests) == 3, len(fake.requests)
    finally:
        fake.stop()
