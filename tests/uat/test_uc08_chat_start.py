"""UAT of UC-08 interactive session start: the installed console script as a real process."""

import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from code_runner import __version__
from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "CHAT_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")
PLAN_OK = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
           '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}')


def _patch(path: str, search: str, replace: str) -> str:
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


FIX_OK = _patch(
    "src/calc.py",
    "def add(a, b):\n    return a - b\n",
    "def add(a, b):\n    return a + b\n",
)
TESTS_OK = (
    _patch(
        "tests/unit/test_calc.py",
        "from calc import sub  # noqa: E402\n",
        "from calc import add, sub  # noqa: E402\n",
    )
    + "\n"
    + _patch(
        "tests/unit/test_calc.py",
        "    assert sub(5, 3) == 2\n",
        "    assert sub(5, 3) == 2\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    )
)
HAPPY = [PLAN_OK, FIX_OK, TESTS_OK]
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
    env.pop("TERM_PROGRAM", None)
    env.update({
        "FORCE_COLOR": "0",
        "NO_COLOR": "1",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
    })
    return env


def _run(cwd: Path, args: list[str], env: dict[str, str], stdin: str = "",
         timeout: int = 240) -> subprocess.CompletedProcess[str]:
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


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"},
    )
    return proc.stdout


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _tree(repo: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for path in sorted(repo.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo).as_posix()
        if rel.split("/")[0] in (".git", ".agent_run"):
            continue
        files[rel] = path.read_bytes()
    return files


def _assert_unchanged_tree(repo: Path, status_before: str, tree_before: dict[str, bytes]) -> None:
    assert _git(repo, "status", "--short") == status_before
    assert _tree(repo) == tree_before


def _assert_banner(stdout: str, repo: Path, *, agent_md: str, tests: str) -> None:
    assert f"repo: {repo.resolve()}" in stdout, stdout
    assert "model: openai/fake-coder" in stdout, stdout
    assert "mode: ask" in stdout, stdout
    assert f"AGENT.md: {agent_md}" in stdout, stdout
    assert f"tests: {tests}" in stdout, stdout
    assert "/help" in stdout, stdout


def _assert_error_line(result: subprocess.CompletedProcess[str], needle: str) -> None:
    lines = [line for line in result.stderr.splitlines() if line.strip()]
    assert len(lines) == 1, f"stderr must be one line, got: {result.stderr!r}"
    assert lines[0].startswith("error: "), f"unexpected error line: {lines[0]!r}"
    assert needle in lines[0], f"{lines[0]!r} does not name {needle}"


def _fake_for(answers: list) -> FakeLLM:
    return FakeLLM(answers).start()


def test_tc90_chat_banner_and_exit(tmp_path):
    """TC-90 code-runner chat shows the banner and /exit leaves the tree unchanged."""
    fake = _fake_for([])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        assert "PLANNER_MODEL" not in (repo / ".env").read_text("utf-8")
        env = _env(tmp_path)
        status_before = _git(repo, "status", "--short")
        tree_before = _tree(repo)
        result = _run(repo, ["chat"], env, stdin="/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        _assert_banner(result.stdout, repo, agent_md="none (/init creates it)", tests="available")
        _assert_unchanged_tree(repo, status_before, tree_before)
        assert len(fake.requests) == 0, fake.requests
    finally:
        fake.stop()


def test_tc91_no_subcommand_and_batch_run_unchanged(tmp_path):
    """TC-91 no arguments opens the chat session; batch run still works as in UC-01 to UC-06."""
    fake = _fake_for(HAPPY)
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        status_before = _git(repo, "status", "--short")
        tree_before = _tree(repo)
        first = _run(repo, [], env, stdin="/exit\n")
        assert first.returncode == 0, f"{first.returncode} {first.stdout!r} {first.stderr!r}"
        _assert_banner(first.stdout, repo, agent_md="none (/init creates it)", tests="available")
        _assert_unchanged_tree(repo, status_before, tree_before)
        assert len(fake.requests) == 0, fake.requests

        with open(repo / ".env", "a", encoding="utf-8", newline="\n") as f:
            f.write("PLANNER_MODEL=openai/fake-planner\n")
        base = _git(repo, "rev-parse", "HEAD").strip()
        second = _run(repo, ["run", "--prompt", "x", "--skip-uat"], env)
        assert second.returncode == 0, f"{second.returncode} {second.stdout!r} {second.stderr!r}"
        for marker in ("plan:", "code: patch applied", "tests: passing", "uat: skipped",
                       "squash: feat:"):
            assert marker in second.stdout, f"{marker!r} missing from {second.stdout!r}"
        branch = _git(repo, "branch", "--show-current").strip()
        assert branch.startswith("agent/task-"), branch
        subjects = _git(repo, "log", "--format=%s", f"{base}..HEAD").splitlines()
        assert len(subjects) == 1 and subjects[0].startswith("feat:"), subjects
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "def add(a, b):\n    return a + b" in calc, calc
        assert len(fake.requests) == 3, fake.requests
        for index, request in enumerate(fake.requests):
            roles = [m["role"] for m in request["messages"]]
            assert roles == ["system", "user"], (index, roles)
            assert "tools" not in request and "functions" not in request, (index, list(request))
            assert not request.get("stream"), (index, request.get("stream"))
    finally:
        fake.stop()


def test_tc92_precondition_refusals(tmp_path):
    """TC-92 each chat precondition failure exits 2 with an error line and no session folder."""
    env = _env(tmp_path)
    fake = _fake_for([])
    try:
        base = make_repo(tmp_path / "base", chat=True, llm_base_url=fake.url)
        env_text = (base / ".env").read_text("utf-8")

        def check(cwd: Path, needle: str) -> None:
            result = _run(cwd, ["chat"], env, stdin="/exit\n")
            assert result.returncode == 2, (
                f"{needle}: {result.returncode} {result.stdout!r} {result.stderr!r}"
            )
            _assert_error_line(result, needle)
            assert "interactive session" not in result.stdout, result.stdout
            assert not (cwd / ".agent_run" / "chat").exists()
            assert not (cwd / ".agent_run").exists(), f"{needle}: .agent_run was created"

        # (a) plain folder, no git
        folder = tmp_path / "notrepo"
        folder.mkdir()
        check(folder, "not a git repository")

        # (b) .env missing
        repo = make_repo(tmp_path / "noenv", chat=True, llm_base_url=fake.url)
        (repo / ".env").unlink()
        check(repo, ".env file is missing")

        # (c) .env not git-ignored
        repo = make_repo(tmp_path / "notignored", chat=True, llm_base_url=fake.url)
        _write(repo / ".gitignore", "")
        _git(repo, "add", ".gitignore")
        _git(repo, "commit", "-m", "drop ignore")
        check(repo, ".env is not git-ignored")

        # (d) no CODER_MODEL / CHAT_MODEL
        repo = make_repo(tmp_path / "nomodel", chat=True, llm_base_url=fake.url)
        _write(repo / ".env", "\n".join(
            line for line in env_text.splitlines()
            if not line.startswith(("CODER_MODEL=", "CHAT_MODEL="))
        ) + "\n")
        check(repo, "CODER_MODEL or CHAT_MODEL")

        # (e) API key missing
        repo = make_repo(tmp_path / "nokey", chat=True, llm_base_url=fake.url)
        _write(repo / ".env", "\n".join(
            line for line in env_text.splitlines() if not line.startswith("OPENAI_API_KEY=")
        ) + "\n")
        check(repo, "OPENAI_API_KEY")
    finally:
        fake.stop()


def test_tc93_session_runs_from_repo_root(tmp_path):
    """TC-93 a session started in a subfolder reads files and saves under the repository root."""
    fake = _fake_for(
        [{"tool_calls": [{"name": "read_file", "args": {"path": "src/calc.py"}}]}, "done"]
    )
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo / "src", ["chat"], env, stdin="read calc\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "read src/calc.py" in result.stdout, result.stdout
        assert "done" in result.stdout, result.stdout
        assert "error:" not in result.stdout, result.stdout
        assert len(fake.requests) == 2, len(fake.requests)
        tool_messages = [
            m for m in fake.requests[1]["messages"] if m.get("role") == "tool"
        ]
        assert tool_messages, fake.requests[1]["messages"]
        content = str(tool_messages[-1].get("content", ""))
        assert "return a - b" in content, content
        assert not content.startswith("error"), content
        assert (repo / ".agent_run" / "chat" / "session.json").is_file()
        assert not (repo / "src" / ".agent_run").exists()
    finally:
        fake.stop()


def test_tc94_diff_shows_only_session_changes(tmp_path):
    """TC-94 /diff shows only the session's edit, not earlier modifications."""
    fake = _fake_for([EDIT_ADD, "edited"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        test_file = repo / "tests" / "unit" / "test_calc.py"
        with open(test_file, "a", encoding="utf-8", newline="\n") as f:
            f.write("# modified before session\n")
        _write(repo / "notes.txt", "notes\n")
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="fix add\ny\n/diff\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "def add(a, b):\n    return a + b" in calc, f"{calc!r}\nstdout={result.stdout!r}"
        parts = result.stdout.split("> ")
        assert len(parts) >= 4, result.stdout
        diff_out = parts[2]
        assert "src/calc.py" in diff_out, diff_out
        assert "+    return a + b" in diff_out, diff_out
        assert "test_calc.py" not in diff_out, diff_out
        assert "notes.txt" not in diff_out, diff_out
        assert "# modified before session" in test_file.read_text("utf-8")
        assert (repo / "notes.txt").is_file()
    finally:
        fake.stop()


def test_tc95_agent_md_loaded(tmp_path):
    """TC-95 AGENT.md is loaded into the banner and the system prompt."""
    fake = _fake_for(["ok"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _write(repo / "AGENT.md", "RULE-MARKER-7\n")
        _git(repo, "add", "AGENT.md")
        _git(repo, "commit", "-m", "add agent rules")
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="hi\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "AGENT.md: loaded" in result.stdout, result.stdout
        assert len(fake.requests) == 1, len(fake.requests)
        system = fake.requests[0]["messages"][0]
        assert system["role"] == "system", system
        assert "RULE-MARKER-7" in str(system.get("content", "")), system
    finally:
        fake.stop()


def test_tc96_no_runner_detected(tmp_path):
    """TC-96 no runner marker: banner says unavailable and /test says no test runner detected."""
    fake = _fake_for([])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _git(repo, "rm", "requirements.txt")
        _git(repo, "commit", "-m", "remove runner marker")
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="/test\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "tests: none found (/test is unavailable)" in result.stdout, result.stdout
        assert "no test runner detected" in result.stdout, result.stdout
        assert len(fake.requests) == 0, fake.requests
    finally:
        fake.stop()


def test_tc97_eof_denies_edit(tmp_path):
    """TC-97 closing stdin at the permission question denies the edit and exits 0."""
    fake = _fake_for([EDIT_ADD, "ok"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="fix add\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "Allow?" in result.stdout, result.stdout
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "def add(a, b):\n    return a - b" in calc, calc
        assert "return a + b" not in calc, calc
        assert len(fake.requests) == 2, len(fake.requests)
        tool_messages = [
            m for m in fake.requests[1]["messages"] if m.get("role") == "tool"
        ]
        assert any("denied by the developer" in str(m.get("content", ""))
                   for m in tool_messages), tool_messages
        assert _git(repo, "status", "--short") == ""
    finally:
        fake.stop()


def test_tc98_continue_saved_session(tmp_path):
    """TC-98 --continue loads the saved conversation; no saved session starts a new one cleanly."""
    env = _env(tmp_path)
    fake1 = _fake_for(["answer A"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake1.url)
        first = _run(repo, ["chat"], env, stdin="question MARK-A\n/exit\n")
        assert first.returncode == 0, f"{first.returncode} {first.stdout!r} {first.stderr!r}"

        fake2 = _fake_for(["answer B"])
        try:
            env_text = (repo / ".env").read_text("utf-8").splitlines()
            lines = [
                f"OPENAI_API_BASE={fake2.url}" if line.startswith("OPENAI_API_BASE=") else line
                for line in env_text
            ]
            _write(repo / ".env", "\n".join(lines) + "\n")
            second = _run(repo, ["chat", "--continue"], env, stdin="second\n/exit\n")
            assert second.returncode == 0, (
                f"{second.returncode} {second.stdout!r} {second.stderr!r}"
            )
            assert len(fake2.requests) == 1, len(fake2.requests)
            messages = fake2.requests[0]["messages"]
            assert messages[0]["role"] == "system", messages[0]
            pairs = [(m["role"], m.get("content")) for m in messages]
            assert ("user", "question MARK-A") in pairs, pairs
            assert ("assistant", "answer A") in pairs, pairs
            assert ("user", "second") in pairs, pairs
            i_user = pairs.index(("user", "question MARK-A"))
            i_ans = pairs.index(("assistant", "answer A"))
            i_next = pairs.index(("user", "second"))
            assert i_user < i_ans < i_next, pairs
        finally:
            fake2.stop()

        fake3 = _fake_for(["answer C"])
        try:
            fresh = make_repo(tmp_path / "fresh", chat=True, llm_base_url=fake3.url)
            third = _run(fresh, ["chat", "--continue"], env, stdin="hello\n/exit\n")
            assert third.returncode == 0, (
                f"{third.returncode} {third.stdout!r} {third.stderr!r}"
            )
            bad = [
                line for line in third.stdout.splitlines()
                if line.startswith(("error", "warning"))
            ]
            assert bad == [], third.stdout
            assert "answer C" in third.stdout, third.stdout
            assert len(fake3.requests) == 1, len(fake3.requests)
            msgs = fake3.requests[0]["messages"]
            assert len(msgs) == 2, msgs
            assert [m["role"] for m in msgs] == ["system", "user"], msgs
            assert msgs[1].get("content") == "hello", msgs
        finally:
            fake3.stop()
    finally:
        fake1.stop()


def test_tc159_user_settings_file_and_helpful_errors(tmp_path):
    """TC-159 no repo .env: user settings start the session; missing settings and plain folders exit 2 with next steps."""
    fake = _fake_for(["answer A"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        (repo / ".env").unlink()
        home = tmp_path / "home"
        settings = home / ".code-runner" / ".env"
        _write(settings, (
            "CODER_MODEL=openai/user-model\n"
            "OPENAI_API_KEY=sk-fake\n"
            f"OPENAI_API_BASE={fake.url}\n"
        ))
        env = _env(tmp_path)
        first = _run(repo, [], env, stdin="hi\n/exit\n")
        assert first.returncode == 0, f"{first.returncode} {first.stdout!r} {first.stderr!r}"
        assert "model: openai/user-model" in first.stdout, first.stdout
        assert len(fake.requests) == 1, fake.requests
        assert fake.requests[0]["model"] == "user-model", fake.requests[0].get("model")

        settings.unlink()
        shutil.rmtree(repo / ".agent_run", ignore_errors=True)
        second = _run(repo, [], env, stdin="hi\n/exit\n")
        assert second.returncode == 2, f"{second.returncode} {second.stdout!r} {second.stderr!r}"
        stderr_lines = [line for line in second.stderr.splitlines() if line.strip()]
        assert len(stderr_lines) == 1, f"stderr must be one line, got: {second.stderr!r}"
        line = stderr_lines[0]
        assert line.startswith("error: .env file is missing; "), line
        assert str(settings) in line, line
        assert not (repo / ".agent_run").exists()

        plain = tmp_path / "plain"
        plain.mkdir()
        third = _run(plain, [], env, stdin="hi\n/exit\n")
        assert third.returncode == 2, f"{third.returncode} {third.stdout!r} {third.stderr!r}"
        stderr_lines = [line for line in third.stderr.splitlines() if line.strip()]
        assert len(stderr_lines) == 1, f"stderr must be one line, got: {third.stderr!r}"
        line = stderr_lines[0]
        assert "not a git repository" in line, line
        assert "git init" in line, line
    finally:
        fake.stop()


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_tc165_first_start_line_and_banner(tmp_path):
    """TC-165 first start prints starting... first, shows the plain banner and exits 0 on empty input."""
    repo = make_repo(tmp_path / "crepo", chat=True)
    _git(repo, "rm", "requirements.txt")
    _git(repo, "commit", "-m", "remove runner marker")
    env = _env(tmp_path)
    result = _run(repo, [], env, stdin="")
    assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
    lines = result.stdout.splitlines()
    assert lines and lines[0] == "starting...", lines[:5]
    assert "AGENT.md: none (/init creates it)" in result.stdout, result.stdout
    assert "tests: none found (/test is unavailable)" in result.stdout, result.stdout
    banner_last = "type a request in plain words; type /help for commands, /exit to leave"
    prompt_index = next(i for i, line in enumerate(lines) if line.startswith("> "))
    assert lines[prompt_index - 1] == banner_last, lines[:prompt_index + 1]


def test_tc166_plain_model_errors(tmp_path):
    """TC-166 closed port, 401 and 429 each print one plain error line and the session stays open."""
    env = _env(tmp_path)

    def check(result: subprocess.CompletedProcess[str]) -> str:
        assert result.returncode == 0, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        for stream in (result.stdout, result.stderr):
            assert "litellm" not in stream, stream
            assert "Exception" not in stream, stream
        lines = result.stdout.splitlines()
        errors = [(i, line) for i, line in enumerate(lines) if line.startswith("error:")]
        assert len(errors) == 1, f"expected one error line, got: {errors}\n{result.stdout!r}"
        index, line = errors[0]
        assert lines[index + 1].startswith("> "), lines[index:index + 3]
        return line

    # (a) closed local port
    closed = _closed_port()
    first = make_repo(
        tmp_path / "closed", chat=True, llm_base_url=f"http://127.0.0.1:{closed}/v1"
    )
    line = check(_run(first, [], env, stdin="hi\n/exit\n"))
    assert f"http://127.0.0.1:{closed}/v1" in line, line
    assert "OPENAI_API_BASE" in line, line

    # (b) 401 authentication error
    fake401 = _fake_for([{"status": 401, "error": "Incorrect API key provided: sk-fake"}])
    try:
        second = make_repo(tmp_path / "s401", chat=True, llm_base_url=fake401.url)
        line = check(_run(second, [], env, stdin="hi\n/exit\n"))
        assert "OPENAI_API_KEY" in line, line
        assert str(second / ".env") in line, line
    finally:
        fake401.stop()

    # (c) 429 rate limit
    fake429 = _fake_for([{"status": 429, "error": "quota used up"}])
    try:
        third = make_repo(tmp_path / "s429", chat=True, llm_base_url=fake429.url)
        line = check(_run(third, [], env, stdin="hi\n/exit\n"))
        assert "/retry" in line, line
    finally:
        fake429.stop()


def test_tc167_bare_words_and_request(tmp_path):
    """TC-167 bare help and ? show the command list; EXIT leaves; only the real request reaches the model."""
    fake = _fake_for(["one answer"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, [], env, stdin="help\n?\nhelp me fix the test\nEXIT\n")
        assert result.returncode == 0, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        assert result.stdout.count("show this list") == 2, result.stdout
        assert len(fake.requests) == 1, fake.requests
        messages = fake.requests[0]["messages"]
        assert messages[-1]["role"] == "user", messages[-1]
        assert messages[-1]["content"] == "help me fix the test", messages[-1]
    finally:
        fake.stop()


def _described_lines(text: str) -> list[str]:
    """Indented lines that stand after a 'positional arguments:' or 'options:' heading."""
    lines: list[str] = []
    in_section = False
    for line in text.splitlines():
        if line.strip() in ("positional arguments:", "options:"):
            in_section = True
            continue
        if not line.startswith(" "):
            in_section = False
            continue
        if in_section and line.strip():
            lines.append(line)
    return lines


def _stripped_stdout(stdout: str) -> list[str]:
    """Output lines with a leading '> ' prompt removed."""
    out: list[str] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        while line.startswith(">"):
            line = line[1:].strip()
        out.append(line)
    return out


def test_tc168_version_and_help_descriptions(tmp_path):
    """TC-168 --version prints code-runner <version> and every help line has a description."""
    folder = tmp_path / "nogit"
    folder.mkdir()
    env = _env(tmp_path)
    env["COLUMNS"] = "80"

    version = _run(folder, ["--version"], env)
    assert version.returncode == 0, f"{version.returncode} {version.stdout!r} {version.stderr!r}"
    assert version.stdout == f"code-runner {__version__}\n", version.stdout

    expected = {
        ("--help",): ("run", "abort", "chat"),
        ("chat", "--help"): ("--continue",),
        ("run", "--help"): ("--spec",),
    }
    for args, items in expected.items():
        result = _run(folder, list(args), env)
        label = " ".join(args)
        assert result.returncode == 0, f"{label}: {result.returncode} {result.stdout!r} {result.stderr!r}"
        described = _described_lines(result.stdout)
        assert len(described) >= 3, f"{label}: {result.stdout!r}"
        for line in described:
            assert re.match(r"^ +\S.*? {2,}\S", line), f"{label}: no description on {line!r}"
        names = [
            part
            for line in described
            for part in re.split(r"[,\s]+", re.split(r" {2,}", line.strip(), maxsplit=1)[0])
            if part
        ]
        for item in items:
            assert item in names, f"{label}: {item!r} missing from {described!r}"


def test_tc169_no_empty_sessions(tmp_path):
    """TC-169 a session without a request leaves nothing; --continue starts fresh; /resume lists local time."""
    fake = _fake_for(["answer one"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)

        first = _run(repo, ["chat"], env, stdin="/exit\n")
        assert first.returncode == 0, f"{first.returncode} {first.stdout!r} {first.stderr!r}"
        lines = _stripped_stdout(first.stdout)
        assert "no requests; session not saved" in lines, first.stdout
        for prefix in ("session ", "program run:", "last request:", "remaining:"):
            assert not any(line.startswith(prefix) for line in lines), (prefix, first.stdout)

        second = _run(repo, ["chat", "--continue"], env, stdin="/resume\n/exit\n")
        assert second.returncode == 0, f"{second.returncode} {second.stdout!r} {second.stderr!r}"
        lines = _stripped_stdout(second.stdout)
        assert any("no saved sessions" in line for line in lines), second.stdout
        assert "continued session" not in second.stdout, second.stdout

        third = _run(repo, ["chat"], env, stdin="one request\n/new\n/resume\n\n/exit\n")
        assert third.returncode == 0, f"{third.returncode} {third.stdout!r} {third.stderr!r}"
        lines = _stripped_stdout(third.stdout)
        entry = re.compile(r"^1\. \S+  \d{4}-\d{2}-\d{2} \d{2}:\d{2}  one request$")
        assert any(entry.match(line) for line in lines), third.stdout
        assert not any(line.startswith("2. ") for line in lines), third.stdout
        assert len(fake.requests) == 1, fake.requests
    finally:
        fake.stop()


BAD_ERROR_TEXT = re.compile(r"litellm|[Ee]xception|\w+Error\b")


def test_tc172_plain_errors_for_every_failure(tmp_path):
    """TC-172 six failed requests each print one plain error line and the session stays open."""
    env = _env(tmp_path)

    def check(result: subprocess.CompletedProcess[str]) -> tuple[list[str], str]:
        assert result.returncode == 0, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        body = result.stdout.split("/exit to leave", 1)[1]
        for line in [*body.splitlines(), *result.stderr.splitlines()]:
            assert not BAD_ERROR_TEXT.search(line), line
        errors = [line for line in result.stdout.splitlines() if line.startswith("error:")]
        return errors, result.stdout

    answers = [
        {"status": 500, "error": "boom"},
        {"body": "not json"},
        {"text": "half an answer", "cut": True},
        {"stream_error": "Provider returned error"},
        {"text": "some text", "stream_error": "Provider returned error"},
        "all good",
    ]
    with FakeLLM(answers) as fake:
        repo = make_repo(tmp_path / "one", chat=True, llm_base_url=fake.url)
        errors, out = check(_run(repo, [], env, stdin="a\nb\nc\nd\ne\nf\n/exit\n"))
        assert len(fake.requests) == 6, len(fake.requests)
    assert len(errors) == 5, errors
    assert all("/retry" in line for line in errors), errors
    expected = [
        "error: boom",
        "error: the provider sent no answer that can be read",
        "error: cannot connect to",
        "error: Provider returned error",
        "error: Provider returned error",
    ]
    for line, start in zip(errors, expected):
        assert line.startswith(start), f"{line!r} does not start with {start!r}"
    assert "all good" in out, out
    assert out.count("done:") == 1, out

    closed = _closed_port()
    repo = make_repo(
        tmp_path / "two", chat=True, llm_base_url=f"http://127.0.0.1:{closed}/v1"
    )
    errors, _ = check(_run(repo, [], env, stdin="a\n/exit\n"))
    assert len(errors) == 1, errors
    assert "OPENAI_API_BASE" in errors[0], errors[0]
    assert "/retry" in errors[0], errors[0]


def test_tc176_first_run_setup_saves_and_starts(tmp_path):
    """TC-176 first start asks for service, address, model and key, saves the user settings and starts the session."""
    fake = _fake_for(["hello", "again"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        (repo / ".env").unlink()
        env = _env(tmp_path)
        key = "sk-t37-first-run-key-8c41"
        settings = tmp_path / "home" / ".code-runner" / ".env"
        stdin = f"4\n{fake.url}\nfake-coder\n{key}\nhi\n/exit\n"
        result = _run(repo, ["chat"], env, stdin=stdin)
        assert result.returncode == 0, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        out = result.stdout
        markers = [
            f"no settings yet; set up now (saved in {settings})",
            "1) GLM (z.ai)",
            "2) DeepSeek",
            "3) OpenAI",
            "4) other OpenAI-compatible service",
            "choose 1-4 (Enter to stop): ",
            "address (https://...): ",
            "model: ",
            "API key: ",
            f"saved {settings}",
            "hello",
        ]
        start = 0
        for marker in markers:
            index = out.find(marker, start)
            assert index >= 0, f"{marker!r} missing after position {start} in {out!r}"
            start = index + len(marker)

        expected = (
            "CODER_MODEL=openai/fake-coder\n"
            f"OPENAI_API_BASE={fake.url}\n"
            f"OPENAI_API_KEY={key}\n"
        ).encode()
        assert settings.read_bytes() == expected, settings.read_bytes()
        assert fake.auth == [f"Bearer {key}"], fake.auth
        assert len(fake.requests) == 1, fake.requests
        assert fake.requests[0]["model"] == "fake-coder", fake.requests[0].get("model")
        assert key not in result.stdout and key not in result.stderr

        second = _run(repo, ["chat"], env, stdin="hi again\n/exit\n")
        assert second.returncode == 0, (
            f"{second.returncode} {second.stdout!r} {second.stderr!r}"
        )
        assert "no settings yet" not in second.stdout, second.stdout
        assert "again" in second.stdout, second.stdout
        assert len(fake.requests) == 2, fake.requests
        assert fake.auth[1] == f"Bearer {key}", fake.auth
        assert key not in second.stdout and key not in second.stderr
    finally:
        fake.stop()


def test_tc177_first_run_refusals_and_no_questions(tmp_path):
    """TC-177 wrong or missing setup answers exit 2 and write nothing; repo .env, run and non-repos ask nothing."""
    fake = _fake_for([])
    try:
        refusals = [
            ("empty", "", None),
            ("nine", "9\n", None),
            ("bad_address", "4\nftp://x\n", "address (https://...): "),
            ("empty_key", "2\n\n\n", "model [deepseek-flash]: "),
        ]
        for name, stdin, extra_prompt in refusals:
            part = tmp_path / name
            part.mkdir()
            env = _env(part)
            repo = make_repo(part / "crepo", chat=True, llm_base_url=fake.url)
            (repo / ".env").unlink()
            settings = part / "home" / ".code-runner" / ".env"
            result = _run(repo, ["chat"], env, stdin=stdin)
            assert result.returncode == 2, (
                f"{name}: {result.returncode} {result.stdout!r} {result.stderr!r}"
            )
            _assert_error_line(result, ".env file is missing; ")
            assert f"no settings yet; set up now (saved in {settings})" in result.stdout, (
                name, result.stdout
            )
            assert "choose 1-4 (Enter to stop): " in result.stdout, (name, result.stdout)
            if extra_prompt:
                assert extra_prompt in result.stdout, (name, result.stdout)
            assert not settings.exists(), name
            assert not settings.parent.exists(), name

        # (e) repository with .env asks nothing and exits 0
        part = tmp_path / "withe"
        part.mkdir()
        env = _env(part)
        repo = make_repo(part / "crepo", chat=True, llm_base_url=fake.url)
        settings = part / "home" / ".code-runner" / ".env"
        result = _run(repo, ["chat"], env, stdin="/exit\n")
        assert result.returncode == 0, (
            f"with .env: {result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        assert "no settings yet" not in result.stdout, result.stdout
        assert not settings.exists()

        # (f) batch run without .env asks nothing
        part = tmp_path / "run"
        part.mkdir()
        env = _env(part)
        repo = make_repo(part / "crepo", chat=True, llm_base_url=fake.url)
        (repo / ".env").unlink()
        settings = part / "home" / ".code-runner" / ".env"
        result = _run(repo, ["run", "--prompt", "x", "--skip-uat"], env)
        assert result.returncode == 2, (
            f"run: {result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        _assert_error_line(result, ".env file is missing")
        assert "no settings yet" not in result.stdout, result.stdout
        assert not settings.exists()

        # (g) a folder that is not a Git repository asks nothing
        part = tmp_path / "plain"
        part.mkdir()
        env = _env(part)
        folder = part / "notrepo"
        folder.mkdir()
        settings = part / "home" / ".code-runner" / ".env"
        result = _run(folder, ["chat"], env, stdin="")
        assert result.returncode == 2, (
            f"not a repo: {result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        _assert_error_line(result, "not a git repository")
        assert "no settings yet" not in result.stdout, result.stdout
        assert not settings.exists()
        assert fake.requests == [], fake.requests
    finally:
        fake.stop()


def test_tc190_mintty_without_terminal_asks_nothing(tmp_path):
    """TC-190 a mintty window without a terminal asks nothing and points to winpty code-runner."""
    fake = _fake_for(["hello"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        (repo / ".env").unlink()
        env = {**_env(tmp_path), "TERM_PROGRAM": "mintty"}
        key = "sk-t42-mintty-key-5d27"
        stdin = f"4\n{fake.url}\nfake-coder\n{key}\nhi\n/exit\n"
        result = _run(repo, ["chat"], env, stdin=stdin)
        assert result.returncode == 2, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        line = ("no settings yet; this window would show the key as you type it, "
                "so start the setup with: winpty code-runner")
        assert result.stdout.splitlines().count(line) == 1, result.stdout
        for marker in ("set up now", "choose 1-4", "model", "API key: "):
            assert marker not in result.stdout, (marker, result.stdout)
        _assert_error_line(result, ".env file is missing; ")
        assert not (tmp_path / "home" / ".code-runner").exists()
        assert fake.requests == [], fake.requests
        assert key not in result.stdout and key not in result.stderr
    finally:
        fake.stop()


def test_tc170_price_warning_once_and_nearest_command(tmp_path):
    """TC-170 the missing-price warning appears once; a mistyped command names the nearest real one."""
    fake = _fake_for(["answer one", "answer two"])
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="one\ntwo\n/hlep\n/nope\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        warnings = result.stdout.count("no price for model") + result.stderr.count("no price for model")
        assert warnings == 1, f"{warnings}: {result.stdout!r} {result.stderr!r}"
        lines = _stripped_stdout(result.stdout)
        assert "unknown command, did you mean /help?" in lines, result.stdout
        assert "unknown command, try /help" in lines, result.stdout
        assert len(fake.requests) == 2, fake.requests
    finally:
        fake.stop()
