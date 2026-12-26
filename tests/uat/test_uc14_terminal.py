"""UAT of UC-14 terminal experience: Chinese round-trip and the 20-line console cut."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "CHAT_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")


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
    for key in ("PYTHONIOENCODING", "PYTHONUTF8", "PYTHONLEGACYWINDOWSSTDIO"):
        env.pop(key, None)
    env.update({
        "FORCE_COLOR": "0",
        "NO_COLOR": "1",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    })
    return env


def _run_bytes(cwd: Path, env: dict[str, str], stdin: bytes, timeout: int = 120):
    return subprocess.run(
        [_console_script(), "chat"],
        cwd=cwd,
        env=env,
        input=stdin,
        check=False,
        capture_output=True,
        timeout=timeout,
    )


def test_tc143_chinese_round_trip(tmp_path):
    """TC-143 a Chinese request answers, edits a Chinese file and round-trips with no decode error."""
    fake = FakeLLM([
        {"tool_calls": [{
            "name": "edit_file",
            "args": {
                "path": "notes_zh.txt",
                "search": "旧内容",
                "replace": "你好，文件",
            },
        }]},
        "你好，世界",
    ]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        notes = repo / "notes_zh.txt"
        notes.write_bytes("旧内容\n".encode())
        env = {**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}
        for cmd in (
            ["git", "add", "notes_zh.txt"],
            ["git", "commit", "-m", "add notes"],
        ):
            subprocess.run(cmd, cwd=repo, env=env, check=True, capture_output=True)
        env = _env(tmp_path)
        result = _run_bytes(
            repo, env, "请改一个文件\ny\n/exit\n".encode(),
        )
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        try:
            stdout = result.stdout.decode("utf-8")
        except UnicodeDecodeError as err:
            raise AssertionError(f"stdout is not valid UTF-8: {err}") from err
        stderr = result.stderr.decode("utf-8", errors="replace")
        assert "你好，世界" in stdout, stdout
        combined = stdout + stderr
        for bad in ("UnicodeEncodeError", "UnicodeDecodeError", "Traceback"):
            assert bad not in combined, combined
        assert len(fake.requests) == 2, len(fake.requests)
        first_user = [
            m for m in fake.requests[0]["messages"]
            if m.get("role") == "user" and "请改一个文件" in str(m.get("content", ""))
        ]
        assert first_user, fake.requests[0]["messages"]
        assert notes.read_bytes() == "你好，文件\n".encode(), notes.read_bytes()
    finally:
        fake.stop()


def test_tc144_long_output_cut_in_console(tmp_path):
    """TC-144 long command output is cut to 20 lines in the console; the model gets it up to 2000 chars."""
    command = (
        f'"{sys.executable}" -c "for i in range(1, 101): print(\'line\', i)"'
    )
    fake = FakeLLM([
        {"tool_calls": [{"name": "run_command", "args": {"command": command}}]},
        "done",
    ]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = subprocess.run(
            [_console_script(), "chat"],
            cwd=repo,
            env=env,
            input="run it\ny\n/exit\n",
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "done" in result.stdout, result.stdout
        assert "error:" not in result.stdout, result.stdout
        assert "line 1" in result.stdout, result.stdout
        assert "line 20" in result.stdout, result.stdout
        assert "... 80 more lines" in result.stdout, result.stdout
        lines = [line.strip() for line in result.stdout.splitlines()]
        assert "line 21" not in lines, result.stdout
        assert "line 100" not in lines, result.stdout
        assert len(fake.requests) == 2, len(fake.requests)
        tools = [m for m in fake.requests[1]["messages"] if m.get("role") == "tool"]
        assert tools, fake.requests[1]["messages"]
        content = str(tools[-1].get("content", ""))
        assert "line 1" in content and "line 100" in content, content
        assert len(content) <= 2000, len(content)
    finally:
        fake.stop()
