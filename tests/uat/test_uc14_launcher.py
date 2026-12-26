"""UAT of UC-14 easy start: docs/quickstart.md and the real code-runner.cmd, started from other folders."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code-runner.cmd"
ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "CHAT_MODEL")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")


def _run(cwd: Path, home: Path, stdin: str, *argv: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items()
           if k not in ENV_KEYS and not k.upper().startswith(CLEAR_PREFIXES)}
    env.update({"FORCE_COLOR": "0", "NO_COLOR": "1", "HOME": str(home), "USERPROFILE": str(home),
                "GIT_CEILING_DIRECTORIES": str(home.parent)})
    return subprocess.run([str(SCRIPT), *argv], cwd=cwd, env=env, input=stdin, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=180, check=False)


def test_tc161_quickstart_page():
    """TC-161 the page shows the start command, settings file, git init and everyday commands in 60 lines."""
    text = (ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 60
    for part in ("code-runner.cmd", r"\.code-runner\.env", "CODER_MODEL=", "OPENAI_API_BASE=", "OPENAI_API_KEY=",
                 "git init", "/diff", "/undo", "/test", "/commit", "/help", "/exit", "--continue"):
        assert part in text, part


def test_tc161_script_calls_the_program_next_to_it():
    """TC-161 code-runner.cmd names the program by the script's own folder and passes all arguments."""
    text = SCRIPT.read_text(encoding="utf-8")
    assert r'"%~dp0.venv\Scripts\code-runner.exe" %*' in text, text


@pytest.mark.skipif(sys.platform != "win32", reason="code-runner.cmd is a Windows script")
def test_tc161_script_starts_a_session_from_another_folder(tmp_path):
    """TC-161 the real script passes arguments and exit codes and works in the folder the user is in."""
    home = tmp_path / "home"
    home.mkdir()
    fake = FakeLLM(["hello back"]).start()
    try:
        repo = make_repo(tmp_path / "my project", chat=True, llm_base_url=fake.url)
        session = _run(repo, home, "hi\n/exit\n")
        assert session.returncode == 0, f"{session.stdout!r} {session.stderr!r}"
        assert "my project" in session.stdout, session.stdout
        assert "hello back" in session.stdout, session.stdout
        assert len(fake.requests) == 1, len(fake.requests)

        refused = _run(repo, home, "", "run", "--spec", "no such file.md", "--skip-uat")
        assert refused.returncode == 2, f"{refused.stdout!r} {refused.stderr!r}"
        assert "spec file not found: no such file.md" in refused.stderr, refused.stderr
    finally:
        fake.stop()
