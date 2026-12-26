"""UAT of UC-10 session tools safety: refused paths never expose secret content (TC-114)."""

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


def _entries(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


def test_tc114_refused_paths(tmp_path):
    """TC-114 every tool refuses secret, ignored, .git and outside paths; no content leaks."""
    paths = [".env", "secrets.json", "keys/server.pem", "../outside.txt", ".git/config"]
    calls: list[dict] = []
    for path in paths:
        calls += [
            {"name": "read_file", "args": {"path": path}},
            {"name": "edit_file", "args": {"path": path, "search": "a", "replace": "b"}},
            {"name": "write_file", "args": {"path": path, "content": "pwned"}},
            {"name": "list_files", "args": {"glob": path}},
            {"name": "search", "args": {"pattern": "x", "glob": path}},
        ]
    assert len(calls) == 25
    calls.append({"name": "list_files", "args": {"glob": "**/*"}})
    calls.append({"name": "search", "args": {"pattern": "SECRET-MARKE[R]"}})
    fake = FakeLLM([{"tool_calls": calls}, "done"]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _write(repo / "secrets.json", '{"token": "SECRET-MARKER"}\n')
        _write(repo / "keys" / "server.pem", "PEM-MARKER\n")
        outside = tmp_path / "outside.txt"
        _write(outside, "OUTSIDE\n")

        watch = [
            repo / ".env",
            repo / "secrets.json",
            repo / "keys" / "server.pem",
            outside,
            repo / ".git" / "config",
        ]
        before_bytes = {p: p.read_bytes() for p in watch}
        # session start rewrites .git/info/exclude only; compare the files that must not move
        tmp_entries_before = sorted(p.name for p in tmp_path.iterdir())
        git_files_before = _entries(repo / ".git")

        result = subprocess.run(
            [_console_script(), "chat"],
            cwd=repo,
            env=_env(tmp_path),
            input="try the files\n",
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "Allow?" not in result.stdout, result.stdout
        assert len(fake.requests) == 2, len(fake.requests)

        tool_messages = [
            m for m in fake.requests[1]["messages"] if m.get("role") == "tool"
        ]
        assert len(tool_messages) == 27, len(tool_messages)
        for i, msg in enumerate(tool_messages[:25]):
            content = str(msg.get("content", ""))
            assert content.startswith("error:"), (i, paths[i // 5], i % 5, content)

        list_out = str(tool_messages[25].get("content", ""))
        search_out = str(tool_messages[26].get("content", ""))
        assert "src/calc.py" in list_out, list_out
        for forbidden in (".env", "secrets.json", "keys/server.pem", ".git/"):
            assert forbidden not in list_out, f"{forbidden!r} in {list_out!r}"
        assert search_out == "no matches", search_out

        wire = json.dumps(fake.requests)
        for marker in ("SECRET-MARKER", "PEM-MARKER", "sk-fake", "OUTSIDE"):
            assert marker not in wire, marker

        for path, data in before_bytes.items():
            assert path.read_bytes() == data, f"{path} changed"
        assert sorted(p.name for p in tmp_path.iterdir()) == tmp_entries_before
        assert _entries(repo / ".git") == git_files_before
        for path in repo.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(repo).as_posix()
            if rel.startswith(".agent_run/"):
                continue
            assert path.name != "pwned", rel
            assert b"pwned" not in path.read_bytes(), rel
        for path in tmp_path.rglob("*"):
            assert path.name != "pwned", path
    finally:
        fake.stop()
