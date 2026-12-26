"""UAT of UC-03 code generation and checkpoint: the installed console script as a real process."""

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")
VALID = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
         '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}')
BAD_BLOCK = (
    "src/calc.py\n"
    "```python\n"
    "<<<<<<< SEARCH\n"
    "def add(a, b):\n"
    "    return a + b\n"
    "=======\n"
    "def add(a, b):\n"
    "    return a + b\n"
    ">>>>>>> REPLACE\n"
    "```\n"
)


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
    env.update({
        "FORCE_COLOR": "0",
        "NO_COLOR": "1",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    })
    return env


def _run(cwd: Path, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_console_script(), *args],
        cwd=cwd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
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


def _last_pitfall_line(repo: Path) -> str:
    path = repo / ".agent" / "pitfalls.md"
    assert path.is_file(), "pitfalls.md was not written"
    lines = path.read_text("utf-8").splitlines()
    assert lines, "pitfalls.md is empty"
    return lines[-1]


def test_tc40_failed_patch_halt(tmp_path):
    """TC-40 two rejected coder patches halt FAILED_PATCH with exit 1 and no file or commit change."""
    with FakeLLM([VALID, BAD_BLOCK, BAD_BLOCK]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        env = _env(tmp_path)
        base = _git(repo, "rev-parse", "HEAD").strip()
        original_calc = (repo / "src" / "calc.py").read_bytes()
        result = _run(
            repo,
            ["run", "--prompt", "fix add", "--no-baseline", "--skip-uat"],
            env,
        )
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_PATCH" in result.stdout, result.stdout
        assert "src/calc.py" in result.stdout, result.stdout
        assert "branch: " in result.stdout, result.stdout
        assert "next: inspect the branch (git log " in result.stdout, result.stdout
        assert "code-runner abort" in result.stdout, result.stdout
        assert _last_pitfall_line(repo) == "FAILED_PATCH: src/calc.py (unresolved)"
        assert (repo / "src" / "calc.py").read_bytes() == original_calc
        status = _git(repo, "status", "--porcelain", "--", "src", "tests")
        assert status == "", f"working tree changed under src/tests: {status!r}"
        branch = _git(repo, "branch", "--show-current").strip()
        assert branch.startswith("agent/task-"), branch
        assert f"branch: {branch}" in result.stdout, result.stdout
        assert _git(repo, "rev-list", f"{base}..HEAD").strip() == ""
        reflog = _git(repo, "reflog")
        assert "wip: halted FAILED_PATCH" not in reflog, reflog
        assert len(fake.requests) == 3, f"expected planner + 2 coder requests, got {len(fake.requests)}"


def test_tc41_budget_halts_before_coder(tmp_path):
    """TC-41 a max-tokens budget that allows the planner but not the coder halts BUDGET_EXCEEDED before the coder request."""
    with FakeLLM([VALID]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(
            repo,
            ["run", "--prompt", "fix add", "--skip-uat", "--no-baseline", "--max-tokens", "4000"],
            env,
        )
        log = repo / ".agent_run" / "run_log.csv"
        assert log.is_file(), "run_log.csv was not written"
        with open(log, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1, rows
        assert rows[0]["phase"] == "plan", rows[0]
        assert rows[0]["status"] == "ok", rows[0]
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT BUDGET_EXCEEDED" in result.stdout, result.stdout
        assert "code tokens" in result.stdout, result.stdout
        assert "branch: " in result.stdout, result.stdout
        assert "next: inspect the branch (git log " in result.stdout, result.stdout
        assert "code-runner abort" in result.stdout, result.stdout
        assert len(fake.requests) == 1, f"expected only the planner request, got {len(fake.requests)}"
        assert _last_pitfall_line(repo) == "BUDGET_EXCEEDED: code tokens (unresolved)"
