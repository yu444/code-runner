"""UAT of UC-06 final squash, pitfall line, archive and summary."""

import csv
import json
import os
import re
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
PLAN_TC69 = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false},'
             '{"path":"src/extra_mod.py","new":true}],"CONTEXT_FILES":[],'
             '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}')


def _patch(path: str, search: str, replace: str) -> str:
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


FIX_OK = _patch(
    "src/calc.py",
    "def add(a, b):\n    return a - b\n",
    "def add(a, b):\n    return a + b\n",
)
CODE_V1 = _patch(
    "src/calc.py",
    "def add(a, b):\n    return a - b\n",
    "def add(a, b):\n    return a - b  # v1\n",
)
GEN_ADD = (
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
FIX_V1 = _patch("src/calc.py", "    return a - b  # v1\n", "    return a + b\n")
NEW_EXTRA = "src/extra_mod.py\n```python\ndef extra():\n    return 1\n```\n"
CODE_TC69 = FIX_OK + "\n" + NEW_EXTRA
HAPPY = [VALID, FIX_OK, GEN_ADD]
RETRY = [VALID, CODE_V1, GEN_ADD, FIX_V1]
PADDING = "".join(
    f"# padding line {i:05d} for the pitfall budget case\n" for i in range(1, 2001)
)
FIX_BIG = _patch("src/calc.py", "    return a - b  # v1\n", "    return a + b\n" + PADDING)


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
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    })
    return env


def _run(cwd: Path, args: list[str], env: dict[str, str],
         timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_console_script(), *args],
        cwd=cwd,
        env=env,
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


def _git_rc(repo: Path, *args: str) -> int:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"},
    ).returncode


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _make_repo(tmp_path: Path, name: str, url: str) -> Path:
    repo = make_repo(tmp_path / name, llm_base_url=url)
    _write(repo / ".gitignore", ".env\n__pycache__/\n.pytest_cache/\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "arrange")
    return repo


def _run_cmd(extra: tuple[str, ...] = ()) -> list[str]:
    return ["run", "--prompt", "fix add", "--skip-uat", "--no-baseline", *extra]


def _archive_folders(repo: Path) -> list[Path]:
    root = repo / ".agent_run" / "archive"
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir())


def _pitfalls(repo: Path) -> Path:
    return repo / ".agent" / "pitfalls.md"


def _last_pitfall_line(repo: Path) -> str:
    path = _pitfalls(repo)
    assert path.is_file(), "pitfalls.md was not written"
    lines = path.read_text("utf-8").splitlines()
    assert lines, "pitfalls.md is empty"
    return lines[-1]


def _hook_repo(tmp_path: Path, url: str) -> tuple[Path, Path]:
    repo = _make_repo(tmp_path, "repo", url)
    marker = tmp_path / "hook_ran.txt"
    hook = repo / ".git" / "hooks" / "pre-commit"
    _write(hook, (
        "#!/bin/sh\n"
        f'echo ran >> "{marker.as_posix()}"\n'
        "exit 1\n"
    ))
    os.chmod(hook, 0o755)
    return repo, marker


def test_tc69_single_squash_commit_and_subject_cut(tmp_path):
    """TC-69 final squash leaves one commit with a 72-char subject holding new and changed files."""
    spec = tmp_path / "task.md"
    _write(spec, "a" * 100 + "\nmore\n")
    with FakeLLM([PLAN_TC69, CODE_TC69, GEN_ADD]) as fake:
        repo = _make_repo(tmp_path, "repo", fake.url)
        base = _git(repo, "rev-parse", "HEAD").strip()
        result = _run(
            repo,
            ["run", "--spec", str(spec), "--skip-uat", "--no-baseline"],
            _env(tmp_path),
        )
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert _git(repo, "rev-list", "--count", f"{base}..HEAD").strip() == "1"
        subject = _git(repo, "log", "-1", "--format=%s").strip()
        assert subject == "feat: " + "a" * 66, subject
        assert len(subject) == 72, len(subject)
        shown = _git(repo, "show", "--name-only", "--format=", "HEAD").splitlines()
        for path in ("src/calc.py", "src/extra_mod.py", "tests/unit/test_calc.py"):
            assert path in shown, shown
        subjects = _git(repo, "log", "--format=%s").splitlines()
        assert not any(s.startswith("wip") for s in subjects), subjects
        assert _git(repo, "status", "--porcelain") == ""


def test_tc70_failing_pre_commit_hook_halts_and_keeps_changes_staged(tmp_path):
    """TC-70 a failing pre-commit hook halts FAILED_COMMIT_HOOK, exit 1, changes stay staged."""
    with FakeLLM(HAPPY) as fake:
        repo, marker = _hook_repo(tmp_path, fake.url)
        base = _git(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, _run_cmd(), _env(tmp_path))
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_COMMIT_HOOK" in result.stdout, result.stdout
        assert _git(repo, "rev-parse", "HEAD").strip() == base
        staged = _git(repo, "diff", "--cached", "--name-only").splitlines()
        assert "src/calc.py" in staged, staged
        assert "tests/unit/test_calc.py" in staged, staged
        reflog = _git(repo, "reflog")
        assert "wip: halted" not in reflog, reflog
        assert marker.is_file(), "the pre-commit hook never ran"
        assert len(marker.read_text("utf-8").splitlines()) == 1, marker.read_text("utf-8")
        assert _last_pitfall_line(repo) == "FAILED_COMMIT_HOOK: feat: fix add (unresolved)"
        assert len(fake.requests) == 3, len(fake.requests)


def test_tc71_pitfall_line_appended_uncommitted_from_last_retry(tmp_path):
    """TC-71 one retry sends a 100-token pitfall request and appends its first line uncommitted."""
    answer = "\n  \nRoot: wrong operator -> Fix: use +\nsecond line"
    with FakeLLM([*RETRY, answer]) as fake:
        repo = _make_repo(tmp_path, "repo", fake.url)
        result = _run(repo, _run_cmd(), _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 5, len(fake.requests)
        pitfall_requests = [r for r in fake.requests if r.get("max_tokens") == 100]
        assert len(pitfall_requests) == 1, [r.get("max_tokens") for r in fake.requests]
        assert fake.requests[-1].get("max_tokens") == 100
        folders = _archive_folders(repo)
        assert len(folders) == 1, folders
        meta = json.loads((folders[0] / "run_meta.json").read_text("utf-8"))
        retry = meta["retries"][-1]
        assert "+    return a + b" in retry["diff"], retry["diff"]
        user = pitfall_requests[0]["messages"][1]["content"]
        assert retry["failure"] in user, user[:500]
        assert retry["diff"] in user, user[:500]
        assert _last_pitfall_line(repo) == "Root: wrong operator -> Fix: use +"
        status = _git(repo, "status", "--porcelain")
        assert any("pitfalls.md" in line or ".agent/" in line for line in status.splitlines()), status
        shown = _git(repo, "show", "--name-only", "--format=", "HEAD").splitlines()
        assert not any("pitfalls.md" in p for p in shown), shown


def test_tc72_no_retry_sends_no_pitfall_request(tmp_path):
    """TC-72 a run without retries sends no pitfall request and leaves pitfalls.md absent."""
    with FakeLLM(HAPPY) as fake:
        repo = _make_repo(tmp_path, "repo", fake.url)
        result = _run(repo, _run_cmd(), _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 3, len(fake.requests)
        assert not any(r.get("max_tokens") == 100 for r in fake.requests)
        assert not _pitfalls(repo).exists()
        assert "pitfall: no retries" in result.stdout, result.stdout


def test_tc73_empty_pitfall_answer_dropped(tmp_path):
    """TC-73 an empty pitfall answer is dropped with a notice and nothing is appended."""
    with FakeLLM([*RETRY, "   \n\n"]) as fake:
        repo = _make_repo(tmp_path, "repo", fake.url)
        result = _run(repo, _run_cmd(), _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 5, len(fake.requests)
        assert fake.requests[-1].get("max_tokens") == 100
        assert "pitfall: empty answer dropped" in result.stdout, result.stdout
        assert not _pitfalls(repo).exists()


def test_tc74_pitfall_skipped_when_budget_too_small(tmp_path):
    """TC-74 a pitfall request that exceeds the token budget is skipped and the run exits 0."""
    with FakeLLM([VALID, CODE_V1, GEN_ADD, FIX_BIG]) as fake:
        repo = _make_repo(tmp_path, "repo", fake.url)
        base = _git(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, _run_cmd(("--max-tokens", "12000")), _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "pitfall: skipped, no budget left" in result.stdout, result.stdout
        assert len(fake.requests) == 4, len(fake.requests)
        assert not any(r.get("max_tokens") == 100 for r in fake.requests)
        subjects = _git(repo, "log", f"{base}..HEAD", "--format=%s").splitlines()
        assert subjects == ["feat: fix add"], subjects
        assert not _pitfalls(repo).exists()


def test_tc75_archive_and_summary_agree(tmp_path):
    """TC-75 archive holds the run files and the summary agrees with run_meta, run_log and files."""
    with FakeLLM(HAPPY) as fake:
        repo = _make_repo(tmp_path, "repo", fake.url)
        _write(
            repo / ".env",
            "OPENAI_API_KEY=sk-fake\n"
            f"OPENAI_API_BASE={fake.url}\n"
            "PLANNER_MODEL=openai/gpt-4o-mini\n"
            "CODER_MODEL=openai/gpt-4o-mini\n",
        )
        result = _run(repo, _run_cmd(), _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        folders = _archive_folders(repo)
        assert len(folders) == 1, folders
        folder = folders[0]
        for name in ("task_spec.md", "plan.json", "run_log.csv", "run_meta.json"):
            assert (folder / name).is_file(), name
        assert not (repo / ".agent_run" / "run_meta.json").exists()
        files_m = re.search(r"^\| files changed \| (\d+) \|$", result.stdout, re.MULTILINE)
        tests_m = re.search(r"^\| tests passed \| (\d+) \|$", result.stdout, re.MULTILINE)
        tokens_m = re.search(r"^\| total tokens \| (\d+) \|$", result.stdout, re.MULTILINE)
        usd_m = re.search(r"^\| total USD \| ([\d.]+) \|$", result.stdout, re.MULTILINE)
        assert files_m and tests_m and tokens_m and usd_m, result.stdout
        assert int(files_m.group(1)) == 2, result.stdout
        assert int(tests_m.group(1)) > 0, result.stdout
        meta = json.loads((folder / "run_meta.json").read_text("utf-8"))
        with open(folder / "run_log.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        log_tokens = sum(int(r["prompt_tokens"]) + int(r["completion_tokens"]) for r in rows)
        assert meta["total_tokens"] == log_tokens, (meta["total_tokens"], log_tokens)
        assert int(tokens_m.group(1)) == meta["total_tokens"], (tokens_m.group(1), meta["total_tokens"])
        assert meta["total_cost_usd"] is not None, "cost was unknown; model must be priced"
        assert f"{meta['total_cost_usd']:.6f}" == usd_m.group(1), (
            meta["total_cost_usd"], usd_m.group(1))


def test_tc76_abort_after_killed_squash_restores_main(tmp_path):
    """TC-76 abort cleans a commit-less squash state: back on main at base, no branch, clean tree."""
    with FakeLLM(HAPPY) as fake:
        repo, _marker = _hook_repo(tmp_path, fake.url)
        base = _git(repo, "rev-parse", "HEAD").strip()
        env = _env(tmp_path)
        result = _run(repo, _run_cmd(), env)
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_COMMIT_HOOK" in result.stdout, result.stdout
        (repo / ".git" / "hooks" / "pre-commit").unlink()
        assert _git(repo, "rev-parse", "HEAD").strip() == base
        assert _git_rc(repo, "diff", "--cached", "--quiet") == 1
        assert (repo / ".agent_run" / "run_meta.json").is_file()

        aborted = _run(repo, ["abort"], env)
        assert aborted.returncode == 0, (
            f"{aborted.returncode} {aborted.stdout!r} {aborted.stderr!r}")
        assert _git(repo, "branch", "--show-current").strip() == "main"
        assert _git(repo, "rev-parse", "HEAD").strip() == base
        assert _git(repo, "branch", "--list", "agent/*").strip() == ""
        assert _git(repo, "status", "--porcelain") == ""
