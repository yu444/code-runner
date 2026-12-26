"""UAT of UC-07 abort: the installed console script as a real process on temp repos."""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")
VALID = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
         '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}')
NOPE = VALID.replace("src/calc.py", "src/nope.py")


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


def _archive_folders(repo: Path) -> list[Path]:
    archive = repo / ".agent_run" / "archive"
    if not archive.is_dir():
        return []
    return sorted(archive.iterdir())


def _halted(tmp_path: Path, *, commit_change: bool = True) -> tuple[Path, dict[str, str], str, str]:
    """Run a real FAILED_PLAN halt; return (repo, env, base sha, agent branch name)."""
    with FakeLLM([NOPE]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        env = _env(tmp_path)
        base = _git(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat", "--no-baseline"], env)
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_PLAN" in result.stdout, result.stdout
        branch = _git(repo, "branch", "--show-current").strip()
        assert branch.startswith("agent/task-"), branch
        assert (repo / ".agent_run" / "run_meta.json").is_file()
        if commit_change:
            calc = repo / "src" / "calc.py"
            calc.write_text(calc.read_text("utf-8") + "\n# agent edit\n", encoding="utf-8")
            _git(repo, "add", "src/calc.py")
            _git(repo, "commit", "-m", "agent change")
            calc.write_text(calc.read_text("utf-8") + "\n# dirty\n", encoding="utf-8")
            (repo / "src" / "extra.py").write_text("x = 1\n", encoding="utf-8")
        return repo, env, base, branch


def test_tc79_abort_restores_repo(tmp_path):
    """TC-79 abort returns to base on main, deletes the agent branch, archives, keeps ignored .env."""
    repo, env, base, branch = _halted(tmp_path)
    env_file = repo / ".env"
    env_file.write_text(env_file.read_text("utf-8") + "KEEP=1\n", encoding="utf-8")

    result = _run(repo, ["abort"], env)

    assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
    assert _git(repo, "branch", "--show-current").strip() == "main"
    assert _git(repo, "rev-parse", "HEAD").strip() == base
    assert _git(repo, "branch", "--list", "agent/*").strip() == ""
    assert _git(repo, "status", "--porcelain") == ""
    assert not (repo / "src" / "extra.py").exists()
    assert "KEEP=1" in env_file.read_text("utf-8")
    assert not (repo / ".agent_run" / "run_meta.json").exists()
    folders = _archive_folders(repo)
    assert len(folders) == 1, folders
    names = {p.name for p in folders[0].iterdir()}
    assert {"run_meta.json", "task_spec.md", "run_log.csv"} <= names, names
    assert f"abort: on main at {base[:7]}" in result.stdout, result.stdout
    assert f"abort: deleted branch {branch}" in result.stdout, result.stdout
    assert "abort: archived to .agent_run/archive/" in result.stdout, result.stdout


def test_tc80_abort_after_reset_before_checkout(tmp_path):
    """TC-80 abort completes after a kill between the reset and the checkout."""
    repo, env, base, branch = _halted(tmp_path)
    _git(repo, "reset", "--hard", base)
    _git(repo, "clean", "-fd")

    result = _run(repo, ["abort"], env)

    assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
    assert result.stderr == "", result.stderr
    assert _git(repo, "branch", "--show-current").strip() == "main"
    assert _git(repo, "rev-parse", "HEAD").strip() == base
    assert branch not in _git(repo, "branch", "--list")
    folders = _archive_folders(repo)
    assert folders, "no archive folder created"
    assert any((f / "run_meta.json").is_file() for f in folders)


def test_tc81_abort_removes_leftover_tmp(tmp_path):
    """TC-81 abort deletes a leftover archive/<stamp>.tmp folder and redoes the archive."""
    repo, env, _base, _branch = _halted(tmp_path)
    tmp_archive = repo / ".agent_run" / "archive" / "20200101T000000Z.tmp"
    tmp_archive.mkdir(parents=True)
    (tmp_archive / "partial.txt").write_text("partial\n", encoding="utf-8")

    result = _run(repo, ["abort"], env)

    assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
    assert not tmp_archive.exists()
    folders = _archive_folders(repo)
    assert len(folders) == 1, folders
    assert not folders[0].name.endswith(".tmp"), folders[0].name
    assert (folders[0] / "run_meta.json").is_file()
    assert _git(repo, "branch", "--show-current").strip() == "main"


def test_tc81a_abort_after_archive_rename(tmp_path):
    """TC-81a abort deletes run_meta.json and archives it when the rest was already renamed."""
    repo, env, _base, branch = _halted(tmp_path, commit_change=False)
    _git(repo, "checkout", "main")
    _git(repo, "branch", "-D", branch)
    old_archive = repo / ".agent_run" / "archive" / "20200101T000000Z"
    old_archive.mkdir(parents=True)
    moved = []
    for name in ("task_spec.md", "run_log.csv", "plan.json"):
        src = repo / ".agent_run" / name
        if src.is_file():
            shutil.copy2(src, old_archive / name)
            src.unlink()
            moved.append(name)
    assert "task_spec.md" in moved and "run_log.csv" in moved, moved

    result = _run(repo, ["abort"], env)

    assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
    assert not (repo / ".agent_run" / "run_meta.json").exists()
    for name in moved:
        assert (old_archive / name).is_file(), name
    folders = [f for f in _archive_folders(repo) if f.name != "20200101T000000Z"]
    assert len(folders) == 1, folders
    assert (folders[0] / "run_meta.json").is_file()
    leftover = [p for p in (repo / ".agent_run").iterdir()]
    assert [p.name for p in leftover] == ["archive"], leftover


def test_tc173_ctrl_c_halts_interrupted_and_aborts(tmp_path):
    """TC-173 Ctrl-C during a run halts INTERRUPTED within 5 s and abort restores main."""
    with FakeLLM([{"stall": 60, "text": VALID}]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        env = _env(tmp_path)
        pitfalls = repo / ".agent" / "pitfalls.md"
        pitfalls.parent.mkdir(parents=True, exist_ok=True)
        pitfalls.write_text("# pitfalls\n- P-001: one line\n", encoding="utf-8", newline="\n")
        _git(repo, "add", ".agent/pitfalls.md")
        _git(repo, "commit", "-m", "pitfalls")
        base = _git(repo, "rev-parse", "HEAD").strip()
        pitfalls_bytes = pitfalls.read_bytes()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        proc = subprocess.Popen(
            [_console_script(), "run", "--prompt", "fix add", "--skip-uat", "--no-baseline"],
            cwd=repo,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
        try:
            deadline = time.monotonic() + 120
            while not fake.requests:
                if proc.poll() is not None:
                    out, _ = proc.communicate()
                    raise AssertionError(
                        f"process ended before the request: {proc.returncode} {out!r}"
                    )
                assert time.monotonic() < deadline, "no planner request within 120 s"
                time.sleep(0.05)
            started = time.monotonic()
            if sys.platform == "win32":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGINT)
            try:
                out, _ = proc.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, _ = proc.communicate()
                raise AssertionError(f"no halt within 30 s; output: {out!r}")
            elapsed = time.monotonic() - started
        finally:
            fake.release.set()
            if proc.poll() is None:
                proc.kill()
                proc.communicate()

        assert elapsed < 5, f"halt took {elapsed:.1f} s"
        assert proc.returncode == 1, f"{proc.returncode} {out!r}"
        assert "HALT INTERRUPTED: stopped by Ctrl-C" in out, out
        branch = _git(repo, "branch", "--show-current").strip()
        assert branch.startswith("agent/task-"), branch
        assert f"branch: {branch}" in out, out
        assert "code-runner abort" in out, out
        assert "Traceback" not in out, out
        assert len(fake.requests) == 1, fake.requests
        assert pitfalls.read_bytes() == pitfalls_bytes

        result = _run(repo, ["abort"], env)
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert _git(repo, "branch", "--show-current").strip() == "main"
        assert _git(repo, "rev-parse", "HEAD").strip() == base
        assert _git(repo, "status", "--porcelain") == ""


def test_tc82_abort_nothing_to_abort(tmp_path):
    """TC-82 abort on a repo with no run_meta.json reports nothing to abort and changes nothing."""
    repo = make_repo(tmp_path / "repo")
    env = _env(tmp_path)
    log_before = _git(repo, "log", "--all", "--format=%H")
    branches_before = _git(repo, "branch")
    status_before = _git(repo, "status", "--porcelain")

    result = _run(repo, ["abort"], env)

    assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
    assert "nothing to abort" in result.stdout, result.stdout
    assert _git(repo, "log", "--all", "--format=%H") == log_before
    assert _git(repo, "branch") == branches_before
    assert _git(repo, "status", "--porcelain") == status_before
    assert not (repo / ".agent_run").exists()
