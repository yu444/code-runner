"""UAT of UC-01 preflight checks: the installed console script run as a real process."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
PROTECTED_MSG = (
    "the task names only tests/uat/test_a.py, which code-runner never edits; "
    "if other code must change so that it passes, name that file in the task too"
)
VALID = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
         '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}')
NOPE = VALID.replace("src/calc.py", "src/nope.py")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")
FULL_CFG = {
    "server_start_cmd": 'server_start_cmd = "x"',
    "health_url": 'health_url = "http://127.0.0.1:1/health"',
    "port": "port = 8123",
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


def _one_error_line(result: subprocess.CompletedProcess[str]) -> str:
    lines = [line for line in result.stderr.splitlines() if line.strip()]
    assert len(lines) == 1, f"stderr must be one line, got: {result.stderr!r}"
    assert lines[0].startswith("error: "), f"unexpected error line: {lines[0]!r}"
    return lines[0]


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


def _commit(repo: Path, *paths: str) -> None:
    _git(repo, "add", *paths)
    _git(repo, "commit", "-m", "test setup")


def _state(repo: Path) -> dict[str, object]:
    exclude = repo / ".git" / "info" / "exclude"
    return {
        "branches": _git(repo, "branch", "--list"),
        "log": _git(repo, "log", "--all", "--oneline"),
        "exclude": exclude.read_text("utf-8") if exclude.exists() else None,
        "agent_run": (repo / ".agent_run").exists(),
        "pitfalls": (repo / ".agent" / "pitfalls.md").exists(),
    }


def test_tc11_invalid_invocations(tmp_path):
    """TC-11 bad arguments and unusable specs exit 2 with one error line and no state change."""
    repo = make_repo(tmp_path / "repo")
    env = _env(tmp_path)
    spec = tmp_path / "spec.md"
    _write(spec, "fix add\n")
    spec_dir = tmp_path / "specdir"
    spec_dir.mkdir()
    before = _state(repo)
    cases = [
        (["run"], "spec"),
        (["run", "--spec", str(spec), "--prompt", "x"], "spec"),
        (["run", "--spec", str(tmp_path / "missing.md")], "spec"),
        (["run", "--spec", str(spec_dir), "--skip-uat"], "spec"),
        (["run", "--prompt", "x", "--max-cost", "0", "--skip-uat"], "max-cost"),
        (["run", "--prompt", "x", "--max-cost", "abc", "--skip-uat"], "max-cost"),
        (["run", "--prompt", "x", "--max-tokens", "-5", "--skip-uat"], "max-tokens"),
    ]
    for args, needle in cases:
        result = _run(repo, args, env)
        assert result.returncode == 2, f"{args}: {result.returncode} {result.stderr!r}"
        line = _one_error_line(result)
        assert needle in line.lower(), f"{args}: {line!r} does not name {needle}"
        assert _state(repo) == before, f"{args} changed state"


def test_tc12_not_a_repo_and_dirty_tree(tmp_path):
    """TC-12 non-repo folder and dirty working tree exit 2 naming the problem, no branch."""
    env = _env(tmp_path)
    source = make_repo(tmp_path / "source")

    folder = tmp_path / "notrepo"
    folder.mkdir()
    shutil.copyfile(source / ".env", folder / ".env")
    result = _run(folder, ["run", "--prompt", "x", "--skip-uat"], env)
    assert result.returncode == 2, result.stderr
    line = _one_error_line(result)
    assert "not a git repository" in line, line
    assert not (folder / ".agent_run").exists()
    assert not (folder / ".agent" / "pitfalls.md").exists()

    modified = make_repo(tmp_path / "modified")
    with open(modified / "src" / "calc.py", "a", encoding="utf-8", newline="\n") as f:
        f.write("# changed\n")
    before = _state(modified)
    result = _run(modified, ["run", "--prompt", "x", "--skip-uat"], env)
    assert result.returncode == 2, result.stderr
    line = _one_error_line(result)
    assert "dirty" in line, line
    assert _state(modified) == before

    untracked = make_repo(tmp_path / "untracked")
    _write(untracked / "notes.txt", "notes\n")
    before = _state(untracked)
    result = _run(untracked, ["run", "--prompt", "x", "--skip-uat"], env)
    assert result.returncode == 2, result.stderr
    line = _one_error_line(result)
    assert "dirty" in line, line
    assert _state(untracked) == before


def test_tc13_precondition_errors(tmp_path):
    """TC-13 every precondition failure exits 2 naming the problem; the full config passes."""
    env = _env(tmp_path)
    base_repo = make_repo(tmp_path / "base")
    good_env_text = (base_repo / ".env").read_text("utf-8")

    def check_fail(repo: Path, repo_env: dict[str, str], args: list[str], needle: str) -> None:
        before = _state(repo)
        result = _run(repo, args, repo_env)
        assert result.returncode == 2, f"{needle}: {result.returncode} {result.stderr!r}"
        line = _one_error_line(result)
        assert needle in line, f"{line!r} does not contain {needle!r}"
        assert _state(repo) == before, f"{needle}: state changed"

    # 1. .env missing
    repo = make_repo(tmp_path / "c1")
    (repo / ".env").unlink()
    check_fail(repo, env, ["run", "--prompt", "x", "--skip-uat"], ".env file is missing")

    # 2. .env not git-ignored
    repo = make_repo(tmp_path / "c2")
    _write(repo / ".gitignore", "")
    _commit(repo, ".gitignore")
    check_fail(repo, env, ["run", "--prompt", "x", "--skip-uat"], ".env is not git-ignored")

    # 3. PLANNER_MODEL missing
    repo = make_repo(tmp_path / "c3")
    _write(repo / ".env", "\n".join(
        line for line in good_env_text.splitlines() if not line.startswith("PLANNER_MODEL=")
    ) + "\n")
    check_fail(repo, env, ["run", "--prompt", "x", "--skip-uat"], "PLANNER_MODEL")

    # 4. CODER_MODEL missing
    repo = make_repo(tmp_path / "c4")
    _write(repo / ".env", "\n".join(
        line for line in good_env_text.splitlines() if not line.startswith("CODER_MODEL=")
    ) + "\n")
    check_fail(repo, env, ["run", "--prompt", "x", "--skip-uat"], "CODER_MODEL")

    # 5. OPENAI_API_KEY missing from .env and from the child environment
    repo = make_repo(tmp_path / "c5")
    _write(repo / ".env", "\n".join(
        line for line in good_env_text.splitlines() if not line.startswith("OPENAI_API_KEY=")
    ) + "\n")
    check_fail(repo, env, ["run", "--prompt", "x", "--skip-uat"], "API key missing: OPENAI_API_KEY")

    # 6. invalid .agent/config.toml
    repo = make_repo(tmp_path / "c6")
    _write(repo / ".agent" / "config.toml", "port = ")
    _commit(repo, ".agent/config.toml")
    check_fail(repo, env, ["run", "--prompt", "x", "--skip-uat"], "invalid .agent/config.toml")

    # 7. each UAT config key missing, without --skip-uat
    for index, missing_key in enumerate(FULL_CFG, start=1):
        repo = make_repo(tmp_path / f"c7_{index}")
        text = "\n".join(line for key, line in FULL_CFG.items() if key != missing_key) + "\n"
        _write(repo / ".agent" / "config.toml", text)
        _commit(repo, ".agent/config.toml")
        check_fail(repo, env, ["run", "--prompt", "x"], missing_key)

    # 8. no test runner marker
    repo = make_repo(tmp_path / "c8")
    _git(repo, "rm", "requirements.txt")
    _git(repo, "commit", "-m", "drop runner marker")
    check_fail(repo, env, ["run", "--prompt", "x", "--skip-uat"], "no test runner detected")

    # The full config passes preflight with --skip-uat and reaches branch creation.
    repo = make_repo(tmp_path / "pass")
    _write(repo / ".agent" / "config.toml", "\n".join(FULL_CFG.values()) + "\n")
    _commit(repo, ".agent/config.toml")
    result = _run(repo, ["run", "--prompt", "x", "--skip-uat"], env)
    assert result.returncode != 2, result.stderr
    assert "error: missing in .agent/config.toml" not in result.stderr, result.stderr
    branch = _git(repo, "branch", "--show-current").strip()
    assert branch.startswith("agent/"), branch


def test_tc186_protected_only_task_refused_before_model_call(tmp_path):
    """TC-186 a task naming only a protected file exits 2 with one error line and no model request."""
    with FakeLLM([]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        _write(repo / "tests" / "uat" / "test_a.py", "def test_a():\n    assert True\n")
        _commit(repo, "tests/uat/test_a.py")
        env = _env(tmp_path)
        before = _state(repo)
        expected = "error: " + PROTECTED_MSG

        def check(args: list[str], label: str) -> None:
            result = _run(repo, args, env)
            assert result.returncode == 2, f"{label}: {result.returncode} {result.stderr!r}"
            assert _one_error_line(result) == expected, f"{label}: {result.stderr!r}"
            assert result.stderr.strip() == expected, f"{label}: extra stderr: {result.stderr!r}"
            assert result.stdout == "", f"{label}: stdout not empty: {result.stdout!r}"
            assert _state(repo) == before, f"{label}: state changed"
            assert fake.requests == [], f"{label}: model request was sent: {fake.requests}"

        for prompt in (
            "make tests/uat/test_a.py pass",
            "make tests\\uat\\test_a.py pass",
            'make "tests/uat/test_a.py" pass',
            "make tests/uat/test_a.py::test_x pass",
        ):
            check(["run", "--prompt", prompt, "--skip-uat"], prompt)

        spec = tmp_path / "spec.md"
        _write(spec, "make tests/uat/test_a.py pass\n")
        check(["run", "--spec", str(spec), "--skip-uat"], "spec")


def test_tc187_protected_with_editable_or_no_file_goes_on_to_planning(tmp_path):
    """TC-187 a task naming a protected file and an editable file, or no file, still goes on to planning."""
    for index, prompt in enumerate((
        "make tests/uat/test_a.py and src/calc.py pass",
        "fix add",
    )):
        with FakeLLM([NOPE]) as fake:
            repo = make_repo(tmp_path / f"repo_{index}", llm_base_url=fake.url)
            _write(repo / "tests" / "uat" / "test_a.py", "def test_a():\n    assert True\n")
            _commit(repo, "tests/uat/test_a.py")
            env = _env(tmp_path)
            result = _run(repo, ["run", "--prompt", prompt, "--skip-uat", "--no-baseline"], env)
            assert result.returncode == 1, f"{prompt}: {result.returncode} {result.stdout!r} {result.stderr!r}"
            assert len(fake.requests) == 1, f"{prompt}: expected 1 planner request, got {len(fake.requests)}"
            branch = _git(repo, "branch", "--show-current").strip()
            assert branch.startswith("agent/task-"), f"{prompt}: branch {branch!r}"
            assert "HALT FAILED_PLAN" in result.stdout, f"{prompt}: {result.stdout!r}"
            assert "src/nope.py" in result.stdout, f"{prompt}: {result.stdout!r}"
            assert "the task names only" not in result.stderr, f"{prompt}: {result.stderr!r}"


def test_tc18_run_in_progress(tmp_path):
    """TC-18 an agent branch halts RUN_IN_PROGRESS with exit 1 and changes nothing."""
    repo = make_repo(tmp_path / "repo")
    env = _env(tmp_path)
    _git(repo, "checkout", "-b", "agent/task-old")
    before = _state(repo)
    result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], env)
    assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
    assert "RUN_IN_PROGRESS" in result.stdout, result.stdout
    assert "code-runner abort" in result.stdout, result.stdout
    assert _git(repo, "branch", "--show-current").strip() == "agent/task-old"
    assert _state(repo) == before
