"""UAT of UC-11 tests in the session: /test, run_tests, baseline and runner errors."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "CHAT_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")

TEST_MORE_FAIL = (
    "import sys\n"
    "from pathlib import Path\n\n"
    "sys.path.insert(0, str(Path(__file__).resolve().parents[2] / \"src\"))\n\n"
    "from calc import add  # noqa: E402\n\n\n"
    "def test_add():\n"
    "    assert add(2, 3) == 5\n\n\n"
    "def test_one():\n"
    "    assert True\n"
)

TEST_MORE_ONLY_FAIL = (
    "import sys\n"
    "from pathlib import Path\n\n"
    "sys.path.insert(0, str(Path(__file__).resolve().parents[2] / \"src\"))\n\n"
    "from calc import add  # noqa: E402\n\n\n"
    "def test_add():\n"
    "    assert add(2, 3) == 5\n"
)

TEST_NOISY = (
    "def test_noisy():\n"
    "    print(\"x\" * 10000)\n"
    "    assert False\n"
)

RUN_TESTS = {"tool_calls": [{"name": "run_tests", "args": {}}]}
EDIT_SUB = {
    "tool_calls": [{
        "name": "edit_file",
        "args": {
            "path": "src/calc.py",
            "search": "def sub(a, b):\n    return a - b",
            "replace": "def sub(a, b):\n    return a * b",
        },
    }]
}
EDIT_ADD_FIX = {
    "tool_calls": [{
        "name": "edit_file",
        "args": {
            "path": "src/calc.py",
            "search": "return a - b\n\n\ndef sub",
            "replace": "return a + b\n\n\ndef sub",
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


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=False,
    )


def _git_ok(repo: Path, *args: str) -> str:
    result = _git(repo, *args)
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"
    return result.stdout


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


def test_tc120_slash_test_prints_short_result_no_model_no_change(tmp_path):
    """TC-120 /test prints 1 failed, 2 passed and the failing name; no model call and no file change."""
    fake = FakeLLM([]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _write(repo / "tests" / "unit" / "test_more.py", TEST_MORE_FAIL)
        _git_ok(repo, "add", "tests/unit/test_more.py")
        _git_ok(repo, "commit", "-m", "add failing and passing tests")
        before = _git_ok(repo, "status", "--porcelain")
        result = _run(repo, _env(tmp_path), stdin="/test\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "1 failed, 2 passed" in result.stdout, result.stdout
        assert "test_add" in result.stdout, result.stdout
        assert fake.requests == [], fake.requests
        assert _git_ok(repo, "status", "--porcelain") == before, result.stdout
    finally:
        fake.stop()


def test_tc121_run_tests_result_capped_keeps_head_and_tail(tmp_path):
    """TC-121 run_tests sends the model at most 2,000 characters, keeping the head and the tail."""
    fake = FakeLLM([RUN_TESTS, "done"]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _write(repo / "tests" / "unit" / "test_noisy.py", TEST_NOISY)
        _git_ok(repo, "add", "tests/unit/test_noisy.py")
        _git_ok(repo, "commit", "-m", "add a noisy failing test")
        result = _run(repo, _env(tmp_path), stdin="run the tests\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 2, len(fake.requests)
        tool_msgs = [m for m in fake.requests[1]["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1, tool_msgs
        content = str(tool_msgs[0]["content"])
        assert len(content) <= 2000, len(content)
        assert content.startswith("exit 1: fail"), content[:200]
        assert "[truncated]" in content, content[:200]
        assert "short test summary info" in content, content[-400:]
    finally:
        fake.stop()


def test_tc122_no_tests_collected_and_runner_error_without_zero_failing(tmp_path):
    """TC-122 /test says no tests were collected, then shows a runner error and never 0 failing."""
    fake = FakeLLM([]).start()
    try:
        repo = make_repo(tmp_path / "a", chat=True, llm_base_url=fake.url)
        _git_ok(repo, "rm", "tests/unit/test_calc.py")
        _git_ok(repo, "commit", "-m", "remove the only test")
        result = _run(repo, _env(tmp_path), stdin="/test\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "no tests were collected" in result.stdout, result.stdout
        assert "0 failed" not in result.stdout and "0 failing" not in result.stdout, result.stdout
    finally:
        fake.stop()

    fake = FakeLLM([]).start()
    try:
        repo = make_repo(tmp_path / "b", chat=True, llm_base_url=fake.url)
        _config(repo, "full_suite_cmd = '\"" + sys.executable + "\" -m nosuchpkg_t20'\n")
        result = _run(repo, _env(tmp_path), stdin="/test\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "test runner error (exit 1)" in result.stdout, result.stdout
        assert "No module named nosuchpkg_t20" in result.stdout, result.stdout
        assert "0 failed" not in result.stdout and "0 failing" not in result.stdout, result.stdout
    finally:
        fake.stop()


def test_tc123_baseline_remembers_failures_and_reports_new(tmp_path):
    """TC-123 /test before any change remembers the baseline; the second /test reports 1 new failure."""
    fake = FakeLLM([EDIT_SUB, "ok"]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _write(repo / "tests" / "unit" / "test_more.py", TEST_MORE_ONLY_FAIL)
        _git_ok(repo, "add", "tests/unit/test_more.py")
        _git_ok(repo, "commit", "-m", "add one failing test")
        result = _run(repo, _env(tmp_path), stdin="/test\nbreak sub\ny\n/test\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "baseline: 1 failing before you started (remembered)" in result.stdout, result.stdout
        assert "1 failing before you started, 1 new" in result.stdout, result.stdout
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "return a * b" in calc, calc
        assert len(fake.requests) == 2, len(fake.requests)
    finally:
        fake.stop()


def test_tc124_agent_fixes_failing_test_and_real_suite_passes(tmp_path):
    """TC-124 the scripted request runs tests, fixes add, reruns tests and the real suite exits 0."""
    fake = FakeLLM([RUN_TESTS, EDIT_ADD_FIX, RUN_TESTS, "fixed"]).start()
    try:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        _write(repo / "tests" / "unit" / "test_more.py", TEST_MORE_FAIL)
        _git_ok(repo, "add", "tests/unit/test_more.py")
        _git_ok(repo, "commit", "-m", "add failing and passing tests")
        env = _env(tmp_path)
        result = _run(repo, env, stdin="fix the failing test\ny\n/exit\n")
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "done: files changed 1, tests run 2" in result.stdout, result.stdout
        check = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"], cwd=repo,
            env={**env, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        assert check.returncode == 0, check.stdout + check.stderr
        assert len(fake.requests) == 4, len(fake.requests)
    finally:
        fake.stop()
