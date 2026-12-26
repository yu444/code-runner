"""UAT of UC-04 unit test generation, retry loop and regression gate."""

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
PLAN_TC53 = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false},{"path":"src/extra.py","new":false}],'
             '"CONTEXT_FILES":[],"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],'
             '"STEP_PLAN":["fix add"]}')


def _patch(path: str, search: str, replace: str) -> str:
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


CODE_V1 = _patch(
    "src/calc.py",
    "def add(a, b):\n    return a - b\n",
    "def add(a, b):\n    return a - b  # v1\n",
)

_GEN_TAIL = "    assert sub(5, 3) == 2\n"


def _gen(add_test_body: str) -> str:
    return (
        _patch(
            "tests/unit/test_calc.py",
            "from calc import sub  # noqa: E402\n",
            "from calc import add, sub  # noqa: E402\n",
        )
        + "\n"
        + _patch(
            "tests/unit/test_calc.py",
            "    assert sub(5, 3) == 2\n",
            _GEN_TAIL + "\n\ndef test_add():\n" + add_test_body,
        )
    )


GEN_ADD = _gen("    assert add(2, 3) == 5\n")
GEN_10K = _gen('    assert add(2, 3) == 5, "x" * 10000\n')
GEN_DEP = _gen("    raise ModuleNotFoundError(\"No module named 'requests'\")\n")
GEN_CALC = _gen(
    "    if add(2, 3) != 5:\n"
    "        raise ModuleNotFoundError(\"No module named 'calc'\")\n"
)
PITFALL = "Root: wrong operator -> Fix: use +"


def _retry(k: int) -> str:
    return _patch(
        "src/calc.py",
        f"    return a - b  # v{k - 1}\n",
        f"    return a - b  # v{k}\n",
    )


RETRY_2, RETRY_3, RETRY_4 = _retry(2), _retry(3), _retry(4)
FIX_V1 = _patch("src/calc.py", "    return a - b  # v1\n", "    return a + b\n")
BAD = _patch("src/calc.py", "not in the file\n", "x = 1\n")
CODE_TC53 = (
    _patch(
        "src/calc.py",
        "def add(a, b):\n    return a - b\n",
        "def add(a, b):\n    return a + b\n",
    )
    + "\n"
    + _patch("src/extra.py", "    return a * b\n", "    return a + b\n")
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


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _commit_all(repo: Path, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)


def _last_pitfall_line(repo: Path) -> str:
    path = repo / ".agent" / "pitfalls.md"
    assert path.is_file(), "pitfalls.md was not written"
    lines = path.read_text("utf-8").splitlines()
    assert lines, "pitfalls.md is empty"
    return lines[-1]


def _users(fake: FakeLLM) -> list[str]:
    return [r["messages"][1]["content"] for r in fake.requests]


def _failure_text(user: str) -> str:
    head = "## Failure (truncated)\n"
    tail = "\n\n## Editable files"
    assert head in user and tail in user, user
    return user.split(head, 1)[1].split(tail, 1)[0]


def _run_cmd(extra: tuple[str, ...] = ()) -> list[str]:
    return ["run", "--prompt", "fix add", "--skip-uat", *extra]


def test_tc05_failure_truncated_head_and_tail(tmp_path):
    """TC-05 a failing test with 10,000 characters of output sends at most 2,000 chars, head and tail."""
    with FakeLLM([VALID, CODE_V1, GEN_10K, FIX_V1, PITFALL]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        result = _run(repo, _run_cmd(("--no-baseline",)), _env(tmp_path))
        users = _users(fake)
        retries = [u for u in users
                   if "## Failure (truncated)" in u and "## Diff applied by the retry" not in u]
        assert len(retries) == 1, f"expected one retry request, got {len(retries)}"
        failure = _failure_text(retries[0])
        assert len(failure) <= 2000, len(failure)
        assert "FAILURES" in failure, failure[:300]
        assert "...[truncated]..." in failure, failure
        assert re.search(r"\d+ failed.* in \d+\.\d+s", failure), failure[-300:]
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "final squash is not implemented" not in result.stderr, result.stderr
        assert len(fake.requests) == 5, f"expected 5 requests, got {len(fake.requests)}"
        assert "wip: phase-3 unit tests passing" in _git(repo, "reflog"), _git(repo, "reflog")


def test_tc42_single_test_generation_request(tmp_path):
    """TC-42 exactly one test-generation request, built from TEST_FILES, CONTEXT and updated TARGET files."""
    with FakeLLM([VALID, CODE_V1, GEN_ADD, FIX_V1, PITFALL]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        result = _run(repo, _run_cmd(("--no-baseline",)), _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        users = _users(fake)
        gens = [u for u in users if "## Test files (editable)" in u]
        retries = [u for u in users
                   if "## Failure (truncated)" in u and "## Diff applied by the retry" not in u]
        assert len(gens) == 1, f"expected one test-generation request, got {len(gens)}"
        assert len(retries) == 1, f"expected one retry request, got {len(retries)}"
        assert len(fake.requests) == 5, f"expected 5 requests, got {len(fake.requests)}"
        gen = gens[0]
        assert "from calc import sub  # noqa: E402" in gen, gen
        assert "## Read-only files" in gen, gen
        assert "# v1" in gen, gen
        assert "wip: phase-3 unit tests passing" in _git(repo, "reflog"), _git(repo, "reflog")


def test_tc48_three_retries_then_failed_unit_tests(tmp_path):
    """TC-48 three retries then halt FAILED_UNIT_TESTS, exit 1, wip commits kept."""
    with FakeLLM([VALID, CODE_V1, GEN_ADD, RETRY_2, RETRY_3, RETRY_4]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        base = _git(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, _run_cmd(("--no-baseline",)), _env(tmp_path))
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        users = _users(fake)
        retries = [u for u in users if "## Failure (truncated)" in u]
        assert len(retries) == 3, f"expected 3 retry requests, got {len(retries)}"
        assert len(fake.requests) == 6, f"expected 6 requests, got {len(fake.requests)}"
        assert "HALT FAILED_UNIT_TESTS" in result.stdout, result.stdout
        subjects = _git(repo, "log", f"{base}..HEAD", "--format=%s")
        assert "wip: phase-2 code generation" in subjects, subjects
        assert "wip: halted FAILED_UNIT_TESTS" in subjects, subjects


def _exit_code_repo(tmp_path: Path, code: int, url: str) -> Path:
    repo = make_repo(tmp_path / "repo", llm_base_url=url)
    _write(repo / "exit_code.py", "import sys; sys.exit(int(sys.argv[1]))\n")
    _write(repo / ".agent" / "config.toml",
           f"unit_test_cmd = '\"{sys.executable}\" exit_code.py {code}'\n")
    _commit_all(repo, "add exit code config")
    return repo


def test_tc49_exit_5_failed_no_tests(tmp_path):
    """TC-49 a unit_test_cmd that exits 5 halts FAILED_NO_TESTS."""
    with FakeLLM([VALID, CODE_V1, GEN_ADD]) as fake:
        repo = _exit_code_repo(tmp_path, 5, fake.url)
        result = _run(repo, _run_cmd(("--no-baseline",)), _env(tmp_path))
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_NO_TESTS" in result.stdout, result.stdout
        assert not any("## Failure" in u for u in _users(fake)), _users(fake)
        assert _last_pitfall_line(repo) == "FAILED_NO_TESTS: exit 5 (unresolved)"


def test_tc50_runner_exit_codes_halt_failed_test_runner(tmp_path):
    """TC-50 runner exits 2, 3, 4, 9 each halt FAILED_TEST_RUNNER."""
    for code in (2, 3, 4, 9):
        with FakeLLM([VALID, CODE_V1, GEN_ADD]) as fake:
            repo = _exit_code_repo(tmp_path / f"run{code}", code, fake.url)
            result = _run(repo, _run_cmd(("--no-baseline",)), _env(tmp_path))
            assert result.returncode == 1, (code, result.returncode, result.stdout, result.stderr)
            assert "HALT FAILED_TEST_RUNNER" in result.stdout, (code, result.stdout)
            assert _last_pitfall_line(repo) == f"FAILED_TEST_RUNNER: exit {code} (unresolved)", code


def test_tc51_missing_dependency_requests(tmp_path):
    """TC-51 ModuleNotFoundError for a package not in the repo map halts FAILED_MISSING_DEPENDENCY."""
    with FakeLLM([VALID, CODE_V1, GEN_DEP]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        result = _run(repo, _run_cmd(("--no-baseline",)), _env(tmp_path))
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_MISSING_DEPENDENCY: requests" in result.stdout, result.stdout
        assert not any("## Failure" in u for u in _users(fake)), _users(fake)
        assert len(fake.requests) == 3, f"expected 3 requests, got {len(fake.requests)}"
        assert _last_pitfall_line(repo) == "FAILED_MISSING_DEPENDENCY: requests (unresolved)"


def test_tc52_module_in_repo_is_normal_retry(tmp_path):
    """TC-52 ModuleNotFoundError for a module that exists in the repo is a normal failure, not missing."""
    with FakeLLM([VALID, CODE_V1, GEN_CALC, FIX_V1, PITFALL]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        result = _run(repo, _run_cmd(("--no-baseline",)), _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "FAILED_MISSING_DEPENDENCY" not in result.stdout, result.stdout
        retries = [u for u in _users(fake)
                   if "## Failure (truncated)" in u and "## Diff applied by the retry" not in u]
        assert len(retries) == 1, f"expected one retry request, got {len(retries)}"
        assert len(fake.requests) == 5, f"expected 5 requests, got {len(fake.requests)}"
        assert "No module named 'calc'" in _failure_text(retries[0]), retries[0]
        assert "wip: phase-3 unit tests passing" in _git(repo, "reflog"), _git(repo, "reflog")


def test_tc53_regression_new_failure(tmp_path):
    """TC-53 a model fix that breaks another test halts FAILED_REGRESSION, no fix request."""
    with FakeLLM([PLAN_TC53, CODE_TC53, GEN_ADD]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        _write(repo / "src" / "extra.py", "def mul(a, b):\n    return a * b\n")
        _write(repo / "tests" / "unit" / "test_other.py", (
            "import sys\n"
            "from pathlib import Path\n\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[2] / \"src\"))\n\n"
            "from extra import mul  # noqa: E402\n\n\n"
            "def test_other():\n"
            "    assert mul(2, 3) == 6\n"
        ))
        _commit_all(repo, "add extra module and test")
        base = _git(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, _run_cmd(), _env(tmp_path))
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_REGRESSION" in result.stdout, result.stdout
        assert "test_other.py::test_other" in result.stdout, result.stdout
        assert "wip: phase-2 code generation" in _git(repo, "log", f"{base}..HEAD", "--format=%s")
        assert len(fake.requests) == 3, f"expected 3 requests, got {len(fake.requests)}"
        assert _last_pitfall_line(repo).endswith("test_other.py::test_other (unresolved)"), \
            _last_pitfall_line(repo)


def test_tc55_patches_fail_twice_in_retry(tmp_path):
    """TC-55 two rejected retry patches halt FAILED_PATCH."""
    with FakeLLM([VALID, CODE_V1, GEN_ADD, BAD, BAD]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        result = _run(repo, _run_cmd(("--no-baseline",)), _env(tmp_path))
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_PATCH" in result.stdout, result.stdout
        users = _users(fake)
        assert sum("## Failure (truncated)" in u for u in users) == 1, users
        assert sum("## Rejected patch" in u for u in users) == 1, users
        assert len(fake.requests) == 5, f"expected 5 requests, got {len(fake.requests)}"
        assert _last_pitfall_line(repo) == "FAILED_PATCH: src/calc.py (unresolved)"


def test_tc77_halt_commits_uncommitted_edits(tmp_path):
    """TC-77 halted run commits wip: halted FAILED_UNIT_TESTS with the last edit, names the status."""
    with FakeLLM([VALID, CODE_V1, GEN_ADD, RETRY_2, RETRY_3, RETRY_4]) as fake:
        repo = make_repo(tmp_path / "repo", llm_base_url=fake.url)
        result = _run(repo, _run_cmd(("--no-baseline",)), _env(tmp_path))
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert _git(repo, "log", "-1", "--format=%s").strip() == "wip: halted FAILED_UNIT_TESTS"
        shown = _git(repo, "show", "HEAD", "--", "src/calc.py")
        assert "# v4" in shown, shown
        status = _git(repo, "status", "--porcelain", "--", "src", "tests")
        assert status == "", f"working tree changed under src/tests: {status!r}"
        line = _last_pitfall_line(repo)
        assert line.startswith("FAILED_UNIT_TESTS: "), line
        assert line.endswith("test_calc.py::test_add (unresolved)"), line
        branch = _git(repo, "branch", "--show-current").strip()
        assert f"branch: {branch}" in result.stdout, result.stdout
        assert "next: inspect the branch (git log " in result.stdout, result.stdout
        assert "code-runner abort" in result.stdout, result.stdout
