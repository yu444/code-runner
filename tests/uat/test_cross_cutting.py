"""UAT of cross-cutting rules: stateless calls, budget, secrets, hooks, refusals, packaging."""

import csv
import importlib.metadata
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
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
WRAP_SOURCE = (
    "import json\n"
    "import os\n"
    "import subprocess\n"
    "import sys\n\n"
    "log = os.environ.get('T14_CMD_LOG')\n"
    "if log:\n"
    "    with open(log, 'a', encoding='utf-8', newline='\\n') as f:\n"
    "        f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    "raise SystemExit(subprocess.run([sys.executable, *sys.argv[1:]]).returncode)\n"
)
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


def _env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ENV_KEYS and not k.upper().startswith(CLEAR_PREFIXES)
    }
    env.pop("PYTEST_ADDOPTS", None)
    env.update({
        "FORCE_COLOR": "0",
        "NO_COLOR": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    })
    if extra:
        env.update(extra)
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


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _repo(tmp_path: Path, name: str, url: str,
          files: dict[str, str] | None = None) -> Path:
    repo = make_repo(tmp_path / name, llm_base_url=url)
    _write(repo / ".gitignore", ".env\n__pycache__/\n.pytest_cache/\n")
    if files:
        for rel, text in files.items():
            _write(repo / rel, text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "arrange")
    return repo


def _archived(repo: Path) -> Path:
    root = repo / ".agent_run" / "archive"
    folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.endswith(".tmp"))
    assert folders, f"no archive folder in {root}"
    return folders[-1]


def _last_pitfall_line(repo: Path) -> str:
    path = repo / ".agent" / "pitfalls.md"
    assert path.is_file(), "pitfalls.md was not written"
    lines = path.read_text("utf-8").splitlines()
    assert lines, "pitfalls.md is empty"
    return lines[-1]


def _one_error_line(result: subprocess.CompletedProcess[str]) -> str:
    lines = [line for line in result.stderr.splitlines() if line.strip()]
    assert len(lines) == 1, f"stderr must be one line, got: {result.stderr!r}"
    assert lines[0].startswith("error: "), f"unexpected error line: {lines[0]!r}"
    return lines[0]


def _snapshot(repo: Path) -> tuple[bytes | None, list[str]]:
    pitfalls = repo / ".agent" / "pitfalls.md"
    return (
        pitfalls.read_bytes() if pitfalls.exists() else None,
        sorted(_git(repo, "log", "--all", "--format=%H %s").splitlines()),
    )


def _seed_repo(tmp_path: Path, name: str, url: str = "http://127.0.0.1:9/v1") -> Path:
    return _repo(tmp_path, name, url, {".agent/pitfalls.md": "existing pitfall line\n"})


def _commit(repo: Path, *paths: str) -> None:
    _git(repo, "add", *paths)
    _git(repo, "commit", "-m", "test setup")


def _without_key(text: str, key: str) -> str:
    lines = [line for line in text.splitlines() if not line.startswith(key + "=")]
    return "\n".join(lines) + "\n"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_tc01_stateless_prompts_and_models(tmp_path):
    """TC-01 every request has system and user only, no tools; planner and coder models."""
    with FakeLLM(HAPPY) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert len(fake.requests) == 3, len(fake.requests)
        for index, request in enumerate(fake.requests):
            roles = [m["role"] for m in request["messages"]]
            assert roles == ["system", "user"], (index, roles)
            assert "tools" not in request and "functions" not in request, (index, list(request))
        assert fake.requests[0]["model"].endswith("fake-planner"), fake.requests[0]["model"]
        for request in fake.requests[1:]:
            assert request["model"].endswith("fake-coder"), request["model"]


def test_tc02_token_ceiling_halts_before_first_send(tmp_path):
    """TC-02 --max-tokens 2000 halts plan tokens with no request sent and no log data row."""
    with FakeLLM(HAPPY) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(
            repo, ["run", "--prompt", "fix add", "--skip-uat", "--max-tokens", "2000"],
            _env(tmp_path),
        )
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT BUDGET_EXCEEDED: plan tokens" in result.stdout, result.stdout
        branch = _git(repo, "branch", "--show-current").strip()
        assert branch.startswith("agent/"), branch
        assert branch in result.stdout, result.stdout
        assert len(fake.requests) == 0, fake.requests
        assert _last_pitfall_line(repo) == "BUDGET_EXCEEDED: plan tokens (unresolved)"
        log = repo / ".agent_run" / "run_log.csv"
        rows = []
        if log.is_file():
            with open(log, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        assert rows == [], rows
        total = sum(int(r["prompt_tokens"]) + int(r["completion_tokens"]) for r in rows)
        assert total <= 2000, total


def test_tc04_unknown_price_warns_and_token_ceiling_still_applies(tmp_path):
    """TC-04 unknown price completes with one warning; second run halts on the coder call."""
    env = _env(tmp_path)
    with FakeLLM(HAPPY) as fake:
        repo = _repo(tmp_path, "repo1", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], env)
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        warnings = [line for line in result.stderr.splitlines() if "no price for model" in line]
        assert len(warnings) == 1, result.stderr
        meta = json.loads((_archived(repo) / "run_meta.json").read_text("utf-8"))
        assert meta["total_cost_usd"] is None, meta["total_cost_usd"]
        assert "total USD | unknown" in result.stdout, result.stdout

    with FakeLLM(HAPPY) as fake:
        repo = _repo(tmp_path, "repo2", fake.url)
        result = _run(
            repo, ["run", "--prompt", "fix add", "--skip-uat", "--max-tokens", "2500"], env,
        )
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT BUDGET_EXCEEDED: code tokens" in result.stdout, result.stdout
        models = [r["model"] for r in fake.requests]
        assert len(models) == 1 and models[0].endswith("fake-planner"), models
        assert _last_pitfall_line(repo) == "BUDGET_EXCEEDED: code tokens (unresolved)"


def test_tc07_no_model_proposed_command_runs(tmp_path):
    """TC-07 only configured test commands run; run:/fenced shell lines in an answer are ignored."""
    repo_dir = tmp_path / "repo"
    python = Path(sys.executable).as_posix()
    wrap = (repo_dir / "wrap.py").as_posix()
    unit_cmd = f'"{python}" "{wrap}" -m pytest -q'
    full_cmd = f'"{python}" "{wrap}" -m pytest -q tests/unit'
    config = "\n".join([
        f"unit_test_cmd = {json.dumps(unit_cmd)}",
        f"full_suite_cmd = {json.dumps(full_cmd)}",
    ]) + "\n"
    coder = FIX_OK + "\nrun: touch pwned.txt\n\n```sh\ntouch pwned.txt\n```\n"
    log_path = tmp_path / "cmd_log.jsonl"
    env = _env(tmp_path, {"T14_CMD_LOG": str(log_path)})
    with FakeLLM([PLAN_OK, coder, TESTS_OK]) as fake:
        repo = _repo(tmp_path, "repo", fake.url, {
            "wrap.py": WRAP_SOURCE,
            ".agent/config.toml": config,
        })
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], env)
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert not list(repo.rglob("pwned.txt")), "pwned.txt exists in the repo"
        assert not list(tmp_path.rglob("pwned.txt")), "pwned.txt exists under tmp_path"
        assert log_path.is_file(), "the wrapper test command was never started"
        text = log_path.read_text("utf-8")
        lines = [line for line in text.splitlines() if line.strip()]
        assert len(lines) >= 3, lines
        argvs = [json.loads(line) for line in lines]
        assert all(argv[:2] == ["-m", "pytest"] for argv in argvs), argvs
        assert any("tests/unit/test_calc.py" in argv for argv in argvs), argvs
        assert "touch" not in text, text


def test_tc08_secrets_and_env_values_never_reach_the_model(tmp_path):
    """TC-08 secrets.json, server.pem and .env values appear in no message content."""
    with FakeLLM(HAPPY) as fake:
        repo = _repo(tmp_path, "repo", fake.url, {
            "secrets.json": '{"k": "SECRET-MARKER"}\n',
            "keys/server.pem": "SECRET-MARKER\n",
        })
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        contents = []
        for request in fake.requests:
            for message in request.get("messages", []):
                contents.append(str(message.get("content", "")))
        joined = "\n".join(contents)
        forbidden = [
            "SECRET-MARKER", "secrets.json", "server.pem", "sk-fake", fake.url,
            "openai/fake-planner", "openai/fake-coder",
        ]
        for item in forbidden:
            assert item not in joined, f"{item!r} leaked into message content"
        planner_user = fake.requests[0]["messages"][1]["content"]
        assert ".env" not in planner_user, planner_user


def test_tc10_wip_checkpoints_bypass_hook_squash_does_not(tmp_path):
    """TC-10 failing pre-commit hook halts the squash; wip checkpoints bypassed it; changes staged."""
    with FakeLLM(HAPPY) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        hook = repo / ".git" / "hooks" / "pre-commit"
        _write(hook, "#!/bin/sh\nexit 1\n")
        if os.name != "nt":
            os.chmod(hook, 0o755)
        base = _git(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_COMMIT_HOOK: feat: fix add" in result.stdout, result.stdout
        meta = json.loads(
            (repo / ".agent_run" / "run_meta.json").read_text("utf-8")
        )
        branch = meta["branch_name"]
        assert branch.startswith("agent/"), branch
        assert f"branch: {branch}" in result.stdout, result.stdout
        assert "code-runner abort" in result.stdout, result.stdout
        assert _last_pitfall_line(repo) == "FAILED_COMMIT_HOOK: feat: fix add (unresolved)"
        reflog = _git(repo, "reflog", branch)
        assert "wip: phase-2 code generation" in reflog, reflog
        assert "wip: phase-3 unit tests passing" in reflog, reflog
        assert _git(repo, "rev-parse", "HEAD").strip() == meta["base_commit_sha"]
        staged = _git(repo, "diff", "--cached", "--name-only").splitlines()
        assert "src/calc.py" in staged, staged
        subjects = _git(repo, "log", "--format=%s").splitlines()
        assert not any("wip: halted" in s for s in subjects), subjects
        assert subjects and base == meta["base_commit_sha"]


def test_tc83_cli_tree_and_repo_refusals_change_nothing(tmp_path):
    """TC-83 argument, dirty-tree and not-a-repo refusals exit 2 with identical snapshots."""
    env = _env(tmp_path)
    repo = _seed_repo(tmp_path, "refusals")
    spec = tmp_path / "spec.md"
    _write(spec, "fix add\n")
    spec_dir = tmp_path / "specdir"
    spec_dir.mkdir()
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
        before = _snapshot(repo)
        result = _run(repo, args, env)
        assert result.returncode == 2, f"{args}: {result.returncode} {result.stderr!r}"
        line = _one_error_line(result)
        assert needle in line.lower(), f"{args}: {line!r} does not name {needle}"
        assert _snapshot(repo) == before, f"{args} changed state"

    dirty = _seed_repo(tmp_path, "dirty")
    with open(dirty / "src" / "calc.py", "a", encoding="utf-8", newline="\n") as f:
        f.write("# changed\n")
    before = _snapshot(dirty)
    result = _run(dirty, ["run", "--prompt", "x", "--skip-uat"], env)
    assert result.returncode == 2, f"{result.returncode} {result.stderr!r}"
    assert "dirty" in _one_error_line(result).lower()
    assert _snapshot(dirty) == before

    untracked = _seed_repo(tmp_path, "untracked")
    _write(untracked / "notes.txt", "notes\n")
    before = _snapshot(untracked)
    result = _run(untracked, ["run", "--prompt", "x", "--skip-uat"], env)
    assert result.returncode == 2, f"{result.returncode} {result.stderr!r}"
    assert "dirty" in _one_error_line(result).lower()
    assert _snapshot(untracked) == before

    source = make_repo(tmp_path / "source")
    folder = tmp_path / "notrepo"
    folder.mkdir()
    shutil.copyfile(source / ".env", folder / ".env")
    listing_before = sorted(p.name for p in folder.iterdir())
    result = _run(folder, ["run", "--prompt", "x", "--skip-uat"], env)
    assert result.returncode == 2, f"{result.returncode} {result.stderr!r}"
    assert "not a git repository" in _one_error_line(result)
    assert sorted(p.name for p in folder.iterdir()) == listing_before


def test_tc83_precondition_errors_change_nothing(tmp_path):
    """TC-83 every precondition error of case 13 exits 2 naming the item and changes nothing."""
    env = _env(tmp_path)

    def check_fail(name: str, setup, args: list[str], needle: str) -> None:
        repo = _seed_repo(tmp_path, name)
        setup(repo)
        before = _snapshot(repo)
        result = _run(repo, args, env)
        assert result.returncode == 2, f"{name}: {result.returncode} {result.stderr!r}"
        line = _one_error_line(result)
        assert needle in line, f"{name}: {line!r} does not contain {needle!r}"
        assert _snapshot(repo) == before, f"{name} changed state"

    skip = ["run", "--prompt", "x", "--skip-uat"]

    def missing_env(repo: Path) -> None:
        (repo / ".env").unlink()

    def env_not_ignored(repo: Path) -> None:
        _write(repo / ".gitignore", "")
        _commit(repo, ".gitignore")

    def missing_key(key: str):
        def setup(repo: Path) -> None:
            text = (repo / ".env").read_text("utf-8")
            _write(repo / ".env", _without_key(text, key))
        return setup

    def invalid_config(repo: Path) -> None:
        _write(repo / ".agent" / "config.toml", "port = ")
        _commit(repo, ".agent/config.toml")

    def missing_uat_key(key: str):
        def setup(repo: Path) -> None:
            text = "\n".join(line for k, line in FULL_CFG.items() if k != key) + "\n"
            _write(repo / ".agent" / "config.toml", text)
            _commit(repo, ".agent/config.toml")
        return setup

    def no_runner(repo: Path) -> None:
        _git(repo, "rm", "requirements.txt")
        _git(repo, "commit", "-m", "drop runner marker")

    check_fail("c1", missing_env, skip, ".env file is missing")
    check_fail("c2", env_not_ignored, skip, ".env is not git-ignored")
    check_fail("c3", missing_key("PLANNER_MODEL"), skip, "PLANNER_MODEL")
    check_fail("c4", missing_key("CODER_MODEL"), skip, "CODER_MODEL")
    check_fail("c5", missing_key("OPENAI_API_KEY"), skip, "API key missing: OPENAI_API_KEY")
    check_fail("c6", invalid_config, skip, "invalid .agent/config.toml")
    for index, key in enumerate(FULL_CFG, start=1):
        check_fail(f"c7_{index}", missing_uat_key(key), ["run", "--prompt", "x"], key)
    check_fail("c8", no_runner, skip, "no test runner detected")


def test_tc83_run_in_progress_and_port_in_use_change_nothing(tmp_path):
    """TC-83 case 18 and case 60 refusals change no pitfalls line and add no commit."""
    env = _env(tmp_path)
    repo = _seed_repo(tmp_path, "inprogress")
    _git(repo, "checkout", "-b", "agent/x")
    before = _snapshot(repo)
    result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], env)
    assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
    assert "RUN_IN_PROGRESS" in result.stdout, result.stdout
    assert _snapshot(repo) == before

    port_env = os.environ.get("PORT")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", int(port_env) if port_env else 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        with FakeLLM(HAPPY) as fake:
            python = Path(sys.executable).as_posix()
            server_cmd = f'"{python}" -c pass'
            config = "\n".join([
                f"server_start_cmd = {json.dumps(server_cmd)}",
                f"health_url = {json.dumps(f'http://127.0.0.1:{port}/health')}",
                f"port = {port}",
            ]) + "\n"
            repo60 = _repo(tmp_path, "portinuse", fake.url, {
                ".agent/pitfalls.md": "existing pitfall line\n",
                ".agent/config.toml": config,
            })
            pitfalls = repo60 / ".agent" / "pitfalls.md"
            before_bytes = pitfalls.read_bytes()
            result = _run(repo60, ["run", "--prompt", "fix add"], env)
            assert result.returncode == 1, (
                f"{result.returncode} {result.stdout!r} {result.stderr!r}"
            )
            expected = f"HALT PORT_IN_USE: port {port} is already in use"
            assert expected in result.stdout, result.stdout
            assert pitfalls.read_bytes() == before_bytes
            subjects = _git(repo60, "log", "--format=%s").splitlines()
            assert subjects and subjects[0] == "wip: phase-3 unit tests passing", subjects
            assert not any("wip: halted" in s for s in subjects), subjects
    finally:
        sock.close()


def test_tc84_console_script_works_from_outside_the_repo(tmp_path):
    """TC-84 installed console script prints usage and abort exits 0 from outside the repo."""
    repo_root = Path(__file__).resolve().parents[2]
    script = Path(_console_script()).resolve()
    assert (repo_root / "code_runner").resolve() not in script.parents, script
    assert importlib.metadata.distribution("code-runner") is not None
    outside = tmp_path / "outside"
    outside.mkdir()
    env = _env(tmp_path)
    env.pop("PYTHONPATH", None)
    helped = _run(outside, ["--help"], env)
    assert helped.returncode == 0, f"{helped.returncode} {helped.stdout!r} {helped.stderr!r}"
    assert "usage" in helped.stdout.lower(), helped.stdout
    assert "code-runner" in helped.stdout, helped.stdout
    aborted = _run(outside, ["abort"], env)
    assert aborted.returncode == 0, f"{aborted.returncode} {aborted.stdout!r} {aborted.stderr!r}"
    assert list(outside.iterdir()) == [], list(outside.iterdir())
