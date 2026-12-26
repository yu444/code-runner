"""UAT of completed UC-05 runs: the real UAT phase, server lifecycle and cleanup."""

import json
import os
import shutil
import socket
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
CONFTEST = 'pytest_plugins = ["code_runner.uat_plugin"]\n'
PITFALL = "Check the operator before patching."

HOME_PAGE = (
    "import os\n\n\n"
    "def test_home(page):\n"
    "    page.goto(os.environ[\"UAT_BASE_URL\"] + \"/\")\n"
    "    assert \"Sample app\" in page.content()\n"
)

UAT_RAN_PAGE = (
    "import os\n"
    "from pathlib import Path\n\n\n"
    "def test_home(page):\n"
    "    Path(os.environ[\"T15_UAT_RAN\"]).write_text(\"ran\", encoding=\"utf-8\")\n"
    "    page.goto(os.environ[\"UAT_BASE_URL\"] + \"/\")\n"
    "    assert \"Sample app\" in page.content()\n"
)

TC62_PAGE = (
    "import os\n"
    "from pathlib import Path\n\n\n"
    "def test_home(page):\n"
    "    marker = Path(os.environ[\"T15_MARKER\"])\n"
    "    page.goto(os.environ[\"UAT_BASE_URL\"] + \"/\")\n"
    "    assert \"Sample app\" in page.content()\n"
    "    if not marker.exists():\n"
    "        marker.write_text(\"first\", encoding=\"utf-8\")\n"
    "        page.evaluate(\"console.error('FIRST-ATTEMPT')\")\n"
)

SLEEP_PAGE = (
    "import os\n"
    "import time\n\n\n"
    "def test_home(page):\n"
    "    page.goto(os.environ[\"UAT_BASE_URL\"] + \"/\")\n"
    "    assert \"Sample app\" in page.content()\n"
    "    time.sleep(3)\n"
)

FAIL_PAGE = (
    "import os\n\n\n"
    "def test_home_shows_missing_text(page):\n"
    "    page.goto(os.environ[\"UAT_BASE_URL\"] + \"/\")\n"
    "    assert \"text the app never shows\" in page.content()\n"
)

SESSION_CONFTEST = (
    "import json\n"
    "import os\n\n\n"
    "def pytest_collection_finish(session):\n"
    "    path = os.environ.get(\"T15_SESSION_LOG\")\n"
    "    if not path:\n"
    "        return\n"
    "    data = {\"args\": list(session.config.invocation_params.args),\n"
    "            \"items\": [item.nodeid for item in session.items]}\n"
    "    with open(path, \"a\", encoding=\"utf-8\", newline=\"\\n\") as f:\n"
    "        f.write(json.dumps(data) + \"\\n\")\n"
)

SERVER_SOURCE = '''import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = (
    b"<!doctype html><html><head><title>Sample</title></head>"
    b"<body><h1>Sample app</h1></body></html>"
)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            code, body, ctype = 200, b"ok", "text/plain"
        elif self.path == "/":
            code, body, ctype = 200, PAGE, "text/html"
        else:
            code, body, ctype = 404, b"not found", "text/plain"
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def write_pid(path):
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8", newline="\\n") as f:
            f.write(str(os.getpid()) + "\\n")


def serve(port, pid_file):
    write_pid(pid_file)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def arg_value(args, name):
    if name in args:
        return args[args.index(name) + 1]
    return None


def main():
    mode = sys.argv[1]
    if mode == "parent":
        port, child_port = int(sys.argv[2]), int(sys.argv[3])
        rest = sys.argv[4:]
        pid_file = arg_value(rest, "--pid-file")
        child_pid_file = arg_value(rest, "--child-pid-file")
        write_pid(pid_file)
        subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "child", str(child_port),
             "--pid-file", child_pid_file],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        serve(port, None)
    else:
        port = int(sys.argv[2])
        pid_file = arg_value(sys.argv[3:], "--pid-file")
        serve(port, pid_file)


if __name__ == "__main__":
    main()
'''


def _patch(path: str, search: str, replace: str) -> str:
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


CODE_OK = _patch(
    "src/calc.py",
    "def add(a, b):\n    return a - b\n",
    "def add(a, b):\n    return a + b\n",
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
FIX1 = _patch("src/calc.py", "    return a + b\n", "    return a + b  # uat1\n")
FIX2 = _patch("src/calc.py", "    return a + b  # uat1\n", "    return a + b  # uat2\n")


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


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _server_script(tmp_path: Path) -> Path:
    script = tmp_path / "uc05_server.py"
    _write(script, SERVER_SOURCE)
    return script


def _server_cmd(script: Path, port: int, pid_file: Path, *, mode: str = "single",
                child_port: int | None = None, child_pid_file: Path | None = None) -> str:
    python = Path(sys.executable).as_posix()
    parts = [f'"{python}"', f'"{script.as_posix()}"']
    if mode == "parent":
        assert child_port is not None and child_pid_file is not None
        parts += [
            "parent", str(port), str(child_port),
            "--pid-file", f'"{pid_file.as_posix()}"',
            "--child-pid-file", f'"{child_pid_file.as_posix()}"',
        ]
    else:
        parts += ["single", str(port), "--pid-file", f'"{pid_file.as_posix()}"']
    return " ".join(parts)


def _config_toml(port: int, server_start_cmd: str, health_url: str | None = None,
                 health_timeout_s: int | None = None) -> str:
    lines = [
        f"server_start_cmd = {json.dumps(server_start_cmd)}",
        f"health_url = {json.dumps(health_url or f'http://127.0.0.1:{port}/health')}",
        f"port = {port}",
    ]
    if health_timeout_s is not None:
        lines.append(f"health_timeout_s = {health_timeout_s}")
    return "\n".join(lines) + "\n"


def _setup_repo(work: Path, name: str, url: str, config: str,
                uat_files: dict[str, str] | None) -> Path:
    repo = make_repo(work / name, llm_base_url=url)
    _write(repo / ".gitignore", ".env\n__pycache__/\n.pytest_cache/\n")
    _write(repo / ".agent" / "config.toml", config)
    if uat_files:
        for rel, text in uat_files.items():
            _write(repo / rel, text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "arrange")
    return repo


def _alive(pid: int) -> bool:
    if os.name == "nt":
        cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
               f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').ProcessId"]
    else:
        cmd = ["ps", "-o", "pid=", "-p", str(pid)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    return bool(res.stdout.strip())


def _wait_dead(pids: list[int], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(_alive(p) for p in pids):
            return True
        time.sleep(0.1)
    return not any(_alive(p) for p in pids)


def _pids(path: Path) -> list[int]:
    if not path.is_file():
        return []
    return [int(line.strip()) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _tail(path: Path, limit: int = 3000) -> str:
    try:
        text = path.read_text("utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:]


def _archived(repo: Path) -> Path:
    root = repo / ".agent_run" / "archive"
    folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.endswith(".tmp"))
    assert folders, f"no archive folder in {root}"
    return folders[-1]


def _sessions(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _poll_meta_pid(repo: Path, proc: subprocess.Popen, log_path: Path,
                    timeout: float = 40.0) -> int:
    deadline = time.monotonic() + timeout
    meta_path = repo / ".agent_run" / "run_meta.json"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"code-runner exited early ({proc.returncode}):\n{_tail(log_path)}")
        try:
            meta = json.loads(meta_path.read_text("utf-8"))
        except (OSError, ValueError):
            meta = None
        if isinstance(meta, dict):
            pid = meta.get("server_pid")
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
                return pid
        time.sleep(0.1)
    raise AssertionError(f"server_pid was not recorded in time:\n{_tail(log_path)}")


def _session_kind(session: dict) -> str:
    args = session["args"]
    if any("--ignore=tests/uat" in a for a in args):
        return "full"
    if args and args[0] == "tests/unit/test_calc.py":
        return "targeted"
    return "other"


def test_tc56_uat_passes_and_server_is_gone(tmp_path):
    """TC-56 a passing UAT phase prints uat: passing (0 retries), squashes and leaves no server."""
    script = _server_script(tmp_path)
    port = _free_port()
    pid_file = tmp_path / "server.pid"
    cmd = _server_cmd(script, port, pid_file)
    with FakeLLM([VALID, CODE_OK, GEN_ADD]) as fake:
        repo = _setup_repo(tmp_path, "repo", fake.url, _config_toml(port, cmd), {
            "tests/uat/conftest.py": CONFTEST,
            "tests/uat/test_home.py": HOME_PAGE,
        })
        env = _env(tmp_path, {"UAT_BASE_URL": f"http://127.0.0.1:{port}"})
        result = _run(repo, ["run", "--prompt", "fix add"], env)
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "uat: passing (0 retries)" in result.stdout, result.stdout
        assert "squash: feat: fix add" in result.stdout, result.stdout
        assert result.stdout.index("uat: passing (0 retries)") < result.stdout.index(
            "squash: feat: fix add"
        ), result.stdout
        pids = _pids(pid_file)
        assert len(pids) == 1, pids
        assert _wait_dead(pids), f"server pid still alive: {pids}"


def test_tc57_skip_uat_starts_no_server_and_runs_no_uat(tmp_path):
    """TC-57 --skip-uat prints skipped, starts no server and never runs the UAT command."""
    script = _server_script(tmp_path)
    port = _free_port()
    pid_file = tmp_path / "server.pid"
    marker = tmp_path / "uat_ran.txt"
    cmd = _server_cmd(script, port, pid_file)
    with FakeLLM([VALID, CODE_OK, GEN_ADD]) as fake:
        repo = _setup_repo(tmp_path, "repo", fake.url, _config_toml(port, cmd), {
            "tests/uat/conftest.py": CONFTEST,
            "tests/uat/test_home.py": UAT_RAN_PAGE,
        })
        env = _env(tmp_path, {
            "UAT_BASE_URL": f"http://127.0.0.1:{port}",
            "T15_UAT_RAN": str(marker),
        })
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], env)
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        out = result.stdout
        assert "uat: skipped (--skip-uat)" in out, out
        assert out.index("uat: skipped (--skip-uat)") < out.index("squash:"), out
        assert out.index("squash:") < out.index("archive:"), out
        assert not pid_file.exists(), "the server must not have been started"
        assert not marker.exists(), "the UAT command must not have run"


def test_tc62_one_uat_fix_restarts_server_and_reruns_unit_tests(tmp_path):
    """TC-62 one UAT retry sends the failure and log, reruns unit tests, restarts and passes."""
    script = _server_script(tmp_path)
    port = _free_port()
    pid_file = tmp_path / "server.pid"
    marker = tmp_path / "first_marker.txt"
    sessions = tmp_path / "sessions.jsonl"
    cmd = _server_cmd(script, port, pid_file)
    answers = [VALID, CODE_OK, GEN_ADD, FIX1, PITFALL]
    with FakeLLM(answers) as fake:
        repo = _setup_repo(tmp_path, "repo", fake.url, _config_toml(port, cmd), {
            "tests/uat/conftest.py": CONFTEST,
            "tests/uat/test_home.py": TC62_PAGE,
            "tests/unit/conftest.py": SESSION_CONFTEST,
        })
        env = _env(tmp_path, {
            "UAT_BASE_URL": f"http://127.0.0.1:{port}",
            "T15_MARKER": str(marker),
            "T15_SESSION_LOG": str(sessions),
        })
        result = _run(repo, ["run", "--prompt", "fix add"], env)
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "uat: passing (1 retries)" in result.stdout, result.stdout
        users = [
            r["messages"][1]["content"] for r in fake.requests
            if len(r.get("messages", [])) > 1
        ]
        uat_requests = [u for u in users if "## UAT failure" in u]
        assert len(uat_requests) == 1, len(uat_requests)
        user = uat_requests[0]
        assert "FIRST-ATTEMPT" in user and "test_home" in user, user
        lowered = user.lower()
        for tag in ("<html", "<!doctype", "<body"):
            assert tag not in lowered, f"{tag} found in the UAT fix request"
        assert len([u for u in users if "## Test files (editable)" in u]) == 1, users
        logged = _sessions(sessions)
        assert [_session_kind(s) for s in logged] == [
            "full", "targeted", "full", "targeted", "full",
        ], logged
        pids = _pids(pid_file)
        assert len(pids) == 2 and len(set(pids)) == 2, pids
        assert _wait_dead(pids), f"server pids still alive: {pids}"
        errors_file = _archived(repo) / "uat_errors.log"
        assert errors_file.is_file(), list(_archived(repo).iterdir())
        assert "FIRST-ATTEMPT" not in errors_file.read_text("utf-8")
        reflog = _git(repo, "reflog", "--format=%gs").splitlines()
        assert "commit: wip: phase-4 uat passing" in reflog, reflog


def test_tc66_parent_and_child_servers_are_killed(tmp_path):
    """TC-66 parent and child server processes are dead after a passed run and a FAILED_UAT halt."""
    script = _server_script(tmp_path)
    port = _free_port()
    child_port = _free_port()
    while child_port == port:
        child_port = _free_port()
    parent_pid = tmp_path / "r1_parent.pid"
    child_pid = tmp_path / "r1_child.pid"
    cmd = _server_cmd(
        script, port, parent_pid, mode="parent",
        child_port=child_port, child_pid_file=child_pid,
    )
    config = _config_toml(
        child_port, cmd, health_url=f"http://127.0.0.1:{child_port}/health", health_timeout_s=10,
    )
    with FakeLLM([VALID, CODE_OK, GEN_ADD]) as fake:
        repo = _setup_repo(tmp_path / "case1", "repo", fake.url, config, {
            "tests/uat/conftest.py": CONFTEST,
            "tests/uat/test_home.py": HOME_PAGE,
        })
        env = _env(tmp_path, {"UAT_BASE_URL": f"http://127.0.0.1:{child_port}"})
        result = _run(repo, ["run", "--prompt", "fix add"], env)
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        pids = _pids(parent_pid) + _pids(child_pid)
        assert len(_pids(parent_pid)) == 1 and len(_pids(child_pid)) == 1, pids
        assert _wait_dead(pids), f"server tree still alive: {pids}"

    port2 = _free_port()
    child_port2 = _free_port()
    while child_port2 in (port2, port):
        child_port2 = _free_port()
    parent_pid2 = tmp_path / "r2_parent.pid"
    child_pid2 = tmp_path / "r2_child.pid"
    cmd2 = _server_cmd(
        script, port2, parent_pid2, mode="parent",
        child_port=child_port2, child_pid_file=child_pid2,
    )
    config2 = _config_toml(
        child_port2, cmd2, health_url=f"http://127.0.0.1:{child_port2}/health",
        health_timeout_s=10,
    )
    answers2 = [VALID, CODE_OK, GEN_ADD, FIX1, FIX2]
    with FakeLLM(answers2) as fake2:
        repo2 = _setup_repo(tmp_path / "case2", "repo", fake2.url, config2, {
            "tests/uat/conftest.py": CONFTEST,
            "tests/uat/test_home.py": FAIL_PAGE,
        })
        env2 = _env(tmp_path, {"UAT_BASE_URL": f"http://127.0.0.1:{child_port2}"})
        result2 = _run(repo2, ["run", "--prompt", "fix add"], env2)
        assert result2.returncode == 1, (
            f"{result2.returncode} {result2.stdout!r} {result2.stderr!r}"
        )
        assert "HALT FAILED_UAT" in result2.stdout, result2.stdout
        pids2 = _pids(parent_pid2) + _pids(child_pid2)
        assert _pids(parent_pid2) and _pids(child_pid2), pids2
        assert _wait_dead(pids2), f"server tree still alive: {pids2}"


def test_tc68_server_pid_is_set_while_running_and_null_after_cleanup(tmp_path):
    """TC-68 run_meta.json carries server_pid during the UAT phase and null in the archive."""
    script = _server_script(tmp_path)
    port = _free_port()
    pid_file = tmp_path / "server.pid"
    cmd = _server_cmd(script, port, pid_file)
    with FakeLLM([VALID, CODE_OK, GEN_ADD]) as fake:
        repo = _setup_repo(tmp_path, "repo", fake.url, _config_toml(port, cmd), {
            "tests/uat/conftest.py": CONFTEST,
            "tests/uat/test_home.py": SLEEP_PAGE,
        })
        env = _env(tmp_path, {"UAT_BASE_URL": f"http://127.0.0.1:{port}"})
        log_path = tmp_path / "run.log"
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [_console_script(), "run", "--prompt", "fix add"],
                cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                pid = _poll_meta_pid(repo, proc, log_path)
                assert isinstance(pid, int) and not isinstance(pid, bool) and pid > 0, pid
                assert proc.poll() is None, "code-runner exited before server_pid was observed"
                code = proc.wait(timeout=180)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        assert code == 0, f"{code}\n{_tail(log_path)}"
        meta = json.loads((_archived(repo) / "run_meta.json").read_text("utf-8"))
        assert meta["server_pid"] is None, meta["server_pid"]
