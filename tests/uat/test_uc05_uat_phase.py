"""UAT of UC-05 UAT phase, server lifecycle and orphan recovery."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")
VALID = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
         '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}')
CONFTEST = 'pytest_plugins = ["code_runner.uat_plugin"]\n'

FAIL_PAGE = (
    "import os\n\n\n"
    "def test_home_shows_missing_text(page):\n"
    "    page.goto(os.environ[\"UAT_BASE_URL\"] + \"/\")\n"
    "    assert \"text the app never shows\" in page.content()\n"
)

SLEEP_PAGE = (
    "import os\n"
    "import time\n"
    "from pathlib import Path\n\n\n"
    "def test_sleeps():\n"
    "    Path(os.environ[\"UAT_STARTED\"]).write_text(str(os.getpid()), encoding=\"utf-8\")\n"
    "    time.sleep(60)\n"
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
BAD1 = _patch("src/calc.py", "not in the file\n", "x = 1\n")
BAD2 = _patch("src/calc.py", "also not in the file\n", "y = 2\n")
UNPARSABLE1 = "I cannot produce a patch for this failure."
UNPARSABLE2 = "Still no patch block in this answer."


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


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) != 0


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


def _first_pid(path: Path) -> int:
    values = _pids(path)
    assert values, f"no pid recorded in {path}"
    return values[0]


def _taskkill(pid: int, *, tree: bool) -> None:
    args = ["taskkill", "/F"]
    if tree:
        args.append("/T")
    args += ["/PID", str(pid)]
    subprocess.run(args, capture_output=True, check=False)


def _tail(path: Path, limit: int = 3000) -> str:
    try:
        text = path.read_text("utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:]


def _run_streaming(cmd: list[str], cwd: Path, env: dict[str, str], timeout: int = 120):
    """Run cmd, stream stdout lines, return (code, text, passing_time, exit_time)."""
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    lines: list[str] = []
    marks: list[float] = []

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            now = time.monotonic()
            lines.append(line)
            if "tests: passing" in line:
                marks.append(now)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise AssertionError("code-runner did not exit within the timeout") from None
    exit_time = time.monotonic()
    thread.join(timeout=10)
    return code, "".join(lines), (marks[0] if marks else None), exit_time


def _child_python(launcher_pid: int) -> int | None:
    query = (f"Get-CimInstance Win32_Process -Filter 'ParentProcessId={launcher_pid}' "
             "| Where-Object { $_.Name -eq 'python.exe' } "
             "| Select-Object -ExpandProperty ProcessId")
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query],
            capture_output=True, text=True, check=False, timeout=30,
        )
        for line in res.stdout.split():
            if line.strip().isdigit():
                return int(line.strip())
        time.sleep(0.1)
    return None


def _hard_kill_runner(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        py_pid = _child_python(proc.pid)
        assert py_pid is not None, "code-runner launcher has no python.exe child"
        subprocess.run(["taskkill", "/F", "/PID", str(py_pid)], capture_output=True, check=False)
    else:
        os.kill(proc.pid, signal.SIGKILL)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=15)


def _poll_meta_pid(repo: Path, proc: subprocess.Popen, log_path: Path, timeout: float = 40.0):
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


def _poll_file(path: Path, proc: subprocess.Popen, log_path: Path, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file() and path.read_text("utf-8").strip():
            return
        if proc.poll() is not None:
            raise AssertionError(f"code-runner exited early ({proc.returncode}):\n{_tail(log_path)}")
        time.sleep(0.1)
    raise AssertionError(f"{path.name} was not written in time:\n{_tail(log_path)}")


def _start_orphaned_run(tmp_path: Path, name: str, fake: FakeLLM, script: Path):
    work = tmp_path / name
    work.mkdir(parents=True, exist_ok=True)
    parent_pid_file = work / "parent.pid"
    child_pid_file = work / "child.pid"
    started = work / "started.txt"
    parent_port = _free_port()
    child_port = _free_port()
    while child_port == parent_port:
        child_port = _free_port()
    cmd = _server_cmd(
        script, parent_port, parent_pid_file, mode="parent",
        child_port=child_port, child_pid_file=child_pid_file,
    )
    config = _config_toml(
        child_port, cmd, health_url=f"http://127.0.0.1:{child_port}/health",
        health_timeout_s=10,
    )
    repo = _setup_repo(work, "repo", fake.url, config, {
        "tests/uat/conftest.py": CONFTEST,
        "tests/uat/test_sleep.py": SLEEP_PAGE,
    })
    env = _env(tmp_path, {
        "UAT_STARTED": str(started),
        "UAT_BASE_URL": f"http://127.0.0.1:{child_port}",
    })
    log_path = work / "run.log"
    log = open(log_path, "w", encoding="utf-8")  # noqa: SIM115 - closed after the child exits
    proc = subprocess.Popen(
        [_console_script(), "run", "--prompt", "fix add", "--no-baseline"],
        cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    pytest_pid: int | None = None
    parent_pid: int | None = None
    child_pid: int | None = None
    try:
        _poll_meta_pid(repo, proc, log_path)
        _poll_file(started, proc, log_path)
        pytest_pid = int(started.read_text("utf-8").strip())
        parent_pid = _first_pid(parent_pid_file)
        child_pid = _first_pid(child_pid_file)
        assert _alive(parent_pid), "server parent is not alive before the hard kill"
        assert _alive(child_pid), "server child is not alive before the hard kill"
        _hard_kill_runner(proc)
    except BaseException:
        if proc.poll() is None:
            _hard_kill_runner(proc)
        _cleanup_pids(pytest_pid, _safe_first_pid(parent_pid_file), _safe_first_pid(child_pid_file))
        raise
    finally:
        log.close()
    return repo, env, parent_pid, child_pid, pytest_pid


def _safe_first_pid(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        return _first_pid(path)
    except (OSError, ValueError, AssertionError):
        return None


def _cleanup_pids(pytest_pid: int | None, parent_pid: int | None,
                  child_pid: int | None = None) -> None:
    if pytest_pid:
        if os.name == "nt":
            _taskkill(pytest_pid, tree=True)
        else:
            try:
                os.kill(pytest_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        _wait_dead([pytest_pid], timeout=5)
    if parent_pid and _alive(parent_pid):
        if os.name == "nt":
            _taskkill(parent_pid, tree=True)
        else:
            try:
                os.killpg(parent_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if child_pid and _alive(child_pid):
        if os.name == "nt":
            _taskkill(child_pid, tree=True)
        else:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_tc60_port_in_use_halts_without_commit_or_pitfall(tmp_path):
    """TC-60 port already taken halts PORT_IN_USE, exit 1, no new commit and no pitfalls line."""
    script = _server_script(tmp_path)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        with FakeLLM([VALID, CODE_OK, GEN_ADD]) as fake:
            pid_file = tmp_path / "unused.pid"
            cmd = _server_cmd(script, port, pid_file)
            repo = _setup_repo(tmp_path, "repo", fake.url, _config_toml(port, cmd), None)
            base = _git(repo, "rev-parse", "HEAD").strip()
            env = _env(tmp_path, {"UAT_BASE_URL": f"http://127.0.0.1:{port}"})
            result = _run(repo, ["run", "--prompt", "fix add", "--no-baseline"], env)
            assert result.returncode == 1, (
                f"{result.returncode} {result.stdout!r} {result.stderr!r}"
            )
            assert f"HALT PORT_IN_USE: port {port} is already in use" in result.stdout, result.stdout
            subjects = _git(repo, "log", f"{base}..HEAD", "--format=%s").splitlines()
            assert "wip: phase-2 code generation" in subjects, subjects
            assert "wip: phase-3 unit tests passing" in subjects, subjects
            assert subjects[0] == "wip: phase-3 unit tests passing", subjects
            assert not any("wip: halted" in s for s in subjects), subjects
            assert not (repo / ".agent" / "pitfalls.md").exists()
            assert not pid_file.exists(), "server must not have been started"
    finally:
        sock.close()


def test_tc61_health_timeout_halts_after_timeout_and_kills_server(tmp_path):
    """TC-61 health_url never answers: halt FAILED_SERVER_START after ~2 s and server tree is gone."""
    script = _server_script(tmp_path)
    server_port = _free_port()
    closed_port = _free_port()
    while closed_port == server_port:
        closed_port = _free_port()
    pid_file = tmp_path / "server.pid"
    cmd = _server_cmd(script, server_port, pid_file)
    config = _config_toml(
        server_port, cmd,
        health_url=f"http://127.0.0.1:{closed_port}/health",
        health_timeout_s=2,
    )
    with FakeLLM([VALID, CODE_OK, GEN_ADD]) as fake:
        repo = _setup_repo(tmp_path, "repo", fake.url, config, None)
        env = _env(tmp_path)
        code, out, passed_at, exit_at = _run_streaming(
            [_console_script(), "run", "--prompt", "fix add", "--no-baseline"], repo, env,
        )
        assert code == 1, f"{code}\n{out}"
        assert "HALT FAILED_SERVER_START" in out, out
        assert passed_at is not None, f"tests: passing line was not seen:\n{out}"
        elapsed = exit_at - passed_at
        assert elapsed >= 2.0, f"halted after {elapsed:.2f}s, expected at least 2s:\n{out}"
        assert elapsed < 30.0, f"halt took {elapsed:.2f}s:\n{out}"

    pids = _pids(pid_file)
    assert pids, "the server did not write its pid file"
    assert _wait_dead(pids), f"server pid still alive: {pids}"


def test_tc63_failed_uat_stops_after_two_fix_requests(tmp_path):
    """TC-63 llm never fixes UAT: exactly 2 fix requests then halt FAILED_UAT, exit 1, server gone."""
    script = _server_script(tmp_path)
    port = _free_port()
    pid_file = tmp_path / "server.pid"
    cmd = _server_cmd(script, port, pid_file)
    with FakeLLM([VALID, CODE_OK, GEN_ADD, FIX1, FIX2]) as fake:
        repo = _setup_repo(tmp_path, "repo", fake.url, _config_toml(port, cmd), {
            "tests/uat/conftest.py": CONFTEST,
            "tests/uat/test_uat_app.py": FAIL_PAGE,
        })
        env = _env(tmp_path, {"UAT_BASE_URL": f"http://127.0.0.1:{port}"})
        result = _run(repo, ["run", "--prompt", "fix add", "--no-baseline"], env)
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        users = [r["messages"][1]["content"] for r in fake.requests if len(r.get("messages", [])) > 1]
        fix_requests = [u for u in users if "## UAT failure" in u]
        assert len(fix_requests) == 2, f"expected 2 fix requests, got {len(fix_requests)}"
        assert "HALT FAILED_UAT" in result.stdout, result.stdout
    pids = _pids(pid_file)
    assert pids, "the server did not write its pid file"
    assert _wait_dead(pids), f"server pid still alive: {pids}"


def test_tc64_exit_5_no_tests_and_exit_4_runner_halt(tmp_path):
    """TC-64 UAT command exit 5 halts FAILED_NO_TESTS; exit 4 halts FAILED_TEST_RUNNER."""
    script = _server_script(tmp_path)
    port1 = _free_port()
    pid1 = tmp_path / "repo1.pid"
    with FakeLLM([VALID, CODE_OK, GEN_ADD]) as fake:
        repo1 = _setup_repo(tmp_path, "repo1", fake.url, _config_toml(
            port1, _server_cmd(script, port1, pid1), health_timeout_s=10,
        ), {"tests/uat/conftest.py": CONFTEST})
        result1 = _run(repo1, ["run", "--prompt", "fix add", "--no-baseline"],
                       _env(tmp_path, {"UAT_BASE_URL": f"http://127.0.0.1:{port1}"}))
        assert result1.returncode == 1, (
            f"{result1.returncode} {result1.stdout!r} {result1.stderr!r}"
        )
        assert "HALT FAILED_NO_TESTS: exit 5" in result1.stdout, result1.stdout

    port2 = _free_port()
    pid2 = tmp_path / "repo2.pid"
    with FakeLLM([VALID, CODE_OK, GEN_ADD]) as fake:
        repo2 = _setup_repo(tmp_path, "repo2", fake.url, _config_toml(
            port2, _server_cmd(script, port2, pid2), health_timeout_s=10,
        ), None)
        result2 = _run(repo2, ["run", "--prompt", "fix add", "--no-baseline"],
                       _env(tmp_path, {"UAT_BASE_URL": f"http://127.0.0.1:{port2}"}))
        assert result2.returncode == 1, (
            f"{result2.returncode} {result2.stdout!r} {result2.stderr!r}"
        )
        assert "HALT FAILED_TEST_RUNNER: exit 4" in result2.stdout, result2.stdout

    for pid_file in (pid1, pid2):
        pids = _pids(pid_file)
        assert pids, f"the server did not write {pid_file}"
        assert _wait_dead(pids), f"server pid still alive: {pids}"


def test_tc65_uat_patch_rejected_twice_halts_failed_patch(tmp_path):
    """TC-65 a UAT patch rejected twice halts FAILED_PATCH."""
    script = _server_script(tmp_path)
    port = _free_port()
    pid_file = tmp_path / "server.pid"
    cmd = _server_cmd(script, port, pid_file)
    with FakeLLM([VALID, CODE_OK, GEN_ADD, BAD1, BAD2]) as fake:
        repo = _setup_repo(tmp_path, "repo", fake.url, _config_toml(port, cmd), {
            "tests/uat/conftest.py": CONFTEST,
            "tests/uat/test_uat_app.py": FAIL_PAGE,
        })
        env = _env(tmp_path, {"UAT_BASE_URL": f"http://127.0.0.1:{port}"})
        result = _run(repo, ["run", "--prompt", "fix add", "--no-baseline"], env)
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_PATCH" in result.stdout, result.stdout
        assert len(fake.requests) == 5, f"expected 5 requests, got {len(fake.requests)}"
    pids = _pids(pid_file)
    assert pids, "the server did not write its pid file"
    assert _wait_dead(pids), f"server pid still alive: {pids}"


def test_tc67b_abort_and_rerun_end_orphaned_server_tree(tmp_path):
    """TC-67b after a hard kill of code-runner, abort and rerun end the orphaned server tree."""
    script = _server_script(tmp_path)
    with FakeLLM([VALID, CODE_OK, GEN_ADD, VALID, CODE_OK, GEN_ADD]) as fake:
        repo, env, parent_pid, child_pid, pytest_pid = _start_orphaned_run(
            tmp_path, "case1", fake, script,
        )
        try:
            result = _run(repo, ["abort"], env)
            assert result.returncode == 0, (
                f"{result.returncode} {result.stdout!r} {result.stderr!r}"
            )
            assert _wait_dead([parent_pid, child_pid], timeout=10), (
                f"server tree still alive after abort: parent={_alive(parent_pid)} "
                f"child={_alive(child_pid)}"
            )
            archive = repo / ".agent_run" / "archive"
            folders = sorted(p for p in archive.iterdir() if p.is_dir())
            assert len(folders) == 1, folders
            archived = json.loads((folders[0] / "run_meta.json").read_text("utf-8"))
            assert archived["server_pid"] is None, archived
            assert _git(repo, "branch", "--show-current").strip() == "main"
        finally:
            _cleanup_pids(pytest_pid, parent_pid)

        repo2, env2, parent2, child2, pytest2 = _start_orphaned_run(
            tmp_path, "case2", fake, script,
        )
        try:
            branch = _git(repo2, "branch", "--show-current").strip()
            assert branch.startswith("agent/"), branch
            result2 = _run(repo2, ["run", "--prompt", "x"], env2)
            assert result2.returncode == 1, (
                f"{result2.returncode} {result2.stdout!r} {result2.stderr!r}"
            )
            assert "HALT RUN_IN_PROGRESS" in result2.stdout, result2.stdout
            assert _wait_dead([parent2, child2], timeout=10), (
                f"server tree still alive after rerun: parent={_alive(parent2)} "
                f"child={_alive(child2)}"
            )
            assert _git(repo2, "branch", "--show-current").strip() == branch
        finally:
            _cleanup_pids(pytest2, parent2)


def _tc174_held_ctrl_c(work: Path, presses: int, gap: float) -> None:
    script = _server_script(work)
    parent_port = _free_port()
    child_port = _free_port()
    while child_port == parent_port:
        child_port = _free_port()
    parent_pid_file = work / "parent.pid"
    child_pid_file = work / "child.pid"
    started = work / "started.txt"
    cmd = _server_cmd(
        script, parent_port, parent_pid_file, mode="parent",
        child_port=child_port, child_pid_file=child_pid_file,
    )
    config = _config_toml(parent_port, cmd, health_timeout_s=20)
    with FakeLLM([VALID, CODE_OK, GEN_ADD]) as fake:
        repo = _setup_repo(work, "repo", fake.url, config, {
            "tests/uat/conftest.py": CONFTEST,
            "tests/uat/test_sleep.py": SLEEP_PAGE,
        })
        base = _git(repo, "rev-parse", "HEAD").strip()
        env = _env(work, {
            "UAT_STARTED": str(started),
            "UAT_BASE_URL": f"http://127.0.0.1:{parent_port}",
        })
        log_path = work / "run.log"
        log = open(log_path, "w", encoding="utf-8")  # noqa: SIM115 - closed in finally
        if os.name == "nt":
            extra: dict = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        else:
            extra = {"start_new_session": True}
        proc = None
        pytest_pid: int | None = None
        try:
            proc = subprocess.Popen(
                [_console_script(), "run", "--prompt", "fix add", "--no-baseline"],
                cwd=repo, env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, **extra,
            )
            _poll_meta_pid(repo, proc, log_path, 120.0)
            _poll_file(started, proc, log_path)
            try:
                pytest_pid = int(started.read_text("utf-8").strip())
            except (OSError, ValueError):
                pytest_pid = None
            parent_pid = _first_pid(parent_pid_file)
            child_pid = _first_pid(child_pid_file)
            assert _alive(parent_pid), "server parent is not alive before the signals"
            assert _alive(child_pid), "server child is not alive before the signals"
            for _ in range(presses):
                if proc.poll() is not None:
                    break
                try:
                    if os.name == "nt":
                        proc.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        os.killpg(proc.pid, signal.SIGINT)
                except OSError:
                    break
                time.sleep(gap)
            code = proc.wait(timeout=60)
            log.close()
            text = log_path.read_text("utf-8", errors="replace")
            assert code == 1, f"exit {code}:\n{text[-3000:]}"
            assert "HALT INTERRUPTED: stopped by Ctrl-C" in text, text[-3000:]
            assert "Traceback" not in text, text[-3000:]
            assert _wait_dead([parent_pid, child_pid], timeout=10), (
                f"server tree still alive: parent={_alive(parent_pid)} child={_alive(child_pid)}"
            )
            assert _port_free(parent_port), f"parent port {parent_port} still answers"
            assert _port_free(child_port), f"child port {child_port} still answers"
            meta = json.loads((repo / ".agent_run" / "run_meta.json").read_text("utf-8"))
            assert meta["server_pid"] is None, meta
            # HEAD back at base is a case 79 / UC-07 postcondition check, not part of this case.
            result = _run(repo, ["abort"], env)
            assert result.returncode == 0, (
                f"{result.returncode} {result.stdout!r} {result.stderr!r}"
            )
            assert _git(repo, "branch", "--show-current").strip() == "main"
            assert _git(repo, "status", "--porcelain").strip() == ""
            assert _git(repo, "rev-parse", "HEAD").strip() == base
        finally:
            if not log.closed:
                log.close()
            if proc is not None and proc.poll() is None:
                try:
                    _hard_kill_runner(proc)
                except (AssertionError, OSError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait(timeout=15)
            _cleanup_pids(pytest_pid, _safe_first_pid(parent_pid_file),
                          _safe_first_pid(child_pid_file))


@pytest.mark.parametrize(
    ("presses", "gap"),
    [(25, 0.040), (3, 0.150)],
    ids=["25_signals_40ms", "3_signals_150ms"],
)
def test_tc174_held_ctrl_c_ends_server_tree_and_abort_restores_main(tmp_path, presses, gap):
    """TC-174 held Ctrl-C in the UAT phase ends the server tree, ports are free and abort restores main."""
    _tc174_held_ctrl_c(tmp_path, presses, gap)


def test_tc78_halt_during_uat_ends_server_before_wip_commit(tmp_path):
    """TC-78 a halt during UAT ends the server tree before the wip halt commit."""
    script = _server_script(tmp_path)
    port = _free_port()
    pid_file = tmp_path / "server.pid"
    cmd = _server_cmd(script, port, pid_file)
    hook_log = tmp_path / "hook.log"
    hook_dir = tmp_path / "hook"
    hook_py = hook_dir / "post_commit.py"
    _write(hook_py, (
        "import os\n"
        "import subprocess\n"
        "import sys\n\n"
        "pid_file, log_file = sys.argv[1], sys.argv[2]\n"
        "pids = []\n"
        "try:\n"
        "    with open(pid_file, encoding=\"utf-8\") as f:\n"
        "        for line in f:\n"
        "            if line.strip().isdigit():\n"
        "                pids.append(int(line.strip()))\n"
        "except OSError:\n"
        "    pass\n\n"
        "def alive(pid):\n"
        "    if os.name == \"nt\":\n"
        "        cmd = [\"powershell.exe\", \"-NoProfile\", \"-NonInteractive\", \"-Command\",\n"
        "               f\"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').ProcessId\"]\n"
        "    else:\n"
        "        cmd = [\"ps\", \"-o\", \"pid=\", \"-p\", str(pid)]\n"
        "    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)\n"
        "    return bool(res.stdout.strip())\n\n"
        "state = \"alive\" if any(alive(p) for p in pids) else \"dead\"\n"
        "sha = subprocess.run(\n"
        "    [\"git\", \"rev-parse\", \"HEAD\"], capture_output=True, text=True, check=True\n"
        ").stdout.strip()\n"
        "with open(log_file, \"a\", encoding=\"utf-8\", newline=\"\\n\") as f:\n"
        "    f.write(f\"{sha} {state}\\n\")\n"
    ))
    with FakeLLM([VALID, CODE_OK, GEN_ADD, FIX1, UNPARSABLE1, UNPARSABLE2]) as fake:
        repo = _setup_repo(tmp_path, "repo", fake.url, _config_toml(port, cmd), {
            "tests/uat/conftest.py": CONFTEST,
            "tests/uat/test_uat_app.py": FAIL_PAGE,
        })
        hook = repo / ".git" / "hooks" / "post-commit"
        _write(hook, (
            "#!/bin/sh\n"
            f'"{Path(sys.executable).as_posix()}" "{hook_py.as_posix()}" '
            f'"{pid_file.as_posix()}" "{hook_log.as_posix()}"\n'
        ))
        os.chmod(hook, 0o755)
        env = _env(tmp_path, {"UAT_BASE_URL": f"http://127.0.0.1:{port}"})
        result = _run(repo, ["run", "--prompt", "fix add", "--no-baseline"], env)
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_PATCH" in result.stdout, result.stdout

        commits = _git(repo, "log", "--format=%H %s").splitlines()
        halted = [c for c in commits if c.endswith(" wip: halted FAILED_PATCH")]
        assert len(halted) == 1, commits
        halted_sha = halted[0].split()[0]
        entries = {}
        for line in hook_log.read_text("utf-8").splitlines():
            sha, state = line.split()
            entries[sha] = state
        assert halted_sha in entries, hook_log.read_text("utf-8")
        assert entries[halted_sha] == "dead", f"server was alive at the halt commit: {entries}"

    pids = _pids(pid_file)
    assert pids, "the server did not write its pid file"
    assert _wait_dead(pids), f"server pid still alive: {pids}"
