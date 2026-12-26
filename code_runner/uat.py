"""UAT server lifecycle (UC-05): port check, start/stop of the server tree, orphan recovery."""

import contextlib
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from code_runner import runners
from code_runner.config import Config
from code_runner.halt import Halt
from code_runner.state import RunState


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        try:
            s.connect(("127.0.0.1", port))
            return True
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if os.name != "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def process_cmdline(pid: int) -> str | None:
    if pid <= 0 or pid == os.getpid():
        return None
    if os.name == "nt":
        cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
               f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"]
    else:
        cmd = ["ps", "-o", "args=", "-p", str(pid)]
    try:
        res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    out = (res.stdout or "").strip()
    return out or None


def _norm(text: str) -> str:
    text = text.replace("\\", "/")
    return text.lower() if os.name == "nt" else text


def cmd_matches(cmdline: str, server_start_cmd: str | None) -> bool:
    if server_start_cmd is None or not server_start_cmd.strip():
        return False
    tokens = runners.split_cmd(server_start_cmd)
    line = _norm(cmdline)
    if _norm(Path(tokens[0]).stem) not in line:
        return False
    return all(_norm(t) in line for t in tokens[1:])


def kill_tree(pid: int, proc: subprocess.Popen | None = None) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, check=False)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGTERM)  # type: ignore[attr-defined]
            deadline = time.monotonic() + 5
            gone = False
            while time.monotonic() < deadline:
                if proc is not None:
                    proc.poll()
                try:
                    os.killpg(pid, 0)  # type: ignore[attr-defined]
                except ProcessLookupError:
                    gone = True
                    break
                except PermissionError:
                    pass
                time.sleep(0.1)
            if not gone:
                os.killpg(pid, signal.SIGKILL)  # type: ignore[attr-defined]
    if proc is not None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)


def uat_failure(output: str) -> str:
    def html(line: str, prefix_len: int) -> bool:
        return line[prefix_len:].strip().startswith("<")

    kept = []
    for line in output.splitlines():
        for prefix in ("E ", "FAILED ", "ERROR "):
            if line.startswith(prefix):
                if not html(line, len(prefix)):
                    kept.append(line)
                break
    if not kept:
        kept = [ln for ln in output.splitlines()[-20:] if not ln.strip().startswith("<")]
    return runners.truncate("\n".join(kept), 2000)


class Server:
    def __init__(self, cmd: str, port: int, health_url: str, timeout: int, state: RunState) -> None:
        self.cmd, self.port, self.health_url, self.timeout, self.state = cmd, port, health_url, timeout, state
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        argv = runners.split_cmd(self.cmd)
        argv[0] = shutil.which(argv[0]) or argv[0]
        extra: dict = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                       else {"start_new_session": True})
        try:
            self.proc = subprocess.Popen(argv, cwd=self.state.repo, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, **extra)
        except OSError as err:
            raise Halt("FAILED_SERVER_START", self.health_url) from err
        self.state.meta["server_pid"] = self.proc.pid
        self.state.save()
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(self.health_url, timeout=1) as resp:
                    if 200 <= resp.status < 400:
                        return
            except (urllib.error.URLError, OSError, TimeoutError):
                pass
            time.sleep(0.2)
        self.stop()
        raise Halt("FAILED_SERVER_START", self.health_url)

    def stop(self) -> None:
        pid = self.proc.pid if self.proc is not None else self.state.meta.get("server_pid")
        if not pid:
            return
        kill_tree(pid, self.proc)
        self.proc = None
        self.state.meta["server_pid"] = None
        self.state.save()


def recover_orphan(state: RunState, cfg: Config) -> None:
    pid = state.meta.get("server_pid")
    if not pid:
        return
    line = process_cmdline(pid)
    if line and cmd_matches(line, cfg.server_start_cmd):
        kill_tree(pid)
        print(f"uat: ended orphan server tree (pid {pid})")
    state.meta["server_pid"] = None
    state.save()
