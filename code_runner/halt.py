"""Halt statuses, the two error classes and the automatic halt handler (UC-07)."""

from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

from code_runner.state import RunState

STATUSES: tuple[str, ...] = (
    "RUN_IN_PROGRESS", "FAILED_PLAN", "FAILED_PATCH", "FAILED_NO_TESTS", "FAILED_TEST_RUNNER",
    "FAILED_MISSING_DEPENDENCY", "FAILED_UNIT_TESTS", "FAILED_REGRESSION", "PORT_IN_USE",
    "FAILED_SERVER_START", "FAILED_UAT", "INTERRUPTED", "FAILED_COMMIT_HOOK", "BUDGET_EXCEEDED",
    "REPLY_CUT_OFF",
)


class Halt(Exception):
    """A run stopped with one of STATUSES."""

    def __init__(self, status: str, detail: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"unknown halt status: {status}")
        self.status = status
        self.detail = detail
        super().__init__(f"{status}: {detail}")


class PreconditionError(Exception):
    """A precondition failed before any state change (exit code 2)."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


PREFLIGHT_REFUSALS: tuple[str, ...] = ("RUN_IN_PROGRESS", "PORT_IN_USE")


interrupted = False  # True once Ctrl-C or Ctrl-Break was pressed in this run


def _on_interrupt(signum, frame) -> None:
    global interrupted
    interrupted = True
    raise KeyboardInterrupt


def install_interrupt_handler() -> None:
    """For `run`: Ctrl-C and Ctrl-Break raise KeyboardInterrupt and set `interrupted`, because a library that is
    loading can turn the exception into another error (P-125)."""
    global interrupted
    interrupted = False
    if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:  # ignored from the start: a background job
        signal.signal(signal.SIGINT, _on_interrupt)
    if sys.platform == "win32":
        signal.signal(signal.SIGBREAK, _on_interrupt)


def ignore_interrupts() -> None:
    """Ignore Ctrl-C (and Ctrl-Break) until the process ends: a second key press must not break off a halt."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if sys.platform == "win32":
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)


def shielded() -> dict:
    """Popen options that keep Ctrl-C and Ctrl-Break in this console away from a child process (P-124)."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def pitfall_line(halt: Halt) -> str:
    from code_runner import plan

    lines = halt.detail.splitlines()
    detail = lines[0] if lines else ""
    if halt.status == "FAILED_PLAN":
        detail = plan.pitfall_detail(detail)
    return f"{halt.status}: {detail} (unresolved)"


def append_pitfall(repo: Path, line: str) -> None:
    path = Path(repo) / ".agent" / "pitfalls.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.read_bytes() if path.is_file() else b""
    with open(path, "ab") as f:
        if old and not old.endswith(b"\n"):
            f.write(b"\n")
        f.write((line + "\n").encode("utf-8"))


def handle_halt(repo: Path, state: RunState, halt: Halt) -> int:
    from code_runner import gitops, uat

    pid = state.meta.get("server_pid")
    ended = uat.end_server(state, pid) if pid else True
    print(f"HALT {halt.status}: {halt.detail}")
    if not ended:
        print(uat.STILL_RUNNING.format(pid=pid))
    if halt.status in PREFLIGHT_REFUSALS:
        print(f"branch: {gitops.current_branch(repo)}")
        print("next: finish the run (merge or inspect the branch) or run code-runner abort")
        return 1
    if halt.status != "FAILED_COMMIT_HOOK":
        try:
            gitops.checkpoint(repo, f"wip: halted {halt.status}")
        except gitops.GitError as err:
            if halt.status != "INTERRUPTED":
                raise
            print(f"note: uncommitted changes were not saved: {str(err).splitlines()[0]}")
    if halt.status != "INTERRUPTED":
        append_pitfall(repo, pitfall_line(halt))
    branch = state.meta.get("branch_name") or gitops.current_branch(repo)
    print(f"branch: {branch}")
    print(f"next: inspect the branch (git log {branch})")
    print("next: or run code-runner abort to discard it")
    return 1


def abort_run(repo: Path) -> int:
    """UC-07 abort. Returns 0 when done or nothing to abort, 1 when it refuses (see guide T08 4 step 4)."""
    from code_runner import gitops

    repo = Path(repo)
    meta_path = repo / ".agent_run" / "run_meta.json"
    if not meta_path.is_file():
        print("abort: nothing to abort (no .agent_run/run_meta.json)")
        return 0
    state = RunState(repo)
    meta = state.load()
    base = meta["base_commit_sha"]
    original = meta["original_branch"]
    branch = meta["branch_name"]
    from code_runner import config, uat
    from code_runner.config import Config

    try:
        cfg = config.load_config(repo)
    except PreconditionError:
        cfg = Config()
    uat.recover_orphan(state, cfg)
    current = gitops.current_branch(repo)
    if current == branch:
        gitops.reset_hard_and_clean(repo, base)
        gitops.checkout(repo, original)
    elif current != original:
        print(f"error: on branch {current}, expected {branch} or {original}; "
              f"check out {original} and rerun code-runner abort", file=sys.stderr)
        return 1
    gitops.delete_branch(repo, branch)
    final = state.archive()
    print(f"abort: on {original} at {base[:7]}")
    print(f"abort: deleted branch {branch}")
    print(f"abort: archived to {final.relative_to(repo).as_posix()}")
    return 0
