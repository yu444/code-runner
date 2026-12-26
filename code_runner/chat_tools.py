"""Tools the model may call in a session (UC-10: the seven session tools)."""

import difflib
import json
import os
import posixpath
import re
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path

from code_runner import chat_perm, chat_snap, config, gitops, patcher, runners, uat
from code_runner.halt import Halt

MAX_READ_LINES = 400
MAX_READ_CHARS = 20_000  # whole read_file result, marker included
MAX_TOOL_CHARS = 8_000  # whole search or list_files result, marker included
MAX_MATCHES = 100
MARKER_ROOM = 200  # kept free for the marker text when something is left out
OWN_LIMIT = ("read_file", "list_files", "search")  # chat.py does not cut these results
READ_ONLY = ("read_file", "list_files", "search", "run_tests")

_SPLIT = re.compile(r"&&|\|\||[;|&\n]")
_GIT = r"^git(?:\s+-c\s+\S+|\s+-\S+)*\s+"
DENIED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rm -rf /", re.compile(r"^rm(?=\s)(?=.*\s(?:-[a-z]*r[a-z]*|--recursive)(?:\s|$))"
                            r"(?=.*\s(?:/|/\*|~|~/|~/\*)(?:\s|$))")),
    ("format", re.compile(r"^format(?:\.com)?(?:\s|$)")),
    ("del /s on a drive root", re.compile(r"^(?:del|erase)(?=\s)(?=.*\s/s(?:\s|$))"
                                          r"(?=.*\s(?:[a-z]:\\\*?|[a-z]:/\*?|\\\*?)(?:\s|$))")),
    ("git push", re.compile(_GIT + r"push(?:\s|$)")),
    ("git reset --hard", re.compile(_GIT + r"reset(?=.*\s--hard(?:\s|$))")),
    ("curl | sh", re.compile(r"(?:^|[\s;&|])(?:curl|wget)(?:\s[^|]*)?\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash)(?:\s|$)")),
    ("sudo", re.compile(r"^sudo(?:\s|$)")),
)
_WHOLE = ("curl | sh",)


class ToolError(Exception):
    """A tool call was refused (bad path or command)."""


def _given_rel(base: Path, root: Path, path: str) -> str:
    """The path as the model sent it, normalised and relative to the root."""
    if os.path.isabs(path) or re.match(r"^[A-Za-z]:", path):
        norm = Path(os.path.normpath(path))
        for r in (Path(os.path.abspath(root)), base):
            try:
                return norm.relative_to(r).as_posix()
            except ValueError:
                continue
        return ""
    return posixpath.normpath(path)


def check_path(root: Path, path: str) -> str:
    """Return the POSIX path relative to root; raise ToolError for any refused path."""
    path = (path or "").replace("\\", "/")
    if not path.strip():
        raise ToolError("empty path")
    base = Path(root).resolve()
    full = (base / path).resolve()
    if full != base and base not in full.parents:
        raise ToolError(f"path outside the repository: {path}")
    rel = full.relative_to(base).as_posix()
    given = _given_rel(base, Path(root), path)
    for cand in (rel, given):
        if cand.split("/")[0].casefold() == ".git":
            raise ToolError(f"path inside .git is refused: {path}")
    rules = config.load_ignore(base)
    if any(c and c != "." and rules.match(c) for c in (rel, rel.lower(), given, given.lower())):
        raise ToolError(f"path is ignored and refused: {path}")
    return rel


def check_command(cmd: str, cfg: config.Config) -> None:
    """Raise ToolError when the command is refused (deny list or built-in dangerous patterns)."""
    if not (cmd or "").strip():
        raise ToolError("empty command")
    segments = [s.strip() for s in _SPLIT.split(cmd) if s.strip()]
    for seg in segments:
        low = seg.casefold()
        for p in cfg.deny_commands:
            pc = p.casefold()
            if low == pc or low.startswith(pc + " "):
                raise ToolError(f"command refused by deny_commands: {p}")
    whole = " ".join(cmd.split()).casefold()
    for label, rx in DENIED_PATTERNS:
        if label in _WHOLE:
            if rx.search(whole):
                raise ToolError(f"command refused (dangerous: {label})")
            continue
        for seg in segments:
            if rx.search(" ".join(seg.split()).casefold()):
                raise ToolError(f"command refused (dangerous: {label})")


def _fit(lines: list[str], limit: int, more: bool) -> int:
    """How many leading whole lines fit in limit; `more` = lines beyond this list are already left out."""
    if not more and len("\n".join(lines)) <= limit:
        return len(lines)
    size = 0
    for i, line in enumerate(lines):
        size += len(line) + 1
        if size > limit - MARKER_ROOM:
            return i
    return len(lines)


def read_file(session, path: str, start: int | None = None, end: int | None = None) -> str:
    rel = check_path(session.root, path)
    full = Path(session.root) / rel
    if not full.is_file():
        return f"error: file not found: {path}"
    lines = full.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    first = max(start or 1, 1)
    last = len(lines) if end is None else min(end, len(lines))
    chosen = range(first, last + 1)
    total = len(chosen)
    out = [f"{n:>5} | {lines[n - 1]}" for n in chosen[:MAX_READ_LINES]]
    kept = _fit(out, MAX_READ_CHARS, total > len(out))
    if out and kept == 0:
        # The first line alone is too long: cut it, or the model would get the same start forever.
        size = MAX_READ_CHARS - MARKER_ROOM - 1
        out[0] = f"{out[0][:size]} ... (line cut: {len(out[0]) - size} more characters)"
        kept = 1
    out = out[:kept]
    if total > kept:
        out.append(f"... ({total - kept} more lines; read again with start={first + kept})")
    return "\n".join(out)


def _check_glob(root: Path, glob: str) -> str:
    g = glob.replace("\\", "/")
    if not g.strip() or g.startswith("/") or re.match(r"^[A-Za-z]:", g) or ".." in g.split("/"):
        raise ToolError(f"glob must be relative to the repository: {glob}")
    if not any(c in g for c in "*?["):
        check_path(root, g)
    return g


def _walk(root: Path) -> Iterator[str]:
    """Rel POSIX paths of every file the tools may see (ignored, .git and .agent_run excluded)."""
    base = Path(root).resolve()
    rules = config.load_ignore(base)
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        rel_dir = Path(dirpath).relative_to(base).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(
            d for d in dirnames
            if d.casefold() not in (".git", ".agent_run")
            and not rules.match(prefix + d + "/x") and not rules.match((prefix + d + "/x").lower()))
        for name in sorted(filenames):
            rel = prefix + name
            try:
                check_path(base, rel)
            except ToolError:
                continue
            yield rel


def _files(root: Path, glob: str | None) -> list[str]:
    files = list(_walk(root))
    if glob is None:
        return files
    rx = re.compile(config._glob_to_regex(_check_glob(root, glob)))
    return [f for f in files if rx.fullmatch(f)]


def list_files(session, glob: str) -> str:
    _check_glob(session.root, glob)
    files = sorted(_files(session.root, glob))
    if not files:
        return f"no files match {glob}"
    kept = _fit(files, MAX_TOOL_CHARS, False)
    out = files[:kept]
    if len(files) > kept:
        out.append(f"... ({len(files) - kept} more)")
    return "\n".join(out)


def search(session, pattern: str, glob: str | None = None) -> str:
    try:
        rx = re.compile(pattern)
    except re.error as err:
        raise ToolError(f"invalid pattern: {err}") from None
    if glob is not None:
        _check_glob(session.root, glob)
    out: list[str] = []
    total = 0
    for rel in _files(session.root, glob):
        data = (Path(session.root) / rel).read_bytes()
        if b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
        for n, line in enumerate(text.split("\n"), 1):
            if rx.search(line):
                total += 1
                if len(out) < MAX_MATCHES:
                    out.append(f"{rel}:{n}: {line[:200]}")
    if total == 0:
        return "no matches"
    kept = _fit(out, MAX_TOOL_CHARS, total > len(out))
    out = out[:kept]
    if total > kept:
        out.append(f"... ({total - kept} more)")
    return "\n".join(out)


def _snapshot_once(session, root: Path) -> None:
    """Take the snapshot of this request before its first change."""
    if any(s.get("request") == session.request_no for s in session.snapshots):
        return
    try:
        sha = chat_snap.take_snapshot(root)
    except (gitops.GitError, OSError) as err:
        first = (str(err).splitlines() or [""])[0]
        print(f"snapshot failed: {first}")
        answer = session.read_line("Continue without a snapshot? /undo will be unavailable for this request [y/n] ")
        if not (answer is not None and answer.strip().lower().startswith("y")):
            session.stop_reason = "no snapshot"
            raise ToolError("not run: no snapshot could be taken") from None
        print(f"warning: no snapshot for request {session.request_no}; /undo is unavailable for it")
        sha = None
    session.snapshots.append({"request": session.request_no, "text": session.current_request_text, "sha": sha})
    session.save()


def edit_file(session, path: str, search: str, replace: str) -> str:
    root = Path(session.root)
    rel = check_path(root, path)
    full = root / rel
    if not full.is_file():
        return f"error: file not found: {path}"
    text = full.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
    search = search.replace("\r\n", "\n")
    replace = replace.replace("\r\n", "\n")
    count = text.count(search) if search else 0
    if count != 1:
        return f"error: search text matched {count} times in {path}"
    new_text = text.replace(search, replace, 1)
    preview = "".join(difflib.unified_diff(
        text.splitlines(keepends=True), new_text.splitlines(keepends=True), f"a/{rel}", f"b/{rel}"))
    res = chat_perm.gate(session, "edit", preview)
    if res is not None:
        return res
    _snapshot_once(session, root)
    try:
        patcher.apply(root, [patcher.Block(rel, search, replace, "")], {rel}, set())
    except patcher.PatchRejected as err:
        return f"error: {err.reason}: {path}"
    return f"edited {rel}"


def write_file(session, path: str, content: str) -> str:
    root = Path(session.root)
    rel = check_path(root, path)
    if patcher.is_protected(rel):
        return f"error: protected path: {path}"
    full = root / rel
    if full.is_dir():
        return f"error: is a directory: {path}"
    exists = full.is_file()
    old = full.read_bytes().decode("utf-8", errors="replace") if exists else ""
    preview = "".join(difflib.unified_diff(
        old.splitlines(keepends=True), content.splitlines(keepends=True),
        f"a/{rel}" if exists else "/dev/null", f"b/{rel}"))
    res = chat_perm.gate(session, "write", preview)
    if res is not None:
        return res
    _snapshot_once(session, root)
    full.parent.mkdir(parents=True, exist_ok=True)
    tmp = full.with_name(full.name + ".tmp")
    tmp.write_bytes(content.encode("utf-8"))
    os.replace(tmp, full)
    return f"wrote {rel} ({len(content.splitlines())} lines)"


def _allowed(session, command: str) -> bool:
    c = command.strip().casefold()
    for p in session.cfg.allow_commands:
        pc = p.strip().casefold()
        if c == pc or c.startswith(pc + " "):
            return True
    words = command.split()
    return bool(words) and words[0] in (getattr(session, "allowed_commands", None) or [])


def run_command(session, command: str) -> str:
    check_command(command, session.cfg)
    if not _allowed(session, command):
        res = chat_perm.gate(session, "command", "$ " + command, command)
        if res is not None:
            return res
    _snapshot_once(session, Path(session.root))
    return execute_command(session, command)


def execute_command(session, command: str) -> str:
    """Check and run a command without asking; ToolError when refused."""
    check_command(command, session.cfg)
    extra: dict = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                   else {"start_new_session": True})
    proc = subprocess.Popen(
        command, shell=True, cwd=session.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, **extra)
    timeout = session.cfg.command_timeout_s
    try:
        output, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        uat.kill_tree(proc.pid, proc)
        output = ""
        try:
            output, _ = proc.communicate(timeout=5)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            pass
        return f"timed out after {timeout} s; process tree stopped\n" + runners.truncate(output or "")
    except KeyboardInterrupt:
        uat.kill_tree(proc.pid, proc)
        raise
    return f"exit {proc.returncode}\n" + runners.truncate(output or "")


def _test_cmd(session, target: str | None) -> list[str]:
    """The test command for the whole suite or one target; ToolError for a refused target."""
    runner = session.runner
    if target is None:
        return runner.full_cmd()
    if runner.kind == "dotnet":
        return runner.targeted_cmds({"TEST_CLASSES": [target]})[0]
    check_path(session.root, target.split("::")[0])
    return runner.targeted_cmds({"TEST_FILES": [target]})[0]


def test_report(session, code: int, output: str, *, baseline_ok: bool = False) -> tuple[str, str]:
    """Return (status, short) for one test run (P-105: a runner error is never `0 failing`)."""
    failing = runners.failing_tests(output)
    passed = runners.passed_count(output) or 0
    kind = getattr(session.runner, "kind", "python")
    error = f"test runner error (exit {code})"
    if code == 0:
        status = "pass"
    elif kind == "python":
        if code == 5:
            status = "no tests collected"
        elif code == 1 and failing:
            status = "fail"
        else:
            status = error
    else:
        status = "fail" if failing else error
    if status == "no tests collected":
        return status, "no tests were collected"
    if status == error:
        return status, f"{error}: see the output below"
    lines = [f"{len(failing)} failed, {passed} passed"]
    if failing:
        more = f" and {len(failing) - 5} more" if len(failing) > 5 else ""
        lines.append("failing: " + ", ".join(failing[:5]) + more)
    baseline = getattr(session, "baseline_failures", None)
    if baseline_ok and baseline is None:
        session.baseline_failures = list(failing)
        lines.append(f"baseline: {len(failing)} failing before you started (remembered)")
    elif baseline is not None:
        old = sum(1 for f in failing if f in baseline)
        lines.append(f"{old} failing before you started, {len(failing) - old} new")
    return status, "\n".join(lines)


def run_tests(session, target: str | None = None) -> str:
    if session.runner is None:
        return "error: no test runner detected"
    cmd = _test_cmd(session, target)
    try:
        code, output = runners.run(cmd, session.root)
    except Halt:
        return f"test runner error: cannot start {cmd[0]}"
    status, short = test_report(session, code, output)
    head = f"exit {code}: {status}\n{short}\n"
    if len(head) > 1800:
        head = head[:1799] + "\n"
    return head + runners.truncate(output, 2000 - len(head))


TOOLS: dict[str, Callable[..., str]] = {
    "read_file": read_file, "list_files": list_files, "search": search, "edit_file": edit_file,
    "write_file": write_file, "run_command": run_command, "run_tests": run_tests,
}

_ARGS: dict[str, tuple[dict[str, str], set[str]]] = {
    # name: ({arg: kind}, required)
    "read_file": ({"path": "str", "start": "int", "end": "int"}, {"path"}),
    "list_files": ({"glob": "str"}, {"glob"}),
    "search": ({"pattern": "str", "glob": "str"}, {"pattern"}),
    "edit_file": ({"path": "str", "search": "str", "replace": "str"}, {"path", "search", "replace"}),
    "write_file": ({"path": "str", "content": "str"}, {"path", "content"}),
    "run_command": ({"command": "str"}, {"command"}),
    "run_tests": ({"target": "str"}, set()),
}

_DESCRIPTIONS = {
    "read_file": "Read a text file of the repository with numbered lines (at most 400 lines and 20,000 characters "
                 "per call; the last line says where to continue).",
    "list_files": "List repository files matching a glob (*.py = top level, **/*.py = any depth).",
    "search": "Search repository files for a regular expression; optional glob limits the files.",
    "edit_file": "Replace one exact occurrence of search text in a file with replace text.",
    "write_file": "Create or replace a whole file with the given content.",
    "run_command": "Run a shell command in the repository root and return its exit code and output.",
    "run_tests": "Run the test suite, or one test file (or class for .NET) given as target.",
}


def tool_schemas(mode: str = "ask") -> list[dict]:
    schemas = []
    for name, (kinds, required) in _ARGS.items():
        if mode == "plan" and name not in READ_ONLY:
            continue
        props = {k: {"type": "string" if v == "str" else "integer"} for k, v in kinds.items()}
        schemas.append({"type": "function", "function": {
            "name": name, "description": _DESCRIPTIONS[name],
            "parameters": {"type": "object", "properties": props, "required": sorted(required)},
        }})
    return schemas


def _valid(name: str, args: dict) -> bool:
    kinds, required = _ARGS[name]
    if not required <= set(args) or not set(args) <= set(kinds):
        return False
    for key, value in args.items():
        if kinds[key] == "str":
            if not isinstance(value, str):
                return False
        elif value is not None and (not isinstance(value, int) or isinstance(value, bool)):
            return False
    return True


def run_tool(session, name: str, arguments: str) -> str:
    """Run one tool call; never raises (except KeyboardInterrupt)."""
    try:
        try:
            args = json.loads(arguments or "{}")
        except ValueError:
            return f"error: invalid arguments for {name}"
        if not isinstance(args, dict):
            return f"error: invalid arguments for {name}"
        if name not in TOOLS:
            return f"error: unknown tool {name}"
        if not _valid(name, args):
            return f"error: invalid arguments for {name}"
        if getattr(session, "mode", "ask") == "plan" and name not in READ_ONLY:
            return f"error: {name} is not available in plan mode"
        return TOOLS[name](session, **args)
    except ToolError as err:
        return f"error: {err}"
    except OSError as err:
        return f"error: {err}"
    except Exception as err:  # noqa: BLE001 - a tool failure goes back to the model
        return f"error: {name} failed: {err}"
