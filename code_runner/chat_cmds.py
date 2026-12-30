"""Slash commands of the interactive session (T21 completes the table)."""

import difflib
import math
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from code_runner import (
    chat_llm,
    chat_perm,
    chat_snap,
    chat_store,
    chat_tools,
    chat_ui,
    config,
    gitops,
    preflight,
    runners,
)
from code_runner.halt import Halt
from code_runner.prompts import INIT_SYSTEM

INIT_FILES = ("README.md", "README.rst", "README.txt", "pyproject.toml", "setup.cfg", "requirements.txt",
              "package.json", "Cargo.toml", "go.mod", "pom.xml", "Makefile", "CMakeLists.txt")


def _help(session, arg: str) -> None:
    for name in COMMANDS:
        print(f"{name:<13} {HELP[name]}")
    print("@path         attach a file's text to the request")
    print("!command      run a shell command (same allow and deny rules)")


def _money(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.4f}"


def cost_lines(session) -> list[str]:
    tokens = session.meta.get("total_tokens") or 0
    cost = session.meta.get("total_cost_usd")
    run_tokens = session.run_tokens + tokens - session.tokens_at_load
    if session.run_cost is None or cost is None or session.cost_at_load is None:
        run_cost = None
    else:
        run_cost = session.run_cost + cost - session.cost_at_load
    if session.last_usage is None:
        last = "last request: none"
    else:
        last = f"last request: tokens {session.last_usage[0]}, cost {_money(session.last_usage[1])}"
    remaining_cost = None if cost is None else max(0.0, session.max_cost - cost)
    return [
        f"session {session.id}: tokens {tokens}, cost {_money(cost)}",
        f"program run: tokens {run_tokens}, cost {_money(run_cost)}",
        last,
        f"remaining: tokens {max(0, session.max_tokens - tokens)}, cost {_money(remaining_cost)}",
    ]


def _cost(session, arg: str) -> None:
    for line in cost_lines(session):
        print(line)


def _model(session, arg: str) -> None:
    name = arg.strip()
    if not name:
        print(f"model: {session.model}")
        return
    import litellm

    litellm.suppress_debug_info = True  # else litellm prints "Provider List: ..." for an unknown provider
    try:
        missing = litellm.validate_environment(model=name)["missing_keys"]
    except Exception as err:  # noqa: BLE001 - any failure leaves the model unchanged
        print(f"error: {err}; model unchanged")
        return
    if missing:
        print(f"error: API key missing: {', '.join(missing)} (needed by {name}); model unchanged")
        return
    problem = preflight.unknown_model(name)
    if problem:
        print(f"error: {problem}; model unchanged")
        return
    session.model = name
    session.save()
    print(f"model: {name}")


def _compact(session, arg: str) -> None:
    chat_store.compact(session)


def _new(session, arg: str) -> None:
    if chat_store.has_request(session.messages):
        session.save()
        chat_store.archive_current(session.root)
    session.reset(None)
    print(f"new session {session.id}")


def _strip_fence(text: str) -> str:
    stripped = text.strip()
    lines = stripped.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]) + "\n"
    return text


def _init(session, arg: str) -> None:
    root = Path(session.root)
    blocks = []
    for name in INIT_FILES:
        if len(blocks) >= 10:
            break
        path = root / name
        if not path.is_file():
            continue
        try:
            chat_tools.check_path(root, name)
        except chat_tools.ToolError:
            print(f"not sent to the model (ignored): {name}")
            continue
        text = path.read_text("utf-8", errors="replace")
        blocks.append(f"## {name}\n{runners.truncate(text, 4000)}")
    rules = config.load_ignore(root)
    layout = sorted({f.split("/")[0] for f in gitops.tracked_files(root)
                     if not rules.match(f) and not rules.match(f.lower())})
    blocks.append("## layout\n" + "\n".join(layout))
    msgs = [{"role": "system", "content": INIT_SYSTEM}, {"role": "user", "content": "\n\n".join(blocks)}]
    try:
        result = chat_llm.stream_turn(session, msgs, [])
        text = result.text or ""
        if not text.strip() and not result.cut:
            raise ValueError("empty reply")
    except Exception as err:  # noqa: BLE001 - includes Halt for a limit
        print(f"error: /init failed: {chat_llm.error_text(err, root, '/init')}; AGENT.md not written")
        return
    print()
    if result.cut:
        print(f"error: /init failed: the reply was cut off at {chat_llm.MAX_REPLY_TOKENS} tokens; AGENT.md not written")
        return
    text = _strip_fence(text)
    target = root / "AGENT.md"
    prompt = "AGENT.md exists; overwrite it? [y/n] " if target.exists() else "Write AGENT.md? [y/n] "
    answer = session.read_line(prompt)
    if answer is None or not answer.strip().lower().startswith("y"):
        print("AGENT.md not written")
        return
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    session.agent_md = text
    print("AGENT.md written (used from the next session or /new)")


def _first_request(data: dict) -> str:
    for m in data.get("messages") or []:
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        content = m.get("content")
        if not isinstance(content, str) or content.startswith("(note:"):
            continue
        line = content.split("<file ")[0]
        line = (line.splitlines() or [""])[0]
        return line[:60]
    return "(earlier requests summarised)"


def _local_time(stored) -> str:
    """The stored UTC time as local YYYY-MM-DD HH:MM, for display only."""
    try:
        return datetime.fromisoformat(stored).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OverflowError, OSError):
        return "unknown time"


def pick_session(root, read_line) -> tuple[str, dict | None]:
    """List saved sessions and ask for one. Return ("none"|"cancelled"|"chosen", data)."""
    entries = chat_store.list_sessions(Path(root))
    if not entries:
        print("no saved sessions")
        return "none", None
    for i, (_path, data) in enumerate(entries, 1):
        print(f"{i}. {data['id']}  {_local_time(data.get('started_at'))}  {_first_request(data)}")
    answer = read_line(f"Resume which session [1-{len(entries)}, empty to cancel]: ")
    try:
        n = int((answer or "").strip())
    except ValueError:
        n = 0
    if not 1 <= n <= len(entries):
        return "cancelled", None
    return "chosen", entries[n - 1][1]


def _resume(session, arg: str) -> None:
    if chat_store.has_request(session.messages):
        session.save()
        chat_store.save_copy(session)
    status, data = pick_session(session.root, session.read_line)
    if status == "cancelled":
        print("resume cancelled")
    if data is None:
        return
    session.reset(data)
    session.save()
    cost = session.meta.get("total_cost_usd")
    print(f"resumed session {session.id} ({len(session.messages)} messages, "
          f"tokens {session.meta.get('total_tokens') or 0}, cost {_money(cost)})")


def _exit(session, arg: str) -> str:
    return "exit"


def _diff(session, arg: str) -> None:
    diff = chat_snap.session_diff(session)
    print(chat_ui.colour_diff(diff) if diff else "no changes in this session")


def _test(session, arg: str) -> None:
    if session.runner is None:
        print("no test runner detected")
        return
    target = arg or None
    try:
        cmd = chat_tools._test_cmd(session, target)
    except chat_tools.ToolError as err:
        print(f"error: {err}")
        return
    try:
        code, out = runners.run(cmd, session.root)
    except Halt:
        print(f"test runner error: cannot start {cmd[0]}")
        return
    status, short = chat_tools.test_report(session, code, out,
                                           baseline_ok=(not arg and not session.snapshots))
    print(short)
    if status.startswith("test runner error"):
        print(runners.truncate(out))


def _undo(session, arg: str) -> None:
    chat_snap.undo(session)


def _commit(session, arg: str) -> None:
    chat_snap.commit_session(session, arg)


def _retry(session, arg: str) -> None:
    session.retry_request()


_LIMIT_USAGE = "usage: /limit tokens <n> | /limit cost <usd>"


def _limit(session, arg: str) -> None:
    parts = arg.split()
    if not parts:
        spent = session.meta.get("total_cost_usd")
        cost = "cost unknown" if spent is None else f"cost ${spent:.4f}"
        print(f"limits: tokens {session.meta.get('total_tokens') or 0}/{session.max_tokens}, "
              f"{cost}/${session.max_cost:.2f}")
        return
    if len(parts) != 2 or parts[0].lower() not in ("tokens", "cost"):
        print(_LIMIT_USAGE)
        return
    kind, value = parts[0].lower(), parts[1]
    try:
        if kind == "tokens":
            n = int(value)
            if n <= 0:
                raise ValueError
            session.max_tokens = n
            session.budget.max_tokens = n
            session.save()
            print(f"token limit set to {n}")
        else:
            usd = float(value)
            if not math.isfinite(usd) or usd <= 0:
                raise ValueError
            session.max_cost = usd
            session.budget.max_cost = usd
            session.save()
            print(f"cost limit set to ${usd:.2f}")
    except ValueError:
        print(_LIMIT_USAGE)


def _plan(session, arg: str) -> None:
    print(chat_perm.toggle_plan(session))


_PERM_USAGE = "usage: /permissions [mode ask|accept-edits|plan | allow <command> | reset]"


def _permissions(session, arg: str) -> None:
    parts = arg.split()
    if not parts:
        if session.allow_all_edits:
            edits = "always allowed this session"
        elif session.mode == "accept-edits":
            edits = "no question"
        else:
            edits = "ask"
        print(f"mode: {session.mode}")
        print(f"edits: {edits}")
        print(f"allow_commands (config): {', '.join(session.cfg.allow_commands) or 'none'}")
        print(f"allowed this session: {', '.join(session.allowed_commands) or 'none'}")
        return
    sub = parts[0].lower()
    if sub == "mode" and len(parts) == 2 and parts[1] in ("ask", "accept-edits", "plan"):
        if parts[1] == "plan" and session.mode != "plan":
            session.prev_mode = session.mode
        session.mode = parts[1]
        session.save()
        print(f"mode: {session.mode}")
    elif sub == "allow" and len(parts) == 2:
        if parts[1] not in session.allowed_commands:
            session.allowed_commands.append(parts[1])
        session.save()
        print(f"allowed this session: {parts[1]}")
    elif sub == "reset" and len(parts) == 1:
        session.allowed_commands.clear()
        session.allow_all_edits = False
        session.save()
        print("session permissions cleared")
    else:
        print(_PERM_USAGE)


COMMANDS: dict[str, Callable[..., str | None]] = {
    "/help": _help, "/exit": _exit, "/quit": _exit, "/new": _new, "/clear": _new, "/compact": _compact,
    "/model": _model, "/cost": _cost, "/limit": _limit, "/retry": _retry, "/diff": _diff, "/undo": _undo,
    "/test": _test, "/commit": _commit, "/plan": _plan, "/permissions": _permissions, "/init": _init,
    "/resume": _resume,
}

HELP: dict[str, str] = {
    "/help": "show this list",
    "/exit": "save the session and leave",
    "/quit": "same as /exit",
    "/new": "save this session and start a new one",
    "/clear": "same as /new",
    "/compact": "replace older messages with a summary",
    "/model": "show or change the model",
    "/cost": "show tokens and cost (session, program run, last request, remaining)",
    "/init": "generate AGENT.md from the repository",
    "/resume": "resume a saved session",
    "/diff": "show the changes made in this session",
    "/test": "run the tests (or one target) and show the result",
    "/undo": "revert the last request that changed files",
    "/commit": "commit the session's changes (empty message offers generate)",
    "/retry": "send the last request again",
    "/limit": "show or change the session limits",
    "/plan": "toggle plan mode (read-only tools; go to implement)",
    "/permissions": "show or change the permission mode and allow list",
}


def run_command_line(session, line: str) -> str | None:
    name, _, arg = line.strip().partition(" ")
    func = COMMANDS.get(name.lower())
    if func is None:
        # compared without the slash: with it, /nope would match /new
        near = difflib.get_close_matches(name.lower()[1:], [c[1:] for c in COMMANDS], n=1)
        print(f"unknown command, did you mean /{near[0]}?" if near else "unknown command, try /help")
        return None
    return func(session, arg.strip())
