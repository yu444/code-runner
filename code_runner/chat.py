"""Interactive session: start-up, prompt loop and the minimal tool loop (HLD 9)."""

import argparse
import json
import re
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from code_runner import (
    __version__,
    budget,
    chat_cmds,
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
from code_runner.halt import Halt, PreconditionError
from code_runner.prompts import CHAT_SYSTEM

MAX_TOOL_CALLS = 40
MAX_INVALID_CALLS = 3
INTERRUPT_NOTE = "(note: the previous request was interrupted by the developer)"
BARE_WORDS = {"help": "/help", "?": "/help", "exit": "/exit", "quit": "/exit"}
_MENTION = re.compile(r"(?<!\S)@(\S+)")


def install_break_handler() -> None:
    """On Windows make Ctrl-Break raise KeyboardInterrupt like Ctrl-C (default action kills the process)."""
    if sys.platform == "win32":
        signal.signal(signal.SIGBREAK, signal.default_int_handler)


def expand_mentions(session, text: str) -> str:
    """Attach each @path as a numbered file block; raise ToolError naming the path when refused."""
    parts: list[str] = []
    pos = 0
    for m in _MENTION.finditer(text):
        path = m.group(1).rstrip(".,;:!?)")
        if not path:
            continue
        try:
            out = chat_tools.read_file(session, path)
            rel = chat_tools.check_path(session.root, path)
        except chat_tools.ToolError as err:
            raise chat_tools.ToolError(f"cannot attach @{path}: {err}") from None
        if out.startswith("error:"):
            raise chat_tools.ToolError(f"cannot attach @{path}: {out[7:].strip()}")
        end = m.start() + 1 + len(path)
        parts.append(text[pos:end])
        parts.append(f"\n\n<file {rel}>\n{out}\n</file>\n")
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _input(prompt: str) -> str | None:
    try:
        return input(prompt)
    except EOFError:
        return None


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Session:
    def __init__(self, root: Path, model: str, cfg: config.Config, runner: runners.Runner | None,
                 agent_md: str | None, max_cost: float, max_tokens: int, data: dict | None = None) -> None:
        self.root = Path(root)
        self.model = model
        self.cfg = cfg
        self.runner = runner
        self.agent_md = agent_md
        self.max_cost = max_cost
        self.max_tokens = max_tokens
        self.run_tokens = 0
        self.run_cost: float | None = 0.0
        self.reset(data)

    def reset(self, data: dict | None) -> None:
        """Start a new session (data None) or load a saved one; the outgoing spend goes to the run totals."""
        cfg = self.cfg
        if hasattr(self, "meta"):
            self.run_tokens += (self.meta.get("total_tokens") or 0) - self.tokens_at_load
            cost = self.meta.get("total_cost_usd")
            if cost is None or self.cost_at_load is None or self.run_cost is None:
                self.run_cost = None
            else:
                self.run_cost += cost - self.cost_at_load
        self.current_request_text = ""
        self.last_request = ""
        self.last_usage: tuple[int, float | None] | None = None
        if data is None:
            self.id = chat_store.new_id()
            self.started_at = _now()
            try:
                self.start_head = gitops.head_sha(self.root)
            except gitops.GitError:
                self.start_head = ""
            self.mode = cfg.permission_mode
            self.allowed_commands: list[str] = []
            self.allow_all_edits = False
            self.meta: dict = {"total_tokens": 0, "total_cost_usd": 0.0}
            self.messages: list[dict] = [{"role": "system",
                                          "content": build_system_prompt(self.root, self.agent_md)}]
            self.snapshots: list[dict] = []
            self.undone_paths: list[str] = []
        else:
            self.id = str(data["id"])
            self.started_at = data.get("started_at") or _now()
            self.start_head = data.get("start_head") or ""
            self.mode = data.get("mode") or cfg.permission_mode
            self.allowed_commands = list(data.get("allowed_commands") or [])
            self.allow_all_edits = bool(data.get("allow_all_edits", False))
            cost = data.get("total_cost_usd", 0.0)
            self.meta = {"total_tokens": data.get("total_tokens") or 0,
                         "total_cost_usd": 0.0 if "total_cost_usd" not in data else cost}
            self.messages = list(data["messages"])
            self.snapshots = list(data.get("snapshots") or [])
            self.undone_paths = list(data.get("undone_paths") or [])
            if isinstance(data.get("max_cost"), (int, float)) and not isinstance(data.get("max_cost"), bool):
                self.max_cost = float(data["max_cost"])
            if isinstance(data.get("max_tokens"), int) and not isinstance(data.get("max_tokens"), bool):
                self.max_tokens = data["max_tokens"]
        self.tokens_at_load = self.meta.get("total_tokens") or 0
        self.cost_at_load = self.meta.get("total_cost_usd")
        self.prev_mode = cfg.permission_mode if cfg.permission_mode != "plan" else "ask"
        self.denials = 0
        self.baseline_failures: list[str] | None = None
        self.stop_reason: str = ""
        self.request_no = max((s.get("request", 0) for s in self.snapshots), default=0)
        self.budget = budget.Budget(self.max_tokens, self.max_cost, state=self)  # type: ignore[arg-type]

    def save(self) -> None:
        chat_store.save(self)

    def log_call(self, *args, **kwargs) -> None:
        """Budget calls this; the batch run_log.csv is not written by a session."""

    def to_dict(self) -> dict:
        return {
            "id": self.id, "started_at": self.started_at, "start_head": self.start_head, "model": self.model,
            "mode": self.mode, "allowed_commands": self.allowed_commands, "allow_all_edits": self.allow_all_edits,
            "total_tokens": self.meta.get("total_tokens") or 0, "total_cost_usd": self.meta.get("total_cost_usd"),
            "messages": self.messages, "max_cost": self.max_cost, "max_tokens": self.max_tokens,
            "snapshots": self.snapshots, "undone_paths": self.undone_paths,
        }

    def read_line(self, prompt: str) -> str | None:
        return _input(prompt)

    def handle_line(self, text: str) -> str | None:
        try:
            bare = BARE_WORDS.get(text.strip().lower())
            if bare:
                return chat_cmds.run_command_line(self, bare)
            if text.strip().lower() == "go" and self.mode == "plan":
                self.mode = self.prev_mode
                self.save()
                print(f"plan mode off (mode: {self.mode}); implementing the plan")
                self.run_request(chat_perm.GO_TEXT)
                return None
            if text.startswith("/"):
                return chat_cmds.run_command_line(self, text)
            if text.startswith("!"):
                self.run_bang(text[1:].strip())
                return None
            self.run_request(text)
        except Exception as err:  # noqa: BLE001 - a session never exits 1 (HLD 9.1)
            print(f"error: {err}")
        return None

    def run_request(self, text: str) -> None:
        self.last_request = text
        try:
            content = expand_mentions(self, text)
        except chat_tools.ToolError as err:
            print(f"error: {err}")
            return
        self.denials = 0
        self.stop_reason = ""
        if self.mode == "plan":
            content = content + "\n\n" + chat_perm.PLAN_NOTE
        self.request_no += 1
        self.current_request_text = text
        tokens0, cost0 = self._baseline()
        self.messages.append({"role": "user", "content": content})
        self.save()
        try:
            self._auto_compact()
            self._loop(tokens0, cost0)
        finally:
            self._set_usage(tokens0, cost0)
            chat_snap.record_after(self)

    def _baseline(self) -> tuple[int, float | None]:
        return self.meta.get("total_tokens") or 0, self.meta.get("total_cost_usd")

    def _set_usage(self, tokens0: int, cost0: float | None) -> None:
        tokens, cost = self._baseline()
        self.last_usage = (tokens - tokens0, None if cost is None or cost0 is None else cost - cost0)

    def _auto_compact(self) -> None:
        try:
            count = chat_store.token_count(self)
        except Exception:  # noqa: BLE001 - an unknown count means no compaction
            count = 0
        window = chat_store.context_window(self.model)
        if count > 0.8 * window:
            print(f"notice: conversation uses {count} of {window} tokens (over 80%); compacting")
            chat_store.compact(self)

    def retry_request(self) -> None:
        if not self.last_request:
            print("nothing to retry")
            return
        last = self.messages[-1] if self.messages else {}
        if last.get("role") == "user" and not str(last.get("content") or "").startswith("(note:"):
            tokens0, cost0 = self._baseline()
            try:
                self._loop(tokens0, cost0)
            finally:
                self._set_usage(tokens0, cost0)
                chat_snap.record_after(self)
        else:
            self.run_request(self.last_request)

    def run_bang(self, command: str) -> None:
        if not command:
            print("usage: !<command>")
            return
        try:
            out = chat_tools.execute_command(self, command)
        except chat_tools.ToolError as err:
            print(f"error: {err}")
            return
        except KeyboardInterrupt:
            print("interrupted")
            return
        print(out)

    def _close_calls(self, note: str) -> None:
        """Answer every tool call of the last assistant message that has no tool message yet."""
        answered = set()
        for msg in reversed(self.messages):
            if msg.get("role") == "tool":
                answered.add(msg.get("tool_call_id"))
                continue
            if msg.get("role") == "assistant":
                for call in msg.get("tool_calls") or []:
                    if call["id"] not in answered:
                        self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": note})
            break
        self.save()

    def _files_changed(self) -> int:
        snap = next((s for s in self.snapshots if s.get("request") == self.request_no), None)
        if snap is None or not snap.get("sha"):
            return 0
        changes = gitops.name_status(self.root, snap["sha"], gitops.worktree_tree(self.root))
        hidden = chat_snap.was_hidden(self.root, [snap["sha"]])
        return sum(1 for c, p in changes if c != "A" or not hidden(p))

    def _loop(self, tokens0: int, cost0: float | None) -> None:
        executed = invalid = tests = 0
        try:
            while True:
                try:
                    result = chat_llm.stream_turn(self, self.messages, chat_tools.tool_schemas(self.mode))
                except Halt as err:
                    if err.detail.endswith("tokens"):
                        print(f"\nlimit reached: session token limit {self.max_tokens} "
                              "(raise it with /limit tokens N)")
                    else:
                        print(f"\nlimit reached: session cost limit ${self.max_cost:.2f} "
                              "(raise it with /limit cost USD)")
                    return
                except Exception as err:  # noqa: BLE001 - network or HTTP errors end the request only
                    print(f"\nerror: {chat_llm.error_text(err, self.root)}")
                    return
                msg: dict = {"role": "assistant", "content": result.text}
                if result.tool_calls:
                    msg["tool_calls"] = [
                        {"id": c["id"], "type": "function",
                         "function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in result.tool_calls
                    ]
                self.messages.append(msg)
                self.save()
                print()
                if result.cut:
                    print(f"note: the reply was cut off at {chat_llm.MAX_REPLY_TOKENS} tokens; type continue for the rest")
                if not result.tool_calls:
                    self._print_summary(tests, tokens0, cost0)
                    return
                for call in result.tool_calls:
                    print(chat_ui.tool_line(*_describe(call["name"], call["arguments"])).rstrip())
                    out = chat_tools.run_tool(self, call["name"], call["arguments"])
                    if out.startswith("error: "):
                        print("failed: " + " ".join(out.removeprefix("error: ").split()))
                    elif call["name"] in ("run_command", "run_tests"):
                        print(chat_ui.tool_output(out))
                    content = out if call["name"] in chat_tools.OWN_LIMIT else runners.truncate(out)
                    self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
                    self.save()
                    executed += 1
                    if call["name"] == "run_tests":
                        tests += 1
                    if out.startswith(("error: unknown tool ", "error: invalid arguments for ")):
                        invalid += 1
                    else:
                        invalid = 0
                    if getattr(self, "stop_reason", ""):
                        self._close_calls("not run: request stopped")
                        print("request stopped: no snapshot was taken; nothing was changed")
                        self.stop_reason = ""
                        return
                    if getattr(self, "denials", 0) >= chat_perm.MAX_DENIALS:
                        self._close_calls("not run: request stopped")
                        self.denials = 0
                        print(f"request stopped: denied {chat_perm.MAX_DENIALS} times in a row. "
                              "What should I do instead?")
                        return
                    if invalid == MAX_INVALID_CALLS:
                        self._close_calls("not run: request stopped")
                        print(f"request stopped: {MAX_INVALID_CALLS} invalid tool calls in a row")
                        return
                    if executed >= MAX_TOOL_CALLS:
                        self._close_calls("not run: request stopped")
                        print(f"request stopped: {MAX_TOOL_CALLS} tool calls (type a new request to continue)")
                        return
        except KeyboardInterrupt:
            self._close_calls("not run: interrupted")
            self.messages.append({"role": "user", "content": INTERRUPT_NOTE})
            self.save()
            print("\ninterrupted")

    def _print_summary(self, tests: int, tokens0: int, cost0: float | None) -> None:
        tokens = (self.meta.get("total_tokens") or 0) - tokens0
        total_cost = self.meta.get("total_cost_usd")
        cost = "unknown" if total_cost is None or cost0 is None else f"${total_cost - cost0:.4f}"
        print(f"done: files changed {self._files_changed()}, tests run {tests}, tokens {tokens}, cost {cost}")


def _describe(name: str, arguments: str) -> tuple[str, str]:
    verbs = {"read_file": ("read", "path"), "edit_file": ("edit", "path"), "write_file": ("write", "path"),
             "list_files": ("list", "glob"), "search": ("search", "pattern"),
             "run_command": ("run", "command"), "run_tests": ("test", "target")}
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        return name, ""
    if name not in verbs:
        return name, ""
    verb, key = verbs[name]
    value = args.get(key) if isinstance(args, dict) else None
    if not isinstance(value, str):
        return ("test", "") if name == "run_tests" else (name, "")
    return verb, value


def build_system_prompt(root: Path, agent_md: str | None) -> str:
    files = gitops.tracked_files(root)
    folders = sorted({f.split("/")[0] for f in files if "/" in f})
    text = CHAT_SYSTEM + f"\n\nRepository: {len(files)} tracked files; top-level folders: {', '.join(folders)}"
    if agent_md:
        text += f"\n\nProject rules from AGENT.md:\n{agent_md}"
    return text


def banner(session: Session) -> str:
    if session.agent_md is not None:
        agent = "loaded"
    elif (session.root / "AGENT.md").is_file():
        agent = "not loaded (it matches the ignore rules)"
    else:
        agent = "none (/init creates it)"
    return "\n".join([
        f"code-runner {__version__} interactive session",
        f"repo: {session.root}",
        f"model: {session.model}",
        f"mode: {session.mode}",
        f"AGENT.md: {agent}",
        "tests: " + ("available" if session.runner is not None else "none found (/test is unavailable)"),
        "type a request in plain words; type /help for commands, /exit to leave",
    ])


def _read_request(session: Session) -> str | None:
    line = session.read_line("> ")
    if line is None:
        return None
    while line.endswith("\\"):
        more = session.read_line("... ")
        if more is None:
            return line[:-1]
        line = line[:-1] + "\n" + more
    return line


def main(args: argparse.Namespace) -> int:
    chat_ui.setup_console()
    install_break_handler()
    print("starting...", flush=True)  # before litellm is imported, which can take a minute
    try:
        root, model = preflight.check_chat(args, Path.cwd())
    except PreconditionError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    gitops.ensure_excluded(root)
    cfg = config.load_config(root)
    try:
        runner: runners.Runner | None = runners.detect(root, cfg)
    except PreconditionError:
        runner = None
    agent_path = root / "AGENT.md"
    agent_md = None
    if agent_path.is_file():
        try:
            chat_tools.check_path(root, "AGENT.md")
            agent_md = agent_path.read_text("utf-8", errors="replace")
        except chat_tools.ToolError:
            pass  # the banner says so

    path = root / chat_store.SESSION_DIR / "session.json"
    data = None
    if args.resume and not args.continue_:
        if path.exists():
            try:
                chat_store.load(path)
                chat_store.archive_current(root)
            except ValueError:
                print("warning: saved session is unreadable, starting a new one")
                path.replace(path.with_name("session.json.bad"))
        status, data = chat_cmds.pick_session(root, _input)
        if status == "cancelled":
            print("resume cancelled; new session")
    elif args.continue_:
        try:
            data = chat_store.load(path) if path.exists() else None
            if data is None or not chat_store.has_request(data["messages"]):
                newest = chat_store.list_sessions(root, 1)
                data = newest[0][1] if newest else None
        except ValueError:
            print("warning: saved session is unreadable, starting a new one")
            path.replace(path.with_name("session.json.bad"))
    elif path.exists():
        chat_store.archive_current(root)
    session_model = args.model or ((data or {}).get("model") if args.continue_ else None) or model
    session = Session(root, session_model, cfg, runner, agent_md, args.max_cost, args.max_tokens, data)

    print(banner(session))
    if data is not None:
        print(f"continued session {session.id} ({len(session.messages)} messages)")
    first_interrupt: float | None = None
    while True:
        try:
            line = _read_request(session)
        except KeyboardInterrupt:
            now = time.monotonic()
            if first_interrupt is not None and now - first_interrupt <= 1.0:
                print()
                break
            first_interrupt = now
            print("\n(press Ctrl-C again to exit)")
            continue
        first_interrupt = None
        if line is None:
            break
        if not line.strip():
            continue
        try:
            if session.handle_line(line) == "exit":
                break
        except KeyboardInterrupt:
            print("interrupted")
    if not chat_store.has_request(session.messages):
        print("no requests; session not saved")
        return 0
    session.save()
    for text in chat_cmds.cost_lines(session):
        print(text)
    print(f"session saved: {session.id}")
    return 0
