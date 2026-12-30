"""Session file store: .agent_run/chat/session.json and past sessions (HLD 9.3)."""

import json
import os
import secrets
from datetime import UTC, datetime
from pathlib import Path

from code_runner import chat_llm, runners, state
from code_runner.prompts import COMPACT_SYSTEM

SESSION_DIR = ".agent_run/chat"
DEFAULT_WINDOW = 100_000


def new_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(2)


def has_request(messages: list) -> bool:
    """True once a request was made: only a request, or a note about one, adds a user message."""
    return any(isinstance(m, dict) and m.get("role") == "user" for m in messages)


def save(session) -> None:
    """Write session.json; a session without a request is never written (UC-14 First-time user, rule 6)."""
    if not has_request(session.messages):
        return
    root = Path(session.root)
    (root / ".agent_run" / "chat").mkdir(parents=True, exist_ok=True)
    state.RunState(root).write_json("chat/session.json", session.to_dict())


def load(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text("utf-8"))
    except (OSError, ValueError) as err:
        raise ValueError(f"unreadable session file: {err}") from None
    if not isinstance(data, dict) or "id" not in data or "model" not in data \
            or not isinstance(data.get("messages"), list):
        raise ValueError("invalid session file")
    return data


def _safe_id(sid: str) -> str:
    if not sid or any(c in sid for c in '/\\:*?"<>|') or sid in (".", ".."):
        return new_id()
    return sid


def archive_current(root: Path) -> None:
    current = Path(root) / SESSION_DIR / "session.json"
    try:
        sid = str(load(current)["id"])
    except ValueError:
        sid = new_id()
    sid = _safe_id(sid)
    dest_dir = current.parent / "sessions"
    dest_dir.mkdir(parents=True, exist_ok=True)
    os.replace(current, dest_dir / f"{sid}.json")


def save_copy(session) -> Path:
    root = Path(session.root)
    (root / SESSION_DIR / "sessions").mkdir(parents=True, exist_ok=True)
    name = f"{_safe_id(str(session.id))}.json"
    state.RunState(root).write_json(f"chat/sessions/{name}", session.to_dict())
    return root / SESSION_DIR / "sessions" / name


def list_sessions(root: Path, limit: int = 10) -> list[tuple[Path, dict]]:
    folder = Path(root) / SESSION_DIR / "sessions"
    if not folder.is_dir():
        return []
    files = []
    for p in folder.glob("*.json"):
        try:
            files.append((p.stat().st_mtime, p))
        except OSError:
            continue
    files.sort(key=lambda t: t[0], reverse=True)
    out: list[tuple[Path, dict]] = []
    for _, p in files:
        try:
            data = load(p)
        except ValueError:
            bad = p.with_name(p.name + ".bad")
            os.replace(p, bad)
            print(f"warning: session file {p.name} is unreadable; renamed to {bad.name}")
            continue
        if not has_request(data["messages"]):  # written by an older version
            continue
        out.append((p, data))
        if len(out) >= limit:
            break
    return out


def context_window(model: str) -> int:
    import litellm

    try:
        n = litellm.get_model_info(model)["max_input_tokens"]
    except Exception:  # noqa: BLE001 - any failure means the window is unknown
        return DEFAULT_WINDOW
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else DEFAULT_WINDOW


def token_count(session) -> int:
    import litellm

    return litellm.token_counter(model=session.model, messages=chat_llm.sent_messages(session.messages))


def _transcript(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        role = m.get("role", "")
        if m.get("content"):
            lines.append(f"{role}: {m['content']}")
        for call in m.get("tool_calls") or []:
            lines.append(f"assistant called {call.get('function', {}).get('name', '')}")
    return "\n".join(lines)


def compact(session) -> bool:
    msgs = session.messages
    has_head = bool(msgs) and msgs[0].get("role") == "system"
    head = [msgs[0]] if has_head else []
    rest = msgs[1:] if has_head else list(msgs)
    k = len(rest) - 6
    while k > 0 and rest[k].get("role") == "tool":
        k -= 1
    if k <= 0:
        print("nothing to compact")
        return False
    old = chat_llm.sent_messages(rest)[:k]
    request = [{"role": "system", "content": COMPACT_SYSTEM},
               {"role": "user", "content": runners.truncate(_transcript(old), 12000)}]
    try:
        before = token_count(session)
    except Exception:  # noqa: BLE001
        before = 0
    try:
        result = chat_llm.stream_turn(session, request, [])
        text = (result.text or "").strip()
        if not text and not result.cut:
            raise ValueError("empty summary")
    except Exception as err:  # noqa: BLE001 - includes Halt for a limit
        print(f"error: compact failed: {chat_llm.error_text(err, session.root, '/compact')}; conversation unchanged")
        return False
    print()
    if result.cut:
        print(f"error: compact failed: the reply was cut off at {chat_llm.MAX_REPLY_TOKENS} tokens; conversation unchanged")
        return False
    session.messages = head + [{"role": "user", "content": "(note: summary of the earlier conversation)\n" + text}] \
        + rest[k:]
    session.save()
    try:
        after = token_count(session)
    except Exception:  # noqa: BLE001
        after = 0
    print(f"compacted: tokens before {before}, after {after}")
    return True
