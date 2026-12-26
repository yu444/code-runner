"""Permission question, the gate for changes and commands, and plan mode (T16, T19)."""

from code_runner import chat_ui

QUESTION ="Allow? [y]es / [n]o / [a]lways this session / [e]dit instruction "
DENIED = "denied by the developer"
PLAN_NOTE = ("(plan mode: only read-only tools are available. Read what you need and reply with a "
             "numbered step-by-step plan. Do not change files.)")
GO_TEXT = "implement the plan"
MAX_DENIALS = 3


def ask_permission(session, kind: str, preview: str) -> str:
    """Return "y", "n", "a" or "e" + instruction text."""
    print(chat_ui.colour_diff(preview) if kind in ("edit", "write") else preview)
    print(QUESTION, end="", flush=True)
    answer = session.read_line("")
    if answer is None:
        print()
        return "n"
    a = answer.strip().lower()
    if a.startswith("y"):
        return "y"
    if a.startswith("a"):
        return "a"
    if not a.startswith("e"):
        return "n"
    print("Instruction: ", end="", flush=True)
    text = session.read_line("")
    if text is None:
        print()
        return "n"
    text = text.strip()
    return "e" + text if text else "n"


def gate(session, kind: str, preview: str, command: str = "") -> str | None:
    """Return None to run the change; otherwise the tool result text for the model."""
    if kind in ("edit", "write") and (getattr(session, "allow_all_edits", False)
                                      or getattr(session, "mode", "ask") == "accept-edits"):
        return None
    answer = ask_permission(session, kind, preview)
    if answer == "n":
        session.denials = getattr(session, "denials", 0) + 1
        return DENIED
    session.denials = 0
    if answer.startswith("e"):
        return answer[1:]
    if answer == "a":
        if kind == "command":
            words = command.split()
            if words and words[0] not in session.allowed_commands:
                session.allowed_commands.append(words[0])
        else:
            session.allow_all_edits = True
        session.save()
    return None


def toggle_plan(session) -> str:
    """Switch plan mode on or off; return the line to print."""
    if session.mode != "plan":
        session.prev_mode = session.mode
        session.mode = "plan"
        session.save()
        return "plan mode on: only read-only tools; type go to implement the plan, /plan to leave"
    session.mode = getattr(session, "prev_mode", "ask") or "ask"
    session.save()
    return f"plan mode off (mode: {session.mode})"
