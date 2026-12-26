"""Console set-up and plain output lines for the interactive session (T22 adds colour)."""

import os
import shutil
import sys

DIM = "\x1b[2m"
GREEN = "\x1b[32m"
RED = "\x1b[31m"
RESET = "\x1b[0m"  # the only SGR codes in the project
CUT_LINES = 20
NARROW_COLS = 20  # UC-14 A1 cutoff
_shown = False


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    if sys.platform != "win32":
        return
    try:
        if not sys.stdout.isatty():
            return
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:  # noqa: BLE001, S110 - console tweaks are best effort
        pass


def use_colour(stream=None) -> bool:
    stream = stream or sys.stdout
    if os.environ.get("NO_COLOR", "") != "":
        return False
    force = os.environ.get("FORCE_COLOR")
    if force == "0":
        return False
    if force:
        return True
    try:
        if not stream.isatty():
            return False
        return shutil.get_terminal_size((80, 24)).columns >= NARROW_COLS
    except Exception:  # noqa: BLE001 - never raise from a colour check
        return False


def _on(colour: bool | None) -> bool:
    return use_colour() if colour is None else colour


def dim(text: str, colour: bool | None = None) -> str:
    return f"{DIM}{text}{RESET}" if text and _on(colour) else text


def tool_line(verb: str, detail: str, colour: bool | None = None) -> str:
    return dim(f"{verb} {detail}".rstrip(), colour)


def colour_diff(text: str, colour: bool | None = None) -> str:
    if not _on(colour):
        return text
    out = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        ending = line[len(body):]
        if body.startswith(("+++", "---")):
            out.append(line)
        elif body.startswith("+"):
            out.append(GREEN + body + RESET + ending)
        elif body.startswith("-"):
            out.append(RED + body + RESET + ending)
        else:
            out.append(line)
    return "".join(out)


def cut_lines(text: str, n: int = CUT_LINES) -> str:
    lines = text.splitlines()
    if len(lines) <= n:
        return "\n".join(lines)
    return "\n".join(lines[:n]) + f"\n... {len(lines) - n} more lines"


def tool_output(out: str, colour: bool | None = None) -> str:
    head, _, body = out.partition("\n")
    return dim(head + ("\n" + cut_lines(body) if body.strip() else ""), colour)


def status(text: str) -> None:
    global _shown
    if not use_colour(sys.stdout):
        return
    columns = shutil.get_terminal_size((0, 0)).columns
    if columns < NARROW_COLS:
        return
    sys.stdout.write("\r" + DIM + text[:columns - 1] + RESET)
    sys.stdout.flush()
    _shown = True


def clear_status() -> None:
    global _shown
    if _shown:
        sys.stdout.write("\r\x1b[2K")
        sys.stdout.flush()
        _shown = False
