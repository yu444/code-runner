"""TC-142: colours, status line and console cut of the interactive session (T22)."""

import io
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest

from code_runner import chat_cmds, chat_llm, chat_perm, chat_snap, chat_tools, chat_ui
from code_runner.chat_ui import DIM, GREEN, RED, RESET
from tests.unit.test_chat import fake_factory, make_session, setup  # noqa: F401

PKG = Path(chat_ui.__file__).resolve().parent
DIFF = "--- a\n+++ b\n@@\n+new\n-old\n ctx\n"
HUNDRED = "\n".join(f"line {i}" for i in range(1, 101))


class TTY(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    chat_ui._shown = False


def _cols(monkeypatch, n):
    monkeypatch.setattr(chat_ui.shutil, "get_terminal_size", lambda fallback=None: SimpleNamespace(columns=n))


def test_tc142_colour_forced_on(monkeypatch):
    """TC-142 colour forced on colours diff lines and dims tool lines."""
    monkeypatch.setenv("FORCE_COLOR", "1")
    lines = chat_ui.colour_diff(DIFF).splitlines(keepends=True)
    assert lines[3] == GREEN + "+new" + RESET + "\n"
    assert lines[4] == RED + "-old" + RESET + "\n"
    assert lines[0] == "--- a\n" and lines[1] == "+++ b\n" and lines[2] == "@@\n" and lines[5] == " ctx\n"
    assert chat_ui.tool_line("read", "x.py") == DIM + "read x.py" + RESET


def test_tc142_no_color_env(monkeypatch):
    """TC-142 NO_COLOR wins over FORCE_COLOR."""
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("NO_COLOR", "1")
    assert chat_ui.colour_diff(DIFF) == DIFF
    assert chat_ui.tool_line("read", "x.py") == "read x.py"


def test_tc142_not_a_terminal(monkeypatch):
    """TC-142 no colour when stdout is not a terminal."""
    assert chat_ui.use_colour(io.StringIO()) is False
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    for out in (chat_ui.colour_diff(DIFF), chat_ui.tool_line("read", "x"), chat_ui.tool_output("exit 0\nx")):
        assert "\x1b" not in out


def test_force_color_zero_on_tty(monkeypatch):
    """TC-142 FORCE_COLOR=0 turns colour off on a terminal."""
    monkeypatch.setenv("FORCE_COLOR", "0")
    assert chat_ui.use_colour(TTY()) is False


def test_tty_without_env_is_colour():
    """TC-142 a terminal gets colour."""
    assert chat_ui.use_colour(TTY()) is True


def test_isatty_raises_is_false():
    """TC-142 isatty raising means no colour."""
    class Bad:
        def isatty(self):
            raise ValueError("closed")
    assert chat_ui.use_colour(Bad()) is False


def test_empty_no_color_is_ignored(monkeypatch):
    """TC-142 an empty NO_COLOR is ignored."""
    monkeypatch.setenv("NO_COLOR", "")
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert chat_ui.use_colour(io.StringIO()) is True


def test_colour_diff_keeps_line_endings():
    """TC-142 line endings stay after RESET."""
    assert chat_ui.colour_diff("+a\r\n-b", True) == GREEN + "+a" + RESET + "\r\n" + RED + "-b" + RESET
    assert chat_ui.colour_diff("", True) == ""


def test_tool_line_plain_matches_old_format():
    """TC-142 plain tool line is unchanged."""
    assert chat_ui.tool_line("ran", "pytest   ", False) == "ran pytest"


def test_cut_lines_exactly_20():
    """TC-142 20 lines are not cut."""
    text = "\n".join(f"l{i}" for i in range(20))
    assert chat_ui.cut_lines(text) == text


def test_cut_lines_21():
    """TC-142 21 lines are cut to 20 plus a marker."""
    lines = [f"l{i}" for i in range(21)]
    assert chat_ui.cut_lines("\n".join(lines)) == "\n".join(lines[:20]) + "\n... 1 more lines"


def test_cut_lines_100():
    """TC-142 100 lines show 20 and the count."""
    out = chat_ui.cut_lines(HUNDRED).split("\n")
    assert len(out) == 21 and out[19] == "line 20" and out[-1] == "... 80 more lines"


def test_cut_lines_crlf_and_unicode():
    """TC-142 CRLF and Chinese text."""
    out = chat_ui.cut_lines("".join(f"你好 {i}\r\n" for i in range(25))).split("\n")
    assert len(out) == 21 and out[0] == "你好 0" and out[-1] == "... 5 more lines"


def test_tool_output_header_not_counted():
    """TC-142 the header line is not counted."""
    out = chat_ui.tool_output("exit 0\n" + HUNDRED, False).split("\n")
    assert out[0] == "exit 0" and out[1] == "line 1" and out[20] == "line 20" and out[21] == "... 80 more lines"
    assert len(out) == 22


def test_tool_output_single_line():
    """TC-142 a single line prints as is."""
    assert chat_ui.tool_output("error: denied", False) == "error: denied"
    assert chat_ui.tool_output("", False) == ""
    assert chat_ui.tool_output("exit 0\n\n  \n", False) == "exit 0"


def test_tool_output_dim():
    """TC-142 tool output is dimmed."""
    out = chat_ui.tool_output("exit 0\nx", True)
    assert out.startswith(DIM) and out.endswith(RESET)


def test_status_off_when_not_tty(capsys):
    """TC-142 no status line when not a terminal."""
    chat_ui.status("thinking...")
    chat_ui.clear_status()
    assert capsys.readouterr().out == ""


def test_status_and_clear_on_tty(monkeypatch):
    """TC-142 status line and clear on a terminal."""
    tty = TTY()
    monkeypatch.setattr(sys, "stdout", tty)
    _cols(monkeypatch, 80)
    chat_ui.status("thinking...")
    assert "\r" + DIM + "thinking..." in tty.getvalue()
    chat_ui.clear_status()
    assert tty.getvalue().endswith("\r\x1b[2K")
    size = len(tty.getvalue())
    chat_ui.clear_status()
    assert len(tty.getvalue()) == size


def test_status_narrow_terminal(monkeypatch):
    """TC-142 no status line on a narrow terminal."""
    tty = TTY()
    monkeypatch.setattr(sys, "stdout", tty)
    _cols(monkeypatch, 10)
    chat_ui.status("thinking...")
    assert tty.getvalue() == ""


def test_narrow_tty_no_colour(monkeypatch):
    """TC-142 narrow terminal gets no colour unless forced."""
    tty = TTY()
    monkeypatch.setattr(sys, "stdout", tty)
    _cols(monkeypatch, 10)
    assert chat_ui.use_colour(tty) is False
    for out in (chat_ui.colour_diff("+a\n"), chat_ui.tool_line("read", "x"), chat_ui.tool_output("exit 0\nx")):
        assert "\x1b" not in out
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert chat_ui.use_colour(tty) is True


def test_only_allowed_sgr_codes():
    """TC-142 only default, dim, green and red codes."""
    source = (PKG / "chat_ui.py").read_text(encoding="utf-8")
    codes = set(re.findall(r"\\x1b(\[[0-9;]*m)", source))
    assert codes and codes <= {"[0m", "[2m", "[31m", "[32m"}


def test_no_ansi_outside_chat_ui():
    """TC-142 chat_ui.py is the only module with ANSI codes."""
    for path in PKG.glob("*.py"):
        if path.name == "chat_ui.py":
            continue
        text = path.read_text(encoding="utf-8")
        for token in ("\\x1b", "\\033", "\\u001b", "\x1b"):
            assert token not in text, path.name


def test_stream_turn_clears_status_on_error(monkeypatch):
    """TC-142 the status line is cleared when the model call fails."""
    calls = []
    monkeypatch.setattr(chat_ui, "status", lambda t: calls.append(("status", t)))
    monkeypatch.setattr(chat_ui, "clear_status", lambda: calls.append(("clear",)))
    monkeypatch.setattr(litellm, "token_counter", lambda **kw: 1)

    def boom(**kw):
        raise RuntimeError("down")
    monkeypatch.setattr(litellm, "completion", boom)
    session = SimpleNamespace(model="m", budget=SimpleNamespace(check=lambda *a: None))
    with pytest.raises(RuntimeError):
        chat_llm.stream_turn(session, [{"role": "user", "content": "hi"}], [])
    assert calls[0] == ("status", "thinking...") and ("clear",) in calls[1:]


def test_loop_prints_cut_output(tmp_path, monkeypatch, fake_factory, capsys):  # noqa: F811
    """TC-142 long command output is cut in the console only."""
    _fake, root = setup(tmp_path, monkeypatch, fake_factory,
                        [{"tool_calls": [{"name": "run_command", "args": {"command": "x"}}]}, "done"])
    monkeypatch.setattr(chat_tools, "run_tool", lambda s, name, args: "exit 0\n" + HUNDRED)
    s = make_session(root)
    s.run_request("run")
    lines = capsys.readouterr().out.splitlines()
    assert "line 20" in lines and "... 80 more lines" in lines and "line 21" not in lines
    tool = next(m for m in s.messages if m["role"] == "tool")
    assert "line 100" in tool["content"]


def test_diff_command_coloured(monkeypatch, capsys):
    """TC-142 /diff output is coloured."""
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setattr(chat_snap, "session_diff", lambda s: "+x\n")
    chat_cmds._diff(SimpleNamespace(), "")
    assert GREEN + "+x" in capsys.readouterr().out


def test_permission_preview_coloured_only_for_edits(monkeypatch, capsys):
    """TC-142 only edit and write previews are coloured."""
    monkeypatch.setenv("FORCE_COLOR", "1")
    session = SimpleNamespace(read_line=lambda prompt: "n")
    assert chat_perm.ask_permission(session, "edit", "-a\n+b\n") == "n"
    out = capsys.readouterr().out
    assert RED + "-a" in out and GREEN + "+b" in out
    chat_perm.ask_permission(session, "command", "$ -rm")
    out = capsys.readouterr().out
    assert "$ -rm\n" in out and "\x1b" not in out
