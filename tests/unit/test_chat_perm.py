import json

import pytest

from code_runner import chat_perm
from code_runner.chat import Session
from code_runner.config import Config
from tests.support.repo_factory import make_repo


@pytest.fixture
def crepo(tmp_path):
    return make_repo(tmp_path / "r", chat=True)


def session(root, answers=(), **cfg):
    s = Session(root, "openai/fake-coder", Config(**cfg), None, None, 5.0, 100000)
    queue = list(answers)

    def read_line(prompt):
        if not queue:
            raise AssertionError("read_line called with no answer queued")
        return queue.pop(0)

    s.read_line = read_line
    return s


def saved(root):
    return json.loads((root / ".agent_run" / "chat" / "session.json").read_text("utf-8"))


def test_answer_a(crepo):
    assert chat_perm.ask_permission(session(crepo, ["a"]), "edit", "p") == "a"
    assert chat_perm.ask_permission(session(crepo, ["Always"]), "edit", "p") == "a"


def test_answer_e_reads_instruction(crepo, capsys):
    assert chat_perm.ask_permission(session(crepo, ["e", "use +, not -"]), "edit", "p") == "euse +, not -"
    assert "Instruction:" in capsys.readouterr().out


def test_answer_e_empty_or_eof_is_n(crepo):
    assert chat_perm.ask_permission(session(crepo, ["e", "  "]), "edit", "p") == "n"
    assert chat_perm.ask_permission(session(crepo, ["e", None]), "edit", "p") == "n"


def test_gate_y_runs_once(crepo):
    s = session(crepo, ["y"])
    assert chat_perm.gate(s, "edit", "p") is None
    assert s.allow_all_edits is False and s.denials == 0


def test_gate_n_counts(crepo):
    s = session(crepo, ["n", "n"])
    assert chat_perm.gate(s, "edit", "p") == "denied by the developer"
    assert chat_perm.gate(s, "command", "$ x", "x") == "denied by the developer"
    assert s.denials == 2


@pytest.mark.parametrize("answers", [["y"], ["a"], ["e", "do X"]])
def test_gate_y_resets_denials(crepo, answers):
    s = session(crepo, answers)
    s.denials = 2
    chat_perm.gate(s, "command", "$ echo hi", "echo hi")
    assert s.denials == 0


def test_gate_a_edit_sets_allow_all(crepo):
    s = session(crepo, ["a"])
    s.messages.append({"role": "user", "content": "x"})
    assert chat_perm.gate(s, "write", "p") is None
    assert s.allow_all_edits is True and saved(crepo)["allow_all_edits"] is True
    assert chat_perm.gate(s, "edit", "p") is None


def test_gate_a_command_remembers_first_word(crepo):
    s = session(crepo, ["a", "a"])
    assert chat_perm.gate(s, "command", "$ echo hi", "echo hi") is None
    assert chat_perm.gate(s, "command", "$ echo hi", "echo hi") is None
    assert s.allowed_commands == ["echo"]


def test_gate_e_returns_instruction(crepo):
    assert chat_perm.gate(session(crepo, ["e", "do X"]), "edit", "p") == "do X"


def test_gate_accept_edits_no_question(crepo):
    s = session(crepo, [], permission_mode="accept-edits")
    assert chat_perm.gate(s, "edit", "p") is None
    assert chat_perm.gate(s, "write", "p") is None


def test_gate_accept_edits_command_asks(crepo):
    s = session(crepo, ["n"], permission_mode="accept-edits")
    assert chat_perm.gate(s, "command", "$ x", "x") == chat_perm.DENIED


def test_toggle_plan(crepo):
    s = session(crepo)
    s.messages.append({"role": "user", "content": "x"})
    text = chat_perm.toggle_plan(s)
    assert s.mode == "plan" and s.prev_mode == "ask" and "go" in text
    assert saved(crepo)["mode"] == "plan"
    chat_perm.toggle_plan(s)
    assert s.mode == "ask" and saved(crepo)["mode"] == "ask"
    s.mode = "accept-edits"
    chat_perm.toggle_plan(s)
    chat_perm.toggle_plan(s)
    assert s.mode == "accept-edits"
