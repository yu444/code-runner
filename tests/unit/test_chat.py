import argparse
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys

import litellm
import pytest

from code_runner import chat, chat_llm, chat_perm, chat_snap, chat_tools, config, gitops, runners
from code_runner.chat import Session, banner, build_system_prompt
from code_runner.halt import Halt, PreconditionError
from code_runner.prompts import CHAT_SYSTEM
from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

KEYS = ("OPENAI_API_KEY", "CHAT_MODEL", "CODER_MODEL", "PLANNER_MODEL", "OPENAI_API_BASE")
MODEL = "openai/fake-coder"
READ_MARKER = re.compile(r"\.\.\. \(\d+ more lines; read again with start=\d+\)")


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=True).stdout


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for k in KEYS:
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    for k in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(k, str(tmp_path / "home"))


@pytest.fixture
def fake_factory():
    fakes = []

    def make(answers):
        f = FakeLLM(answers).start()
        fakes.append(f)
        return f

    yield make
    for f in fakes:
        f.stop()


def setup(tmp_path, monkeypatch, fake_factory, answers, **kw):
    fake = fake_factory(answers)
    root = make_repo(tmp_path / "r", chat=True, llm_base_url=fake.url)
    config.load_env(root)
    monkeypatch.chdir(root)
    return fake, root


def make_session(root, max_tokens=2000000):
    return Session(root, MODEL, config.Config(), runners.detect(root), None, 5.0, max_tokens)


def saved(root):
    return json.loads((root / ".agent_run" / "chat" / "session.json").read_text("utf-8"))


def chat_args(*argv):
    return argparse.Namespace(command="chat", resume=False, continue_="--continue" in argv, model=None,
                              max_cost=5.0, max_tokens=2000000)


def test_build_system_prompt(tmp_path):
    root = make_repo(tmp_path / "r", chat=True)
    text = build_system_prompt(root, "RULE-MARKER-7")
    assert "RULE-MARKER-7" in text and CHAT_SYSTEM in text and "4 tracked files" in text and "src" in text
    assert "AGENT.md" not in build_system_prompt(root, None)


def test_banner_lines(tmp_path):
    root = make_repo(tmp_path / "r", chat=True)
    text = banner(make_session(root))
    for part in (f"repo: {root}", f"model: {MODEL}", "mode: ask", "AGENT.md: none (/init creates it)",
                 "tests: available"):
        assert part in text.splitlines()
    assert text.splitlines()[-1] == "type a request in plain words; type /help for commands, /exit to leave"
    s = Session(root, MODEL, config.Config(), None, "x", 5.0, 10)
    lines = banner(s).splitlines()
    assert "AGENT.md: loaded" in lines and "tests: none found (/test is unavailable)" in lines


def test_run_request_text(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["hello"])
    make_session(root).run_request("hi")
    assert "hello" in capsys.readouterr().out
    req = fake.requests[0]
    assert req["stream"] is True and len(req["tools"]) == 7
    assert [m["role"] for m in req["messages"]] == ["system", "user"]
    data = saved(root)
    assert [m["role"] for m in data["messages"]][1:] == ["user", "assistant"] and data["total_tokens"] == 15


def test_run_request_tool_loop(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory,
                       [{"tool_calls": [{"name": "read_file", "args": {"path": "src/calc.py"}}]}, "done"])
    make_session(root).run_request("read")
    assert "read src/calc.py" in capsys.readouterr().out
    msgs = fake.requests[1]["messages"]
    assistant = next(m for m in msgs if m["role"] == "assistant")
    tool = next(m for m in msgs if m["role"] == "tool")
    assert tool["tool_call_id"] == assistant["tool_calls"][0]["id"] == "call_1_0"
    assert "return a - b" in tool["content"]


def test_run_request_tool_result_capped(tmp_path, monkeypatch, fake_factory):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory,
                       [{"tool_calls": [{"name": "read_file", "args": {"path": "big.txt"}}]}, "done"])
    (root / "big.txt").write_text("".join("x" * 49 + "\n" for _ in range(400)), encoding="utf-8")
    s = make_session(root)
    s.run_request("read")
    tool = next(m for m in s.messages if m["role"] == "tool")
    content = tool["content"]
    assert content == chat_tools.read_file(s, "big.txt")
    assert 2000 < len(content) <= 20_000 and "[truncated]" not in content
    assert READ_MARKER.fullmatch(content.split("\n")[-1])


def test_run_request_search_and_list_not_cut(tmp_path, monkeypatch, fake_factory):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory,
                       [{"tool_calls": [{"name": "search", "args": {"pattern": "hit"}}]},
                        {"tool_calls": [{"name": "list_files", "args": {"glob": "many/*"}}]}, "done"])
    (root / "hits.txt").write_text(("hit " + "h" * 60 + "\n") * 50, encoding="utf-8")
    (root / "many").mkdir()
    for i in range(80):
        (root / "many" / f"f{i:03}_{'n' * 40}.txt").write_text("x\n", encoding="utf-8")
    s = make_session(root)
    s.run_request("look")
    contents = [m["content"] for m in s.messages if m["role"] == "tool"]
    assert contents == [chat_tools.search(s, "hit"), chat_tools.list_files(s, "many/*")]
    for content in contents:
        assert 2000 < len(content) <= 8000 and "[truncated]" not in content


def test_run_request_own_limit_tool_errors_stored_as_returned(tmp_path, monkeypatch, fake_factory):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory,
                       [{"tool_calls": [{"name": "read_file", "args": {"path": "nope.txt"}}]},
                        {"tool_calls": [{"name": "search", "args": {"pattern": "("}}]}, "done"])
    s = make_session(root)
    s.run_request("look")
    contents = [m["content"] for m in s.messages if m["role"] == "tool"]
    assert contents[0] == "error: file not found: nope.txt"
    assert len(contents) == 2 and contents[1].startswith("error: invalid pattern: ")


@pytest.mark.parametrize("name", ["run_command", "run_tests", "edit_file", "write_file"])
def test_run_request_other_tools_still_cut(tmp_path, monkeypatch, fake_factory, name):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [{"tool_calls": [{"name": name, "args": {}}]}, "done"])
    long = "H" * 3000 + "T" * 3000
    monkeypatch.setattr(chat_tools, "run_tool", lambda session, tool, arguments: long)
    s = make_session(root)
    s.run_request("go on")
    content = next(m for m in s.messages if m["role"] == "tool")["content"]
    assert content == runners.truncate(long) and len(content) <= 2000
    assert content.startswith("H") and content.endswith("T") and "[truncated]" in content


def test_run_request_malformed_tool_args(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory,
                       [{"tool_calls": [{"name": "read_file", "args": "{bad"}]}, "done"])
    s = make_session(root)
    s.run_request("read")
    assert "read_file" in capsys.readouterr().out.splitlines()
    tool = next(m for m in s.messages if m["role"] == "tool")
    assert tool["content"] == "error: invalid arguments for read_file"


def test_run_request_http_error(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [{"status": 500}])
    s = make_session(root)
    s.run_request("hi")
    assert "error:" in capsys.readouterr().out
    assert s.messages[-1] == {"role": "user", "content": "hi"} and len(fake.requests) == 1


def test_run_request_budget(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["x"])
    make_session(root, max_tokens=100).run_request("hi")
    assert "limit reached:" in capsys.readouterr().out and fake.requests == []


def test_run_request_tool_call_cap(tmp_path, monkeypatch, fake_factory, capsys):
    call = {"tool_calls": [{"name": "read_file", "args": {"path": "src/calc.py"}}]}
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [call] * 41)
    make_session(root).run_request("loop")
    assert "request stopped: 40 tool calls (type a new request" in capsys.readouterr().out
    assert len(fake.requests) == 40


def test_handle_line_never_raises(tmp_path, monkeypatch, capsys):
    root = make_repo(tmp_path / "r", chat=True)
    s = make_session(root)
    monkeypatch.setattr(s, "run_request", lambda t: (_ for _ in ()).throw(RuntimeError("boom")))
    assert s.handle_line("hi") is None
    assert "error: boom" in capsys.readouterr().out


def test_commands(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["x"])
    s = make_session(root)
    s.handle_line("/help")
    out = capsys.readouterr().out
    assert "/exit" in out and "/diff" in out
    s.handle_line("/nope")
    assert "unknown command, try /help" in capsys.readouterr().out
    assert s.handle_line("/exit") == "exit" and s.handle_line("/quit") == "exit"
    s.handle_line("/diff")
    assert "no changes in this session" in capsys.readouterr().out
    s.runner = None
    s.handle_line("/test")
    assert "no test runner detected" in capsys.readouterr().out
    assert fake.requests == []


def run_main(monkeypatch, stdin, *argv):
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    return chat.main(chat_args(*argv))


def test_main_eof_exits_0(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    assert run_main(monkeypatch, "") == 0
    assert not (root / ".agent_run" / "chat").exists()
    assert "no requests; session not saved" in capsys.readouterr().out


def test_main_backslash_join(tmp_path, monkeypatch, fake_factory):
    fake, _root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    assert run_main(monkeypatch, "a\\\nb\n/exit\n") == 0
    assert fake.requests[0]["messages"][-1] == {"role": "user", "content": "a\nb"}


def test_main_precondition_2(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    (root / ".env").unlink()
    assert run_main(monkeypatch, "/exit\n") == 2
    _out, err = capsys.readouterr()
    assert err == (
        f"error: .env file is missing; create {config.user_env_path()} with the lines CODER_MODEL=<model name> "
        "and OPENAI_API_KEY=<your key> (or the key your provider needs)\n")
    assert not (root / ".agent_run" / "chat").exists()


def test_main_continue_loads(tmp_path, monkeypatch, fake_factory):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    d = root / ".agent_run" / "chat"
    d.mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({"id": "KEEP-1", "model": MODEL, "messages": [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "MARK-A"}]}), encoding="utf-8")
    assert run_main(monkeypatch, "next\n/exit\n", "--continue") == 0
    assert "MARK-A" in json.dumps(fake.requests[0]["messages"])
    assert saved(root)["id"] == "KEEP-1"


def test_main_continue_none_saved(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, _root = setup(tmp_path, monkeypatch, fake_factory, [])
    assert run_main(monkeypatch, "/exit\n", "--continue") == 0
    assert "warning" not in capsys.readouterr().out


def test_main_continue_corrupt(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    d = root / ".agent_run" / "chat"
    d.mkdir(parents=True)
    (d / "session.json").write_text("{bad", encoding="utf-8")
    assert run_main(monkeypatch, "/exit\n", "--continue") == 0
    out = capsys.readouterr().out
    assert "warning: saved session is unreadable" in out and "continued session" not in out
    assert (d / "session.json.bad").is_file() and not (d / "session.json").exists()


def test_main_new_archives_old(tmp_path, monkeypatch, fake_factory):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    d = root / ".agent_run" / "chat"
    d.mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({"id": "OLD-1", "model": MODEL, "messages": []}), encoding="utf-8")
    assert run_main(monkeypatch, "hi\n/exit\n") == 0
    assert (d / "sessions" / "OLD-1.json").is_file()
    data = saved(root)
    assert data["id"] != "OLD-1" and [m["role"] for m in data["messages"]] == ["system", "user", "assistant"]


def test_main_excludes_agent_run(tmp_path, monkeypatch, fake_factory):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    before = git(root, "status", "--porcelain")
    assert run_main(monkeypatch, "/exit\n") == 0
    assert git(root, "status", "--porcelain") == before
    assert ".agent_run/" in (root / ".git" / "info" / "exclude").read_text("utf-8")


def test_stream_turn_no_provider_noise(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, ["only this"])
    s = make_session(root)
    s.model = "openai/unpriced-model-xyz"
    capsys.readouterr()
    chat_llm.stream_turn(s, [{"role": "user", "content": "hi"}], [])
    assert capsys.readouterr().out == "only this"


def test_stream_turn_sets_flag_unknown_provider(tmp_path, monkeypatch, fake_factory, capsys):
    monkeypatch.setattr(litellm, "suppress_debug_info", False)
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    s = make_session(root)
    s.model = "nosuchmodel"
    capsys.readouterr()
    with pytest.raises(litellm.BadRequestError):
        chat_llm.stream_turn(s, [{"role": "user", "content": "hi"}], [])
    assert "Provider List" not in capsys.readouterr().out
    assert litellm.suppress_debug_info is True


# ---- T38: cut replies ----

NOTE = "note: the reply was cut off at 4096 tokens; type continue for the rest"


def test_cut_reply_note_then_continue(tmp_path, monkeypatch, fake_factory, capsys):
    fake, _root = setup(tmp_path, monkeypatch, fake_factory,
                        [{"text": "half an ans", "finish_reason": "length"}, "second part"])
    assert run_main(monkeypatch, "q\ncontinue\n/exit\n") == 0
    out = capsys.readouterr().out
    assert out.splitlines().count(NOTE) == 1 and out.count(NOTE) == 1
    at_note = out.index(NOTE)
    assert out.index("half an ans") < at_note < out.index("done: ") < out.index("second part")
    assert len(fake.requests) == 2
    assert [m["content"] for m in fake.requests[1]["messages"][-2:]] == ["half an ans", "continue"]


def test_cut_reply_with_invalid_edit(tmp_path, monkeypatch, fake_factory, capsys):
    call = {"name": "edit_file", "args": '{"path": "src/calc.py", "sea'}
    fake, root = setup(tmp_path, monkeypatch, fake_factory,
                       [{"tool_calls": [call], "finish_reason": "length"}, "ok"])
    before = (root / "src" / "calc.py").read_bytes()
    make_session(root).run_request("fix")
    out = capsys.readouterr().out
    assert out.count(NOTE) == 1
    assert out.index(NOTE) < out.index("failed: invalid arguments for edit_file")
    assert (root / "src" / "calc.py").read_bytes() == before
    assert len(fake.requests) == 2


def test_cut_reply_without_text(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [{"text": "", "finish_reason": "length"}])
    make_session(root).run_request("q")
    out = capsys.readouterr().out
    assert out.index(NOTE) < out.index("done: ")
    assert "error:" not in out


def test_cut_reply_is_not_repeated_and_logged_ok(tmp_path, monkeypatch, fake_factory):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [{"text": "half", "finish_reason": "length"}, "unused"])
    logged = []
    s = make_session(root)
    monkeypatch.setattr(s.budget.state, "log_call", lambda *a: logged.append(a[-1]))
    s.run_request("q")
    assert len(fake.requests) == 1
    assert logged == ["ok"]


def test_whole_reply_has_no_note(tmp_path, monkeypatch, fake_factory, capsys):
    call = {"tool_calls": [{"name": "read_file", "args": {"path": "src/calc.py"}}]}
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["hello", call, "done"])
    s = make_session(root)
    s.run_request("hi")
    s.run_request("read")
    assert len(fake.requests) == 3
    assert "cut off" not in capsys.readouterr().out


# ---- T18: request flow ----

READ_CALC = {"tool_calls": [{"name": "read_file", "args": {"path": "src/calc.py"}}]}
EDIT_ADD = {"tool_calls": [{"name": "edit_file", "args": {
    "path": "src/calc.py", "search": "def add(a, b):\n    return a - b", "replace": "def add(a, b):\n    return a + b"}}]}
UNKNOWN = {"tool_calls": [{"name": "nope_tool", "args": {}}]}


def answer_yes(s):
    s.read_line = lambda prompt: "y"
    return s


def test_tc99_summary_line_and_history(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-99 two requests each end with a summary line; request 2 holds request 1."""
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["A1", "A2"])
    s = make_session(root)
    s.run_request("q one")
    s.run_request("q two")
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("done:")]
    assert len(lines) == 2
    assert all(ln.startswith("done: files changed 0, tests run 0, tokens 15, cost") for ln in lines)
    text = json.dumps(fake.requests[1]["messages"])
    assert "q one" in text and "A1" in text and s.snapshots == []


def test_summary_counts_changed_files_and_tests(tmp_path, monkeypatch, fake_factory, capsys):
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    _fake, root = setup(tmp_path, monkeypatch, fake_factory,
                        [EDIT_ADD, {"tool_calls": [{"name": "run_tests", "args": {}}]}, "all good"])
    gi = root / ".gitignore"
    old = gi.read_text("utf-8") if gi.exists() else ""
    if old and not old.endswith("\n"):
        old += "\n"
    gi.write_text(old + "__pycache__/\n.pytest_cache/\n", encoding="utf-8")
    git(root, "add", ".gitignore")
    git(root, "commit", "-q", "-m", "ignore caches")
    gitops.ensure_excluded(root)
    s = answer_yes(make_session(root))
    s.run_request("fix add")
    out = capsys.readouterr().out
    assert "done: files changed 1, tests run 1" in out, out


def test_tc100_tool_lines_all_verbs():
    """TC-100 one plain tool line per call with a verb for each tool."""
    d = chat._describe
    assert d("read_file", '{"path": "src/calc.py"}') == ("read", "src/calc.py")
    assert d("edit_file", '{"path": "src/calc.py"}') == ("edit", "src/calc.py")
    assert d("write_file", '{"path": "a.txt", "content": ""}') == ("write", "a.txt")
    assert d("list_files", '{"glob": "**/*.py"}') == ("list", "**/*.py")
    assert d("search", '{"pattern": "foo"}') == ("search", "foo")
    assert d("run_command", '{"command": "git status"}') == ("run", "git status")
    assert d("run_tests", '{"target": "tests/x.py"}') == ("test", "tests/x.py")
    assert d("run_tests", "{}") == ("test", "")
    assert d("read_file", "{}") == ("read_file", "")
    assert d("search", "{bad") == ("search", "")
    assert d("run_tests", "{bad") == ("run_tests", "")


def test_tc101_mention_attaches_numbered_text(tmp_path, monkeypatch, fake_factory):
    """TC-101 @path attaches the file with numbered lines."""
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    make_session(root).run_request("explain @src/calc.py")
    user = fake.requests[0]["messages"][-1]["content"]
    assert "<file src/calc.py>" in user and "    1 | " in user


def test_tc101_mention_missing_not_sent(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-101 a missing @path is an error and nothing is sent."""
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    s = make_session(root)
    before = list(s.messages)
    s.run_request("explain @nope.py")
    assert "error: cannot attach @nope.py" in capsys.readouterr().out
    assert fake.requests == [] and s.messages == before and s.request_no == 0


def test_mention_refused_paths(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    s = make_session(root)
    for p in (".env", "../x.py", ".git/config"):
        s.run_request(f"see @{p}")
        out = capsys.readouterr().out
        assert f"error: cannot attach @{p}" in out and "sk-fake" not in out
    assert fake.requests == []


def test_mention_edge_tokens(tmp_path):
    root = make_repo(tmp_path / "r", chat=True)
    s = make_session(root)
    assert chat.expand_mentions(s, "mail a@b.c") == "mail a@b.c"
    out = chat.expand_mentions(s, "see @src/calc.py.")
    assert out.startswith("see @src/calc.py\n\n<file src/calc.py>\n") and out.endswith("</file>\n.")


def test_mention_uses_read_limits(tmp_path):
    root = make_repo(tmp_path / "r", chat=True)
    (root / "big.txt").write_text(("m" * 80 + "\n") * 1000, encoding="utf-8")
    out = chat.expand_mentions(make_session(root), "see @big.txt")
    block = out.split("<file big.txt>\n")[1].split("\n</file>")[0]
    assert 2000 < len(block) <= 20_000
    assert READ_MARKER.fullmatch(block.split("\n")[-1])


def test_tc102_bang_runs_without_model(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-102 !cmd runs directly, no model call."""
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    s = make_session(root)
    before = list(s.messages)
    s.handle_line("!git status --short")
    out = capsys.readouterr().out
    assert "exit 0" in out and "Allow?" not in out
    assert fake.requests == [] and s.messages == before and s.request_no == 0


def test_tc102_bang_refused(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-102 !cmd keeps the deny list and dangerous patterns."""
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    s = make_session(root)
    for cmd in ("!git push", "!sudo ls"):
        s.handle_line(cmd)
        assert "error: command refused" in capsys.readouterr().out
    s.cfg = config.Config(deny_commands=["npm"])
    s.handle_line("!npm test")
    assert "error: command refused" in capsys.readouterr().out
    s.handle_line("!")
    assert "usage: !<command>" in capsys.readouterr().out
    assert fake.requests == []


def _raise_kbi(*a, **k):
    raise KeyboardInterrupt


def test_tc104_interrupt_in_stream(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-104 Ctrl-C during the stream stops the request and notes it."""
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    s = make_session(root)
    monkeypatch.setattr(chat_llm, "stream_turn", _raise_kbi)
    s.run_request("go")
    assert "interrupted" in capsys.readouterr().out
    assert s.messages[-1] == {"role": "user", "content": chat.INTERRUPT_NOTE}
    assert saved(root)["messages"][-1]["content"] == chat.INTERRUPT_NOTE


def test_tc104_interrupt_in_tool_closes_calls(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-104 Ctrl-C in a tool closes unanswered calls and keeps applied edits."""
    two = {"tool_calls": [{"name": "read_file", "args": {"path": "src/calc.py"}},
                          {"name": "read_file", "args": {"path": "src/calc.py"}}]}
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [EDIT_ADD, two])
    s = answer_yes(make_session(root))
    real = chat_tools.run_tool
    monkeypatch.setattr(chat_tools, "run_tool",
                        lambda sess, n, a: _raise_kbi() if n == "read_file" else real(sess, n, a))
    s.run_request("fix")
    assert "interrupted" in capsys.readouterr().out
    ids = [c["id"] for c in s.messages[-4]["tool_calls"]]
    tools = {m["tool_call_id"]: m["content"] for m in s.messages if m["role"] == "tool"}
    assert len(ids) == 2 and all(tools[i] == "not run: interrupted" for i in ids)
    assert "return a + b" in (root / "src" / "calc.py").read_text("utf-8")
    assert s.messages[-1]["content"] == chat.INTERRUPT_NOTE


def test_tc104_next_request_has_note(tmp_path, monkeypatch, fake_factory):
    """TC-104 the next request carries the interruption note."""
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    s = make_session(root)
    real = chat_llm.stream_turn
    monkeypatch.setattr(chat_llm, "stream_turn", _raise_kbi)
    s.run_request("go")
    monkeypatch.setattr(chat_llm, "stream_turn", real)
    s.run_request("again")
    assert chat.INTERRUPT_NOTE in json.dumps(fake.requests[0]["messages"])


def test_tc105_edit_no_match_continues(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-105 an edit that matches nothing goes back to the model."""
    bad = {"tool_calls": [{"name": "edit_file", "args": {"path": "src/calc.py", "search": "NOT-THERE",
                                                          "replace": "x"}}]}
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [bad, "final text"])
    before = (root / "src" / "calc.py").read_bytes()
    s = make_session(root)
    s.run_request("go")
    tool = next(m for m in s.messages if m["role"] == "tool")
    assert tool["content"].startswith("error: search text matched 0 times")
    assert (root / "src" / "calc.py").read_bytes() == before
    assert "final text" in capsys.readouterr().out


def test_tc106_three_invalid_calls_stop(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-106 three invalid tool calls in a row stop the request."""
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [UNKNOWN] * 4)
    make_session(root).run_request("go")
    assert "request stopped: 3 invalid tool calls in a row" in capsys.readouterr().out
    assert len(fake.requests) == 3


def test_invalid_counter_resets(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [UNKNOWN, UNKNOWN, READ_CALC, UNKNOWN, "final"])
    make_session(root).run_request("go")
    out = capsys.readouterr().out
    assert "request stopped" not in out and "final" in out and len(fake.requests) == 5


def test_invalid_stop_closes_remaining(tmp_path, monkeypatch, fake_factory, capsys):
    four = {"tool_calls": [{"name": f"nope{i}", "args": {}} for i in range(4)]}
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [four])
    s = make_session(root)
    s.run_request("go")
    assert "request stopped: 3 invalid" in capsys.readouterr().out
    tools = [m for m in s.messages if m["role"] == "tool"]
    assert len(tools) == 4 and tools[-1]["content"] == "not run: request stopped"
    assert tools[2]["content"].startswith("error: unknown tool")


def test_tc107_http_error_then_retry(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-107 an HTTP error ends the request; /retry sends it once more."""
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [{"status": 500}, "ok"])
    s = make_session(root)
    s.handle_line("go now")
    assert "error:" in capsys.readouterr().out and len(fake.requests) == 1
    s.handle_line("/retry")
    assert "ok" in capsys.readouterr().out
    users = [m["content"] for m in fake.requests[1]["messages"] if m["role"] == "user"]
    assert users.count("go now") == 1


def test_retry_nothing_and_after_interrupt(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    s = make_session(root)
    s.handle_line("/retry")
    assert "nothing to retry" in capsys.readouterr().out
    real = chat_llm.stream_turn
    monkeypatch.setattr(chat_llm, "stream_turn", _raise_kbi)
    s.run_request("go")
    monkeypatch.setattr(chat_llm, "stream_turn", real)
    s.handle_line("/retry")
    users = [m["content"] for m in fake.requests[0]["messages"] if m["role"] == "user"]
    assert users[-2:] == [chat.INTERRUPT_NOTE, "go"] and users.count("go") == 2


def test_tc108_forty_tool_calls(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-108 the request stops after 40 tool calls."""
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [READ_CALC] * 41)
    make_session(root).run_request("loop")
    assert "request stopped: 40 tool calls (type a new request to continue)" in capsys.readouterr().out
    assert len(fake.requests) == 40


def test_tc109_token_limit_and_raise(tmp_path, monkeypatch, fake_factory, capsys):
    """TC-109 the token limit stops a request; /limit tokens raises it and /retry completes."""
    big = {"text": "A1", "usage": {"prompt_tokens": 800, "completion_tokens": 100}}
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [big, "A2"])
    s = make_session(root, max_tokens=1000)
    s.handle_line("q one")
    s.handle_line("q two")
    assert "limit reached: session token limit 1000 (raise it with /limit tokens N)" in capsys.readouterr().out
    assert len(fake.requests) == 1
    s.handle_line("/limit tokens 100000")
    s.handle_line("/retry")
    assert "A2" in capsys.readouterr().out and len(fake.requests) == 2


def test_cost_limit_message(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["x"])
    monkeypatch.setattr(litellm, "cost_per_token", lambda *a, **k: (6.0, 0.0))
    make_session(root).run_request("hi")
    assert "limit reached: session cost limit $5.00 (raise it with /limit cost USD)" in capsys.readouterr().out
    assert fake.requests == []


def test_budget_reserves_no_reply_tokens(tmp_path, monkeypatch, fake_factory):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["x"])
    make_session(root, max_tokens=200).run_request("hi")
    assert len(fake.requests) == 1


@pytest.mark.parametrize("line", ["/limit tokens 0", "/limit tokens -5", "/limit tokens abc", "/limit cost 0",
                                  "/limit cost nan", "/limit cost inf", "/limit cost -1", "/limit foo 3"])
def test_limit_command_validation(tmp_path, capsys, line):
    root = make_repo(tmp_path / "r", chat=True)
    s = make_session(root)
    s.handle_line(line)
    assert "usage: /limit tokens <n> | /limit cost <usd>" in capsys.readouterr().out
    assert (s.max_tokens, s.max_cost, s.budget.max_tokens, s.budget.max_cost) == (2000000, 5.0, 2000000, 5.0)


def test_limit_command_sets_and_shows(tmp_path, capsys):
    root = make_repo(tmp_path / "r", chat=True)
    s = make_session(root)
    s.messages.append({"role": "user", "content": "x"})
    s.handle_line("/limit cost 2.5")
    assert "cost limit set to $2.50" in capsys.readouterr().out
    assert s.max_cost == 2.5 and s.budget.max_cost == 2.5 and saved(root)["max_cost"] == 2.5
    s.handle_line("/limit")
    assert "limits: tokens 0/2000000, cost $0.0000/$2.50" in capsys.readouterr().out
    s.meta["total_cost_usd"] = None
    s.handle_line("/limit")
    assert "cost unknown/$2.50" in capsys.readouterr().out


def test_tc110_saved_after_each_tool_result(tmp_path, monkeypatch, fake_factory):
    """TC-110 session.json holds the tool result before the next model call."""
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [READ_CALC, "done"])
    real = chat_llm.stream_turn
    seen = []

    def wrapper(session, messages, tools):
        if len(seen) == 1:
            seen.append([m for m in saved(root)["messages"] if m["role"] in ("user", "tool")])
        else:
            seen.append(None)
        return real(session, messages, tools)

    monkeypatch.setattr(chat_llm, "stream_turn", wrapper)
    make_session(root).run_request("go")
    msgs = seen[1]
    assert msgs[0] == {"role": "user", "content": "go"}
    assert msgs[1]["role"] == "tool" and "def add" in msgs[1]["content"]


def test_install_break_handler():
    if sys.platform != "win32":
        chat.install_break_handler()
        return
    old = signal.getsignal(signal.SIGBREAK)
    try:
        chat.install_break_handler()
        assert signal.getsignal(signal.SIGBREAK) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGBREAK, old)


def test_execute_command_no_question(tmp_path, capsys):
    root = make_repo(tmp_path / "r", chat=True)
    s = make_session(root)
    s.read_line = lambda prompt: pytest.fail("asked a question")
    assert chat_tools.execute_command(s, "echo ok").startswith("exit 0")
    assert "Allow?" not in capsys.readouterr().out
    with pytest.raises(chat_tools.ToolError):
        chat_tools.execute_command(s, "git push")


# ---- T19: modes, denials, plan, /permissions ----

def answers(s, items):
    queue = list(items)
    s.read_line = lambda prompt: queue.pop(0) if queue else None
    return s


def tool_names(req):
    return {t["function"]["name"] for t in req["tools"]}


def test_session_starts_in_config_mode(tmp_path):
    root = make_repo(tmp_path / "r", chat=True)
    s = Session(root, MODEL, config.Config(permission_mode="accept-edits"), None, None, 5.0, 10)
    assert s.mode == "accept-edits" and s.prev_mode == "accept-edits"
    s = Session(root, MODEL, config.Config(permission_mode="plan"), None, None, 5.0, 10)
    assert s.mode == "plan" and s.prev_mode == "ask"


def test_three_denials_stop_request(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [EDIT_ADD] * 5)
    s = answers(make_session(root), ["n", "n", "n"])
    assert s.handle_line("fix it") is None
    out = capsys.readouterr().out
    assert out.count(chat_perm.QUESTION) == 3
    assert "request stopped: denied 3 times in a row. What should I do instead?" in out
    assert len(fake.requests) == 3 and s.denials == 0
    ids = [c["id"] for m in s.messages if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    answered = [m["tool_call_id"] for m in s.messages if m["role"] == "tool"]
    assert ids == answered


def test_denials_reset_per_request(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [EDIT_ADD, EDIT_ADD, "ok1", EDIT_ADD, "ok2"])
    s = answers(make_session(root), ["n", "n", "n"])
    s.run_request("one")
    s.run_request("two")
    out = capsys.readouterr().out
    assert "request stopped" not in out and "ok2" in out


def test_plan_request_note_and_go(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["plan text", "done"])
    s = make_session(root)
    s.mode = "plan"
    s.run_request("x")
    assert fake.requests[0]["messages"][-1]["content"].endswith(chat_perm.PLAN_NOTE)
    assert tool_names(fake.requests[0]) == set(chat_tools.READ_ONLY)
    s.handle_line("go")
    assert s.mode == "ask"
    assert fake.requests[1]["messages"][-1]["content"] == "implement the plan"
    assert len(fake.requests[1]["tools"]) == 7


def test_go_outside_plan_is_request(tmp_path, monkeypatch, fake_factory):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    make_session(root).handle_line("go")
    assert fake.requests[0]["messages"][-1]["content"] == "go"


def perm_session(root):
    return Session(root, MODEL, config.Config(allow_commands=["echo"]), None, None, 5.0, 10)


def test_permissions_show(tmp_path, capsys):
    s = perm_session(make_repo(tmp_path / "r", chat=True))
    s.handle_line("/permissions")
    out = capsys.readouterr().out
    assert "mode: ask" in out and "allow_commands (config): echo" in out and "allowed this session: none" in out
    assert "edits: ask" in out


def test_permissions_mode_allow_reset(tmp_path, capsys):
    root = make_repo(tmp_path / "r", chat=True)
    s = perm_session(root)
    s.messages.append({"role": "user", "content": "x"})
    s.handle_line("/permissions mode accept-edits")
    assert s.mode == "accept-edits" and saved(root)["mode"] == "accept-edits"
    s.handle_line("/permissions")
    assert "edits: no question" in capsys.readouterr().out
    s.allow_all_edits = True
    s.handle_line("/permissions")
    assert "edits: always allowed this session" in capsys.readouterr().out
    s.handle_line("/permissions allow pytest")
    s.handle_line("/permissions allow pytest")
    assert s.allowed_commands == ["pytest"]
    s.handle_line("/permissions reset")
    assert s.allowed_commands == [] and s.allow_all_edits is False
    assert "session permissions cleared" in capsys.readouterr().out
    for bad in ("mode bogus", "frobnicate", "allow", "allow git status"):
        s.handle_line("/permissions " + bad)
        assert capsys.readouterr().out.startswith("usage: /permissions")
    assert s.mode == "accept-edits" and s.allowed_commands == []
    s.handle_line("/permissions mode ask")
    s.handle_line("/permissions mode plan")
    assert s.prev_mode == "ask"
    s.handle_line("/permissions mode plan")
    assert s.prev_mode == "ask"
    s.handle_line("/plan")
    assert s.mode == "ask"


def test_plan_command_toggles(tmp_path, capsys):
    s = perm_session(make_repo(tmp_path / "r", chat=True))
    s.mode = "accept-edits"
    s.handle_line("/plan")
    assert s.mode == "plan"
    s.handle_line("/plan")
    assert s.mode == "accept-edits"
    capsys.readouterr()
    s.handle_line("/help")
    out = capsys.readouterr().out
    assert "/plan" in out and "/permissions" in out


# T20: /test short result, snapshot stop, record_after, /retry after /undo, /help

MORE_TESTS = ("import sys\nfrom pathlib import Path\n\n"
              "sys.path.insert(0, str(Path(__file__).resolve().parents[2] / \"src\"))\n\n"
              "from calc import add  # noqa: E402\n\n\n"
              "def test_add():\n    assert add(2, 3) == 5\n\n\n"
              "def test_one():\n    assert 1 == 1\n")


def commit_file(root, rel, text):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    git(root, "add", rel)
    git(root, "commit", "-q", "-m", f"add {rel}")


def test_slash_test_prints_short_result_no_model(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    commit_file(root, "tests/unit/test_more.py", MORE_TESTS)
    gitops.ensure_excluded(root)
    before = git(root, "status", "--porcelain")
    s = make_session(root)
    s.handle_line("/test")
    out = capsys.readouterr().out
    assert "1 failed, 2 passed" in out and "test_add" in out
    assert fake.requests == []
    assert git(root, "status", "--porcelain") == before


def test_slash_test_baseline_flow(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    commit_file(root, "tests/unit/test_more.py", MORE_TESTS)
    gitops.ensure_excluded(root)
    s = make_session(root)
    s.handle_line("/test")
    assert "baseline: 1 failing before you started (remembered)" in capsys.readouterr().out
    assert len(s.baseline_failures) == 1
    s.snapshots.append({"request": 1, "text": "x", "sha": gitops.head_sha(root)})
    (root / "tests" / "unit" / "test_new.py").write_text("def test_bad():\n    assert False\n", encoding="utf-8")
    s.handle_line("/test")
    assert "1 failing before you started, 1 new" in capsys.readouterr().out
    base = list(s.baseline_failures)
    s.handle_line("/test tests/unit/test_calc.py")
    assert s.baseline_failures == base
    capsys.readouterr()
    s2 = make_session(root)
    s2.handle_line("/test tests/unit/test_calc.py")
    assert "baseline:" not in capsys.readouterr().out and s2.baseline_failures is None
    before = git(root, "status", "--porcelain")
    s3 = make_session(root)
    s3.handle_line("/test ../x.py")
    assert "error:" in capsys.readouterr().out and s3.baseline_failures is None
    assert git(root, "status", "--porcelain") == before


def test_slash_test_runner_error_shows_text(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    s = make_session(root)
    s.runner = runners.Runner("python", None, f'"{sys.executable}" -m nosuchpkg_t20')
    s.handle_line("/test")
    out = capsys.readouterr().out
    assert "test runner error (exit 1)" in out and "No module named nosuchpkg_t20" in out
    assert "0 failed" not in out


def test_request_stopped_on_snapshot_n(tmp_path, monkeypatch, fake_factory, capsys):
    two = {"tool_calls": EDIT_ADD["tool_calls"] * 2}
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [two, "never"])

    def boom(r):
        raise gitops.GitError("no identity")

    monkeypatch.setattr(chat_snap, "take_snapshot", boom)
    before = (root / "src" / "calc.py").read_bytes()
    s = make_session(root)
    s.mode = "accept-edits"
    s.read_line = lambda prompt: "n"
    s.run_request("fix add")
    out = capsys.readouterr().out
    assert "request stopped: no snapshot was taken" in out
    assert (root / "src" / "calc.py").read_bytes() == before
    ids = [c["id"] for m in s.messages if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    answered = {m["tool_call_id"] for m in s.messages if m["role"] == "tool"}
    assert len(ids) == 2 and set(ids) <= answered
    assert s.stop_reason == ""


def test_record_after_set_after_request(tmp_path, monkeypatch, fake_factory):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [EDIT_ADD, "done", EDIT_ADD, READ_CALC])
    s = answer_yes(make_session(root))
    s.run_request("fix add")
    assert s.snapshots[-1]["after"] == gitops.worktree_tree(root)
    git(root, "checkout", "--", "src/calc.py")
    monkeypatch.setattr(chat_tools, "read_file", _raise_kbi)
    s.run_request("again")
    assert s.snapshots[-1]["request"] == 2
    assert s.snapshots[-1]["after"] == gitops.worktree_tree(root)


def test_retry_after_undo_resends_request(tmp_path, monkeypatch, fake_factory):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [EDIT_ADD, "done", "again"])
    s = answer_yes(make_session(root))
    s.run_request("fix add")
    s.handle_line("/undo")
    assert "request 1 was undone" in s.messages[-1]["content"]
    s.handle_line("/retry")
    last_user = [m for m in fake.requests[-1]["messages"] if m["role"] == "user"][-1]
    assert last_user["content"] == "fix add"


def test_help_lists_undo_commit(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    make_session(root).handle_line("/help")
    out = capsys.readouterr().out
    assert "/undo" in out and "/commit" in out and "/test" in out


# ---- T26: file results already seen are not resent ----

READ_BIG = {"tool_calls": [{"name": "read_file", "args": {"path": "big.txt"}}]}
LIST_SRC = {"tool_calls": [{"name": "list_files", "args": {"glob": "src/*"}}]}
BIG = "h" * 300 + "MIDDLE" + "t" * 9000


def cut(content):
    return content[:300] + "\n" + chat_llm.SEEN_LINE


def tool_contents(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def write_big(root):
    (root / "big.txt").write_text("".join(f"line {i:03d} " + "w" * 30 + "\n" for i in range(200)), encoding="utf-8")


def read_turn(content):
    return [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": content}]


def test_seen_read_result_not_resent(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [READ_BIG, LIST_SRC, "A1", "A2"])
    write_big(root)
    s = make_session(root)
    full = chat_tools.read_file(s, "big.txt")
    assert len(full) > 2000
    s.run_request("one")
    s.run_request("two")
    sent = [tool_contents(r["messages"]) for r in fake.requests]
    assert len(sent) == 4 and sent[1] == [full]
    assert sent[2][0] == sent[3][0] == cut(full)
    assert tool_contents(s.messages)[0] == tool_contents(saved(root)["messages"])[0] == full
    assert chat_llm.SEEN_LINE not in capsys.readouterr().out


def test_retry_after_error_sends_result_whole(tmp_path, monkeypatch, fake_factory):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [READ_BIG, {"status": 500}, "ok"])
    write_big(root)
    s = make_session(root)
    s.handle_line("go")
    s.handle_line("/retry")
    full = chat_tools.read_file(s, "big.txt")
    assert len(fake.requests) == 3
    assert [tool_contents(r["messages"]) for r in fake.requests[1:]] == [[full], [full]]


def test_result_after_40_calls_sent_whole(tmp_path, monkeypatch, fake_factory):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [READ_CALC] * 39 + [READ_BIG, "ok"])
    write_big(root)
    s = make_session(root)
    s.run_request("loop")
    s.run_request("next")
    assert len(fake.requests) == 41
    last = tool_contents(fake.requests[40]["messages"])[-1]
    assert last == chat_tools.read_file(s, "big.txt") == tool_contents(s.messages)[-1]


def test_continue_sends_cut_copy_keeps_file(tmp_path, monkeypatch, fake_factory):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    d = root / ".agent_run" / "chat"
    d.mkdir(parents=True)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}, *read_turn(BIG),
                {"role": "assistant", "content": "ok"}]
    (d / "session.json").write_text(json.dumps({"id": "KEEP-1", "model": MODEL, "messages": messages}),
                                    encoding="utf-8")
    assert run_main(monkeypatch, "next\n/exit\n", "--continue") == 0
    assert tool_contents(fake.requests[0]["messages"]) == [cut(BIG)]
    assert tool_contents(saved(root)["messages"]) == [BIG]


def test_budget_uses_sent_size(tmp_path, monkeypatch, fake_factory):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    user = {"role": "user", "content": "q"}
    head = [{"role": "system", "content": "sys"}, user, *read_turn(BIG)]

    def send(messages):
        s = make_session(root, max_tokens=litellm.token_counter(model=MODEL, messages=messages) - 1)
        s.messages = messages
        return chat_llm.stream_turn(s, s.messages, [])

    assert send([*head, {"role": "assistant", "content": "ok"}, user]).text == "ok"
    assert len(fake.requests) == 1
    with pytest.raises(Halt):
        send([*head, user])
    assert len(fake.requests) == 1


# ---- T27: changes made by run_command belong to the session ----

def command(code):
    return {"tool_calls": [{"name": "run_command", "args": {"command": f'"{sys.executable}" -c "{code}"'}}]}


MAKE = "open('made.txt', 'w').write('MADEMARK')"
MAKE_AND_CHANGE = command(MAKE + "; open('src/calc.py', 'a').write('# more')")
ECHO = {"tool_calls": [{"name": "run_command", "args": {"command": "echo hi"}}]}


def dirty_start(root):
    """The developer's own uncommitted work; returns the bytes of every file the tests compare."""
    with open(root / "requirements.txt", "ab") as f:
        f.write(b"# DIRTYMARK\n")
    (root / "notes.txt").write_bytes(b"NOTESMARK\n")
    return contents(root)


def contents(root):
    return {p: (root / p).read_bytes() for p in ("requirements.txt", "notes.txt", "src/calc.py")}


def test_command_change_belongs_to_session(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [MAKE_AND_CHANGE, "done"])
    before = dirty_start(root)
    s = answer_yes(make_session(root))
    s.handle_line("do it")
    assert "done: files changed 2," in capsys.readouterr().out
    s.handle_line("/diff")
    out = capsys.readouterr().out
    assert "made.txt" in out and "MADEMARK" in out and "src/calc.py" in out
    for other in ("requirements.txt", "notes.txt", "DIRTYMARK", "NOTESMARK"):
        assert other not in out
    s.handle_line("/commit mine")
    assert git(root, "log", "-1", "--format=%s").strip() == "mine"
    assert sorted(git(root, "show", "--name-only", "--format=", "HEAD").split()) == ["made.txt", "src/calc.py"]
    after = contents(root)
    assert all(after[p] == before[p] for p in ("requirements.txt", "notes.txt"))


def test_command_change_undone(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [MAKE_AND_CHANGE, "done"])
    git(root, "config", "core.autocrlf", "false")
    before = dirty_start(root)
    s = answer_yes(make_session(root))
    s.handle_line("do it")
    assert (root / "made.txt").exists() and contents(root) != before
    s.handle_line("/undo")
    assert contents(root) == before and not (root / "made.txt").exists()
    capsys.readouterr()
    s.handle_line("/diff")
    assert "no changes in this session" in capsys.readouterr().out


def test_command_before_edit_undone(tmp_path, monkeypatch, fake_factory):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [command(MAKE), EDIT_ADD, "done"])
    git(root, "config", "core.autocrlf", "false")
    calc0 = (root / "src" / "calc.py").read_bytes()
    s = answer_yes(make_session(root))
    s.handle_line("do it")
    assert len(s.snapshots) == 1 and (root / "made.txt").exists()
    assert (root / "src" / "calc.py").read_bytes() != calc0
    s.handle_line("/undo")
    assert (root / "src" / "calc.py").read_bytes() == calc0 and not (root / "made.txt").exists()


def test_command_without_change_no_entry(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [EDIT_ADD, "one", ECHO, "two"])
    s = answer_yes(make_session(root))
    s.handle_line("fix add")
    capsys.readouterr()
    s.handle_line("say hi")
    assert "done: files changed 0," in capsys.readouterr().out
    assert [e["request"] for e in s.snapshots] == [1]
    s.handle_line("/undo")
    assert "undone: request 1" in capsys.readouterr().out


def test_command_without_change_keeps_earlier_changes(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [command(MAKE), "one", ECHO, "two"])
    s = answer_yes(make_session(root))
    s.handle_line("make it")
    s.handle_line("say hi")
    capsys.readouterr()
    s.handle_line("/diff")
    assert "+MADEMARK" in capsys.readouterr().out
    s.handle_line("/commit mine")
    assert git(root, "show", "--name-only", "--format=", "HEAD").split() == ["made.txt"]


def test_only_command_without_change_leaves_nothing(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [ECHO, "done"])
    before = dirty_start(root)
    head = git(root, "rev-parse", "HEAD")
    s = answer_yes(make_session(root))
    s.handle_line("say hi")
    for line in ("/diff", "/commit mine", "/undo"):
        s.handle_line(line)
    out = capsys.readouterr().out
    for text in ("files changed 0,", "no changes in this session", "nothing to commit", "nothing to undo"):
        assert text in out
    assert git(root, "rev-parse", "HEAD") == head and contents(root) == before


@pytest.mark.parametrize("tail,result", [("import sys; sys.exit(3)", "exit 3"),
                                         ("import time; time.sleep(30)", "timed out after 2 s")],
                         ids=["fails", "times-out"])
def test_command_failed_or_timed_out_is_recorded(tmp_path, monkeypatch, fake_factory, tail, result):
    code = "f = open('made.txt', 'w'); f.write('x'); f.close(); " + tail
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [command(code), "done"])
    s = answer_yes(make_session(root))
    s.cfg = config.Config(command_timeout_s=2)
    s.handle_line("do it")
    assert tool_contents(s.messages)[0].startswith(result)
    assert (root / "made.txt").exists() and s.snapshots[-1]["after"] == gitops.worktree_tree(root)
    s.handle_line("/undo")
    assert not (root / "made.txt").exists()


def test_command_interrupted_is_recorded(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [command(MAKE)])

    def interrupted(session, cmd):
        (root / "made.txt").write_text("x\n", encoding="utf-8")
        raise KeyboardInterrupt

    monkeypatch.setattr(chat_tools, "execute_command", interrupted)
    s = answer_yes(make_session(root))
    s.handle_line("do it")
    assert "interrupted" in capsys.readouterr().out
    assert s.snapshots[-1]["after"] == gitops.worktree_tree(root)
    s.handle_line("/undo")
    assert not (root / "made.txt").exists()


@pytest.mark.parametrize("call,changes", [(ECHO, False), (command(MAKE), True)], ids=["echo", "creates"])
def test_retry_records_after(tmp_path, monkeypatch, fake_factory, call, changes):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [{"status": 500}, call, "ok"])
    s = answer_yes(make_session(root))
    s.handle_line("do it")
    s.handle_line("/retry")
    assert len(tool_contents(s.messages)) == 1
    if changes:
        assert (root / "made.txt").exists() and s.snapshots[-1]["after"] == gitops.worktree_tree(root)
    else:
        assert s.snapshots == []


def test_files_changed_leaves_out_hidden(tmp_path, monkeypatch, fake_factory, capsys):
    code = "open('sub/.gitignore', 'w').write('!.env'); open('sub/new.txt', 'w').write('x')"
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [command(code), "done"])
    (root / "sub").mkdir()
    (root / "sub" / ".env").write_text("KEY=1\n", encoding="utf-8")
    s = answer_yes(make_session(root))
    s.handle_line("do it")
    assert (root / "sub" / "new.txt").exists()
    assert "done: files changed 2," in capsys.readouterr().out


def test_files_changed_counts_rename_as_two(tmp_path, monkeypatch, fake_factory, capsys):
    code = "import os; os.rename('src/calc.py', 'src/calc2.py')"
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [command(code), "done"])
    s = answer_yes(make_session(root))
    s.handle_line("do it")
    assert (root / "src" / "calc2.py").exists()
    assert "done: files changed 2," in capsys.readouterr().out


@pytest.mark.parametrize("ignored", [True, False], ids=["ignored", "not-ignored"])
def test_ignored_agent_md_not_loaded(tmp_path, monkeypatch, fake_factory, capsys, ignored):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    (root / "AGENT.md").write_text("AGENT-MARK\n", encoding="utf-8")
    if ignored:
        (root / ".agentignore").write_text("AGENT.md\n", encoding="utf-8")
    assert run_main(monkeypatch, "hi\n/exit\n") == 0
    out = capsys.readouterr().out
    assert len(fake.requests) == 1
    assert "AGENT.md matches the ignore rules" not in out
    assert out.count("AGENT.md: not loaded (it matches the ignore rules)") == (1 if ignored else 0)
    assert ("AGENT.md: loaded" in out) != ignored
    assert ("AGENT-MARK" in json.dumps(fake.requests)) != ignored
    assert ("AGENT-MARK" in fake.requests[0]["messages"][0]["content"]) != ignored


# ---- T29: a failed tool call is visible ----

def tool_call(name, args):
    return {"tool_calls": [{"name": name, "args": args}]}


def failed_lines(out):
    return [ln for ln in out.splitlines() if ln.startswith("failed:")]


def test_failed_line_under_tool_line(tmp_path, monkeypatch, fake_factory, capsys):
    bad = tool_call("edit_file", {"path": "src/calc.py", "search": "NOT-THERE", "replace": "x"})
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [bad, "done"])
    s = make_session(root)
    s.run_request("go")
    lines = capsys.readouterr().out.splitlines()
    reason = "search text matched 0 times in src/calc.py"
    assert lines[lines.index("edit src/calc.py") + 1] == f"failed: {reason}"
    assert tool_contents(s.messages) == [f"error: {reason}"]


@pytest.mark.parametrize("name", list(chat_tools.TOOLS))
def test_failed_line_every_tool(tmp_path, monkeypatch, fake_factory, capsys, name):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [tool_call(name, {}), "done"])
    monkeypatch.setattr(chat_tools, "run_tool", lambda session, tool, arguments: "error: a\n  b")
    s = make_session(root)
    s.run_request("go")
    out = capsys.readouterr().out
    assert failed_lines(out) == ["failed: a b"] and "error: a" not in out
    assert tool_contents(s.messages) == ["error: a\n  b"]


def test_failed_line_unknown_tool_and_bad_arguments(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [UNKNOWN, tool_call("read_file", "{bad"), "done"])
    make_session(root).run_request("go")
    assert failed_lines(capsys.readouterr().out) == ["failed: unknown tool nope_tool",
                                                     "failed: invalid arguments for read_file"]


@pytest.mark.parametrize("call,result", [
    (READ_CALC, "    1 | def add"), (EDIT_ADD, "denied by the developer"),
    (command("import sys; sys.exit(1)"), "exit 1"), (tool_call("search", {"pattern": "HIT"}), "error:1: HIT"),
], ids=["read", "denied", "exit-1", "search-hit"])
def test_no_failed_line(tmp_path, monkeypatch, fake_factory, capsys, call, result):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [call, "done"])
    (root / "error").write_text("HIT\n", encoding="utf-8")
    s = make_session(root)
    s.read_line = lambda prompt: "n" if call is EDIT_ADD else "y"
    s.run_request("go")
    out = capsys.readouterr().out
    assert tool_contents(s.messages)[0].startswith(result)
    assert "failed:" not in out
    if result == "exit 1":
        assert "exit 1" in out


def test_failed_line_refused_command_once(tmp_path, monkeypatch, fake_factory, capsys):
    call = tool_call("run_command", {"command": "git push"})
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [call, "done"])
    s = make_session(root)
    s.run_request("go")
    out = capsys.readouterr().out
    assert len(failed_lines(out)) == 1 and out.count("command refused") == 1
    assert tool_contents(s.messages)[0].startswith("error: command refused")


def test_bang_error_line_unchanged(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    make_session(root).handle_line("!git push")
    out = capsys.readouterr().out
    assert "error: command refused" in out and "failed:" not in out


def test_bang_takes_no_snapshot(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    s = make_session(root)
    s.handle_line(f'!"{sys.executable}" -c "{MAKE}"')
    assert s.snapshots == [] and (root / "made.txt").exists()
    s.handle_line("/diff")
    s.handle_line("/undo")
    out = capsys.readouterr().out
    assert "no changes in this session" in out and "nothing to undo" in out
    assert (root / "made.txt").exists()


# ---- T31: first-time user ----

def test_starting_printed_and_flushed_before_preflight(monkeypatch):
    raw = io.BytesIO()
    seen = []

    def check(args, cwd):
        seen.append(raw.getvalue())
        raise PreconditionError("stop")

    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="utf-8"))
    monkeypatch.setattr(chat.preflight, "check_chat", check)
    assert chat.main(chat_args()) == 2
    assert len(seen) == 1 and seen[0].startswith(b"starting...")


def test_starting_is_first_line(tmp_path, monkeypatch, fake_factory, capsys):
    setup(tmp_path, monkeypatch, fake_factory, [])
    assert run_main(monkeypatch, "/exit\n") == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "starting..." and out.count("starting...") == 1


def test_failed_precondition_is_one_stderr_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert chat.main(chat_args()) == 2
    out, err = capsys.readouterr()
    assert out == "starting...\n"
    assert len(err.splitlines()) == 1 and err.startswith("error: not a git repository")


def test_bare_exit_ends_main_loop(tmp_path, monkeypatch, fake_factory, capsys):
    fake, _root = setup(tmp_path, monkeypatch, fake_factory, ["x"])
    assert run_main(monkeypatch, "Quit\nnot read\n") == 0
    assert fake.requests == [] and "no requests; session not saved" in capsys.readouterr().out


def test_banner_agent_md_folder_counts_as_none(tmp_path):
    root = make_repo(tmp_path / "r", chat=True)
    (root / "AGENT.md").mkdir()
    assert "AGENT.md: none (/init creates it)" in banner(make_session(root)).splitlines()


@pytest.mark.parametrize("word", ["help", "?", "HELP", " help ", "exit", "quit", "EXIT", "Quit"])
def test_bare_words(tmp_path, monkeypatch, fake_factory, capsys, word):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["x"])
    s = make_session(root)
    s.last_request = "earlier"
    before = list(s.messages)
    is_help = word.strip().lower() in ("help", "?")
    assert s.handle_line(word) == (None if is_help else "exit")
    assert ("show this list" in capsys.readouterr().out) == is_help
    assert fake.requests == [] and s.messages == before and s.last_request == "earlier"


@pytest.mark.parametrize("text", ["help me fix the test", "exit now", "help?"])
def test_longer_lines_are_requests(tmp_path, monkeypatch, fake_factory, text):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    assert make_session(root).handle_line(text) is None
    assert len(fake.requests) == 1
    assert fake.requests[0]["messages"][-1] == {"role": "user", "content": text}


@pytest.mark.parametrize("status", [None, 401, 429, 500], ids=["closed-port", "401", "429", "500"])
def test_request_error_one_plain_line(tmp_path, monkeypatch, fake_factory, capsys, status):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [{"status": status, "error": "boom"}])
    if status is None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        monkeypatch.setenv("OPENAI_API_BASE", f"http://127.0.0.1:{port}/v1")
    s = make_session(root)
    s.handle_line("hi")
    out = capsys.readouterr().out
    assert len([ln for ln in out.splitlines() if ln.startswith("error:")]) == 1
    assert "litellm" not in out and "Exception" not in out
    assert s.messages[-1] == {"role": "user", "content": "hi"}


def test_retry_after_rate_limit(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [{"status": 429, "error": "slow down"}, "ok"])
    s = make_session(root)
    s.handle_line("hi")
    assert "type /retry" in capsys.readouterr().out
    s.handle_line("/retry")
    assert "done:" in capsys.readouterr().out
    assert len(fake.requests) == 2 and s.messages[-1] == {"role": "assistant", "content": "ok"}


# ---- T34: a failure inside a 200 answer ----

def retry_works(s, fake, capsys):
    """/retry after a failed first request: the answer "fine" ends it and the history holds no trace of the failure."""
    s.handle_line("/retry")
    out = capsys.readouterr().out
    assert "fine" in out and "done:" in out
    assert len(fake.requests) == 2
    assert [m["role"] for m in s.messages if m["role"] != "system"] == ["user", "assistant"]


def test_unreadable_answer_then_retry(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [{"body": "not json"}, "fine"])
    s = make_session(root)
    s.handle_line("hello")
    out = capsys.readouterr().out
    assert out.count("error:") == 1 and "done:" not in out
    assert s.messages[-1]["role"] == "user"
    assert not s.meta.get("total_tokens")
    retry_works(s, fake, capsys)


def test_error_after_text_then_retry(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory,
                       [{"text": "some text", "stream_error": "Provider returned error"}, "fine"])
    s = make_session(root)
    s.handle_line("hello")
    out = capsys.readouterr().out
    lines = out.splitlines()
    errors = [i for i, ln in enumerate(lines) if ln.startswith("error: Provider returned error;")]
    assert len(errors) == 1 and out.count("error:") == 1 and "done:" not in out
    assert "some text" in lines[:errors[0]]
    assert s.messages[-1]["role"] == "user"
    retry_works(s, fake, capsys)


# ---- T32: a session without a request leaves nothing on disk ----

def write_archived(root, sid, text, mtime):
    folder = root / ".agent_run" / "chat" / "sessions"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sid}.json"
    path.write_text(json.dumps({"id": sid, "model": MODEL, "messages": [
        {"role": "system", "content": "sys"}, {"role": "user", "content": text}]}), encoding="utf-8")
    os.utime(path, (mtime, mtime))


def test_refused_mention_is_not_a_request(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["x"])
    assert run_main(monkeypatch, "see @nope.py\n/exit\n") == 0
    assert "no requests; session not saved" in capsys.readouterr().out
    assert fake.requests == [] and not (root / ".agent_run" / "chat" / "session.json").exists()


def test_failed_request_is_saved(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [{"status": 500}])
    assert run_main(monkeypatch, "hi\n/exit\n") == 0
    assert "session saved:" in capsys.readouterr().out
    assert saved(root)["messages"][-1] == {"role": "user", "content": "hi"}


def test_exit_without_request_one_line(tmp_path, monkeypatch, fake_factory, capsys):
    setup(tmp_path, monkeypatch, fake_factory, [])
    assert run_main(monkeypatch, "/exit\n") == 0
    out = capsys.readouterr().out
    assert out.split("/exit to leave\n")[1] == "> no requests; session not saved\n"
    lines = [line.removeprefix("> ") for line in out.splitlines()]
    assert not [ln for ln in lines if ln.startswith(("session ", "program run:", "last request:", "remaining:"))]


@pytest.mark.parametrize("empty_current", [False, True], ids=["no-file", "file-without-request"])
def test_continue_falls_back_to_latest(tmp_path, monkeypatch, fake_factory, capsys, empty_current):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    write_archived(root, "NEWER", "MARK-NEWER", 2_000_000)
    write_archived(root, "OLDER", "MARK-OLDER", 1_000_000)
    d = root / ".agent_run" / "chat"
    if empty_current:
        (d / "session.json").write_text(json.dumps({"id": "EMPTY", "model": MODEL, "messages": [
            {"role": "system", "content": "sys"}]}), encoding="utf-8")
    assert run_main(monkeypatch, "next\n/exit\n", "--continue") == 0
    assert "continued session NEWER (" in capsys.readouterr().out
    sent = json.dumps(fake.requests[0]["messages"])
    assert "MARK-NEWER" in sent and "MARK-OLDER" not in sent
    assert saved(root)["id"] == "NEWER"
    assert sorted(p.name for p in (d / "sessions").iterdir()) == ["NEWER.json", "OLDER.json"]


def test_continue_after_empty_start(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    assert run_main(monkeypatch, "hi\n/exit\n") == 0
    first = saved(root)["id"]
    assert run_main(monkeypatch, "/exit\n") == 0
    capsys.readouterr()
    assert run_main(monkeypatch, "/exit\n", "--continue") == 0
    assert f"continued session {first} (" in capsys.readouterr().out


def test_continue_corrupt_does_not_fall_back(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    write_archived(root, "GOOD", "good", 1_000_000)
    (root / ".agent_run" / "chat" / "session.json").write_text("{bad", encoding="utf-8")
    assert run_main(monkeypatch, "/exit\n", "--continue") == 0
    out = capsys.readouterr().out
    assert "warning: saved session is unreadable" in out and "continued session" not in out


def test_continue_without_any_session_starts_new(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    assert run_main(monkeypatch, "/exit\n", "--continue") == 0
    out = capsys.readouterr().out
    assert "continued session" not in out and "warning:" not in out
    assert not (root / ".agent_run" / "chat").exists()


def test_continue_leaves_file_without_request_in_place(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    d = root / ".agent_run" / "chat"
    d.mkdir(parents=True)
    text = json.dumps({"id": "EMPTY", "model": MODEL, "messages": [{"role": "system", "content": "sys"}]})
    (d / "session.json").write_text(text, encoding="utf-8")
    assert run_main(monkeypatch, "/exit\n", "--continue") == 0
    out = capsys.readouterr().out
    assert "continued session" not in out and "no requests; session not saved" in out
    assert [p.name for p in d.iterdir()] == ["session.json"]
    assert (d / "session.json").read_text("utf-8") == text


def test_continue_wins_over_resume_with_fallback(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    write_archived(root, "ONLY", "x", 1_000_000)
    monkeypatch.setattr("sys.stdin", io.StringIO("/exit\n"))
    args = chat_args("--continue")
    args.resume = True
    assert chat.main(args) == 0
    out = capsys.readouterr().out
    assert "continued session ONLY (" in out and "Resume which session" not in out


def test_continue_after_new_and_exit(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, root = setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    assert run_main(monkeypatch, "hi\n/new\n/exit\n") == 0
    out = capsys.readouterr().out
    assert out.endswith("no requests; session not saved\n") and "session saved:" not in out
    d = root / ".agent_run" / "chat"
    assert not (d / "session.json").exists()
    (archived,) = (d / "sessions").iterdir()
    assert run_main(monkeypatch, "/exit\n", "--continue") == 0
    assert f"continued session {archived.stem} (" in capsys.readouterr().out


def test_shell_command_is_not_a_request(tmp_path, monkeypatch, fake_factory, capsys):
    fake, root = setup(tmp_path, monkeypatch, fake_factory, [])
    assert run_main(monkeypatch, "!git --version\n/exit\n") == 0
    out = capsys.readouterr().out
    assert "git version" in out and "no requests; session not saved" in out
    assert fake.requests == [] and not (root / ".agent_run" / "chat" / "session.json").exists()


def test_price_warning_not_repeated_after_resume(tmp_path, monkeypatch, fake_factory, capsys):
    fake, _root = setup(tmp_path, monkeypatch, fake_factory, ["a", "b"])
    assert run_main(monkeypatch, "one\n/new\n/resume\n1\ntwo\n/exit\n") == 0
    out, err = capsys.readouterr()
    assert "resumed session" in out and len(fake.requests) == 2
    assert err.count("no price for model") == 1


def test_price_warning_once_per_session(tmp_path, monkeypatch, fake_factory, capsys):
    fake, _root = setup(tmp_path, monkeypatch, fake_factory, ["a", "b", "c", "d"])
    assert run_main(monkeypatch, "one\ntwo\n/new\nthree\n/exit\n") == 0
    assert capsys.readouterr().err.count("no price for model") == 2
    assert run_main(monkeypatch, "four\n/exit\n", "--continue") == 0
    assert capsys.readouterr().err.count("no price for model") == 0
    assert len(fake.requests) == 4
