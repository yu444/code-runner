import argparse
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import litellm
import pytest

from code_runner import chat, chat_cmds, chat_llm, chat_snap, chat_store, config
from code_runner.chat import Session
from code_runner.chat_llm import TurnResult
from code_runner.halt import Halt
from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

KEYS = ("OPENAI_API_KEY", "CHAT_MODEL", "CODER_MODEL", "PLANNER_MODEL", "OPENAI_API_BASE")
MODEL = "openai/fake-coder"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in KEYS:
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)


@pytest.fixture
def root(tmp_path):
    return make_repo(tmp_path / "r", chat=True)


def make_session(root, max_cost=5.0, max_tokens=1000):
    return Session(root, MODEL, config.Config(), None, None, max_cost, max_tokens)


def saved(root):
    return json.loads((root / ".agent_run" / "chat" / "session.json").read_text("utf-8"))


def spend(session, tokens, cost):
    session.meta["total_tokens"] = (session.meta.get("total_tokens") or 0) + tokens
    old = session.meta.get("total_cost_usd")
    session.meta["total_cost_usd"] = None if old is None or cost is None else old + cost


def fake_turns(monkeypatch, replies, calls=None):
    """Patch stream_turn: each reply is (text, tokens, cost) or an exception."""
    queue = list(replies)

    def turn(session, messages, tools):
        if calls is not None:
            calls.append([dict(m) for m in messages])
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        text, tokens, cost = item
        spend(session, tokens, cost)
        return TurnResult(text=text, tool_calls=[], usage={})

    monkeypatch.setattr(chat_llm, "stream_turn", turn)
    return queue


def answers(session, monkeypatch, values, prompts=None):
    queue = list(values)

    def read_line(prompt):
        if prompts is not None:
            prompts.append(prompt)
        return queue.pop(0)

    monkeypatch.setattr(session, "read_line", read_line)


# 4.1 help


def test_help_lists_every_command_and_prefixes(root, capsys):
    s = make_session(root)
    s.handle_line("/help")
    out = capsys.readouterr().out
    for name in chat_cmds.COMMANDS:
        assert name in out
    for name in ("/new", "/clear", "/compact", "/model", "/cost", "/init", "/resume"):
        assert name in chat_cmds.COMMANDS
    assert "@path" in out and "!command" in out
    assert chat_cmds.HELP.keys() == chat_cmds.COMMANDS.keys()


def test_unknown_command_no_model_call(root, monkeypatch, capsys):
    calls = []
    fake_turns(monkeypatch, [], calls)
    make_session(root).handle_line("/nope")
    assert "unknown command, try /help" in capsys.readouterr().out and calls == []


@pytest.mark.parametrize("line,name", [("/hlep", "/help"), ("/HLEP", "/help"), ("/comit msg", "/commit"),
                                       ("/exi", "/exit"), ("/models", "/model")])
def test_nearest_command(root, monkeypatch, capsys, line, name):
    calls = []
    fake_turns(monkeypatch, [], calls)
    assert make_session(root).handle_line(line) is None
    assert capsys.readouterr().out == f"unknown command, did you mean {name}?\n" and calls == []


@pytest.mark.parametrize("line", ["/nope", "/", "/foo", "/usr/bin"])
def test_no_near_command(root, capsys, line):
    assert make_session(root).handle_line(line) is None
    assert capsys.readouterr().out == "unknown command, try /help\n"


# 4.2 cost


def test_cost_lines_priced(root):
    s = make_session(root)
    spend(s, 100, 0.002)
    s.last_usage = (40, 0.001)
    lines = chat_cmds.cost_lines(s)
    assert lines == [f"session {s.id}: tokens 100, cost $0.0020", "program run: tokens 100, cost $0.0020",
                     "last request: tokens 40, cost $0.0010", "remaining: tokens 900, cost $4.9980"]


def test_cost_lines_unknown_and_none(root):
    s = make_session(root)
    s.meta["total_cost_usd"] = None
    lines = chat_cmds.cost_lines(s)
    assert lines[0].endswith("cost unknown") and lines[1].endswith("cost unknown")
    assert lines[2] == "last request: none" and lines[3].endswith("cost unknown")


def test_cost_remaining_clamped_at_zero(root):
    s = make_session(root)
    spend(s, 1200, 6.0)
    assert chat_cmds.cost_lines(s)[3] == "remaining: tokens 0, cost $0.0000"


def test_limit_changes_remaining(root, capsys):
    s = make_session(root)
    spend(s, 10, 0.25)
    s.handle_line("/limit cost 1.00")
    s.handle_line("/cost")
    assert "remaining: tokens 990, cost $0.7500" in capsys.readouterr().out


def test_last_usage_recorded_by_run_request(root, monkeypatch):
    fake_turns(monkeypatch, [("ok", 30, 0.01)])
    s = make_session(root)
    s.run_request("hi")
    assert s.last_usage[0] == 30 and s.last_usage[1] == pytest.approx(0.01)


# 4.3 model


def test_model_show(root, capsys):
    make_session(root).handle_line("/model")
    assert f"model: {MODEL}" in capsys.readouterr().out


def test_model_missing_key_unchanged(root, monkeypatch, capsys):
    monkeypatch.setattr(litellm, "validate_environment", lambda model: {"missing_keys": ["X_KEY"]})
    s = make_session(root)
    s.messages.append({"role": "user", "content": "x"})
    s.save()
    s.handle_line("/model anthropic/x")
    out = capsys.readouterr().out
    assert "error: API key missing: X_KEY (needed by anthropic/x); model unchanged" in out
    assert s.model == MODEL and saved(root)["model"] == MODEL


def test_model_validate_raises_unchanged(root, monkeypatch, capsys):
    def boom(model):
        raise RuntimeError("bad provider")

    monkeypatch.setattr(litellm, "validate_environment", boom)
    s = make_session(root)
    s.handle_line("/model zzz")
    assert "error: bad provider; model unchanged" in capsys.readouterr().out and s.model == MODEL


def test_model_unknown_unchanged(root, capsys):
    s = make_session(root)
    s.messages.append({"role": "user", "content": "x"})
    s.save()
    s.handle_line("/model gpt-nope-unknown")
    assert capsys.readouterr().out == (
        "error: unknown model: gpt-nope-unknown (provider not recognised); write the name as <provider>/<model>, "
        "for example openai/gpt-4o-mini; model unchanged\n")
    assert s.model == MODEL and saved(root)["model"] == MODEL


def test_model_change_saved(root, monkeypatch):
    monkeypatch.setattr(litellm, "validate_environment", lambda model: {"missing_keys": []})
    s = make_session(root)
    s.messages.append({"role": "user", "content": "x"})
    s.handle_line("/model openai/other")
    assert s.model == "openai/other" and saved(root)["model"] == "openai/other"


# 4.4 compact


def history(n):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(n)]


def test_auto_compact_usage_in_last_usage(root, monkeypatch):
    s = make_session(root, max_tokens=100000)
    s.messages += history(10)
    monkeypatch.setattr(chat_store, "token_count", lambda session: 90000)
    fake_turns(monkeypatch, [("summary", 20, 0.005), ("ok", 30, 0.01)])
    s.run_request("hi")
    assert s.last_usage[0] == 50 and s.last_usage[1] == pytest.approx(0.015)
    monkeypatch.setattr(chat_store, "token_count", lambda session: 0)
    s.messages.append({"role": "user", "content": "again"})
    s.last_request = "again"
    fake_turns(monkeypatch, [("ok", 7, 0.002)])
    s.retry_request()
    assert s.last_usage[0] == 7 and s.last_usage[1] == pytest.approx(0.002)


def test_context_window_model_info_and_default(monkeypatch):
    monkeypatch.setattr(litellm, "get_model_info", lambda model: {"max_input_tokens": 128000})
    assert chat_store.context_window("m") == 128000

    def boom(model):
        raise ValueError("unmapped")

    monkeypatch.setattr(litellm, "get_model_info", boom)
    assert chat_store.context_window("m") == 100000
    for value in (None, 0):
        monkeypatch.setattr(litellm, "get_model_info", lambda model, v=value: {"max_input_tokens": v})
        assert chat_store.context_window("m") == 100000


def test_compact_keeps_last_six_and_summary(root, monkeypatch, capsys):
    s = make_session(root)
    s.messages += history(20)
    s.snapshots = [{"request": 1, "sha": "abc"}]
    last6 = s.messages[-6:]
    fake_turns(monkeypatch, [("S", 5, 0.0)])
    assert chat_store.compact(s) is True
    assert s.messages[0]["role"] == "system" and len(s.messages) == 8
    assert s.messages[1]["content"] == "(note: summary of the earlier conversation)\nS"
    assert s.messages[2:] == last6 and s.snapshots == [{"request": 1, "sha": "abc"}]
    out = capsys.readouterr().out
    assert "compacted: tokens before" in out and "after" in out


def test_compact_does_not_orphan_tool_result(root, monkeypatch):
    s = make_session(root)
    calls = [{"id": c, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
             for c in ("c1", "c2")]
    rest = history(10) + [
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "c1", "content": "x"}, {"role": "tool", "tool_call_id": "c2", "content": "y"},
        {"role": "assistant", "content": "a"}, {"role": "user", "content": "u"},
        {"role": "assistant", "content": "b"}, {"role": "user", "content": "v"}]
    assert rest[-6]["role"] == "tool"
    s.messages += rest
    fake_turns(monkeypatch, [("S", 1, 0.0)])
    assert chat_store.compact(s)
    kept = s.messages[2:]
    assert kept[0]["role"] == "assistant" and kept[0].get("tool_calls")
    ids = {c["id"] for m in kept for c in m.get("tool_calls") or []}
    assert all(m["tool_call_id"] in ids for m in kept if m["role"] == "tool")


def test_compact_nothing_when_six_or_fewer(root, monkeypatch, capsys):
    calls = []
    fake_turns(monkeypatch, [], calls)
    s = make_session(root)
    s.messages += history(6)
    assert chat_store.compact(s) is False
    assert "nothing to compact" in capsys.readouterr().out and calls == []


@pytest.mark.parametrize("reply", [RuntimeError("net down"), ("", 1, 0.0),
                                   Halt("BUDGET_EXCEEDED", "chat tokens")])
def test_compact_failure_keeps_conversation(root, monkeypatch, capsys, reply):
    s = make_session(root)
    s.messages += history(12)
    before = [dict(m) for m in s.messages]
    fake_turns(monkeypatch, [reply])
    assert chat_store.compact(s) is False
    out = capsys.readouterr().out
    assert "error: compact failed:" in out and "conversation unchanged" in out
    assert s.messages == before


def test_compact_halt_keeps_conversation(root, monkeypatch, capsys):
    s = make_session(root)
    s.messages += history(12)
    before = [dict(m) for m in s.messages]
    fake_turns(monkeypatch, [Halt("BUDGET_EXCEEDED", "chat tokens")])
    assert chat_store.compact(s) is False
    assert "compact failed" in capsys.readouterr().out and s.messages == before


BIG = "h" * 300 + "MIDDLE" + "t" * 9000


def read_turn():
    call = {"id": "c", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c", "content": BIG}]


def test_token_count_uses_sent_messages(root):
    s = make_session(root)
    s.messages += [*read_turn(), {"role": "assistant", "content": "ok"}]
    count = chat_store.token_count(s)
    assert count == litellm.token_counter(model=MODEL, messages=chat_llm.sent_messages(s.messages))
    assert count < litellm.token_counter(model=MODEL, messages=s.messages)


def test_compact_transcript_uses_cut_results(root, monkeypatch):
    calls = []
    fake_turns(monkeypatch, [("S", 1, 0.0)], calls)
    s = make_session(root)
    s.messages += [*read_turn(), {"role": "assistant", "content": "ok"}, *history(8)]
    assert chat_store.compact(s)
    text = calls[0][1]["content"]
    assert chat_llm.SEEN_LINE in text and "MIDDLE" not in text


def test_compact_cuts_result_whose_reply_is_kept(root, monkeypatch):
    # The result is the last summarised message; the reply that closes it is the first kept one.
    calls = []
    fake_turns(monkeypatch, [("S", 1, 0.0)], calls)
    s = make_session(root)
    kept = [{"role": "assistant", "content": "closing"}, *history(5)]
    s.messages += [{"role": "user", "content": "q"}, *read_turn(), *kept]
    assert chat_store.compact(s)
    text = calls[0][1]["content"]
    assert chat_llm.SEEN_LINE in text and "MIDDLE" not in text and "closing" not in text
    assert s.messages[2:] == kept


def test_compact_keeps_full_results(root, monkeypatch):
    fake_turns(monkeypatch, [("S", 1, 0.0)])
    s = make_session(root)
    s.messages += [*history(8), *read_turn(), {"role": "assistant", "content": "ok"}, *history(2)]
    assert chat_store.compact(s)
    assert [m["content"] for m in s.messages if m["role"] == "tool"] == [BIG]


def auto_setup(root, monkeypatch, count):
    s = make_session(root, max_tokens=100000)
    s.messages += history(8)
    events = []
    monkeypatch.setattr(chat_store, "context_window", lambda model: 1000)
    monkeypatch.setattr(chat_store, "token_count", lambda session: count)
    monkeypatch.setattr(chat_store, "compact", lambda session: events.append("compact") or False)

    def turn(session, messages, tools):
        events.append("turn")
        return TurnResult(text="ok", tool_calls=[], usage={})

    monkeypatch.setattr(chat_llm, "stream_turn", turn)
    return s, events


def test_auto_compact_over_80_percent(root, monkeypatch, capsys):
    s, events = auto_setup(root, monkeypatch, 801)
    s.run_request("big")
    assert "notice: conversation uses 801 of 1000 tokens (over 80%); compacting" in capsys.readouterr().out
    assert events == ["compact", "turn"]


def test_no_auto_compact_at_exactly_80_percent(root, monkeypatch, capsys):
    s, events = auto_setup(root, monkeypatch, 800)
    s.run_request("big")
    assert "notice:" not in capsys.readouterr().out and events == ["turn"]


# T39: a cut reply is not used by /compact, the automatic compact and /init

COMPACT_CUT = (f"error: compact failed: the reply was cut off at {chat_llm.MAX_REPLY_TOKENS} tokens; "
               "conversation unchanged")
INIT_CUT = f"error: /init failed: the reply was cut off at {chat_llm.MAX_REPLY_TOKENS} tokens; AGENT.md not written"


def cut_turn(monkeypatch, text, calls):
    """Patch stream_turn: print the text like the real one and return it as cut off."""
    def turn(session, messages, tools):
        calls.append([dict(m) for m in messages])
        print(text, end="", flush=True)
        return TurnResult(text=text, tool_calls=[], usage={}, cut=True)

    monkeypatch.setattr(chat_llm, "stream_turn", turn)


@pytest.mark.parametrize("text", ["HALF", ""])
def test_compact_cut_reply_keeps_conversation(root, monkeypatch, capsys, text):
    calls = []
    cut_turn(monkeypatch, text, calls)
    s = make_session(root)
    s.messages += history(12)
    before = [dict(m) for m in s.messages]
    assert chat_store.compact(s) is False
    out = capsys.readouterr().out
    assert COMPACT_CUT in out.splitlines() and "compacted:" not in out
    assert s.messages == before and len(calls) == 1


def test_auto_compact_cut_reply_sends_full_conversation(root, monkeypatch, capsys):
    s = make_session(root, max_tokens=100000)
    s.messages += history(8)
    monkeypatch.setattr(chat_store, "context_window", lambda model: 1000)
    monkeypatch.setattr(chat_store, "token_count", lambda session: 900)
    calls = []

    def turn(session, messages, tools):
        calls.append([dict(m) for m in messages])
        first = len(calls) == 1
        text = "HALF" if first else "ok"
        print(text, end="", flush=True)
        return TurnResult(text=text, tool_calls=[], usage={}, cut=first)

    monkeypatch.setattr(chat_llm, "stream_turn", turn)
    s.run_request("big")
    assert COMPACT_CUT in capsys.readouterr().out.splitlines()
    assert len(calls) == 2
    contents = [m["content"] for m in calls[1]]
    assert contents[1:] == [*(f"m{i}" for i in range(8)), "big"]
    assert not [c for c in contents if "HALF" in c]


@pytest.mark.parametrize("text", ["# Half", "", "```markdown\n# Half"])
def test_init_cut_reply_writes_nothing(root, monkeypatch, capsys, text):
    calls, prompts = [], []
    cut_turn(monkeypatch, text, calls)
    s = make_session(root)
    before = s.agent_md
    answers(s, monkeypatch, [], prompts)
    s.handle_line("/init")
    assert INIT_CUT in capsys.readouterr().out.splitlines()
    assert prompts == [] and len(calls) == 1
    assert not (root / "AGENT.md").exists() and s.agent_md == before


def test_init_cut_reply_keeps_existing_agent_md(root, monkeypatch, capsys):
    (root / "AGENT.md").write_bytes(b"OLD RULES\n")
    calls, prompts = [], []
    cut_turn(monkeypatch, "# Half", calls)
    s = make_session(root)
    s.agent_md = "OLD RULES\n"  # as chat.main loads it at the start
    answers(s, monkeypatch, [], prompts)
    s.handle_line("/init")
    assert INIT_CUT in capsys.readouterr().out.splitlines()
    assert (root / "AGENT.md").read_bytes() == b"OLD RULES\n" and s.agent_md == "OLD RULES\n"
    assert prompts == [] and len(calls) == 1


# 4.5 new / clear


@pytest.mark.parametrize("cmd", ["/new", "/clear"])
def test_new_resets_and_archives(root, monkeypatch, capsys, cmd):
    fake_turns(monkeypatch, [("ok", 30, 0.01)])
    s = make_session(root, max_cost=3.0, max_tokens=5000)
    s.run_request("FIRST-REQ")
    old = s.id
    s.handle_line(cmd)
    assert f"new session {s.id}" in capsys.readouterr().out
    assert s.id != old and [m["role"] for m in s.messages] == ["system"] and s.snapshots == []
    assert s.meta["total_tokens"] == 0 and s.meta["total_cost_usd"] == 0.0
    assert "FIRST-REQ" in (root / ".agent_run/chat/sessions" / f"{old}.json").read_text("utf-8")
    assert s.max_cost == 3.0 and s.max_tokens == 5000 and s.budget.max_cost == 3.0
    assert s.run_tokens == 30 and not (root / ".agent_run/chat/session.json").exists()
    assert chat_cmds.cost_lines(s)[1] == "program run: tokens 30, cost $0.0100"


# T32: a session without a request leaves nothing on disk


@pytest.mark.parametrize("messages,expected", [
    ([], False),
    ([{"role": "system", "content": "s"}], False),
    ([{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}], False),
    (["x"], False),
    ([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], True),
    ([{"role": "system", "content": "s"},
      {"role": "user", "content": "(note: summary of the earlier conversation)\nS"}], True),
], ids=["empty", "system", "assistant", "not-a-dict", "user", "summary"])
def test_has_request(messages, expected):
    assert chat_store.has_request(messages) is expected


def test_nothing_written_without_request(root, capsys):
    s = make_session(root)
    for line in ("/permissions allow pytest", "/limit tokens 9000", "/plan", "/plan", "/new", "/resume"):
        s.handle_line(line)
    lines = capsys.readouterr().out.splitlines()
    assert "no saved sessions" in lines and not [ln for ln in lines if ln.startswith("error:")]
    assert not (root / ".agent_run" / "chat").exists()


def test_settings_before_first_request_are_saved_with_it(root, monkeypatch):
    fake_turns(monkeypatch, [("ok", 1, 0.0)])
    s = make_session(root)
    s.handle_line("/permissions allow pytest")
    s.handle_line("hi")
    assert saved(root)["allowed_commands"] == ["pytest"]


def test_init_alone_is_not_saved(root, monkeypatch):
    fake_turns(monkeypatch, [("# Rules\n", 5, 0.0)])
    s = make_session(root)
    answers(s, monkeypatch, ["n"])
    s.handle_line("/init")
    assert not (root / ".agent_run/chat/session.json").exists()


def test_new_twice_archives_once(root, monkeypatch):
    fake_turns(monkeypatch, [("ok", 1, 0.0)])
    s = make_session(root)
    s.handle_line("hi")
    ids = [s.id]
    for _ in range(2):
        s.handle_line("/new")
        ids.append(s.id)
    assert len(set(ids)) == 3
    assert [p.name for p in (root / ".agent_run/chat/sessions").iterdir()] == [f"{ids[0]}.json"]


def test_stored_time_stays_utc(root, monkeypatch):
    fake_turns(monkeypatch, [("ok", 1, 0.0)])
    make_session(root).handle_line("hi")
    assert saved(root)["started_at"].endswith("+00:00")


def test_run_total_unknown_cost_is_sticky(root, monkeypatch):
    s = make_session(root)
    fake_turns(monkeypatch, [("ok", 10, None), ("ok", 5, 0.01)])
    s.run_request("a")
    assert s.meta["total_cost_usd"] is None
    s.handle_line("/new")
    s.run_request("b")
    assert chat_cmds.cost_lines(s)[1] == "program run: tokens 15, cost unknown"


# 4.6 init


def test_init_n_writes_nothing(root, monkeypatch):
    fake_turns(monkeypatch, [("# Rules\n", 5, 0.0)])
    s = make_session(root)
    answers(s, monkeypatch, ["n"])
    s.handle_line("/init")
    assert not (root / "AGENT.md").exists()


@pytest.mark.parametrize("reply,expected", [("# Rules\nuse tabs\n", "# Rules\nuse tabs\n"),
                                            ("```markdown\n# Rules\nx\n```", "# Rules\nx\n")])
def test_init_y_writes_file(root, monkeypatch, capsys, reply, expected):
    fake_turns(monkeypatch, [(reply, 5, 0.0)])
    s = make_session(root)
    answers(s, monkeypatch, ["y"])
    s.handle_line("/init")
    assert (root / "AGENT.md").read_bytes().decode("utf-8") == expected
    assert s.agent_md == expected
    assert "AGENT.md written (used from the next session or /new)" in capsys.readouterr().out


@pytest.mark.parametrize("answer", ["n", None])
def test_init_existing_unchanged_without_y(root, monkeypatch, capsys, answer):
    (root / "AGENT.md").write_text("old", encoding="utf-8")
    fake_turns(monkeypatch, [("# New\n", 5, 0.0)])
    s = make_session(root)
    prompts = []
    answers(s, monkeypatch, [answer], prompts)
    s.handle_line("/init")
    assert (root / "AGENT.md").read_text("utf-8") == "old"
    assert prompts == ["AGENT.md exists; overwrite it? [y/n] "]
    assert "AGENT.md not written" in capsys.readouterr().out


def test_init_context_limited(root, monkeypatch):
    for name in chat_cmds.INIT_FILES:
        (root / name).write_text(f"content of {name}\n", encoding="utf-8")
    (root / "README.md").write_text("R" * 10000, encoding="utf-8")
    calls = []
    fake_turns(monkeypatch, [("x", 1, 0.0), ("x", 1, 0.0)], calls)
    s = make_session(root)
    answers(s, monkeypatch, ["n", "n"])
    s.handle_line("/init")
    user = calls[0][1]["content"]
    blocks = [line[3:] for line in user.splitlines() if line.startswith("## ") and line != "## layout"]
    assert blocks == list(chat_cmds.INIT_FILES[:10])
    readme = user.split("## README.md\n")[1].split("\n\n## ")[0]
    assert readme.count("R") <= 4000 and len(readme) <= 4000 and "## layout" in user
    (root / "README.md").unlink()
    s.handle_line("/init")
    blocks = [line[3:] for line in calls[1][1]["content"].splitlines()
              if line.startswith("## ") and line != "## layout"]
    assert blocks == list(chat_cmds.INIT_FILES[1:11])
    assert calls[0][0]["content"] == chat_cmds.INIT_SYSTEM


@pytest.mark.parametrize("reply", [RuntimeError("down"), ("  ", 1, 0.0)])
def test_init_model_error(root, monkeypatch, capsys, reply):
    fake_turns(monkeypatch, [reply])
    make_session(root).handle_line("/init")
    out = capsys.readouterr().out
    assert "error: /init failed:" in out and "AGENT.md not written" in out
    assert not (root / "AGENT.md").exists()


def test_init_skips_ignored_files(root, monkeypatch, capsys):
    (root / "README.md").write_text("README-MARK\n", encoding="utf-8")
    (root / ".agentignore").write_text("README.md\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    calls = []
    fake_turns(monkeypatch, [("x", 1, 0.0)], calls)
    s = make_session(root)
    answers(s, monkeypatch, ["n"])
    s.handle_line("/init")
    user = calls[0][1]["content"]
    assert "README-MARK" not in user and "## pyproject.toml\n[project]" in user
    assert "not sent to the model (ignored): README.md" in capsys.readouterr().out.splitlines()


def test_init_skipped_file_does_not_count(root, monkeypatch):
    for name in chat_cmds.INIT_FILES:
        (root / name).write_text(f"content of {name}\n", encoding="utf-8")
    (root / ".agentignore").write_text(chat_cmds.INIT_FILES[0] + "\n", encoding="utf-8")
    calls = []
    fake_turns(monkeypatch, [("x", 1, 0.0)], calls)
    s = make_session(root)
    answers(s, monkeypatch, ["n"])
    s.handle_line("/init")
    blocks = [line[3:] for line in calls[0][1]["content"].splitlines()
              if line.startswith("## ") and line != "## layout"]
    assert blocks == list(chat_cmds.INIT_FILES[1:11])


def test_init_layout_leaves_out_ignored(root, monkeypatch):
    (root / "bin").mkdir()
    for name in ("secrets.json", "SECRETS.txt", "bin/a.txt"):
        (root / name).write_text("x\n", encoding="utf-8")
    chat_snap.gitops._git(root, "add", "-A")
    calls = []
    fake_turns(monkeypatch, [("x", 1, 0.0)], calls)
    s = make_session(root)
    answers(s, monkeypatch, ["n"])
    s.handle_line("/init")
    layout = calls[0][1]["content"].split("## layout\n")[1].splitlines()
    assert "src" in layout and not {"secrets.json", "SECRETS.txt", "bin"} & set(layout)


# 4.7 resume

STARTED = "2026-01-01T00:00:00+00:00"


def write_session(root, sid, first="hello", mtime=None, **extra):
    d = root / ".agent_run" / "chat" / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    data = {"id": sid, "model": MODEL, "started_at": STARTED, "messages": [
        {"role": "system", "content": "sys"}, {"role": "user", "content": first}], **extra}
    p = d / f"{sid}.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


def test_list_sessions_bad_renamed(root, capsys):
    d = root / ".agent_run" / "chat" / "sessions"
    write_session(root, "GOOD")
    (d / "bad1.json").write_text("{bad", encoding="utf-8")
    (d / "bad2.json").write_text(json.dumps({"id": "x", "model": "m"}), encoding="utf-8")
    result = chat_store.list_sessions(root)
    assert [data["id"] for _, data in result] == ["GOOD"]
    assert (d / "bad1.json.bad").is_file() and (d / "bad2.json.bad").is_file()
    out = capsys.readouterr().out
    assert "warning: session file bad1.json is unreadable; renamed to bad1.json.bad" in out
    assert "bad2.json is unreadable" in out
    base = time.time() - 1000
    for i in range(12):
        write_session(root, f"S{i:02d}", mtime=base + i * 10)
    os.utime(d / "GOOD.json", (base - 100, base - 100))
    result = chat_store.list_sessions(root)
    assert [data["id"] for _, data in result] == [f"S{i:02d}" for i in range(11, 1, -1)]


def test_resume_saves_current_first_and_loads(root, monkeypatch, capsys):
    fake_turns(monkeypatch, [("ok", 30, 0.01)])
    s = make_session(root)
    s.run_request("CURRENT-REQ")
    cur = s.id
    write_session(root, "PICK", "picked one", mtime=time.time() - 500, total_tokens=77, total_cost_usd=0.5,
                  max_cost=9.0, max_tokens=4444, snapshots=[{"request": 3, "sha": "abc"}])
    prompts = []
    answers(s, monkeypatch, ["2"], prompts)
    s.handle_line("/resume")
    copy = root / ".agent_run/chat/sessions" / f"{cur}.json"
    assert "CURRENT-REQ" in copy.read_text("utf-8")
    assert prompts == ["Resume which session [1-2, empty to cancel]: "]
    assert s.id == "PICK" and s.messages[1]["content"] == "picked one"
    assert s.meta == {"total_tokens": 77, "total_cost_usd": 0.5}
    assert s.max_cost == 9.0 and s.max_tokens == 4444 and s.snapshots == [{"request": 3, "sha": "abc"}]
    assert s.request_no == 3 and s.model == MODEL and saved(root)["id"] == "PICK"
    assert "resumed session PICK (2 messages, tokens 77, cost $0.5000)" in capsys.readouterr().out
    assert chat_cmds.cost_lines(s)[1] == "program run: tokens 30, cost $0.0100"


def test_resume_listing_format(root, monkeypatch, capsys):
    long = "x" * 80 + "\nsecond line"
    write_session(root, "A1", mtime=time.time() - 100)
    p = write_session(root, "B2", mtime=time.time() - 50)
    data = json.loads(p.read_text("utf-8"))
    data["messages"] = [{"role": "system", "content": "s"}, {"role": "user", "content": "(note: x)"},
                        {"role": "user", "content": long}]
    p.write_text(json.dumps(data), encoding="utf-8")
    os.utime(p, (time.time() - 50, time.time() - 50))
    p = write_session(root, "C3", mtime=time.time() - 10)
    data = json.loads(p.read_text("utf-8"))
    data["messages"] = [{"role": "system", "content": "s"}, {"role": "user", "content": "(note: y)"}]
    p.write_text(json.dumps(data), encoding="utf-8")
    os.utime(p, (time.time() - 10, time.time() - 10))
    write_session(root, "D4", "fix @a.py\n\n<file a.py>\nSECRET\n</file>\n", mtime=time.time() - 5)
    s = make_session(root)
    answers(s, monkeypatch, [""])
    monkeypatch.setattr(chat_store, "save_copy", lambda session: None)
    s.handle_line("/resume")
    out = capsys.readouterr().out
    when = datetime.fromisoformat(STARTED).astimezone().strftime("%Y-%m-%d %H:%M")
    assert f"1. D4  {when}  fix @a.py" in out and "SECRET" not in out
    assert f"2. C3  {when}  (earlier requests summarised)" in out
    assert f"3. B2  {when}  {'x' * 60}\n" in out
    assert f"4. A1  {when}  hello" in out


@pytest.mark.parametrize("zone,expected", [("SGT-8", "2026-12-25 02:30"), ("EST5", "2026-12-24 13:30")])
def test_local_time_uses_time_zone(zone, expected):
    code = "from code_runner.chat_cmds import _local_time; print(_local_time('2026-12-24T18:30:00+00:00'))"
    repo = Path(__file__).resolve().parents[2]
    r = subprocess.run([sys.executable, "-c", code], cwd=repo, env={**os.environ, "TZ": zone},
                       capture_output=True, encoding="utf-8", timeout=120, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout == expected + "\n"


@pytest.mark.parametrize("value", [None, "", "yesterday", 5, "0001-01-01T00:00:00+00:00"])
def test_local_time_bad_value(value):
    text = chat_cmds._local_time(value)
    if str(value).startswith("0001"):
        assert isinstance(text, str)  # the result depends on the time zone of the PC
    else:
        assert text == "unknown time"


def test_bad_time_does_not_break_the_list(root, monkeypatch, capsys):
    write_session(root, "BAD-TIME", "one", started_at=5)
    s = make_session(root)
    answers(s, monkeypatch, [""])
    s.handle_line("/resume")
    assert "1. BAD-TIME  unknown time  one" in capsys.readouterr().out.splitlines()


def test_list_skips_sessions_without_request(root):
    base = time.time() - 1000
    write_session(root, "REAL-OLD", mtime=base)
    write_session(root, "REAL-NEW", mtime=base + 10)
    for i in range(12):
        write_session(root, f"EMPTY{i:02d}", mtime=base + 100 + i, messages=[{"role": "system", "content": "s"}])
    assert [data["id"] for _, data in chat_store.list_sessions(root)] == ["REAL-NEW", "REAL-OLD"]
    assert [data["id"] for _, data in chat_store.list_sessions(root, 1)] == ["REAL-NEW"]
    assert len(list((root / ".agent_run/chat/sessions").glob("*.json"))) == 14


def test_resume_from_empty_session(root, monkeypatch):
    write_session(root, "PICK", "picked one")
    s = make_session(root)
    answers(s, monkeypatch, ["1"])
    s.handle_line("/resume")
    assert s.id == "PICK" and s.messages[1]["content"] == "picked one"
    assert [p.name for p in (root / ".agent_run/chat/sessions").iterdir()] == ["PICK.json"]


@pytest.mark.parametrize("answer", ["", None, "x", "0", "99"])
def test_resume_cancel_inputs(root, monkeypatch, capsys, answer):
    write_session(root, "OTHER")
    s = make_session(root)
    sid, msgs = s.id, list(s.messages)
    answers(s, monkeypatch, [answer])
    s.handle_line("/resume")
    assert "resume cancelled" in capsys.readouterr().out
    assert s.id == sid and s.messages == msgs


def test_resume_no_sessions(root, monkeypatch, capsys):
    monkeypatch.setattr(chat_store, "list_sessions", lambda root, limit=10: [])
    s = make_session(root)
    sid = s.id
    asked = []
    monkeypatch.setattr(s, "read_line", lambda p: asked.append(p))
    s.handle_line("/resume")
    assert "no saved sessions" in capsys.readouterr().out and asked == [] and s.id == sid


def test_save_copy_creates_folder_and_sanitises_id(root):
    s = make_session(root)
    s.id = "a/b:c"
    path = chat_store.save_copy(s)
    assert path.parent == root / ".agent_run" / "chat" / "sessions" and path.is_file()
    assert "/" not in path.name and ":" not in path.name
    assert json.loads(path.read_text("utf-8"))["id"] == "a/b:c"


# 4.8 undo limited to the request's paths


def request_edit(s, path, text):
    s.request_no += 1
    s.snapshots.append({"request": s.request_no, "sha": chat_snap.take_snapshot(s.root), "text": "edit"})
    (s.root / path).write_text(text, encoding="utf-8")
    chat_snap.record_after(s)


def test_undo_only_request_paths(root, monkeypatch, capsys):
    (root / "a.py").write_text("A0\n", encoding="utf-8")
    s = make_session(root)
    request_edit(s, "a.py", "A1\n")
    (root / "b.py").write_text("B\n", encoding="utf-8")
    asked = []
    monkeypatch.setattr(s, "read_line", lambda p: asked.append(p))
    s.handle_line("/undo")
    assert (root / "a.py").read_text("utf-8") == "A0\n" and (root / "b.py").read_text("utf-8") == "B\n"
    assert asked == [] and "undone: request 1" in capsys.readouterr().out


def test_undo_conflict_on_request_path_still_asks(root, monkeypatch, capsys):
    (root / "a.py").write_text("A0\n", encoding="utf-8")
    s = make_session(root)
    request_edit(s, "a.py", "A1\n")
    (root / "a.py").write_text("OUTSIDE\n", encoding="utf-8")
    answers(s, monkeypatch, ["n"])
    s.handle_line("/undo")
    out = capsys.readouterr().out
    assert "changed outside the session since request 1:" in out and "a.py" in out
    assert "undo cancelled; nothing changed" in out
    assert (root / "a.py").read_text("utf-8") == "OUTSIDE\n" and len(s.snapshots) == 1


def test_undo_without_after_restores_whole_tree(root):
    s = make_session(root)
    s.request_no = 1
    s.snapshots.append({"request": 1, "sha": chat_snap.take_snapshot(root), "text": "x"})
    (root / "new1.py").write_text("n\n", encoding="utf-8")
    (root / "new2.py").write_text("n\n", encoding="utf-8")
    s.handle_line("/undo")
    assert not (root / "new1.py").exists() and not (root / "new2.py").exists()


def test_restore_snapshot_paths_filter(root):
    sha = chat_snap.take_snapshot(root)
    (root / "x.py").write_text("x\n", encoding="utf-8")
    (root / "y.py").write_text("y\n", encoding="utf-8")
    assert chat_snap.restore_snapshot(root, sha, {"x.py"}) == (0, 1)
    assert not (root / "x.py").exists() and (root / "y.py").exists()


# 4.9 / 4.10 main, and the T31 error texts through a real HTTP answer


@pytest.fixture
def fake_factory():
    fakes = []

    def make(replies):
        f = FakeLLM(replies).start()
        fakes.append(f)
        return f

    yield make
    for f in fakes:
        f.stop()


def main_setup(tmp_path, monkeypatch, fake_factory, replies=()):
    fake = fake_factory(list(replies))
    r = make_repo(tmp_path / "m", chat=True, llm_base_url=fake.url)
    config.load_env(r)
    monkeypatch.chdir(r)
    return fake, r


@pytest.fixture(autouse=True)
def temp_home(tmp_path, monkeypatch):
    for k in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(k, str(tmp_path / "home"))


def test_init_provider_error_is_plain(tmp_path, monkeypatch, fake_factory, capsys, temp_home):
    _fake, r = main_setup(tmp_path, monkeypatch, fake_factory,
                          [{"status": 401, "error": "bad key"}, {"status": 500, "error": "boom"}])
    s = make_session(r, max_tokens=100000)
    outs = []
    for _ in range(2):
        s.handle_line("/init")
        outs.append(capsys.readouterr().out)
    for out in outs:
        errors = [ln for ln in out.splitlines() if ln.startswith("error:")]
        assert len(errors) == 1
        assert errors[0].startswith("error: /init failed: ") and errors[0].endswith("; AGENT.md not written")
        assert "litellm" not in out and "Exception" not in out and "Error:" not in out
    assert "OPENAI_API_KEY" in outs[0] and "boom; type /init to try again" in outs[1]
    assert not (r / "AGENT.md").exists()


def test_compact_provider_error_is_plain(tmp_path, monkeypatch, fake_factory, capsys, temp_home):
    _fake, r = main_setup(tmp_path, monkeypatch, fake_factory, [{"status": 429, "error": "quota used up"}])
    s = make_session(r, max_tokens=100000)
    s.messages += history(12)
    before = list(s.messages)
    s.handle_line("/compact")
    assert ("error: compact failed: rate limit reached (quota used up); wait a moment, then type /compact; "
            "conversation unchanged") in capsys.readouterr().out.splitlines()
    assert s.messages == before


def test_compact_works_after_a_cut_reply(tmp_path, monkeypatch, fake_factory, capsys):
    # T39: through the real stream_turn; the cut call counts in tokens, and the next /compact is a normal one.
    usage = {"prompt_tokens": 100, "completion_tokens": 20}
    fake, r = main_setup(tmp_path, monkeypatch, fake_factory,
                         [{"text": "HALF", "finish_reason": "length", "usage": usage}, "WHOLE"])
    s = make_session(r, max_tokens=100000)
    s.messages += history(12)
    before = [dict(m) for m in s.messages]
    s.handle_line("/compact")
    assert COMPACT_CUT in capsys.readouterr().out.splitlines()
    assert s.messages == before and len(fake.requests) == 1 and s.meta["total_tokens"] == 120
    s.handle_line("/compact")
    out = capsys.readouterr().out
    assert "compacted: tokens before" in out and "error:" not in out and len(fake.requests) == 2
    assert s.messages[1]["content"].endswith("\nWHOLE") and s.messages[2:] == before[-6:]


def test_init_cut_reply_counts_in_tokens(tmp_path, monkeypatch, fake_factory, capsys):
    usage = {"prompt_tokens": 100, "completion_tokens": 20}
    fake, r = main_setup(tmp_path, monkeypatch, fake_factory,
                         [{"text": "# Half rul", "finish_reason": "length", "usage": usage}, "unused"])
    s = make_session(r, max_tokens=100000)
    answers(s, monkeypatch, [])  # a question would fail the test
    s.handle_line("/init")
    assert INIT_CUT in capsys.readouterr().out.splitlines()
    assert len(fake.requests) == 1 and s.meta["total_tokens"] == 120 and not (r / "AGENT.md").exists()


def chat_args(resume=False):
    return argparse.Namespace(command="chat", resume=resume, continue_=False, model=None, max_cost=5.0,
                              max_tokens=2000000)


def scripted_input(monkeypatch, items):
    queue = list(items)

    def fake_input(prompt=""):
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr("builtins.input", fake_input)
    return queue


def test_double_ctrl_c_exits(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, r = main_setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    scripted_input(monkeypatch, ["hi", KeyboardInterrupt(), KeyboardInterrupt()])
    assert chat.main(chat_args()) == 0
    out = capsys.readouterr().out
    assert out.count("(press Ctrl-C again to exit)") == 1
    assert "program run:" in out and "session saved:" in out
    assert (r / ".agent_run" / "chat" / "session.json").is_file()


def test_double_ctrl_c_without_request(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, r = main_setup(tmp_path, monkeypatch, fake_factory)
    scripted_input(monkeypatch, [KeyboardInterrupt(), KeyboardInterrupt()])
    assert chat.main(chat_args()) == 0
    out = capsys.readouterr().out
    assert out.endswith("no requests; session not saved\n") and "program run:" not in out
    assert not (r / ".agent_run" / "chat").exists()


def test_startup_resume_leaves_out_old_empty_session(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, r = main_setup(tmp_path, monkeypatch, fake_factory)
    d = r / ".agent_run" / "chat"
    d.mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({"id": "EMPTY", "model": MODEL, "messages": [
        {"role": "system", "content": "s"}]}), encoding="utf-8")
    queue = scripted_input(monkeypatch, ["/exit"])
    assert chat.main(chat_args(resume=True)) == 0
    assert "no saved sessions" in capsys.readouterr().out and queue == []
    assert (d / "sessions" / "EMPTY.json").is_file()


def test_single_ctrl_c_then_line_resets(tmp_path, monkeypatch, fake_factory, capsys):
    main_setup(tmp_path, monkeypatch, fake_factory)
    queue = scripted_input(monkeypatch, [KeyboardInterrupt(), "/cost", KeyboardInterrupt(), "/exit"])
    assert chat.main(chat_args()) == 0
    out = capsys.readouterr().out
    assert out.count("(press Ctrl-C again to exit)") == 2 and queue == []


def test_exit_prints_cost_summary(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, r = main_setup(tmp_path, monkeypatch, fake_factory, ["ok"])
    monkeypatch.setattr("sys.stdin", io.StringIO("hi\n/exit\n"))
    assert chat.main(chat_args()) == 0
    out = capsys.readouterr().out
    sid = saved(r)["id"]
    assert f"session {sid}:" in out and "program run:" in out and f"session saved: {sid}" in out


def test_ctrl_c_window_expired(tmp_path, monkeypatch, fake_factory, capsys):
    main_setup(tmp_path, monkeypatch, fake_factory)
    times = iter([0.0, 1.5])
    monkeypatch.setattr(chat.time, "monotonic", lambda: next(times))
    queue = scripted_input(monkeypatch, [KeyboardInterrupt(), KeyboardInterrupt(), "/exit"])
    assert chat.main(chat_args()) == 0
    assert capsys.readouterr().out.count("(press Ctrl-C again to exit)") == 2 and queue == []


def test_startup_resume_lists_and_loads(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, r = main_setup(tmp_path, monkeypatch, fake_factory)
    d = r / ".agent_run" / "chat"
    write_session(r, "SAVED-1", "saved request", mtime=time.time() + 100)
    (d / "session.json").write_text(json.dumps({"id": "CUR-1", "model": MODEL, "messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "current request"}]}), encoding="utf-8")
    scripted_input(monkeypatch, ["1", "/exit"])
    assert chat.main(chat_args(resume=True)) == 0
    out = capsys.readouterr().out
    assert "SAVED-1" in out and "CUR-1" in out and "saved request" in out
    data = saved(r)
    assert data["id"] == "SAVED-1" and data["messages"][1]["content"] == "saved request"
    assert (d / "sessions" / "CUR-1.json").is_file()


def test_startup_resume_none_or_cancel_starts_new(tmp_path, monkeypatch, fake_factory, capsys):
    _fake, r = main_setup(tmp_path, monkeypatch, fake_factory)
    queue = scripted_input(monkeypatch, ["/exit"])
    assert chat.main(chat_args(resume=True)) == 0
    assert "no saved sessions" in capsys.readouterr().out and queue == []
    current = r / ".agent_run" / "chat" / "session.json"
    assert not current.exists()
    write_session(r, "SAVED-1")
    scripted_input(monkeypatch, ["", "/exit"])
    assert chat.main(chat_args(resume=True)) == 0
    assert "resume cancelled; new session" in capsys.readouterr().out
    assert not current.exists()
