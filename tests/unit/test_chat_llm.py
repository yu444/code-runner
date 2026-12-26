import copy
import json
import os
import re
import socket
from types import SimpleNamespace

import httpx
import litellm
import pytest

from code_runner import chat_llm, chat_tools, config
from code_runner.chat_llm import SEEN_LINE, error_text, sent_messages
from code_runner.halt import Halt
from tests.support.fake_llm import FakeLLM

BIG = "h" * 300 + "MIDDLE" + "t" * 9000
CUT = "h" * 300 + "\n" + SEEN_LINE
REPLY = {"role": "assistant", "content": "ok"}
USER = {"role": "user", "content": "go"}


def call(cid, name):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}


def result(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": content}


def turn(cid, name, content):
    return [{"role": "assistant", "content": "", "tool_calls": [call(cid, name)]}, result(cid, content)]


def tool_contents(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def test_seen_line_text():
    assert SEEN_LINE == "... (seen earlier, not resent; read again only the lines you need)"


@pytest.mark.parametrize("name", list(chat_tools.TOOLS))
def test_sent_messages_by_tool(name):
    expected = CUT if name in ("read_file", "search", "list_files") else BIG
    assert tool_contents(sent_messages([USER, *turn("c", name, BIG), REPLY])) == [expected]


def test_sent_messages_latest_results_whole():
    messages = [USER, {"role": "assistant", "content": "", "tool_calls": [call("a", "read_file"), call("b", "read_file")]},
                result("a", BIG), result("b", BIG)]
    assert tool_contents(sent_messages(messages)) == [BIG, BIG]
    assert tool_contents(sent_messages([*messages, USER])) == [BIG, BIG]


def test_sent_messages_several_calls_in_one_reply_closed():
    calls = [call("a", "read_file"), call("b", "run_command"), call("c", "search")]
    messages = [USER, {"role": "assistant", "content": "", "tool_calls": calls},
                result("a", BIG), result("b", BIG), result("c", BIG), REPLY]
    assert tool_contents(sent_messages(messages)) == [CUT, BIG, CUT]


def test_sent_messages_of_cut_copy_is_unchanged():
    once = sent_messages([USER, *turn("c", "read_file", BIG), REPLY])
    assert sent_messages(once) == once


def test_sent_messages_long_list_content_unchanged():
    parts = [{"type": "text", "text": "x"}] * 2001
    assert tool_contents(sent_messages([*turn("c", "read_file", parts), REPLY])) == [parts]


@pytest.mark.parametrize("char", ["x", "你"])
def test_sent_messages_limit_boundary(char):
    assert tool_contents(sent_messages([*turn("c", "search", char * 2000), REPLY])) == [char * 2000]
    assert tool_contents(sent_messages([*turn("c", "search", char * 2001), REPLY])) == [char * 300 + "\n" + SEEN_LINE]


def test_sent_messages_does_not_change_input():
    messages = [USER, *turn("c", "read_file", BIG), REPLY]
    before = copy.deepcopy(messages)
    out = sent_messages(messages)
    assert messages == before
    assert out is not messages and len(out) == len(messages)
    assert out[2] is not messages[2] and out[2] == {"role": "tool", "tool_call_id": "c", "content": CUT}
    assert all(out[i] is messages[i] for i in (0, 1, 3))


def test_sent_messages_reused_call_id():
    messages = [*turn("c", "read_file", BIG), *turn("c", "run_command", BIG), REPLY]
    assert tool_contents(sent_messages(messages)) == [CUT, BIG]


def test_sent_messages_same_file_read_again():
    messages = [*turn("c1", "read_file", BIG), *turn("c2", "read_file", BIG)]
    assert tool_contents(sent_messages(messages)) == [CUT, BIG]
    assert tool_contents(sent_messages([*messages, REPLY])) == [CUT, CUT]


@pytest.mark.parametrize("messages", [
    [result("nope", BIG)],
    [*turn("c", "read_file", "x"), {"role": "tool", "content": BIG}],
    turn("c", "read_file", None),
    [{"role": "assistant", "content": "a", "tool_calls": None}],
    [{"role": "user", "content": BIG}],
], ids=["unknown-id", "no-id", "none-content", "none-calls", "user"])
def test_sent_messages_unknown_or_odd_messages(messages):
    messages = [*messages, REPLY]
    assert sent_messages(messages) == messages


@pytest.mark.parametrize("messages", [[], [{"role": "system", "content": BIG}, USER]])
def test_sent_messages_no_assistant(messages):
    assert sent_messages(messages) == messages


def test_stream_turn_counts_and_sends_cut_copy(monkeypatch):
    seen = {}

    def counter(model, messages):
        seen["count"] = messages
        return 1

    def completion(**kw):
        seen["send"] = kw["messages"]
        return iter(())

    def builder(chunks, messages):
        seen["build"] = messages
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    monkeypatch.setattr(litellm, "token_counter", counter)
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "stream_chunk_builder", builder)
    budget = SimpleNamespace(check=lambda *a: None, record=lambda *a: None)
    messages = [USER, *turn("c", "read_file", BIG), REPLY, USER]
    chat_llm.stream_turn(SimpleNamespace(model="m", budget=budget), messages, [])
    assert {k: tool_contents(v) for k, v in seen.items()} == {"count": [CUT], "send": [CUT], "build": [CUT]}
    assert tool_contents(messages) == [BIG]


# ---- T31: plain error texts ----

KEY = "sk-secret-1"
AGAIN = "; type /retry to try again"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A folder with a .env, a temp home and one key; no other provider key is set."""
    for k in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(k, str(tmp_path / "home"))
    for k in [k for k in os.environ if k.endswith("_API_KEY")]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    root = tmp_path / "r"
    root.mkdir()
    (root / ".env").write_text("X=1\n", encoding="utf-8")
    return root


def failed_call(monkeypatch, base):
    """The exception of a real stream_turn call to base."""
    monkeypatch.setenv("OPENAI_API_BASE", base)
    budget = SimpleNamespace(check=lambda *a: None, record=lambda *a: None)
    with pytest.raises(Exception) as exc:
        chat_llm.stream_turn(SimpleNamespace(model="openai/fake-coder", budget=budget), [USER], [])
    return exc.value


def http_error(monkeypatch, status, text):
    with FakeLLM([{"status": status, "error": text}]) as fake:
        return failed_call(monkeypatch, fake.url)


def chained(cause):
    err = RuntimeError("wrapped")
    err.__cause__ = cause
    return err


def test_error_text_refused_connection(repo, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    err = failed_call(monkeypatch, f"http://127.0.0.1:{port}/v1")
    assert error_text(err, repo) == (
        f"cannot connect to http://127.0.0.1:{port}/v1/chat/completions; check the network and OPENAI_API_BASE in "
        f"{repo / '.env'}, then type /retry (after a settings change start again with --continue)")


def test_error_text_http_500_is_not_a_connection_error(repo, monkeypatch):
    assert error_text(http_error(monkeypatch, 500, "boom"), repo) == "boom" + AGAIN


def test_error_text_timeout(repo):
    request = httpx.Request("POST", "http://host.example/v1/chat/completions")
    text = error_text(chained(httpx.ReadTimeout("slow", request=request)), repo)
    assert text.startswith("cannot connect to http://host.example/v1/chat/completions;")


def test_error_text_address_hides_secrets(repo):
    request = httpx.Request("POST", "https://user:pw@host.example:8443/v1/x?key=SECRET")
    text = error_text(chained(httpx.ConnectError("x", request=request)), repo)
    assert "https://host.example:8443/v1/x;" in text
    address = text.split(";")[0]  # the settings path after it can hold "user"
    assert "user" not in address and "pw" not in address and "SECRET" not in text


def test_error_text_no_request(repo):
    assert "cannot connect to the model provider;" in error_text(httpx.ConnectError("x"), repo)


def test_error_text_cause_cycle(repo):
    a, b = RuntimeError("first"), RuntimeError("second")
    a.__context__, b.__context__ = b, a
    assert error_text(a, repo) == "first" + AGAIN


def test_error_text_rejected_key(repo, monkeypatch):
    text = error_text(http_error(monkeypatch, 401, f"Incorrect API key provided: {KEY}"), repo)
    assert text == (f"the provider rejected the API key; correct OPENAI_API_KEY in {repo / '.env'}, "
                    "then start again with --continue")
    assert KEY not in text


def test_error_text_user_settings_file(repo, monkeypatch):
    (repo / ".env").unlink()
    text = error_text(http_error(monkeypatch, 401, "bad key"), repo)
    assert f"correct OPENAI_API_KEY in {config.user_env_path()}, then" in text


def test_error_text_unknown_key_variable(repo):
    text = error_text(litellm.AuthenticationError("x", "perplexity", "perplexity/x"), repo)
    assert "correct the API key in" in text and "PERPLEXITY" not in text


def test_error_text_rate_limit(repo, monkeypatch):
    assert error_text(http_error(monkeypatch, 429, "quota used up"), repo) == (
        "rate limit reached (quota used up); wait a moment, then type /retry")


@pytest.mark.parametrize("raw,expected", [
    ("boom", "boom"),
    ("", "no reason given"),
    ("\n  \nfirst.\nsecond", "first"),
    (("litellm.BadRequestError: litellm.ContextWindowExceededError: ContextWindowExceededError: OpenAIException - "
      "too long"), "too long"),
    ("litellm.InternalServerError: AnthropicException - down. Handle with `litellm.InternalServerError`.", "down"),
], ids=["plain", "empty", "blank-lines", "nested", "hint"])
def test_error_text_reason(repo, raw, expected):
    assert error_text(RuntimeError(raw), repo) == expected + AGAIN


def test_error_text_reason_odd_class_names(repo):
    text = error_text(RuntimeError("odd litellm.Foo SomeException text"), repo)
    assert "litellm." not in text and "Exception" not in text
    assert text.startswith("odd ") and text.endswith("text" + AGAIN)


def test_error_text_masks_key(repo, monkeypatch):
    assert error_text(RuntimeError(f"bad {KEY} here"), repo) == "bad <OPENAI_API_KEY> here" + AGAIN
    monkeypatch.setenv("OPENAI_API_KEY", "short")
    assert error_text(RuntimeError("a short reason"), repo) == "a short reason" + AGAIN


def test_error_text_lost_connection_found_through_context(repo):
    request = httpx.Request("POST", "http://host.example/v1/chat/completions")
    middle, err = RuntimeError("middle"), RuntimeError("outer")
    middle.__context__ = httpx.RemoteProtocolError("peer closed connection", request=request)
    err.__cause__ = middle
    assert error_text(err, repo, "/init").startswith(
        "cannot connect to http://host.example/v1/chat/completions; check the network")
    assert "then type /init (after" in error_text(err, repo, "/init")


def test_error_text_rate_limit_masks_key_and_stays_one_line(repo):
    err = litellm.RateLimitError(f"OpenAIException - no credit for {KEY}.\nsecond line", "openai", "openai/x")
    assert error_text(err, repo, "/compact") == (
        "rate limit reached (no credit for <OPENAI_API_KEY>); wait a moment, then type /compact")


def test_error_text_halt(repo):
    assert error_text(Halt("BUDGET_EXCEEDED", "chat tokens"), repo) == "BUDGET_EXCEEDED: chat tokens"


# ---- T34: no library names, for every way a call can fail (P-122) ----

LIBRARY_WORD = re.compile(r"litellm|[Ee]xception|\w+Error\b")
NO_ANSWER = "the provider sent no answer that can be read (is OPENAI_API_BASE right?)"


@pytest.mark.parametrize("answer,expected", [
    ({"status": 500, "error": "boom"}, "boom"),
    ({"body": "not json"}, NO_ANSWER),
    ({"body": "<html>\n<b>x</b></html>"}, NO_ANSWER),
    ({"body": ""}, NO_ANSWER),
    ({"stream_error": "Provider returned error"}, "Provider returned error"),
    ({"text": "partial", "stream_error": "Provider returned error"}, "Provider returned error"),
    ({"stream_error": f"bad {KEY} here"}, "bad <OPENAI_API_KEY> here"),
    ({"stream_error": "litellm.APIError: InternalServerError: upstream down"}, "upstream down"),
    ({"stream_error": "InternalServerError"}, "no reason given"),
    ({"stream_error": "first\nsecond"}, "first"),
], ids=["500", "not-json", "html", "empty", "event", "event-after-text", "key", "names", "only-name", "two-lines"])
def test_error_text_failed_stream(repo, monkeypatch, answer, expected):
    with FakeLLM([answer]) as fake:
        text = error_text(failed_call(monkeypatch, fake.url), repo)
    assert text == expected + AGAIN
    assert not LIBRARY_WORD.search(text)


@pytest.mark.parametrize("partial", ["partial", ""], ids=["after-text", "no-text"])
def test_error_text_cut_connection(repo, monkeypatch, partial):
    with FakeLLM([{"text": partial, "cut": True}]) as fake:
        text = error_text(failed_call(monkeypatch, fake.url), repo)
    assert text.startswith(f"cannot connect to {fake.url}/chat/completions; check the network")
    assert "/retry" in text
    assert not LIBRARY_WORD.search(text)


@pytest.mark.parametrize("raw,expected", [
    ("KeyError: 'x'", "'x'"),
    ("litellm.MidStreamFallbackError: Original exception: APIConnectionError: OpenAIException - late", "late"),
    ("openai.APIStatusError", "no reason given"),
    ("OpenAIException - ", "no reason given"),
    ("(InternalServerError)", "no reason given"),
    ("litellm.BadRequestError: VertexAIException BadRequestError - bad input", "bad input"),
    ("an unhandled exception in worker 3", "an unhandled in worker 3"),
    ("服务错误 InternalServerError: 过载", "服务错误 过载"),
], ids=["builtin", "after-original", "only-dotted", "only-dash", "brackets", "two-names", "plain-word", "chinese"])
def test_error_text_names_anywhere(repo, raw, expected):
    text = error_text(RuntimeError(raw), repo)
    assert text == expected + AGAIN
    assert not LIBRARY_WORD.search(text)


@pytest.mark.parametrize("raw", ["Error code: 502", "failed at step 2 - disk full",
                                 "model gpt-4.1 v2.0 not found: try x.y"], ids=["code", "dash", "dots"])
def test_error_text_other_words_stay(repo, raw):
    assert error_text(RuntimeError(raw), repo) == raw + AGAIN


def test_error_text_masks_key_that_holds_a_library_word(repo, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-litellm-1234")
    text = error_text(RuntimeError("bad sk-litellm-1234 here"), repo)
    assert text == "bad <OPENAI_API_KEY> here" + AGAIN
    assert "1234" not in text


def test_error_text_rate_limit_names_after_the_reason(repo):
    err = litellm.RateLimitError("slow Original exception: APIConnectionError: slow", "openai", "openai/x")
    assert error_text(err, repo) == "rate limit reached (slow); wait a moment, then type /retry"


def recorded_turn(monkeypatch, body, recorded):
    """A real stream_turn whose 200 answer is body; each budget record is added to recorded."""
    budget = SimpleNamespace(check=lambda *a: None, record=lambda *a: recorded.append(a))
    with FakeLLM([{"body": body}]) as fake:
        monkeypatch.setenv("OPENAI_API_BASE", fake.url)
        return chat_llm.stream_turn(SimpleNamespace(model="openai/fake-coder", budget=budget), [USER], [])


def test_no_answer_is_not_charged(repo, monkeypatch):
    recorded = []
    with pytest.raises(RuntimeError) as exc:
        recorded_turn(monkeypatch, "not json", recorded)
    assert str(exc.value) == NO_ANSWER
    assert recorded == []


@pytest.mark.parametrize("deltas", [
    [({"role": "assistant", "content": ""}, None), ({}, "stop")],
    [({"role": "assistant", "content": None}, None), ({}, "stop")],
    [({"role": "assistant"}, None), ({}, "stop")],
    [({"role": "assistant", "content": ""}, "stop")],
    [({"role": "assistant", "content": "", "reasoning_content": "hm"}, None), ({}, "length")],
], ids=["empty-content", "null-content", "no-content", "one-chunk", "reasoning-only"])
def test_empty_reply_is_not_an_error(repo, monkeypatch, deltas):
    events = [{"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]} for delta, finish in deltas]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    recorded = []
    reply = recorded_turn(monkeypatch, body, recorded)
    assert reply.text == "" and reply.tool_calls == []
    assert len(recorded) == 1


def sse(delta, finish):
    event = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
             "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(event)}\n\n"


def test_only_a_stop_chunk_is_no_answer(repo, monkeypatch):
    recorded = []
    with pytest.raises(RuntimeError) as exc:
        recorded_turn(monkeypatch, sse({}, "stop") + "data: [DONE]\n\n", recorded)
    assert str(exc.value) == NO_ANSWER
    assert recorded == []


@pytest.mark.parametrize("delta,finish,text,names", [
    ({"content": "hi"}, "stop", "hi", []),
    ({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                      "function": {"name": "search", "arguments": "{}"}}]}, "tool_calls", "", ["search"]),
], ids=["text", "tool-call"])
def test_answer_without_a_role_is_an_answer(repo, monkeypatch, delta, finish, text, names):
    recorded = []
    reply = recorded_turn(monkeypatch, sse(delta, None) + sse({}, finish) + "data: [DONE]\n\n", recorded)
    assert reply.text == text and [c["name"] for c in reply.tool_calls] == names
    assert len(recorded) == 1


@pytest.mark.parametrize("raw,expected", [
    ("", "no reason given"),
    ("\n  \n late line", "late line"),
    (f"litellm.APIError: Original exception: APIConnectionError: bad {KEY}", "bad <OPENAI_API_KEY>"),
    ("slow down. Handle with `litellm.APIError`.", "slow down"),
    ("Original exception: ", "no reason given"),
], ids=["empty", "blank-lines-first", "key-after-original", "hint", "only-marker"])
def test_error_text_reason_edges(repo, raw, expected):
    text = error_text(RuntimeError(raw), repo)
    assert text == expected + AGAIN
    assert not LIBRARY_WORD.search(text)
