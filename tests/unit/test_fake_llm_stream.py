import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request

import litellm
import pytest

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo


def post(url, body):
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=30)


def stream(fake, model="openai/fake-coder"):
    chunks = list(litellm.completion(model=model, api_base=fake.url, api_key="sk-fake",
                                     messages=[{"role": "user", "content": "hi"}], stream=True,
                                     stream_options={"include_usage": True}, num_retries=0))
    return litellm.stream_chunk_builder(chunks, messages=[{"role": "user", "content": "hi"}])


def test_fake_stream_text_and_tools_with_litellm():
    text = "Hello 你好，世界 from the fake, a longer text to split"
    calls = [{"name": "read_file", "args": {"path": "a.py"}}, {"name": "edit_file", "args": {"path": "b", "x": 1}}]
    with FakeLLM([{"text": text, "usage": {"prompt_tokens": 900, "completion_tokens": 5}},
                  {"tool_calls": calls}]) as fake:
        r1 = stream(fake)
        assert r1.choices[0].message.content == text
        assert r1.usage.prompt_tokens == 900 and r1.usage.completion_tokens == 5
        r2 = stream(fake)
        tcs = r2.choices[0].message.tool_calls
        assert [t.function.name for t in tcs] == ["read_file", "edit_file"]
        assert [json.loads(t.function.arguments) for t in tcs] == [c["args"] for c in calls]
        assert [t.id for t in tcs] == ["call_2_0", "call_2_1"]
        assert fake.requests[0]["stream"] is True


def test_fake_status_and_exhausted():
    with FakeLLM([{"status": 500}]) as fake:
        for _ in range(2):
            with pytest.raises(urllib.error.HTTPError) as exc:
                post(fake.url, {"model": "m"})
            assert exc.value.code == 500


def test_fake_stall_release():
    with FakeLLM([{"stall": 30, "text": "x"}, {"stall": 30, "text": "y"}]) as fake:
        threading.Timer(0.2, fake.release.set).start()
        t0 = time.monotonic()
        resp = post(fake.url, {"model": "m", "stream": True})
        body = resp.read().decode()
        assert time.monotonic() - t0 < 10 and "[DONE]" in body
        fake.release.clear()
        result = {}

        def reader():
            try:
                result["body"] = post(fake.url, {"model": "m", "stream": True}).read()
            except Exception as err:  # noqa: BLE001
                result["err"] = err

        th = threading.Thread(target=reader)
        th.start()
        time.sleep(0.3)
        t0 = time.monotonic()
        fake.stop()
        th.join(10)
        assert time.monotonic() - t0 < 10 and not th.is_alive()


def test_fake_non_stream_unchanged():
    with FakeLLM(["plain"]) as fake:
        body = json.loads(post(fake.url, {"model": "m"}).read())
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "plain"}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def test_fake_non_stream_stall():
    with FakeLLM([{"stall": 30, "text": "x"}]) as fake:
        t0 = time.monotonic()
        threading.Timer(0.3, fake.release.set).start()
        body = json.loads(post(fake.url, {"model": "m"}).read())
        assert 0.2 <= time.monotonic() - t0 < 10
    assert body["choices"][0]["message"]["content"] == "x"


STREAM = {"model": "m", "stream": True}


def test_fake_body():
    with FakeLLM([{"body": "not json"}, {"body": "not json"}]) as fake:
        for request in (STREAM, {"model": "m"}):
            resp = post(fake.url, request)
            assert resp.status == 200 and resp.read() == b"not json"


def test_fake_stream_error():
    with FakeLLM([{"stream_error": "e"}, {"text": "t", "stream_error": "e"}]) as fake:
        assert post(fake.url, STREAM).read() == b'data: {"error": {"message": "e"}}\n\n'
        body = post(fake.url, STREAM).read().decode()
    assert body.index('"content": "t"') < body.index('"error"')
    assert "[DONE]" not in body


def test_fake_cut_then_next_answer():
    with FakeLLM([{"text": "t", "cut": True}, "next"]) as fake:
        with pytest.raises(http.client.IncompleteRead) as exc:
            post(fake.url, STREAM).read()
        assert b'"content": "t"' in exc.value.partial and b"[DONE]" not in exc.value.partial
        body = post(fake.url, STREAM).read()
    assert b"next" in body and b"[DONE]" in body


CALLS = [{"name": "read_file", "args": {"path": "a.py"}}]


def plain_finish(fake):
    return json.loads(post(fake.url, {"model": "m"}).read())["choices"][0]["finish_reason"]


def test_fake_finish_reason():
    with FakeLLM([{"text": "t", "finish_reason": "length"}, {"tool_calls": CALLS, "finish_reason": "length"},
                  {"text": "t", "finish_reason": "length"}]) as fake:
        assert stream(fake).choices[0].finish_reason == "length"
        assert stream(fake).choices[0].finish_reason == "length"
        assert plain_finish(fake) == "length"


def test_fake_finish_reason_default():
    with FakeLLM(["t", {"tool_calls": CALLS}, "t", {"tool_calls": CALLS}]) as fake:
        assert stream(fake).choices[0].finish_reason == "stop"
        assert stream(fake).choices[0].finish_reason == "tool_calls"
        assert plain_finish(fake) == "stop"
        assert plain_finish(fake) == "tool_calls"


def test_fake_body_ignores_other_keys():
    with FakeLLM([{"body": "", "text": "t", "stream_error": "e", "cut": True}]) as fake:
        resp = post(fake.url, STREAM)
        assert resp.status == 200 and resp.read() == b""


def test_make_repo_chat(tmp_path):
    env = (make_repo(tmp_path / "a", chat=True) / ".env").read_text("utf-8")
    assert "CODER_MODEL=" in env and "PLANNER_MODEL" not in env
    assert "PLANNER_MODEL=" in (make_repo(tmp_path / "b") / ".env").read_text("utf-8")
    assert os.path.isdir(tmp_path / "b" / ".git")
