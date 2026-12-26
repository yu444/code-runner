import csv
from types import SimpleNamespace

import litellm
import pytest

from code_runner import llm
from code_runner.budget import Budget
from code_runner.halt import Halt
from code_runner.state import RunState


def resp(content="answer", pt=10, ct=5):
    return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct),
                           choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@pytest.fixture
def fake(monkeypatch):
    calls = []
    box = {"resp": resp(), "tokens": 10}

    def completion(**kwargs):
        calls.append(kwargs)
        if isinstance(box["resp"], Exception):
            raise box["resp"]
        return box["resp"]

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "token_counter", lambda **k: box["tokens"])
    monkeypatch.setattr(litellm, "cost_per_token", lambda **k: (0.0, 0.0))
    monkeypatch.setattr(litellm, "completion_cost", lambda **k: 0.01)
    box["calls"] = calls
    return box


def budget(tmp_path, max_tokens=100000):
    st = RunState(tmp_path)
    st.meta = {"total_tokens": 0, "total_cost_usd": 0.0}
    return Budget(max_tokens, 10.0, st)


def rows(st):
    path = st.dir / "run_log.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_call_sends_exactly_system_and_user(tmp_path, fake):
    out = llm.call(budget(tmp_path), "plan", "m", "SYS", "USR", 123)
    assert out == "answer"
    kw = fake["calls"][0]
    assert set(kw) <= {"model", "messages", "max_tokens"}
    assert kw["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}]
    assert kw["max_tokens"] == 123


def test_call_is_stateless(tmp_path, fake):
    b = budget(tmp_path)
    llm.call(b, "plan", "m", "S1", "U1", 10)
    llm.call(b, "plan", "m", "S2", "U2", 10)
    assert fake["calls"][1]["messages"] == [{"role": "system", "content": "S2"},
                                            {"role": "user", "content": "U2"}]


def test_budget_halt_sends_nothing(tmp_path, fake):
    b = budget(tmp_path, max_tokens=5)
    with pytest.raises(Halt) as ei:
        llm.call(b, "plan", "m", "S", "U", 10)
    assert ei.value.status == "BUDGET_EXCEEDED"
    assert fake["calls"] == []
    assert rows(b.state) == []


def test_call_records_usage_and_logs_ok_row(tmp_path, fake):
    b = budget(tmp_path)
    llm.call(b, "code", "mod", "S", "U", 10)
    assert b.state.meta["total_tokens"] == 15
    r = rows(b.state)
    assert len(r) == 1
    assert (r[0]["status"], r[0]["phase"], r[0]["model"]) == ("ok", "code", "mod")


def test_call_error_logs_error_row_and_reraises(tmp_path, fake):
    err = RuntimeError("boom")
    fake["resp"] = err
    fake["tokens"] = 42
    b = budget(tmp_path)
    with pytest.raises(RuntimeError) as ei:
        llm.call(b, "code", "m", "S", "U", 10)
    assert ei.value is err
    r = rows(b.state)
    assert len(r) == 1
    assert r[0]["status"] == "error"
    assert r[0]["prompt_tokens"] == "42"
    assert r[0]["completion_tokens"] == "0"
    assert r[0]["cost_usd"] == ""
    assert b.state.meta["total_tokens"] == 0


def test_none_content_returns_empty_string(tmp_path, fake):
    fake["resp"] = resp(content=None)
    assert llm.call(budget(tmp_path), "plan", "m", "S", "U", 10) == ""


def test_token_counter_used_for_check(tmp_path, fake):
    fake["tokens"] = 900
    with pytest.raises(Halt):
        llm.call(budget(tmp_path, max_tokens=1000), "plan", "m", "S", "U", 200)
    assert fake["calls"] == []
