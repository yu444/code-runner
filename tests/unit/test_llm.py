import csv
from types import SimpleNamespace

import litellm
import pytest

from code_runner import llm
from code_runner.budget import Budget
from code_runner.halt import Halt
from code_runner.state import RunState

_UNSET = object()


def resp(content="answer", pt=10, ct=5, finish=_UNSET):
    choice = SimpleNamespace(message=SimpleNamespace(content=content))
    if finish is not _UNSET:
        choice.finish_reason = finish
    return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct), choices=[choice])


@pytest.fixture
def fake(monkeypatch):
    calls = []
    box = {"resp": resp(), "tokens": 10}

    def completion(**kwargs):
        calls.append(kwargs)
        answer = box["resp"].pop(0) if isinstance(box["resp"], list) else box["resp"]
        if isinstance(answer, BaseException):
            raise answer
        return answer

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


# --- T38: cut replies ---------------------------------------------------------

def cut(content="half"):
    return resp(content, finish="length")


def statuses(b):
    return [r["status"] for r in rows(b.state)]


def test_tc182_cut_reply_asked_again(tmp_path, fake, capsys):
    """TC-182 a cut reply is asked for once more with four times the limit."""
    fake["resp"] = [cut(), resp("full", finish="stop")]
    b = budget(tmp_path)
    assert llm.call(b, "plan", "m", "S", "U", 2000) == "full"
    assert [c["max_tokens"] for c in fake["calls"]] == [2000, 8000]
    assert fake["calls"][0]["messages"] == fake["calls"][1]["messages"]
    assert capsys.readouterr().out == "note: plan reply cut off at 2000 tokens; asking again with 8000\n"
    assert statuses(b) == ["cut", "ok"]
    assert b.state.meta["total_tokens"] == 30


@pytest.mark.parametrize("phase, limit", [("plan", 2000), ("code", 4000), ("test", 4000), ("uat", 4000)])
def test_tc182_cut_twice_halts(tmp_path, fake, phase, limit):
    """TC-182 a second cut reply halts the run with REPLY_CUT_OFF."""
    fake["resp"] = [cut(), cut()]
    b = budget(tmp_path)
    with pytest.raises(Halt) as ei:
        llm.call(b, phase, "m", "S", "U", limit)
    assert ei.value.status == "REPLY_CUT_OFF"
    assert ei.value.detail == f"{phase} reply cut off at {4 * limit} tokens"
    assert len(fake["calls"]) == 2
    assert statuses(b) == ["cut", "cut"]


def test_tc182_cut_reply_that_looks_complete_is_not_used(tmp_path, fake):
    """TC-182 a cut reply is not used even when its text is valid JSON."""
    fake["resp"] = [cut('{"a": 1}'), resp("full")]
    assert llm.call(budget(tmp_path), "plan", "m", "S", "U", 2000) == "full"


def test_tc182_repeat_over_token_ceiling(tmp_path, fake, capsys):
    """TC-182 a repeat that does not fit the token budget is not sent."""
    fake["resp"] = [cut(), resp("full")]
    b = budget(tmp_path, max_tokens=8024)
    with pytest.raises(Halt) as ei:
        llm.call(b, "plan", "m", "S", "U", 2000)
    assert (ei.value.status, ei.value.detail) == ("BUDGET_EXCEEDED", "plan tokens")
    assert len(fake["calls"]) == 1
    assert statuses(b) == ["cut"]
    assert "note:" not in capsys.readouterr().out


def test_tc182_repeat_exactly_at_token_ceiling(tmp_path, fake):
    """TC-182 a repeat that fits the token budget exactly is sent."""
    fake["resp"] = [cut(), resp("full")]
    assert llm.call(budget(tmp_path, max_tokens=8025), "plan", "m", "S", "U", 2000) == "full"
    assert len(fake["calls"]) == 2


def test_tc182_repeat_over_cost_ceiling(tmp_path, fake, monkeypatch):
    """TC-182 a repeat that does not fit the cost budget is not sent."""
    monkeypatch.setattr(litellm, "cost_per_token", lambda **k: (0.0, k["completion_tokens"] * 0.001))
    fake["resp"] = [cut(), resp("full")]
    b = budget(tmp_path)
    b.max_cost = 5.0
    with pytest.raises(Halt) as ei:
        llm.call(b, "plan", "m", "S", "U", 2000)
    assert (ei.value.status, ei.value.detail) == ("BUDGET_EXCEEDED", "plan cost")
    assert len(fake["calls"]) == 1


def test_tc182_pitfall_not_repeated(tmp_path, fake, capsys):
    """TC-182 a cut pitfall reply gives an empty text and is not repeated."""
    fake["resp"] = [cut("half a li"), resp("full")]
    b = budget(tmp_path)
    assert llm.call(b, "pitfall", "m", "S", "U", 100) == ""
    assert len(fake["calls"]) == 1
    assert statuses(b) == ["cut"]
    assert "note:" not in capsys.readouterr().out


def test_each_call_has_its_own_repeat(tmp_path, fake):
    fake["resp"] = [cut(), resp("one"), cut(), resp("two")]
    b = budget(tmp_path)
    assert llm.call(b, "code", "m", "S", "U", 4000) == "one"
    assert llm.call(b, "code", "m", "S", "U", 4000) == "two"
    assert [c["max_tokens"] for c in fake["calls"]] == [4000, 16000, 4000, 16000]
    assert statuses(b) == ["cut", "ok", "cut", "ok"]


def test_cut_call_cost_is_counted(tmp_path, fake):
    fake["resp"] = [cut(), resp("full")]
    b = budget(tmp_path)
    llm.call(b, "plan", "m", "S", "U", 2000)
    assert b.state.meta["total_cost_usd"] == pytest.approx(0.02)
    assert [float(r["cost_usd"]) for r in rows(b.state)] == [0.01, 0.01]


def test_cut_note_flushed_before_the_repeat(tmp_path, fake, monkeypatch):
    events = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: events.append((a[0], k.get("flush"))))
    answers = [cut(), resp("full")]

    def completion(**kwargs):
        events.append(kwargs["max_tokens"])
        return answers.pop(0)

    monkeypatch.setattr(litellm, "completion", completion)
    llm.call(budget(tmp_path), "plan", "m", "S", "U", 2000)
    assert events == [2000, ("note: plan reply cut off at 2000 tokens; asking again with 8000", True), 8000]


@pytest.mark.parametrize("err", [RuntimeError("boom"), KeyboardInterrupt()], ids=["error", "interrupt"])
def test_repeat_error_logged_and_raised(tmp_path, fake, err):
    fake["resp"] = [cut(), err]
    b = budget(tmp_path)
    with pytest.raises(type(err)) as ei:
        llm.call(b, "plan", "m", "S", "U", 2000)
    assert ei.value is err
    assert statuses(b) == ["cut", "error"]


@pytest.mark.parametrize("finish", ["stop", None, "tool_calls", "content_filter", _UNSET],
                         ids=["stop", "none", "tool_calls", "content_filter", "missing"])
def test_other_finish_reasons_are_not_cut(tmp_path, fake, finish):
    fake["resp"] = [resp("text", finish=finish)]
    b = budget(tmp_path)
    assert llm.call(b, "plan", "m", "S", "U", 2000) == "text"
    assert len(fake["calls"]) == 1
    assert statuses(b) == ["ok"]
