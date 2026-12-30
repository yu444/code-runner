import csv
from types import SimpleNamespace

import litellm
import pytest

from code_runner.budget import Budget
from code_runner.halt import Halt
from code_runner.state import RunState


def make_state(tmp_path, tokens=0, cost=0.0):
    st = RunState(tmp_path)
    st.meta = {"total_tokens": tokens, "total_cost_usd": cost}
    return st


def resp(pt=100, ct=50):
    return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct),
                           choices=[SimpleNamespace(message=SimpleNamespace(content="x"))])


def rows(st):
    with open(st.dir / "run_log.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def price(monkeypatch, per_token=(0.0, 0.0), cost=0.0):
    monkeypatch.setattr(litellm, "cost_per_token", lambda **k: per_token)
    monkeypatch.setattr(litellm, "completion_cost", lambda **k: cost)


def no_price(monkeypatch):
    def boom(**k):
        raise ValueError("no price")

    monkeypatch.setattr(litellm, "cost_per_token", boom)
    monkeypatch.setattr(litellm, "completion_cost", boom)


def test_tc03_cost_ceiling_third_call(tmp_path, monkeypatch):
    """TC-03 cost ceiling: the third call is refused before sending once spent cost passes 0.50."""
    price(monkeypatch, cost=0.30)
    st = make_state(tmp_path)
    b = Budget(300000, 0.50, st)
    b.check("code", "m", 100, 50)
    b.record("m", resp(), "code")
    b.check("code", "m", 100, 50)
    b.record("m", resp(), "code")
    with pytest.raises(Halt) as ei:
        b.check("code", "m", 100, 50)
    assert ei.value.status == "BUDGET_EXCEEDED"
    assert ei.value.detail == "code cost"
    assert st.meta["total_tokens"] == 300
    assert st.meta["total_cost_usd"] == pytest.approx(0.60)
    r = rows(st)
    assert len(r) == 2
    assert all(float(x["cost_usd"]) == 0.3 for x in r)


def test_token_ceiling_blocks_before_send(tmp_path, monkeypatch):
    price(monkeypatch)
    b = Budget(1000, 10.0, make_state(tmp_path, tokens=500))
    with pytest.raises(Halt) as ei:
        b.check("plan", "m", 300, 300)
    assert ei.value.status == "BUDGET_EXCEEDED"
    assert ei.value.detail == "plan tokens"


def test_token_ceiling_exact_is_allowed(tmp_path, monkeypatch):
    price(monkeypatch)
    Budget(1000, 10.0, make_state(tmp_path, tokens=400)).check("plan", "m", 300, 300)


def test_cost_estimate_exceeds(tmp_path, monkeypatch):
    price(monkeypatch, per_token=(0.06, 0.05))
    b = Budget(100000, 0.50, make_state(tmp_path, cost=0.40))
    with pytest.raises(Halt) as ei:
        b.check("plan", "m", 10, 10)
    assert ei.value.detail == "plan cost"


def test_cost_estimate_exact_is_allowed(tmp_path, monkeypatch):
    price(monkeypatch, per_token=(0.125, 0.125), cost=0.25)
    b = Budget(100000, 0.50, make_state(tmp_path))
    b.record("m", resp(), "plan")
    b.check("plan", "m", 10, 10)


def test_tokens_checked_before_cost(tmp_path, monkeypatch):
    price(monkeypatch, per_token=(1.0, 1.0))
    b = Budget(100, 0.5, make_state(tmp_path, tokens=90, cost=0.4))
    with pytest.raises(Halt) as ei:
        b.check("plan", "m", 10, 10)
    assert ei.value.detail.endswith("tokens")


def test_unknown_price_token_only_one_warning(tmp_path, monkeypatch, capsys):
    no_price(monkeypatch)
    st = make_state(tmp_path)
    b = Budget(100000, 0.01, st)
    for _ in range(3):
        b.check("code", "m", 100, 50)
        b.record("m", resp(), "code")
    err = capsys.readouterr().err
    assert sum(1 for line in err.splitlines() if line.startswith("warning: no price")) == 1
    assert st.meta["total_cost_usd"] is None
    assert all(x["cost_usd"] == "" for x in rows(st))


def test_loaded_unknown_cost_does_not_warn_again(tmp_path, monkeypatch, capsys):
    no_price(monkeypatch)
    st = make_state(tmp_path, cost=None)
    b = Budget(100000, 0.01, st)
    b.check("code", "m", 100, 50)
    b.record("m", resp(), "code")
    assert "warning" not in capsys.readouterr().err
    assert st.meta["total_cost_usd"] is None


def test_unknown_price_token_ceiling_still_applies(tmp_path, monkeypatch):
    no_price(monkeypatch)
    b = Budget(100, 1.0, make_state(tmp_path))
    with pytest.raises(Halt) as ei:
        b.check("code", "m", 100, 50)
    assert ei.value.detail == "code tokens"


def test_cost_unknown_after_known_stays_null(tmp_path, monkeypatch):
    st = make_state(tmp_path)
    b = Budget(100000, 10.0, st)
    price(monkeypatch, cost=0.1)
    b.record("m", resp(), "code")
    assert st.meta["total_cost_usd"] == pytest.approx(0.1)
    no_price(monkeypatch)
    b.record("m", resp(), "code")
    assert st.meta["total_cost_usd"] is None
    price(monkeypatch, cost=0.1)
    b.record("m", resp(), "code")
    assert st.meta["total_cost_usd"] is None


def test_non_finite_cost_is_unknown(tmp_path, monkeypatch, capsys):
    st = make_state(tmp_path)
    b = Budget(100000, 10.0, st)
    for value in (float("nan"), float("inf"), -1.0):
        price(monkeypatch, cost=value)
        b.record("m", resp(), "code")
        assert st.meta["total_cost_usd"] is None
    assert all(x["cost_usd"] == "" for x in rows(st))
    err = capsys.readouterr().err
    assert sum(1 for line in err.splitlines() if line.startswith("warning: no price")) == 1


def test_record_saves_meta(tmp_path, monkeypatch):
    price(monkeypatch, cost=0.01)
    b = Budget(100000, 10.0, make_state(tmp_path))
    b.record("m", resp(100, 50), "code")
    assert RunState(tmp_path).load()["total_tokens"] == 150


def test_record_status_default_and_cut(tmp_path, monkeypatch):
    price(monkeypatch, cost=0.01)
    st = make_state(tmp_path)
    b = Budget(100000, 10.0, st)
    b.record("m", resp(100, 50), "plan")
    b.record("m", resp(100, 50), "plan", "cut")
    assert [r["status"] for r in rows(st)] == ["ok", "cut"]
    assert st.meta["total_tokens"] == 300


def test_record_none_usage_fields(tmp_path, monkeypatch):
    price(monkeypatch, cost=0.01)
    st = make_state(tmp_path)
    Budget(100000, 10.0, st).record("m", resp(100, None), "code")
    assert st.meta["total_tokens"] == 100
