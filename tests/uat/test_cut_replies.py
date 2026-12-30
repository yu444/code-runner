"""UAT of cut-off model replies (UC-02, UC-03, UC-09, UC-12, UC-13): the real console script against the fake server."""

import csv
import os
import subprocess
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo
from tests.uat.test_completed_runs import (
    CODE_MUL,
    CODE_OK,
    GEN_ADD,
    PLAN_OK,
    _archived,
    _console_script,
    _git,
    _repo,
)
from tests.uat.test_uc12_undo_commit import EDIT_ADD, _git_ok

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "CHAT_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")
NOTE_PLAN = "note: plan reply cut off at 2000 tokens; asking again with 8000"
NOTE_CODE = "note: code reply cut off at 4000 tokens; asking again with 16000"
NOTE_CHAT = "note: the reply was cut off at 4096 tokens; type continue for the rest"


def _env(tmp_path: Path) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ENV_KEYS and not k.upper().startswith(CLEAR_PREFIXES)
    }
    env.pop("PYTHONIOENCODING", None)
    env.pop("PYTEST_ADDOPTS", None)
    env.update({
        "FORCE_COLOR": "0",
        "NO_COLOR": "1",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
    })
    return env


def _run(cwd: Path, args: list[str], env: dict[str, str], stdin: str = "",
         timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_console_script(), *args],
        cwd=cwd,
        env=env,
        input=stdin,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def test_tc179a_cut_plan_is_asked_again_and_run_continues(tmp_path):
    """TC-179 a cut plan reply is repeated with 8000 tokens, the run continues and run_log.csv has a cut row."""
    cut_plan = {"text": '{"TARGET_FILES":[{"path":"src/calc.py"', "finish_reason": "length"}
    with FakeLLM([cut_plan, PLAN_OK, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        out = result.stdout
        assert out.count(NOTE_PLAN) == 1, out
        assert out.count("note: plan reply cut off") == 1, out
        assert [r["max_tokens"] for r in fake.requests] == [2000, 8000, 4000, 4000], (
            [r.get("max_tokens") for r in fake.requests]
        )
        assert fake.requests[0]["messages"] == fake.requests[1]["messages"], fake.requests[:2]
        with open(_archived(repo) / "run_log.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert [row["status"] for row in rows] == ["cut", "ok", "ok", "ok"], rows
        first = "baseline: running the full suite: "
        assert first in out, out
        assert out.index(first) < out.index("baseline: 0 failing"), out


def test_tc179b_two_cut_plans_halt_reply_cut_off(tmp_path):
    """TC-179 two cut plan replies halt REPLY_CUT_OFF and never blame FAILED_PLAN."""
    cut_plan = {"text": "half a plan", "finish_reason": "length"}
    with FakeLLM([cut_plan, cut_plan]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 1, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        assert "HALT REPLY_CUT_OFF: plan reply cut off at 8000 tokens" in result.stdout, result.stdout
        assert "FAILED_PLAN" not in result.stdout, result.stdout
        assert len(fake.requests) == 2, fake.requests


def test_tc180_cut_coder_reply_is_not_applied(tmp_path):
    """TC-180 a cut coder reply with a complete block and a partial one is repeated with 16000 and not applied."""
    cut_code = CODE_MUL + (
        "src/calc.py\n<<<<<<< SEARCH\ndef sub(a, b):\n    return a - b\n=======\n"
    )
    answers = [PLAN_OK, {"text": cut_code, "finish_reason": "length"}, CODE_OK, GEN_ADD]
    with FakeLLM(answers) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        assert [r["max_tokens"] for r in fake.requests] == [2000, 4000, 16000, 4000], (
            [r.get("max_tokens") for r in fake.requests]
        )
        assert result.stdout.count(NOTE_CODE) == 1, result.stdout
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "return a + b" in calc, calc
        reflog = _git(repo, "log", "-p", "--reflog")
        assert "return a * b" not in reflog, reflog[:2000]


def test_tc181_cut_session_reply_shows_note_and_continues(tmp_path):
    """TC-181 a cut chat reply shows the note with 4096 tokens, then continue asks again and finishes."""
    second = "second part"
    assert "the rest" not in second
    answers = [
        {"text": "half an ans", "finish_reason": "length"},
        second,
    ]
    with FakeLLM(answers) as fake:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        env = _env(tmp_path)
        result = _run(repo, ["chat"], env, stdin="q\ncontinue\n/exit\n")
        assert result.returncode == 0, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        out = result.stdout
        assert out.count(NOTE_CHAT) == 1, out
        first_text = out.index("half an ans")
        note = out.index(NOTE_CHAT)
        done = out.index("done: ", note)
        second_text = out.index(second, done)
        assert first_text < note < done < second_text, out
        assert len(fake.requests) == 2, fake.requests


def test_tc183_compact_cut_reply_keeps_conversation(tmp_path):
    """TC-183 a cut /compact summary prints the error line and keeps the earlier messages."""
    answers = [f"answer {i}" for i in range(1, 5)] + [
        {"text": "HALF-SUMMARY", "finish_reason": "length"},
        "after",
    ]
    with FakeLLM(answers) as fake:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        stdin = "".join(f"request {i}\n" for i in range(1, 5)) + "/compact\nnext\n/exit\n"
        result = _run(repo, ["chat"], _env(tmp_path), stdin=stdin)
        assert result.returncode == 0, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        lines = result.stdout.splitlines()
        assert "error: compact failed: the reply was cut off at 4096 tokens; conversation unchanged" in lines, (
            result.stdout
        )
        assert "compacted:" not in result.stdout, result.stdout
        assert len(fake.requests) == 6, fake.requests
        msgs = fake.requests[5]["messages"]
        assert msgs[0]["role"] == "system", msgs[0]
        expected: list[dict] = []
        for i in range(1, 5):
            expected.append({"role": "user", "content": f"request {i}"})
            expected.append({"role": "assistant", "content": f"answer {i}"})
        expected.append({"role": "user", "content": "next"})
        assert msgs[1:] == expected, msgs[1:]
        assert "HALF-SUMMARY" not in str(fake.requests[5]), fake.requests[5]


def test_tc184_init_cut_reply_writes_nothing(tmp_path):
    """TC-184 a cut /init reply prints the error line, asks nothing and writes no AGENT.md."""
    with FakeLLM([{"text": "# Half rul", "finish_reason": "length"}]) as fake:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        result = _run(repo, ["chat"], _env(tmp_path), stdin="/init\n/exit\n")
        assert result.returncode == 0, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        lines = result.stdout.splitlines()
        assert "error: /init failed: the reply was cut off at 4096 tokens; AGENT.md not written" in lines, (
            result.stdout
        )
        assert "[y/n]" not in result.stdout, result.stdout
        assert not (repo / "AGENT.md").exists(), "AGENT.md was written"
        assert len(fake.requests) == 1, fake.requests


def test_tc185_commit_cut_reply_cancels(tmp_path):
    """TC-185 a cut /commit message prints the error line then commit cancelled and changes nothing."""
    answers = [EDIT_ADD, "ok", {"text": "Fix the ad", "finish_reason": "length"}]
    with FakeLLM(answers) as fake:
        repo = make_repo(tmp_path / "crepo", chat=True, llm_base_url=fake.url)
        head = _git_ok(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, ["chat"], _env(tmp_path), stdin="edit add\ny\n/commit\ng\n/exit\n")
        assert result.returncode == 0, (
            f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        )
        lines = result.stdout.splitlines()
        error = "error: the reply was cut off at 4096 tokens"
        assert error in lines, result.stdout
        at = lines.index(error)
        assert lines[at + 1:at + 2] == ["commit cancelled"], lines[at:at + 3]
        assert "proposed:" not in result.stdout, result.stdout
        assert "Use this message?" not in result.stdout, result.stdout
        assert _git_ok(repo, "rev-parse", "HEAD").strip() == head
        assert len(fake.requests) == 3, fake.requests
        calc = (repo / "src" / "calc.py").read_text("utf-8")
        assert "a + b" in calc, calc
        assert _git_ok(repo, "diff", "--cached") == ""

