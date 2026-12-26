import json
import os
import subprocess
import sys

import litellm
import pytest

from code_runner import pipeline, preflight, prompts, runners
from code_runner.budget import Budget
from code_runner.cli import parse_args
from code_runner.halt import Halt
from code_runner.plan import Plan
from code_runner.state import RunState
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
VALID = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
         '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}')
FIX = ("src/calc.py\n<<<<<<< SEARCH\ndef add(a, b):\n    return a - b\n=======\n"
       "def add(a, b):\n    return a + b\n>>>>>>> REPLACE\n")
BAD = "src/calc.py\n<<<<<<< SEARCH\nnot in the file\n=======\nx = 1\n>>>>>>> REPLACE\n"
GEN = ("tests/unit/test_calc.py\n<<<<<<< SEARCH\nfrom calc import sub  # noqa: E402\n=======\n"
       "from calc import add, sub  # noqa: E402\n>>>>>>> REPLACE\n\n"
       "tests/unit/test_calc.py\n<<<<<<< SEARCH\n    assert sub(5, 3) == 2\n=======\n"
       "    assert sub(5, 3) == 2\n\n\ndef test_add():\n    assert add(2, 3) == 5\n>>>>>>> REPLACE\n")
EDIT_TEST = ("tests/unit/test_calc.py\n<<<<<<< SEARCH\n    assert sub(5, 3) == 2\n=======\n"
             "    assert True\n>>>>>>> REPLACE\n")
FAIL_ADD = "FAILED tests/unit/test_calc.py::test_add - assert 1 == 2"
DEP = "E   ModuleNotFoundError: No module named 'requests'"


def version(k):
    """Valid src/calc.py patch that does not fix add: tags the return line # v{k}."""
    old = "    return a - b\n" if k == 1 else f"    return a - b  # v{k - 1}\n"
    return f"src/calc.py\n<<<<<<< SEARCH\ndef add(a, b):\n{old}=======\ndef add(a, b):\n    return a - b  # v{k}\n>>>>>>> REPLACE\n"


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}, check=True).stdout


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setenv("PLANNER_MODEL", "openai/fake-planner")
    monkeypatch.setenv("CODER_MODEL", "openai/fake-coder")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = make_repo(tmp_path / "repo")
    monkeypatch.chdir(r)
    return r


class Script:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, budget, phase, model, system, user, max_tokens):
        self.calls.append({"phase": phase, "system": system, "user": user, "max_tokens": max_tokens})
        return self.answers[len(self.calls) - 1]


class Runs:
    """Scripted runners.run: returns results in order, repeating the last one."""

    def __init__(self, results):
        self.results, self.cmds = list(results), []

    def __call__(self, cmd, cwd):
        self.cmds.append(cmd)
        return self.results[min(len(self.cmds), len(self.results)) - 1]


def fakes(monkeypatch, answers, results):
    s, r = Script(answers), Runs(results)
    monkeypatch.setattr(pipeline.llm, "call", s)
    monkeypatch.setattr(pipeline.runners, "run", r)
    return s, r


def mkplan(targets=(("src/calc.py", False),), context=(), tests=("tests/unit/test_calc.py",), classes=()):
    return Plan(TARGET_FILES=[{"path": p, "new": n} for p, n in targets], CONTEXT_FILES=list(context),
                TEST_FILES=list(tests), TEST_CLASSES=list(classes), STEP_PLAN=["fix add"])


def init(repo, *extra, max_tokens=None):
    args = parse_args(["run", "--no-baseline", "--skip-uat", "--prompt", "fix add", *extra])
    preflight.check(args, repo)
    state = RunState(repo)
    pipeline.init_run(args, repo, state)
    return args, state, Budget(max_tokens or args.max_tokens, args.max_cost, state)


def meta(repo):
    return json.loads((repo / ".agent_run" / "run_meta.json").read_text("utf-8"))


def gate(repo, plan_obj=None, *extra, baseline=None):
    args, state, budget = init(repo, *extra)
    if baseline is not None:
        state.meta["baseline_failures"] = baseline
        state.save()
    runner = runners.detect(repo)
    return pipeline.unit_gate(args, repo, state, budget, plan_obj or mkplan(), runner)


def tphase(repo, plan_obj=None, max_tokens=None):
    args, state, budget = init(repo, max_tokens=max_tokens)
    pipeline.test_phase(args, repo, state, budget, plan_obj or mkplan())


def kinds(script, marker):
    return [c for c in script.calls if marker in c["user"]]


def failure_of(user):
    return user.split("## Failure (truncated)\n", 1)[1].split("\n\n## Editable files", 1)[0]


def halt_of(fn, *a, **k):
    with pytest.raises(Halt) as e:
        fn(*a, **k)
    return e.value.status, e.value.detail


# --- messages ---------------------------------------------------------------

def test_test_user_message_sections(repo):
    write(repo / "src" / "util.py", "UTIL_MARK_1 = 1\n")
    write(repo / "src" / "calc.py", "MARK-UPDATED = 1\n")
    msg = pipeline.test_user_message(mkplan(context=["src/util.py"]), repo)
    heads = ["## Plan", "## Test files (editable)", "## Read-only files", "## Changed files (read-only)"]
    idx = [msg.index(h) for h in heads]
    assert idx == sorted(idx) and idx[0] == 0
    assert "def test_sub():" in msg and "UTIL_MARK_1" in msg and "MARK-UPDATED" in msg


def test_test_user_message_missing_test_file(repo):
    msg = pipeline.test_user_message(mkplan(tests=["tests/unit/test_new.py"]), repo)
    assert "### tests/unit/test_new.py\n(new file: does not exist yet; return its full content)" in msg


def test_test_user_message_only_plan_files(repo):
    write(repo / "src" / "other.py", "OTHER_MARK_9 = 1\n")
    assert "OTHER_MARK_9" not in pipeline.test_user_message(mkplan(), repo)


def test_coder_retry_message_default_unchanged(repo):
    p = mkplan()
    for rej in (pipeline.patcher.PatchRejected("r", "src/calc.py", "BLK"),
                pipeline.patcher.PatchRejected("r", None, None)):
        assert (pipeline.coder_retry_message(rej, "prev", p, repo)
                == pipeline.coder_retry_message(rej, "prev", p, repo, editable=["src/calc.py"]))


def test_unified_diff_new_and_changed(tmp_path):
    write(tmp_path / "a", "y\n")
    write(tmp_path / "b", "z\n")
    d = pipeline.patcher.unified_diff(tmp_path, {"a": "x\n", "b": None}, [tmp_path / "a", tmp_path / "b"])
    for s in ("a/a", "b/a", "/dev/null", "-x", "+y", "+z"):
        assert s in d


# --- test_phase -------------------------------------------------------------

def test_test_phase_single_generation_request(repo, monkeypatch):
    s, _ = fakes(monkeypatch, [GEN, FIX], [(1, FAIL_ADD), (0, ""), (0, "")])
    tphase(repo)
    assert len(kinds(s, "## Test files (editable)")) == 1
    assert len(kinds(s, "## Failure (truncated)")) == 1
    assert all(c["phase"] == "test" and c["max_tokens"] == pipeline.CODER_MAX_TOKENS for c in s.calls)
    assert s.calls[0]["system"] == prompts.CODER_SYSTEM


def test_new_test_file_created(repo, monkeypatch):
    block = "tests/unit/test_new.py\n```\ndef test_x():\n    pass\n```\n"
    fakes(monkeypatch, [block], [(0, "")])
    tphase(repo, mkplan(tests=["tests/unit/test_new.py"]))
    assert (repo / "tests/unit/test_new.py").read_text("utf-8") == "def test_x():\n    pass\n"


def test_generation_cannot_edit_target(repo, monkeypatch):
    calc = (repo / "src/calc.py").read_bytes()
    s, _ = fakes(monkeypatch, [FIX, FIX], [(0, "")])
    assert halt_of(tphase, repo) == ("FAILED_PATCH", "src/calc.py")
    assert (repo / "src/calc.py").read_bytes() == calc
    editable = s.calls[1]["user"].split("## Editable files\n", 1)[1]
    assert "### tests/unit/test_calc.py" in editable and "### src/calc.py" not in editable


def test_pass_first_time_checkpoint(repo, monkeypatch, capsys):
    s, r = fakes(monkeypatch, [GEN], [(0, ""), (0, "")])
    tphase(repo)
    assert len(s.calls) == 1
    assert git(repo, "log", "-1", "--format=%s").strip() == "wip: phase-3 unit tests passing"
    assert meta(repo)["retries"] == []
    assert r.cmds.count(runners.Runner("python").full_cmd()) == 1
    assert "tests: passing (0 retries)" in capsys.readouterr().out


def test_budget_halts_test_generation(repo, monkeypatch):
    def no_send(*a, **k):
        raise AssertionError("completion called")
    monkeypatch.setattr(litellm, "completion", no_send)
    assert halt_of(tphase, repo, max_tokens=pipeline.CODER_MAX_TOKENS - 1) == ("BUDGET_EXCEEDED", "test tokens")


# --- unit_gate retries ------------------------------------------------------

def test_retry_message_content(repo, monkeypatch):
    s, _ = fakes(monkeypatch, [FIX], [(1, FAIL_ADD), (0, ""), (0, "")])
    assert gate(repo) == 1
    c = s.calls[0]
    assert c["system"] == prompts.RETRY_SYSTEM
    assert c["user"].startswith("## Plan")
    assert FAIL_ADD in c["user"]
    assert "## Editable files\n### src/calc.py" in c["user"]
    assert "## Read-only test files (do not change)\n### tests/unit/test_calc.py" in c["user"]


def test_failure_truncated_head_tail(repo, monkeypatch):
    s, _ = fakes(monkeypatch, [FIX], [(1, "HEAD" + "x" * 10000 + "TAIL"), (0, ""), (0, "")])
    gate(repo)
    f = failure_of(s.calls[0]["user"])
    assert len(f) <= 2000 and f.startswith("HEAD") and f.endswith("TAIL")


def test_three_retries_then_failed_unit_tests(repo, monkeypatch):
    fail = (1, "FAILED tests/unit/test_calc.py::test_add - x")
    s, r = fakes(monkeypatch, [version(1), version(2), version(3)], [fail])
    assert halt_of(gate, repo) == ("FAILED_UNIT_TESTS", "tests/unit/test_calc.py::test_add")
    assert len(s.calls) == 3 and len(r.cmds) == 4
    assert runners.Runner("python").full_cmd() not in r.cmds


def test_failed_unit_tests_without_names(repo, monkeypatch):
    fakes(monkeypatch, [version(1), version(2), version(3)], [(1, "boom")])
    assert halt_of(gate, repo) == ("FAILED_UNIT_TESTS", "exit 1")


def test_retry_cannot_edit_test_file(repo, monkeypatch):
    before = (repo / "tests/unit/test_calc.py").read_bytes()
    fakes(monkeypatch, [EDIT_TEST, FIX], [(1, FAIL_ADD), (0, ""), (0, "")])
    gate(repo)
    assert (repo / "tests/unit/test_calc.py").read_bytes() == before
    retries = meta(repo)["retries"]
    assert len(retries) == 2 and all(r["phase"] == "test" for r in retries)


def test_retry_patch_fails_twice(repo, monkeypatch):
    fakes(monkeypatch, [BAD, BAD], [(1, FAIL_ADD)])
    assert halt_of(gate, repo)[0] == "FAILED_PATCH"


def test_retry_recorded_with_diff(repo, monkeypatch):
    fakes(monkeypatch, [FIX], [(1, FAIL_ADD), (0, ""), (0, "")])
    gate(repo)
    last = meta(repo)["retries"][-1]
    assert last["phase"] == "test"
    assert last["failure"] == runners.truncate(FAIL_ADD, 2000)
    assert "-    return a - b" in last["diff"] and "+    return a + b" in last["diff"]


def test_exit5_no_tests(repo, monkeypatch):
    s, _ = fakes(monkeypatch, [], [(5, "")])
    assert halt_of(gate, repo) == ("FAILED_NO_TESTS", "exit 5")
    assert s.calls == []


@pytest.mark.parametrize("n", [2, 3, 4, 9])
def test_runner_error_codes(repo, monkeypatch, n):
    s, _ = fakes(monkeypatch, [], [(n, "")])
    assert halt_of(gate, repo) == ("FAILED_TEST_RUNNER", f"exit {n}")
    assert s.calls == []


def test_missing_dependency_first_failure(repo, monkeypatch):
    s, _ = fakes(monkeypatch, [], [(1, DEP)])
    assert halt_of(gate, repo) == ("FAILED_MISSING_DEPENDENCY", "requests")
    assert s.calls == []


def test_missing_dependency_checked_before_later_retry(repo, monkeypatch):
    s, _ = fakes(monkeypatch, [FIX], [(1, FAIL_ADD), (1, DEP)])
    assert halt_of(gate, repo) == ("FAILED_MISSING_DEPENDENCY", "requests")
    assert len(s.calls) == 1


def test_module_in_repo_is_normal_retry(repo, monkeypatch):
    s, _ = fakes(monkeypatch, [FIX], [(1, "ModuleNotFoundError: No module named 'calc'"), (0, ""), (0, "")])
    assert gate(repo) == 1
    assert len(s.calls) == 1


def test_dependency_check_uses_whole_repo(repo, monkeypatch):
    s, _ = fakes(monkeypatch, [FIX], [(1, "ModuleNotFoundError: No module named 'calc'"), (0, ""), (0, "")])
    assert gate(repo, None, "--scope", "tests") == 1
    assert len(s.calls) == 1


# --- regression gate --------------------------------------------------------

def test_regression_new_failure(repo, monkeypatch):
    s, _ = fakes(monkeypatch, [], [(0, ""), (1, "FAILED tests/unit/test_other.py::test_other - x")])
    assert halt_of(gate, repo) == ("FAILED_REGRESSION", "tests/unit/test_other.py::test_other")
    assert s.calls == []


def test_baseline_failure_not_regression(repo, monkeypatch):
    old = "tests/unit/test_old.py::test_old_bug"
    fakes(monkeypatch, [GEN], [(0, ""), (1, f"FAILED {old} - x")])
    args, state, budget = init(repo)
    state.meta["baseline_failures"] = [old]
    state.save()
    pipeline.test_phase(args, repo, state, budget, mkplan())
    assert git(repo, "log", "-1", "--format=%s").strip() == "wip: phase-3 unit tests passing"


def test_regression_mixed(repo, monkeypatch):
    out = "FAILED tests/unit/test_old.py::test_old_bug - x\nFAILED tests/unit/test_other.py::test_other - y"
    fakes(monkeypatch, [], [(0, ""), (1, out)])
    assert halt_of(gate, repo, baseline=["tests/unit/test_old.py::test_old_bug"]) == (
        "FAILED_REGRESSION", "tests/unit/test_other.py::test_other")


def test_regression_unparsable(repo, monkeypatch):
    fakes(monkeypatch, [], [(0, ""), (1, "boom")])
    assert halt_of(gate, repo) == ("FAILED_REGRESSION", "exit 1")


def test_full_suite_runner_error(repo, monkeypatch):
    fakes(monkeypatch, [], [(0, ""), (3, "")])
    assert halt_of(gate, repo) == ("FAILED_TEST_RUNNER", "exit 3")


# --- other runners ----------------------------------------------------------

def _swap_markers(repo, name, text):
    git(repo, "rm", "-q", "requirements.txt")
    write(repo / name, text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "swap")


def test_node_nonzero_is_failure(repo, monkeypatch):
    _swap_markers(repo, "package.json", "{}\n")
    s, _ = fakes(monkeypatch, [FIX], [(2, "fail"), (0, ""), (0, "")])
    assert gate(repo) == 1
    assert len(s.calls) == 1


def test_dotnet_two_classes(repo, monkeypatch):
    _swap_markers(repo, "App.csproj", "<Project />\n")
    s, r = fakes(monkeypatch, [FIX], [(0, ""), (1, "Failed B.T")] + [(0, "")] * 3)
    assert gate(repo, mkplan(classes=["A", "B"])) == 1
    assert r.cmds[:2] == [["dotnet", "test", "--filter", "FullyQualifiedName~A"],
                          ["dotnet", "test", "--filter", "FullyQualifiedName~B"]]
    assert len(s.calls) == 1


# --- full run ---------------------------------------------------------------

def go(repo):
    args = parse_args(["run", "--no-baseline", "--skip-uat", "--prompt", "fix add"])
    preflight.check(args, repo)
    return pipeline.run(args, repo)


def test_run_halt_commits_uncommitted_edits(repo, monkeypatch):
    fakes(monkeypatch, [VALID, version(1), GEN, version(2), version(3), version(4)], [(1, FAIL_ADD)])
    assert go(repo) == 1
    assert git(repo, "log", "-1", "--format=%s").strip() == "wip: halted FAILED_UNIT_TESTS"
    assert "# v4" in git(repo, "show", "HEAD", "--", "src/calc.py")
    assert "wip: phase-2 code generation" in git(repo, "reflog")
    lines = (repo / ".agent" / "pitfalls.md").read_text("utf-8").splitlines()
    assert lines[-1] == "FAILED_UNIT_TESTS: tests/unit/test_calc.py::test_add (unresolved)"


def test_real_pytest_targeted_run(repo, monkeypatch):
    s = Script([VALID, FIX, GEN])
    monkeypatch.setattr(pipeline.llm, "call", s)
    cmds = []
    real = runners.run

    def spy(cmd, cwd):
        cmds.append(cmd)
        return real(cmd, cwd)
    monkeypatch.setattr(pipeline.runners, "run", spy)
    base = git(repo, "rev-parse", "HEAD").strip()
    assert go(repo) == 0
    assert git(repo, "log", "--format=%s", f"{base}..HEAD").splitlines() == ["feat: fix add"]
    assert cmds[0] == [sys.executable, "-m", "pytest", "tests/unit/test_calc.py", "-q", "--tb=short"]


def test_unit_gate_sets_tests_passed(repo, monkeypatch):
    fakes(monkeypatch, [], [(0, "1 passed"), (0, "3 passed in 0.1s")])
    args, state, budget = init(repo)
    assert state.tests_passed is None
    pipeline.unit_gate(args, repo, state, budget, mkplan(), runners.detect(repo))
    assert state.tests_passed == 3


# --- edge cases ---------------------------------------------------------------

def test_unified_diff_unchanged_file_is_empty(tmp_path):
    write(tmp_path / "a", "same\n")
    assert pipeline.patcher.unified_diff(tmp_path, {"a": "same\n"}, [tmp_path / "a"]) == ""


def test_short_failure_kept_whole(repo, monkeypatch):
    s, _ = fakes(monkeypatch, [FIX], [(1, FAIL_ADD), (0, ""), (0, "")])
    assert gate(repo) == 1
    assert failure_of(kinds(s, "## Failure (truncated)")[0]["user"]) == FAIL_ADD


def test_retry_then_baseline_only_full_failure_passes(repo, monkeypatch):
    old = "FAILED tests/unit/test_old.py::test_old_bug - x"
    s, r = fakes(monkeypatch, [FIX], [(1, FAIL_ADD), (0, ""), (1, old)])
    assert gate(repo, baseline=["tests/unit/test_old.py::test_old_bug"]) == 1
    assert len(r.cmds) == 3 and len(s.calls) == 1
