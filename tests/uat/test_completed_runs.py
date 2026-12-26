"""UAT of completed runs for UC-01 to UC-05: --skip-uat phase assertions on full runs."""

import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from tests.support.fake_llm import FakeLLM
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
CLEAR_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")
PLAN_OK = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
           '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}')
PLAN_CONTEXT = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],'
                '"CONTEXT_FILES":["requirements.txt"],'
                '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],'
                '"STEP_PLAN":["fix add"]}')
PLAN_NEW_TEST = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
                 '"TEST_FILES":["tests/unit/test_add.py"],"TEST_CLASSES":[],'
                 '"STEP_PLAN":["fix add"]}')
PLAN_NEW_TEST_42A = ('{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
                     '"TEST_FILES":["tests/unit/test_new.py"],"TEST_CLASSES":[],'
                     '"STEP_PLAN":["fix add"]}')
PITFALL = "Check the operator before patching."


def _patch(path: str, search: str, replace: str) -> str:
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


CODE_OK = _patch(
    "src/calc.py",
    "def add(a, b):\n    return a - b\n",
    "def add(a, b):\n    return a + b\n",
)
CODE_MUL = _patch(
    "src/calc.py",
    "def add(a, b):\n    return a - b\n",
    "def add(a, b):\n    return a * b\n",
)
FIX_MUL = _patch(
    "src/calc.py",
    "def add(a, b):\n    return a * b\n",
    "def add(a, b):\n    return a + b\n",
)
GEN_ADD = (
    _patch(
        "tests/unit/test_calc.py",
        "from calc import sub  # noqa: E402\n",
        "from calc import add, sub  # noqa: E402\n",
    )
    + "\n"
    + _patch(
        "tests/unit/test_calc.py",
        "    assert sub(5, 3) == 2\n",
        "    assert sub(5, 3) == 2\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    )
)
WEAKEN = _patch(
    "tests/unit/test_calc.py",
    "    assert add(2, 3) == 5\n",
    "    assert add(2, 3) == 6\n",
)
NEW_TEST_CONTENT = (
    "import sys\n"
    "from pathlib import Path\n\n"
    "sys.path.insert(0, str(Path(__file__).resolve().parents[2] / \"src\"))\n\n"
    "from calc import add  # noqa: E402\n\n\n"
    "def test_add():\n"
    "    assert add(2, 3) == 5\n"
)
OLD_BUG_CALC = (
    "import sys\n"
    "from pathlib import Path\n\n"
    "sys.path.insert(0, str(Path(__file__).resolve().parents[2] / \"src\"))\n\n"
    "from calc import add, sub  # noqa: E402\n\n\n"
    "def test_sub():\n"
    "    assert sub(5, 3) == 2\n\n\n"
    "def test_old_bug():\n"
    "    assert add(1, 1) == 3\n"
)
SESSION_CONFTEST = (
    "import json\n"
    "import os\n\n\n"
    "def pytest_collection_finish(session):\n"
    "    path = os.environ.get(\"T15_SESSION_LOG\")\n"
    "    if not path:\n"
    "        return\n"
    "    data = {\"args\": list(session.config.invocation_params.args),\n"
    "            \"items\": [item.nodeid for item in session.items]}\n"
    "    with open(path, \"a\", encoding=\"utf-8\", newline=\"\\n\") as f:\n"
    "        f.write(json.dumps(data) + \"\\n\")\n"
)


def _new_file(path: str, content: str) -> str:
    return f"{path}\n```\n{content}```\n"


def _console_script() -> str:
    directory = Path(sys.executable).parent
    for name in ("code-runner.exe", "code-runner"):
        candidate = directory / name
        if candidate.exists():
            return str(candidate)
    found = shutil.which("code-runner")
    assert found, "code-runner console script is not installed"
    return found


def _env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ENV_KEYS and not k.upper().startswith(CLEAR_PREFIXES)
    }
    env.pop("PYTEST_ADDOPTS", None)
    env.update({
        "FORCE_COLOR": "0",
        "NO_COLOR": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    })
    if extra:
        env.update(extra)
    return env


def _run(cwd: Path, args: list[str], env: dict[str, str],
         timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_console_script(), *args],
        cwd=cwd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"},
    )
    return proc.stdout


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _repo(tmp_path: Path, name: str, url: str,
          files: dict[str, str] | None = None) -> Path:
    repo = make_repo(tmp_path / name, llm_base_url=url)
    _write(repo / ".gitignore", ".env\n__pycache__/\n.pytest_cache/\n")
    if files:
        for rel, text in files.items():
            _write(repo / rel, text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "arrange")
    return repo


def _dotenv(url: str, model: str = "openai/gpt-4o-mini") -> str:
    return (
        "OPENAI_API_KEY=sk-fake\n"
        f"OPENAI_API_BASE={url}\n"
        f"PLANNER_MODEL={model}\n"
        f"CODER_MODEL={model}\n"
    )


def _archived(repo: Path) -> Path:
    root = repo / ".agent_run" / "archive"
    folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.endswith(".tmp"))
    assert folders, f"no archive folder in {root}"
    return folders[-1]


def _sessions(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _between(text: str, start: str, end: str) -> str:
    assert start in text and end in text, (start, end, text)
    return text.split(start, 1)[1].split(end, 1)[0]


def _users(fake: FakeLLM) -> list[str]:
    return [r["messages"][1]["content"] for r in fake.requests if len(r.get("messages", [])) > 1]


def _old_bug_files(sessions: Path | None = None) -> dict[str, str]:
    files = {
        "tests/unit/test_calc.py": OLD_BUG_CALC,
        "tests/uat/test_never.py": "def test_never(): assert False\n",
    }
    if sessions is not None:
        files["tests/unit/conftest.py"] = SESSION_CONFTEST
    return files


def test_tc15_spec_run_writes_branch_meta_spec_and_log_header(tmp_path):
    """TC-15 --spec copies the spec bytes, names the branch and fills run_meta.json and run_log.csv."""
    spec = tmp_path / "spec.md"
    _write(spec, "fix add\n\nMore text.\n")
    with FakeLLM([PLAN_OK, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        base = _git(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, ["run", "--spec", str(spec), "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        branch = _git(repo, "branch", "--show-current").strip()
        assert re.fullmatch(r"agent/task-\d{8}T\d{6}Z", branch), branch
        archive = _archived(repo)
        meta = json.loads((archive / "run_meta.json").read_text("utf-8"))
        assert meta["base_commit_sha"] == base, meta
        assert meta["original_branch"] == "main", meta
        assert meta["branch_name"] == branch, meta
        assert (archive / "task_spec.md").read_bytes() == spec.read_bytes()
        header = (archive / "run_log.csv").read_text("utf-8").splitlines()[0]
        assert header == "timestamp,phase,model,prompt_tokens,completion_tokens,cost_usd,status"


def test_tc16_prompt_run_writes_task_spec(tmp_path):
    """TC-16 --prompt stores the prompt text as the archived task_spec.md."""
    with FakeLLM([PLAN_OK, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        archived = _archived(repo) / "task_spec.md"
        assert archived.read_text("utf-8") == "fix add"


def test_tc17_exclude_file_is_listed_once_across_two_runs(tmp_path):
    """TC-17 .agent_run/ is excluded once, hidden from git status and .gitignore is untouched."""
    with FakeLLM([PLAN_OK, CODE_OK, GEN_ADD, PLAN_OK, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        gitignore = (repo / ".gitignore").read_bytes()
        env = _env(tmp_path)
        first = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], env)
        assert first.returncode == 0, f"{first.returncode} {first.stdout!r} {first.stderr!r}"
        abort = _run(repo, ["abort"], env)
        assert abort.returncode == 0, f"{abort.returncode} {abort.stdout!r} {abort.stderr!r}"
        assert "nothing to abort" in abort.stdout, abort.stdout
        _git(repo, "checkout", "main")
        second = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], env)
        assert second.returncode == 0, f"{second.returncode} {second.stdout!r} {second.stderr!r}"
        exclude_rel = _git(repo, "rev-parse", "--git-path", "info/exclude").strip()
        raw_lines = (repo / exclude_rel).read_text("utf-8").splitlines()
        assert raw_lines.count(".agent_run/") == 1, raw_lines
        lines = [
            line for line in raw_lines
            if line.strip() and not line.startswith("#")
        ]
        assert lines == [".agent_run/"], lines
        status = _git(repo, "status", "--porcelain")
        assert not any(".agent_run" in line for line in status.splitlines()), status
        assert (repo / ".gitignore").read_bytes() == gitignore


def test_tc19_baseline_holds_old_failure_and_excludes_uat(tmp_path):
    """TC-19 baseline_failures holds test_old_bug and the baseline session excluded tests/uat/."""
    sessions = tmp_path / "sessions.jsonl"
    answers = [PLAN_NEW_TEST, CODE_OK, _new_file("tests/unit/test_add.py", NEW_TEST_CONTENT)]
    with FakeLLM(answers) as fake:
        repo = _repo(tmp_path, "repo", fake.url, _old_bug_files(sessions))
        result = _run(
            repo, ["run", "--prompt", "fix add", "--skip-uat"],
            _env(tmp_path, {"T15_SESSION_LOG": str(sessions)}),
        )
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        meta = json.loads((_archived(repo) / "run_meta.json").read_text("utf-8"))
        assert meta["baseline_failures"] == ["tests/unit/test_calc.py::test_old_bug"], meta
        logged = _sessions(sessions)
        assert logged, "no pytest session was logged"
        first = logged[0]
        assert any("--ignore=tests/uat" in a for a in first["args"]), first
        assert not any(i.startswith("tests/uat/") for i in first["items"]), first


def test_tc20_no_baseline_skips_full_run_before_planning(tmp_path):
    """TC-20 --no-baseline reports skipped, runs only targeted first and halts on the old failure."""
    sessions = tmp_path / "sessions.jsonl"
    answers = [PLAN_NEW_TEST, CODE_OK, _new_file("tests/unit/test_add.py", NEW_TEST_CONTENT)]
    with FakeLLM(answers) as fake:
        repo = _repo(tmp_path, "repo", fake.url, _old_bug_files(sessions))
        result = _run(
            repo, ["run", "--prompt", "fix add", "--no-baseline", "--skip-uat"],
            _env(tmp_path, {"T15_SESSION_LOG": str(sessions)}),
        )
        assert result.returncode == 1, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "HALT FAILED_REGRESSION: tests/unit/test_calc.py::test_old_bug" in result.stdout
        assert result.stdout.index("baseline: skipped") < result.stdout.index("plan:"), result.stdout
        meta = json.loads((repo / ".agent_run" / "run_meta.json").read_text("utf-8"))
        assert meta["baseline_failures"] == [], meta
        logged = _sessions(sessions)
        assert logged, "no pytest session was logged"
        targeted = [
            i for i, s in enumerate(logged)
            if s["args"] and s["args"][0] == "tests/unit/test_add.py"
        ]
        assert targeted and targeted[0] == 0, logged
        for session in logged[:targeted[0]]:
            assert not any("--ignore=tests/uat" in a for a in session["args"]), session
        pitfalls = (repo / ".agent" / "pitfalls.md").read_text("utf-8")
        assert pitfalls.rstrip("\n").endswith(
            "FAILED_REGRESSION: tests/unit/test_calc.py::test_old_bug (unresolved)"
        ), pitfalls


def test_tc03a_priced_model_budget_and_cost_sum(tmp_path):
    """TC-03a a priced model halts on a tiny cost ceiling and records per-row and total cost."""
    with FakeLLM([PLAN_OK, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        _write(repo / ".env", _dotenv(fake.url))
        env = _env(tmp_path)
        first = _run(
            repo, ["run", "--prompt", "fix add", "--skip-uat", "--max-cost", "0.000001"], env,
        )
        assert first.returncode == 1, f"{first.returncode} {first.stdout!r} {first.stderr!r}"
        assert "HALT BUDGET_EXCEEDED: plan cost" in first.stdout, first.stdout
        assert len(fake.requests) == 0, fake.requests
        pitfalls = (repo / ".agent" / "pitfalls.md").read_text("utf-8")
        assert pitfalls.rstrip("\n").endswith("BUDGET_EXCEEDED: plan cost (unresolved)"), pitfalls
        abort = _run(repo, ["abort"], env)
        assert abort.returncode == 0, f"{abort.returncode} {abort.stdout!r} {abort.stderr!r}"
        second = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], env)
        assert second.returncode == 0, f"{second.returncode} {second.stdout!r} {second.stderr!r}"
        archive = _archived(repo)
        with open(archive / "run_log.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows, "archived run_log.csv has no rows"
        costs = [float(row["cost_usd"]) for row in rows]
        assert all(cost > 0 for cost in costs), costs
        meta = json.loads((archive / "run_meta.json").read_text("utf-8"))
        assert math.isclose(meta["total_cost_usd"], sum(costs), rel_tol=1e-9), (
            meta["total_cost_usd"], sum(costs)
        )


def test_tc23_agentignore_hides_legacy_from_repo_map(tmp_path):
    """TC-23 .agentignore excludes legacy/old.py from the repo map sent to the planner."""
    with FakeLLM([PLAN_OK, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url, {
            ".agentignore": "legacy/\n",
            "legacy/old.py": "def old(): pass\n",
        })
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        planner_user = fake.requests[0]["messages"][1]["content"]
        assert "src/calc.py" in planner_user, planner_user
        assert "legacy/old.py" not in planner_user, planner_user


def test_tc24_planner_gets_last_30_pitfall_lines_and_no_tools(tmp_path):
    """TC-24 the planner request holds pitfalls lines 11-40, the spec and repo map, and no tools."""
    pitfalls_text = "".join(f"pitfall line {n} end\n" for n in range(1, 41))
    with FakeLLM([PLAN_OK, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url, {".agent/pitfalls.md": pitfalls_text})
        pitfalls_bytes = (repo / ".agent" / "pitfalls.md").read_bytes()
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        request = fake.requests[0]
        user = request["messages"][1]["content"]
        for n in range(11, 41):
            assert f"pitfall line {n} end" in user, f"missing pitfall line {n}"
        assert "pitfall line 10 end" not in user, user
        assert "fix add" in user, user
        assert "src/calc.py" in user, user
        assert "tools" not in request and "functions" not in request, list(request)
        assert (repo / ".agent" / "pitfalls.md").read_bytes() == pitfalls_bytes


def test_tc25_plan_file_schema_and_log_row(tmp_path):
    """TC-25 plan.json has the documented schema and run_log.csv has one plan row with token counts."""
    with FakeLLM([PLAN_OK, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        archive = _archived(repo)
        plan_data = json.loads((archive / "plan.json").read_text("utf-8"))
        assert set(plan_data) == {
            "TARGET_FILES", "CONTEXT_FILES", "TEST_FILES", "TEST_CLASSES", "STEP_PLAN",
        }, plan_data.keys()
        assert plan_data["TARGET_FILES"] == [{"path": "src/calc.py", "new": False}], plan_data
        for key in ("TARGET_FILES", "CONTEXT_FILES", "TEST_FILES", "TEST_CLASSES", "STEP_PLAN"):
            assert isinstance(plan_data[key], list), (key, type(plan_data[key]))
        with open(archive / "run_log.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        plan_rows = [row for row in rows if row["phase"] == "plan"]
        assert len(plan_rows) == 1, rows
        row = plan_rows[0]
        assert row["model"] == "openai/fake-planner", row
        assert row["prompt_tokens"] == "10", row
        assert row["completion_tokens"] == "5", row
        assert row["status"] == "ok", row


def test_tc33_coder_request_sections_and_no_extra_files(tmp_path):
    """TC-33 the coder request holds plan, read-only context, editable target and no other files."""
    with FakeLLM([PLAN_CONTEXT, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        request = fake.requests[1]
        system = request["messages"][0]["content"]
        user = request["messages"][1]["content"]
        assert "## Plan" in user and "fix add" in user, user
        read_only = _between(
            user, "## Read-only files (do not change)", "## Editable files",
        )
        assert "### requirements.txt" in read_only, read_only
        editable = user.split("## Editable files", 1)[1]
        assert "### src/calc.py" in editable and "return a - b" in editable, editable
        headers = re.findall(r"^### (\S+)$", user, flags=re.MULTILINE)
        assert headers == ["requirements.txt", "src/calc.py"], headers
        assert "Do not add dependencies" in system, system


def test_tc34_code_checkpoint_only_in_reflog_after_squash(tmp_path):
    """TC-34 src/calc.py is fixed, wip phase-2 is in the reflog and no wip commit survives on the branch."""
    with FakeLLM([PLAN_OK, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        base = _git(repo, "rev-parse", "HEAD").strip()
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "return a + b" in (repo / "src" / "calc.py").read_text("utf-8")
        reflog = _git(repo, "reflog", "--format=%gs").splitlines()
        assert "commit: wip: phase-2 code generation" in reflog, reflog
        subjects = _git(repo, "log", "--format=%s", f"{base}..HEAD").splitlines()
        assert subjects and not any(s.startswith("wip") for s in subjects), subjects


def test_tc39_bad_block_then_good_one_counts_as_retry(tmp_path):
    """TC-39 a bad SEARCH is rejected with current content, the retry succeeds and UC-06 counts it."""
    bad = _patch("src/calc.py", "not present in calc\n", "x = 1\n")
    with FakeLLM([PLAN_OK, bad, CODE_OK, GEN_ADD, PITFALL]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        rejected = [r for r in fake.requests if "## Rejected patch" in r["messages"][1]["content"]]
        assert len(rejected) == 1, len(rejected)
        user = rejected[0]["messages"][1]["content"]
        assert "Reason:" in user, user
        assert "## Rejected block" in user and "not present in calc" in user, user
        current = user.split("## Current content", 1)[1]
        assert "return a - b" in current and "def sub" in current, current
        meta = json.loads((_archived(repo) / "run_meta.json").read_text("utf-8"))
        assert [r["phase"] for r in meta["retries"]] == ["code"], meta["retries"]
        assert fake.requests[-1]["max_tokens"] == 100, fake.requests[-1]


def test_tc39a_plain_text_output_is_truncated_in_retry(tmp_path):
    """TC-39a an answer with plain text is rejected, the retry shows <=2000 chars and the full target."""
    plain = "HEAD-MARK" + "z" * (3000 - len("HEAD-MARK") - len("TAIL-MARK")) + "TAIL-MARK"
    assert len(plain) == 3000
    with FakeLLM([PLAN_OK, plain, CODE_OK, GEN_ADD, PITFALL]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        rejected = [r for r in fake.requests if "## Rejected patch" in r["messages"][1]["content"]]
        assert len(rejected) == 1, len(rejected)
        user = rejected[0]["messages"][1]["content"]
        previous = _between(
            user, "## Previous output (truncated)\n", "\n\n## Editable files",
        )
        assert len(previous) <= 2000, len(previous)
        assert "def add(a, b):\n    return a - b\n" in user, user
        assert "def sub(a, b):\n    return a - b\n" in user, user
        assert "## Rejected block" not in user, user
        assert "return a + b" in (repo / "src" / "calc.py").read_text("utf-8")


def test_tc42a_new_test_file_is_created_and_collected(tmp_path):
    """TC-42a a new TEST_FILES path is created exactly, committed and collected by pytest."""
    sessions = tmp_path / "sessions.jsonl"
    answers = [
        PLAN_NEW_TEST_42A,
        CODE_OK,
        _new_file("tests/unit/test_new.py", NEW_TEST_CONTENT),
    ]
    with FakeLLM(answers) as fake:
        repo = _repo(tmp_path, "repo", fake.url, {"tests/unit/conftest.py": SESSION_CONFTEST})
        result = _run(
            repo, ["run", "--prompt", "fix add", "--skip-uat"],
            _env(tmp_path, {"T15_SESSION_LOG": str(sessions)}),
        )
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        shown = _git(repo, "show", "HEAD:tests/unit/test_new.py").replace("\r\n", "\n")
        assert shown == NEW_TEST_CONTENT, shown
        names = _git(repo, "show", "--name-only", "--format=", "HEAD").splitlines()
        assert "tests/unit/test_new.py" in names, names
        logged = _sessions(sessions)
        target = ["tests/unit/test_new.py", "-q", "--tb=short"]
        matches = [s for s in logged if s["args"] == target]
        assert len(matches) == 1, logged
        assert matches[0]["items"] == ["tests/unit/test_new.py::test_add"], matches[0]


def test_tc43_unit_gate_runs_full_once_without_uat_and_checkpoints(tmp_path):
    """TC-43 happy path logs baseline full, targeted and final full sessions and a phase-3 checkpoint."""
    sessions = tmp_path / "sessions.jsonl"
    with FakeLLM([PLAN_OK, CODE_OK, GEN_ADD]) as fake:
        repo = _repo(tmp_path, "repo", fake.url, {
            "tests/unit/conftest.py": SESSION_CONFTEST,
            "tests/uat/test_never.py": "def test_never(): assert False\n",
        })
        result = _run(
            repo, ["run", "--prompt", "fix add", "--skip-uat"],
            _env(tmp_path, {"T15_SESSION_LOG": str(sessions)}),
        )
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "tests: passing (0 retries)" in result.stdout, result.stdout
        logged = _sessions(sessions)
        assert len(logged) == 3, logged
        baseline, targeted, final = logged
        assert any("--ignore=tests/uat" in a for a in baseline["args"]), baseline
        assert targeted["args"] == ["tests/unit/test_calc.py", "-q", "--tb=short"], targeted
        assert any("--ignore=tests/uat" in a for a in final["args"]), final
        for session in logged:
            assert not any(i.startswith("tests/uat/") for i in session["items"]), session
        reflog = _git(repo, "reflog", "--format=%gs").splitlines()
        assert "commit: wip: phase-3 unit tests passing" in reflog, reflog


def test_tc46_one_unit_test_retry_request_has_failure_and_read_only_tests(tmp_path):
    """TC-46 a wrong fix causes one retry request with failing test, editable target and read-only test."""
    with FakeLLM([PLAN_OK, CODE_MUL, GEN_ADD, FIX_MUL, PITFALL]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "tests: passing (1 retries)" in result.stdout, result.stdout
        retries = [
            u for u in _users(fake)
            if "## Failure (truncated)" in u and "## Read-only test files (do not change)" in u
        ]
        assert len(retries) == 1, len(retries)
        user = retries[0]
        assert "test_add" in user and "assert" in user, user
        editable = _between(
            user, "## Editable files", "## Read-only test files (do not change)",
        )
        assert "### src/calc.py" in editable, editable
        read_only = user.split("## Read-only test files (do not change)", 1)[1]
        assert "### tests/unit/test_calc.py" in read_only, read_only


def test_tc47_retry_cannot_weaken_test_file(tmp_path):
    """TC-47 a retry patch outside the editable set is rejected and the test file stays unchanged."""
    with FakeLLM([PLAN_OK, CODE_MUL, GEN_ADD, WEAKEN, FIX_MUL, PITFALL]) as fake:
        repo = _repo(tmp_path, "repo", fake.url)
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        rejected = [u for u in _users(fake) if "## Rejected patch" in u]
        assert len(rejected) == 1, len(rejected)
        user = rejected[0]
        assert "Reason: outside editable set" in user, user
        previous = _between(
            user, "## Previous output (truncated)", "## Editable files",
        )
        assert "tests/unit/test_calc.py" in previous, previous
        assert "== 6" in previous, previous
        shown = _git(repo, "show", "HEAD:tests/unit/test_calc.py")
        assert "assert add(2, 3) == 5" in shown, shown
        assert "== 6" not in shown, shown


def test_tc54_baseline_failure_is_not_a_regression(tmp_path):
    """TC-54 an unchanged baseline failure passes the unit gate and the run squashes."""
    answers = [PLAN_NEW_TEST, CODE_OK, _new_file("tests/unit/test_add.py", NEW_TEST_CONTENT)]
    with FakeLLM(answers) as fake:
        repo = _repo(tmp_path, "repo", fake.url, _old_bug_files())
        result = _run(repo, ["run", "--prompt", "fix add", "--skip-uat"], _env(tmp_path))
        assert result.returncode == 0, f"{result.returncode} {result.stdout!r} {result.stderr!r}"
        assert "FAILED_REGRESSION" not in result.stdout, result.stdout
        assert "squash: feat: fix add" in result.stdout, result.stdout
        meta = json.loads((_archived(repo) / "run_meta.json").read_text("utf-8"))
        assert "tests/unit/test_calc.py::test_old_bug" in meta["baseline_failures"], meta
