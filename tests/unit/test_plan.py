import copy
import json
import subprocess

import pytest

from code_runner import plan as planmod
from code_runner.config import load_ignore
from code_runner.halt import Halt

PLAN_OK = json.loads(
    '{"TARGET_FILES":[{"path":"src/calc.py","new":false}],"CONTEXT_FILES":[],'
    '"TEST_FILES":["tests/unit/test_calc.py"],"TEST_CLASSES":[],"STEP_PLAN":["fix add"]}'
)


def _make(root, files):
    root.mkdir(exist_ok=True)
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init"],
                   cwd=root, check=True)
    return root


@pytest.fixture
def repo(tmp_path):
    return _make(tmp_path / "repo", {
        "pyproject.toml": "[project]\nname='x'\n",
        "src/calc.py": "def add(a, b):\n    return a - b\n",
        "tests/unit/test_calc.py": "def test_add():\n    pass\n",
    })


def _plan(**changes):
    p = copy.deepcopy(PLAN_OK)
    p.update(changes)
    return p


def _ok(plan, repo, scope=None):
    return planmod.validate(plan, repo, scope, load_ignore(repo))


def _fails(plan, repo, detail, scope=None, exact=False):
    with pytest.raises(Halt) as e:
        _ok(plan, repo, scope)
    assert e.value.status == "FAILED_PLAN"
    if exact:
        assert e.value.detail == detail
    else:
        assert detail in e.value.detail, e.value.detail
    return e.value


def _parse_fails(text, detail):
    with pytest.raises(Halt) as e:
        planmod.parse(text)
    assert e.value.status == "FAILED_PLAN"
    assert e.value.detail == detail


def test_valid_plan_passes(repo):
    result = _ok(_plan(), repo)
    assert set(result) == set(planmod.KEYS)
    assert result == PLAN_OK


def test_tc29_non_json():
    """TC-29 non-JSON response."""
    _parse_fails("here is the plan", "plan is not valid JSON")


def test_parse_not_object():
    _parse_fails("[1]", "plan is not a JSON object")


def test_parse_fenced_json():
    text = json.dumps(PLAN_OK)
    assert planmod.parse("```json\n" + text + "\n```") == planmod.parse(text) == PLAN_OK


@pytest.mark.parametrize("key", planmod.KEYS)
def test_tc29_missing_key(repo, key):
    """TC-29 missing key."""
    p = _plan()
    del p[key]
    _fails(p, repo, f"missing key {key}")


@pytest.mark.parametrize("value", ["src/calc.py", ["src/calc.py"], [{"path": "src/calc.py", "new": 1}],
                                   [{"new": False}]])
def test_tc29_target_wrong_type(repo, value):
    """TC-29 TARGET_FILES wrong type."""
    _fails(_plan(TARGET_FILES=value), repo, "TARGET_FILES has the wrong type")


@pytest.mark.parametrize("key,value", [("CONTEXT_FILES", "x"), ("TEST_FILES", [1]), ("STEP_PLAN", {})])
def test_other_lists_wrong_type(repo, key, value):
    _fails(_plan(**{key: value}), repo, f"{key} has the wrong type")


def test_tc29_test_classes_wrong_type(repo):
    """TC-29 TEST_CLASSES wrong type."""
    _fails(_plan(TEST_CLASSES="Foo"), repo, "TEST_CLASSES has the wrong type")


def test_empty_path(repo):
    _fails(_plan(TARGET_FILES=[{"path": "", "new": True}]), repo, "TARGET_FILES has an empty path")


def test_tc29_empty_target(repo):
    """TC-29 empty TARGET_FILES."""
    _fails(_plan(TARGET_FILES=[]), repo, "TARGET_FILES has 0 entries (allowed 1 to 5)")


def test_tc29_empty_test_files(repo):
    """TC-29 empty TEST_FILES."""
    _fails(_plan(TEST_FILES=[]), repo, "TEST_FILES has 0 entries (allowed 1 to 3)")


def test_tc29_six_targets(repo):
    """TC-29 six targets."""
    targets = [{"path": f"src/n{i}.py", "new": True} for i in range(6)]
    _fails(_plan(TARGET_FILES=targets), repo, "TARGET_FILES has 6 entries")
    _ok(_plan(TARGET_FILES=targets[:5]), repo)


def test_tc29_six_context(repo):
    """TC-29 six context files."""
    for i in range(6):
        (repo / "src" / f"c{i}.py").write_text("x = 1\n", encoding="utf-8")
    ctx = [f"src/c{i}.py" for i in range(6)]
    _fails(_plan(CONTEXT_FILES=ctx), repo, "CONTEXT_FILES has 6 entries")
    _ok(_plan(CONTEXT_FILES=ctx[:5]), repo)


def test_tc29_four_test_files(repo):
    """TC-29 four test files."""
    tests = [f"tests/unit/test_n{i}.py" for i in range(4)]
    _fails(_plan(TEST_FILES=tests), repo, "TEST_FILES has 4 entries")
    _ok(_plan(TEST_FILES=tests[:3]), repo)


def test_tc29_test_classes_python(repo):
    """TC-29 TEST_CLASSES in a python project."""
    _fails(_plan(TEST_CLASSES=["Foo"]), repo, "TEST_CLASSES must be empty for a python project")


def test_tc29_dotnet_classes(tmp_path):
    """TC-29 dotnet TEST_CLASSES."""
    root = _make(tmp_path / "net", {"App.csproj": "<Project/>", "src/Calc.cs": "class Calc {}",
                                    "tests/CalcTests.cs": "class CalcTests {}"})
    base = {"TARGET_FILES": [{"path": "src/Calc.cs", "new": False}], "TEST_FILES": ["tests/CalcTests.cs"]}
    _fails(_plan(**base, TEST_CLASSES=[]), root, "TEST_CLASSES has 0 entries (allowed 1 to 3)")
    _fails(_plan(**base, TEST_CLASSES=["A", "B", "C", "D"]), root, "TEST_CLASSES has 4 entries")
    _ok(_plan(**base, TEST_CLASSES=["A"]), root)
    _ok(_plan(**base, TEST_CLASSES=["A", "B", "C"]), root)


def test_node_repo_classes_must_be_empty(tmp_path):
    root = _make(tmp_path / "node", {"package.json": "{}", "src/calc.py": "x", "tests/unit/test_calc.py": "y"})
    _fails(_plan(TEST_CLASSES=["x"]), root, "must be empty for a node project")


def test_tc26_missing_not_new(repo):
    """TC-26 missing file."""
    _fails(_plan(TARGET_FILES=[{"path": "src/nope.py", "new": False}]), repo, "src/nope.py (unresolved)",
           exact=True)


def test_tc26_missing_new_passes(repo):
    """TC-26 missing new target passes."""
    _ok(_plan(TARGET_FILES=[{"path": "src/nope.py", "new": True}]), repo)


def test_tc26_new_test_file_passes(repo):
    """TC-26 new test file passes."""
    _ok(_plan(TEST_FILES=["tests/unit/test_new.py"]), repo)


def test_missing_context_file(repo):
    _fails(_plan(CONTEXT_FILES=["src/none.py"]), repo, "src/none.py (unresolved)", exact=True)


@pytest.mark.parametrize("p", ["../outside.py", "/etc/x.py", "C:/x.py", "src/../../x.py"])
def test_tc26_outside_repo(repo, p):
    """TC-26 outside repository."""
    detail = f"{p} (outside repository)"
    _fails(_plan(TARGET_FILES=[{"path": p, "new": True}]), repo, detail, exact=True)
    _fails(_plan(CONTEXT_FILES=[p]), repo, detail, exact=True)
    _fails(_plan(TEST_FILES=[p]), repo, detail, exact=True)


def test_tc26_outside_scope(repo):
    """TC-26 outside scope."""
    (repo / "src" / "other.py").write_text("x = 1\n", encoding="utf-8")
    _fails(_plan(TARGET_FILES=[{"path": "src/other.py", "new": False}]), repo, "src/other.py (outside scope)",
           scope="src/module", exact=True)
    _ok(_plan(TARGET_FILES=[{"path": "src/module/a.py", "new": True}], CONTEXT_FILES=["src/other.py"]), repo,
        scope="src/module")


def test_tc26_env(repo):
    """TC-26 .env ignored."""
    (repo / ".env").write_text("K=V\n", encoding="utf-8")
    _fails(_plan(TARGET_FILES=[{"path": ".env", "new": False}]), repo, ".env (ignored)", exact=True)
    _fails(_plan(CONTEXT_FILES=[".env"]), repo, ".env (ignored)", exact=True)
    _fails(_plan(TEST_FILES=[".env"]), repo, ".env (ignored)", exact=True)


def test_tc26_agentignore(repo):
    """TC-26 agentignore."""
    (repo / ".agentignore").write_text("legacy/\n", encoding="utf-8")
    (repo / "legacy").mkdir()
    (repo / "legacy" / "old.py").write_text("x = 1\n", encoding="utf-8")
    _fails(_plan(CONTEXT_FILES=["legacy/old.py"]), repo, "legacy/old.py (ignored)", exact=True)


@pytest.mark.parametrize("p", ["tests/uat/x.py", ".git/x", ".agent/x", "requirements.txt", "requirements-dev.txt",
                               "pyproject.toml", "package.json", "package-lock.json", "yarn.lock", "Foo.csproj",
                               "sub/package.json"])
def test_tc27_protected(repo, p):
    """TC-27 protected paths."""
    _fails(_plan(TARGET_FILES=[{"path": p, "new": True}]), repo, f"{p} (protected)", exact=True)
    _fails(_plan(TEST_FILES=[p]), repo, f"{p} (protected)", exact=True)
    f = repo / p
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_text("x\n", encoding="utf-8")
    _ok(_plan(CONTEXT_FILES=[p]), repo)
    _ok(_plan(CONTEXT_FILES=[".git/HEAD"]), repo)


def test_tc28_size_limit(repo):
    """TC-28 size limit."""
    (repo / "src" / "calc.py").write_text("a" * 40_000, encoding="utf-8")
    (repo / "tests" / "unit" / "test_calc.py").write_text("b" * 20_001, encoding="utf-8")
    _fails(_plan(), repo, "listed files total 60001 characters (limit 60000)", exact=True)
    (repo / "tests" / "unit" / "test_calc.py").write_text("b" * 20_000, encoding="utf-8")
    _ok(_plan(), repo)


def test_size_counts_duplicates_once(repo):
    (repo / "src" / "calc.py").write_text("a" * 35_000, encoding="utf-8")
    _ok(_plan(CONTEXT_FILES=["src/calc.py"]), repo)


@pytest.mark.parametrize("p", ["./src/calc.py", "src\\calc.py"])
def test_paths_normalised(repo, p):
    result = _ok(_plan(TARGET_FILES=[{"path": p, "new": False}]), repo)
    assert result["TARGET_FILES"] == [{"path": "src/calc.py", "new": False}]


def test_extra_keys_dropped(repo):
    result = _ok(_plan(NOTE="x"), repo)
    assert "NOTE" not in result


def test_pitfall_detail(repo):
    for reason in ("outside repository", "ignored", "protected", "outside scope", "unresolved"):
        assert planmod.pitfall_detail(f"../x.py ({reason})") == "../x.py"
    assert planmod.pitfall_detail("src/nope.py (unresolved)") == "src/nope.py"
    for d in ("plan is not valid JSON", "missing key STEP_PLAN", "TARGET_FILES has 6 entries (allowed 1 to 5)",
              "listed files total 60001 characters (limit 60000)"):
        assert planmod.pitfall_detail(d) == "invalid plan"
    exc = _fails(_plan(TARGET_FILES=[{"path": "src/nope.py", "new": False}]), repo, "src/nope.py (unresolved)")
    assert f"FAILED_PLAN: {planmod.pitfall_detail(exc.detail)} (unresolved)" == "FAILED_PLAN: src/nope.py (unresolved)"
