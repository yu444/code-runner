import os
import sys
from pathlib import Path

import pytest

from code_runner.config import Config
from code_runner.halt import Halt, PreconditionError
from code_runner.runners import (
    Runner,
    detect,
    failing_tests,
    missing_dependency,
    passed_count,
    run,
    split_cmd,
    truncate,
)

PY = [sys.executable, "-m", "pytest"]
REPO_MAP = "src/calc.py\n  def add(a, b)\nsrc/Models/Invoice.cs\n  class Invoice\nlib/helper.js\n"


def make_repo(tmp_path, *names):
    for n in names:
        (tmp_path / n).write_text("")
    return tmp_path


# TC-06

def test_truncate_short_unchanged():
    """TC-06 100 and 2000 chars are unchanged."""
    assert truncate("a" * 100) == "a" * 100
    assert truncate("a" * 2000) == "a" * 2000


def test_truncate_2001():
    """TC-06 2001 chars become exactly 2000 with head, marker and tail."""
    out = truncate("H" * 1000 + "x" + "T" * 1000)
    assert len(out) == 2000
    assert out.startswith("H" * 900)
    assert out.endswith("T" * 900)
    assert "...[truncated]..." in out


def test_truncate_large():
    """TC-06 100000 chars become 2000 keeping head and tail."""
    out = truncate("A" * 50000 + "B" * 50000)
    assert len(out) == 2000
    assert out[0] == "A" and out[-1] == "B"


def test_truncate_tiny_limit():
    """TC-06 a limit not above the marker length cuts plainly."""
    assert truncate("abcdefghij" * 5, limit=10) == "abcdefghij"


# TC-44

def test_python_targeted():
    """TC-44 python targeted command."""
    plan = {"TEST_FILES": ["tests/unit/test_a.py", "tests/unit/test_b.py"], "TEST_CLASSES": []}
    assert Runner("python").targeted_cmds(plan) == [
        PY + ["tests/unit/test_a.py", "tests/unit/test_b.py", "-q", "--tb=short"]
    ]


def test_dotnet_targeted():
    """TC-44 dotnet targeted commands, one per class."""
    plan = {"TEST_FILES": [], "TEST_CLASSES": ["CalcTests", "MathTests"]}
    assert Runner("dotnet").targeted_cmds(plan) == [
        ["dotnet", "test", "--filter", "FullyQualifiedName~CalcTests"],
        ["dotnet", "test", "--filter", "FullyQualifiedName~MathTests"],
    ]


def test_node_targeted():
    """TC-44 node targeted command."""
    plan = {"TEST_FILES": ["test/a.test.js"], "TEST_CLASSES": []}
    assert Runner("node").targeted_cmds(plan) == [["npm", "test", "--", "test/a.test.js"]]


def test_dotnet_no_classes():
    """TC-44 dotnet with no classes returns no commands."""
    assert Runner("dotnet").targeted_cmds({"TEST_FILES": [], "TEST_CLASSES": []}) == []


def test_full_cmd():
    """TC-44 full suite command per kind."""
    assert Runner("python").full_cmd() == PY + ["--ignore=tests/uat", "-q", "--tb=short"]
    assert Runner("dotnet").full_cmd() == ["dotnet", "test"]
    assert Runner("node").full_cmd() == ["npm", "test"]


def test_uat_cmd():
    """TC-44 UAT command is pytest for every kind."""
    for kind in ("python", "dotnet", "node"):
        assert Runner(kind).uat_cmd() == PY + ["tests/uat", "-q", "--tb=short"]


# TC-45

@pytest.mark.parametrize("marker,kind", [
    ("pyproject.toml", "python"), ("setup.py", "python"), ("requirements-dev.txt", "python"),
    ("App.sln", "dotnet"), ("App.csproj", "dotnet"), ("package.json", "node"),
])
def test_detect_single(tmp_path, marker, kind):
    """TC-45 a single marker file decides the kind."""
    assert detect(make_repo(tmp_path, marker)).kind == kind


@pytest.mark.parametrize("markers,kind", [
    (("pyproject.toml", "package.json"), "python"),
    (("setup.py", "App.csproj"), "python"),
    (("App.csproj", "package.json"), "dotnet"),
])
def test_detect_pairs(tmp_path, markers, kind):
    """TC-45 python beats dotnet beats node."""
    assert detect(make_repo(tmp_path, *markers)).kind == kind


def test_detect_empty(tmp_path):
    """TC-45 an empty folder has no runner."""
    with pytest.raises(PreconditionError, match="no test runner"):
        detect(tmp_path)


def test_detect_directory_marker(tmp_path):
    """TC-45 a directory named like a marker does not count."""
    (tmp_path / "package.json").mkdir()
    with pytest.raises(PreconditionError):
        detect(tmp_path)


def test_unit_override_python(tmp_path):
    """TC-45 unit_test_cmd replaces the python command; files appended."""
    r = detect(make_repo(tmp_path, "pyproject.toml"), Config(unit_test_cmd="python -m pytest -x"))
    plan = {"TEST_FILES": ["tests/unit/test_a.py"], "TEST_CLASSES": []}
    assert r.targeted_cmds(plan) == [["python", "-m", "pytest", "-x", "tests/unit/test_a.py"]]


def test_unit_override_dotnet():
    """TC-45 unit_test_cmd for dotnet appends each class."""
    r = Runner("dotnet", unit_test_cmd="dotnet test --no-build")
    assert r.targeted_cmds({"TEST_FILES": [], "TEST_CLASSES": ["A", "B"]}) == [
        ["dotnet", "test", "--no-build", "A"], ["dotnet", "test", "--no-build", "B"],
    ]


def test_full_override(tmp_path):
    """TC-45 full_suite_cmd replaces the full command."""
    r = detect(make_repo(tmp_path, "setup.py"), Config(full_suite_cmd="python -m pytest tests/unit"))
    assert r.full_cmd() == ["python", "-m", "pytest", "tests/unit"]


def test_classify_python():
    """TC-45 pytest exit code mapping."""
    r = Runner("python")
    assert r.classify(0) == "pass"
    assert r.classify(1) == "fail"
    with pytest.raises(Halt) as e:
        r.classify(5)
    assert (e.value.status, e.value.detail) == ("FAILED_NO_TESTS", "exit 5")
    for code in (2, 3, 4, 9, -1, 255):
        with pytest.raises(Halt) as e:
            r.classify(code)
        assert (e.value.status, e.value.detail) == ("FAILED_TEST_RUNNER", f"exit {code}")


def test_classify_python_override():
    """TC-45 mapping follows project type even with unit_test_cmd."""
    with pytest.raises(Halt) as e:
        Runner("python", unit_test_cmd="foo").classify(5)
    assert e.value.status == "FAILED_NO_TESTS"


def test_classify_dotnet_node():
    """TC-45 dotnet and node: 0 pass, else fail."""
    for kind in ("dotnet", "node"):
        r = Runner(kind)
        assert r.classify(0) == "pass"
        for code in (1, 2, 5, -1, 255):
            assert r.classify(code) == "fail"


def test_classify_dotnet_uat():
    """TC-45 UAT runs use the pytest mapping in any project."""
    r = Runner("dotnet")
    with pytest.raises(Halt) as e:
        r.classify(5, uat=True)
    assert e.value.status == "FAILED_NO_TESTS"
    with pytest.raises(Halt) as e:
        r.classify(2, uat=True)
    assert e.value.status == "FAILED_TEST_RUNNER"
    assert r.classify(1, uat=True) == "fail"


# TC-52a

def test_missing_python():
    """TC-52a python missing module, present and absent."""
    assert missing_dependency("ModuleNotFoundError: No module named 'requests'", REPO_MAP) == "requests"
    assert missing_dependency("ModuleNotFoundError: No module named 'calc'", REPO_MAP) is None
    assert missing_dependency("ModuleNotFoundError: No module named 'yaml.loader'", REPO_MAP) == "yaml"


def test_missing_dotnet():
    """TC-52a dotnet CS0246, present and absent."""
    msg = "error CS0246: The type or namespace name '{}' could not be found"
    assert missing_dependency(msg.format("Newtonsoft"), REPO_MAP) == "Newtonsoft"
    assert missing_dependency(msg.format("Invoice"), REPO_MAP) is None


def test_missing_node():
    """TC-52a node Cannot find module, present, absent, scoped and relative."""
    msg = "Error: Cannot find module '{}'"
    assert missing_dependency(msg.format("lodash"), REPO_MAP) == "lodash"
    assert missing_dependency(msg.format("helper"), REPO_MAP) is None
    assert missing_dependency(msg.format("@scope/pkg/sub"), REPO_MAP) == "@scope/pkg"
    assert missing_dependency(msg.format("./missing"), REPO_MAP) is None


def test_missing_none_and_order():
    """TC-52a no pattern gives None; first absent name wins; word boundary."""
    assert missing_dependency("AssertionError: 1 != 2", REPO_MAP) is None
    out = ("ModuleNotFoundError: No module named 'calc'\n"
           "ModuleNotFoundError: No module named 'requests'\n")
    assert missing_dependency(out, REPO_MAP) == "requests"
    assert missing_dependency("ModuleNotFoundError: No module named 'requests'",
                              "requests_mock.py\n") == "requests"


# Other rules

def test_failing_tests_pytest():
    out = ("FAILED tests/unit/test_a.py::test_x - AssertionError: boom\n"
           "ERROR tests/unit/test_b.py::test_y\n"
           "FAILED tests/unit/test_a.py::test_x - AssertionError: boom\n")
    assert failing_tests(out) == ["tests/unit/test_a.py::test_x", "tests/unit/test_b.py::test_y"]


def test_failing_tests_other():
    assert failing_tests("  Failed Ns.CalcTests.Adds [12 ms]\n") == ["Ns.CalcTests.Adds"]
    assert failing_tests("  ● math › adds\n  ● Test suite failed to run\n") == ["math › adds"]
    assert failing_tests("all good") == []


def test_run_exit_and_output(tmp_path):
    code, out = run([sys.executable, "-c",
                     "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"], tmp_path)
    assert code == 3
    assert "out" in out and "err" in out


def test_run_env(tmp_path):
    _, out = run([sys.executable, "-c",
                  "import os; print(os.environ['FORCE_COLOR'] + os.environ['NO_COLOR'])"], tmp_path)
    assert "01" in out


def test_run_invalid_utf8(tmp_path):
    _, out = run([sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'\\xff\\n')"], tmp_path)
    assert "\ufffd" in out


def test_run_missing_program(tmp_path):
    with pytest.raises(Halt) as e:
        run(["no-such-program-xyz"], tmp_path)
    assert e.value.status == "FAILED_TEST_RUNNER"


def test_run_cwd(tmp_path):
    _, out = run([sys.executable, "-c", "import os; print(os.getcwd())"], tmp_path)
    assert Path(out.strip()).resolve() == tmp_path.resolve()


def test_split_cmd():
    assert split_cmd('python -m pytest "tests/unit/a b.py"') == ["python", "-m", "pytest", "tests/unit/a b.py"]
    with pytest.raises(PreconditionError):
        split_cmd("   ")


# Edge cases implied by section 4

def test_split_cmd_empty_string():
    with pytest.raises(PreconditionError, match="empty command"):
        split_cmd("")


def test_split_cmd_single_quotes():
    assert split_cmd("pytest 'a b.py'") == ["pytest", "a b.py"]


def test_detect_without_cfg_has_no_overrides(tmp_path):
    r = detect(make_repo(tmp_path, "package.json"))
    assert (r.kind, r.unit_test_cmd, r.full_suite_cmd) == ("node", None, None)


def test_detect_requirements_plain(tmp_path):
    assert detect(make_repo(tmp_path, "requirements.txt", "App.sln")).kind == "python"


def test_detect_ignores_subfolder_markers(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "pyproject.toml").write_text("")
    with pytest.raises(PreconditionError):
        detect(tmp_path)


def test_unit_override_node():
    r = Runner("node", unit_test_cmd="npx jest")
    assert r.targeted_cmds({"TEST_FILES": ["a.test.js", "b.test.js"], "TEST_CLASSES": []}) == [
        ["npx", "jest", "a.test.js", "b.test.js"]
    ]


def test_uat_cmd_ignores_overrides():
    r = Runner("node", unit_test_cmd="npx jest", full_suite_cmd="npm run all")
    assert r.uat_cmd() == PY + ["tests/uat", "-q", "--tb=short"]
    assert r.full_cmd() == ["npm", "run", "all"]


def test_classify_node_uat():
    r = Runner("node")
    assert r.classify(0, uat=True) == "pass"
    with pytest.raises(Halt) as e:
        r.classify(255, uat=True)
    assert (e.value.status, e.value.detail) == ("FAILED_TEST_RUNNER", "exit 255")


def test_truncate_custom_limit_keeps_head_and_tail():
    out = truncate("H" * 50 + "T" * 50, limit=60)
    assert len(out) == 60
    assert out.startswith("H") and out.endswith("T") and "...[truncated]..." in out


def test_truncate_limit_plus_one_edge():
    assert truncate("x" * 2001, limit=2001) == "x" * 2001


def test_missing_absolute_path_and_bare_scope():
    msg = "Error: Cannot find module '{}'"
    assert missing_dependency(msg.format("/abs/missing"), REPO_MAP) is None
    assert missing_dependency(msg.format("@scope/pkg"), REPO_MAP) == "@scope/pkg"
    assert missing_dependency(msg.format("lodash/fp"), REPO_MAP) == "lodash"


def test_missing_case_sensitive():
    assert missing_dependency("ModuleNotFoundError: No module named 'Calc'", REPO_MAP) == "Calc"


def test_failing_tests_mixed_and_empty():
    out = "FAILED t.py::a\n  Failed Ns.B [1 ms]\n  ● c\nFAILED t.py::a\n"
    assert failing_tests(out) == ["t.py::a", "Ns.B", "c"]
    assert failing_tests("") == []


def test_run_empty_output(tmp_path):
    assert run([sys.executable, "-c", "pass"], tmp_path) == (0, "")


@pytest.mark.skipif(os.name != "nt", reason="Windows path rule")
def test_split_cmd_windows_backslash():
    assert split_cmd(r"C:\tools\run.cmd -x") == [r"C:\tools\run.cmd", "-x"]


def test_passed_count_pytest():
    assert passed_count("2 failed, 5 passed in 1.0s") == 5


def test_passed_count_last_match():
    assert passed_count("1 passed\n...\n7 passed in 2s") == 7


def test_passed_count_dotnet():
    assert passed_count("Passed!  - Failed: 0, Passed: 4, Skipped: 0") == 4


def test_passed_count_node():
    assert passed_count("# pass 6\n# fail 0") == 6


def test_passed_count_none():
    assert passed_count("") is None
    assert passed_count("no tests ran") is None
