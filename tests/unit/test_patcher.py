"""Unit tests for code_runner.patcher (TC-09, TC-35, TC-36, TC-37, TC-38)."""

from pathlib import Path

import pytest

from code_runner.halt import Halt
from code_runner.patcher import PatchRejected, apply, apply_with_retry, is_protected, parse_blocks

EDITABLE = {"src/calc.py"}
CALC = b"x = 1\ny = 2\n"


def sr(path, search, replace):
    return f"{path}\n<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n"


def new(path, content, tag=""):
    return f"{path}\n```{tag}\n{content}```\n"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/calc.py").write_bytes(CALC)
    return tmp_path


def snapshot(root: Path):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def reject(repo, text, editable=EDITABLE, new_ok=frozenset()):
    before = snapshot(repo)
    with pytest.raises(PatchRejected) as ei:
        apply(repo, parse_blocks(text), set(editable), set(new_ok))
    assert snapshot(repo) == before
    assert not list(repo.rglob("*.code_runner.tmp"))
    return ei.value


VALID = sr("src/calc.py", "y = 2", "y = 5")


# TC-09
def test_tc09_rejects_tests_uat(repo):
    """TC-09 rejects tests/uat edits."""
    (repo / "tests/uat").mkdir(parents=True)
    (repo / "tests/uat/x.py").write_bytes(b"a = 1\n")
    assert reject(repo, sr("tests/uat/x.py", "a = 1", "a = 2")).reason == "protected path"


def test_tc09_rejects_requirements(repo):
    """TC-09 rejects requirements.txt."""
    (repo / "requirements.txt").write_bytes(b"x\n")
    assert reject(repo, sr("requirements.txt", "x", "y")).reason == "protected path"


def test_tc09_rejects_git_config(repo):
    """TC-09 rejects .git/config."""
    (repo / ".git").mkdir()
    (repo / ".git/config").write_bytes(b"x\n")
    assert reject(repo, sr(".git/config", "x", "y")).reason == "protected path"


def test_tc09_rejects_agent_config(repo):
    """TC-09 rejects .agent/config.toml."""
    (repo / ".agent").mkdir()
    (repo / ".agent/config.toml").write_bytes(b"x\n")
    assert reject(repo, sr(".agent/config.toml", "x", "y")).reason == "protected path"


def test_tc09_rejects_unlisted_file(repo):
    """TC-09 rejects a file outside the editable set."""
    (repo / "src/other.py").write_bytes(b"x\n")
    exc = reject(repo, sr("src/other.py", "x", "y"))
    assert (exc.reason, exc.path) == ("outside editable set", "src/other.py")


def test_protected_even_if_editable(repo):
    """TC-09 protected paths stay protected when listed as editable."""
    for p in ["tests/uat/x.py", "requirements-dev.txt", "pyproject.toml", "package.json", "App.csproj",
              "poetry.lock", ".git/config", ".agent/config.toml"]:
        exc = reject(repo, sr(p, "x", "y"), editable={p})
        assert exc.reason == "protected path", p


def test_is_protected_false_for_normal_paths():
    """TC-09 normal paths are not protected."""
    for p in ["src/calc.py", "tests/unit/test_x.py", "tests/uatx.py", "docs/requirements.md",
              "Requirements.txt", "App.CSPROJ"]:
        assert not is_protected(p), p
    assert is_protected(".\\tests\\uat\\a.py")


def test_rejects_path_outside_repo(repo):
    """TC-09 paths escaping the repository are rejected."""
    for p in ["../evil.py", "/etc/x", "C:/x.py", "src/../../x.py"]:
        exc = reject(repo, new(p, "x\n"), editable={p}, new_ok={p})
        assert exc.reason == "path outside repository", p
    assert not (repo.parent / "evil.py").exists()


def test_tc09_atomic_with_valid_first_block(repo):
    """TC-09 a later protected block leaves the earlier valid file unchanged."""
    (repo / "requirements.txt").write_bytes(b"x\n")
    assert reject(repo, VALID + sr("requirements.txt", "x", "y")).reason == "protected path"


# TC-35
def edit_bytes(repo, data, text):
    (repo / "src/calc.py").write_bytes(data)
    apply(repo, parse_blocks(text), EDITABLE, set())
    return (repo / "src/calc.py").read_bytes()


def test_tc35_crlf_preserved(repo):
    """TC-35 CRLF preserved."""
    assert edit_bytes(repo, b"a = 1\r\nb = 2\r\n", sr("src/calc.py", "b = 2", "b = 3")) == b"a = 1\r\nb = 3\r\n"


def test_tc35_lf_preserved(repo):
    """TC-35 LF preserved."""
    out = edit_bytes(repo, b"a = 1\nb = 2\n", sr("src/calc.py", "b = 2", "b = 3"))
    assert out == b"a = 1\nb = 3\n"
    assert b"\r" not in out


def test_tc35_crlf_model_output(repo):
    """TC-35 CRLF model output applies to an LF file."""
    text = sr("src/calc.py", "b = 2", "b = 3").replace("\n", "\r\n")
    assert edit_bytes(repo, b"a = 1\nb = 2\n", text) == b"a = 1\nb = 3\n"


def test_tc35_multiline_search_on_crlf(repo):
    """TC-35 multi-line SEARCH on a CRLF file."""
    out = edit_bytes(repo, b"a = 1\r\nb = 2\r\n", sr("src/calc.py", "a = 1\nb = 2", "a = 0\nb = 0"))
    assert out == b"a = 0\r\nb = 0\r\n"


def test_bom_kept(repo):
    """TC-35 UTF-8 BOM kept."""
    assert edit_bytes(repo, b"\xef\xbb\xbfx = 1\n", sr("src/calc.py", "x = 1", "x = 2")) == b"\xef\xbb\xbfx = 2\n"


# TC-36
def test_tc36_second_block_matches_first_result(repo):
    """TC-36 later blocks see earlier results."""
    text = sr("src/calc.py", "x = 1", "x = 2") + sr("src/calc.py", "x = 2", "x = 3")
    assert edit_bytes(repo, b"x = 1\n", text) == b"x = 3\n"


def test_one_path_line_two_blocks():
    """TC-36 one path line, two blocks."""
    text = ("src/calc.py\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n\n"
            "<<<<<<< SEARCH\nc\n=======\nd\n>>>>>>> REPLACE\n")
    blocks = parse_blocks(text)
    assert [b.path for b in blocks] == ["src/calc.py", "src/calc.py"]
    assert blocks[0].raw == "src/calc.py\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE"
    assert blocks[1].raw == "<<<<<<< SEARCH\nc\n=======\nd\n>>>>>>> REPLACE"


# TC-37
def test_tc37_zero_matches(repo):
    """TC-37 zero matches."""
    bad = sr("src/calc.py", "z = 9", "z = 0")
    exc = reject(repo, VALID + bad)
    assert (exc.reason, exc.path) == ("SEARCH matched 0 times", "src/calc.py")
    assert exc.block == "src/calc.py\n<<<<<<< SEARCH\nz = 9\n=======\nz = 0\n>>>>>>> REPLACE"
    assert exc.block == parse_blocks(bad)[0].raw


def test_tc37_two_matches(repo):
    """TC-37 two matches."""
    (repo / "src/calc.py").write_bytes(b"y = 0\ny = 2\ny = 0\n")
    exc = reject(repo, VALID + sr("src/calc.py", "y = 0", "y = 1"))
    assert (exc.reason, exc.path) == ("SEARCH matched 2 times", "src/calc.py")


def test_tc37_outside_editable(repo):
    """TC-37 outside editable set."""
    (repo / "src/o.py").write_bytes(b"x\n")
    exc = reject(repo, VALID + sr("src/o.py", "x", "y"))
    assert (exc.reason, exc.path) == ("outside editable set", "src/o.py")


def test_tc37_no_block():
    """TC-37 no parsable block."""
    with pytest.raises(PatchRejected) as ei:
        parse_blocks("I cannot do that.")
    assert (ei.value.reason, ei.value.path, ei.value.block) == ("no parsable block", None, None)


def test_tc37_full_content_not_new(repo):
    """TC-37 full content for a file not flagged new."""
    exc = reject(repo, VALID + new("src/calc.py", "z\n"))
    assert (exc.reason, exc.path) == ("full content for a file not flagged new", "src/calc.py")


def test_tc37_new_file_exists(repo):
    """TC-37 new file already exists."""
    (repo / "src/new.py").write_bytes(b"old\n")
    exc = reject(repo, VALID + new("src/new.py", "z\n"), new_ok={"src/new.py"})
    assert (exc.reason, exc.path) == ("new file already exists", "src/new.py")


def test_new_file_twice_in_patch(repo):
    """TC-37 same new file twice."""
    exc = reject(repo, VALID + new("src/n.py", "a\n") + new("src/n.py", "b\n"), new_ok={"src/n.py"})
    assert (exc.reason, exc.path) == ("new file already exists", "src/n.py")
    assert not (repo / "src/n.py").exists()


def test_unterminated_search():
    """TC-37 unterminated SEARCH."""
    with pytest.raises(PatchRejected) as ei:
        parse_blocks("src/calc.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2")
    assert (ei.value.reason, ei.value.path) == ("unterminated block", "src/calc.py")
    assert ei.value.block == "src/calc.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2"


def test_unterminated_fence():
    """TC-37 unterminated fence."""
    with pytest.raises(PatchRejected) as ei:
        parse_blocks("src/n.py\n```python\nx = 1\n")
    assert ei.value.reason == "unterminated block"


def test_empty_search():
    """TC-37 empty SEARCH."""
    for body in ["", "   \n\t"]:
        with pytest.raises(PatchRejected) as ei:
            parse_blocks(f"src/calc.py\n<<<<<<< SEARCH\n{body}\n=======\nx\n>>>>>>> REPLACE\n")
        assert ei.value.reason == "empty SEARCH"


def test_edit_missing_file(repo):
    """TC-37 edit of a missing file."""
    exc = reject(repo, VALID + sr("src/gone.py", "x", "y"), editable={"src/calc.py", "src/gone.py"})
    assert (exc.reason, exc.path) == ("file does not exist", "src/gone.py")


def test_non_utf8_file(repo):
    """TC-37 non-UTF-8 file."""
    (repo / "src/bin.py").write_bytes(b"\xff\xfe\x00")
    exc = reject(repo, VALID + sr("src/bin.py", "x", "y"), editable={"src/calc.py", "src/bin.py"})
    assert (exc.reason, exc.path) == ("file is not UTF-8 text", "src/bin.py")


def test_write_failure_leaves_no_tmp(repo, monkeypatch):
    """TC-37 write failure leaves files unchanged and no tmp."""
    (repo / "src/b.py").write_bytes(b"b = 1\n")
    before = snapshot(repo)
    real = Path.write_bytes
    calls = []

    def flaky(self, data):
        calls.append(self)
        if len(calls) == 2:
            real(self, b"partial")
            raise OSError("disk full")
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", flaky)
    with pytest.raises(OSError):
        apply(repo, parse_blocks(VALID + sr("src/b.py", "b = 1", "b = 2")), {"src/calc.py", "src/b.py"}, set())
    monkeypatch.undo()
    assert snapshot(repo) == before
    assert not list(repo.rglob("*.code_runner.tmp"))


def test_new_file_outside_editable(repo):
    """TC-37 new file outside editable and new_ok."""
    exc = reject(repo, new("src/stray.py", "x\n"))
    assert (exc.reason, exc.path) == ("outside editable set", "src/stray.py")
    assert not (repo / "src/stray.py").exists()


# TC-38
def test_tc38_creates_new_file(repo):
    """TC-38 creates new file."""
    out = apply(repo, parse_blocks(new("src/pkg/new.py", "def f():\n    return 1\n", "python")),
                set(), {"src/pkg/new.py"})
    assert (repo / "src/pkg/new.py").read_bytes() == b"def f():\n    return 1\n"
    assert repo / "src/pkg/new.py" in out


def test_new_then_edit_same_patch(repo):
    """TC-38 new file then edit in one patch."""
    apply(repo, parse_blocks(new("src/n.py", "a = 1\n") + sr("src/n.py", "a = 1", "a = 2")), set(), {"src/n.py"})
    assert (repo / "src/n.py").read_bytes() == b"a = 2\n"


def test_mixed_blocks_any_order(repo):
    """TC-38 mixed blocks, first-touch order."""
    text = VALID + new("src/b.py", "b\n") + sr("src/calc.py", "x = 1", "x = 7")
    out = apply(repo, parse_blocks(text), EDITABLE, {"src/b.py"})
    assert out == [repo / "src/calc.py", repo / "src/b.py"]
    assert (repo / "src/calc.py").read_bytes() == b"x = 7\ny = 5\n"
    assert (repo / "src/b.py").read_bytes() == b"b\n"


def test_wrapper_fence_around_search():
    """TC-38 wrapper fence around SEARCH/REPLACE."""
    text = "src/calc.py\n```python\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n```\n"
    blocks = parse_blocks(text)
    assert len(blocks) == 1
    assert (blocks[0].search, blocks[0].replace) == ("x = 1", "x = 2")
    assert blocks[0].raw == "src/calc.py\n```python\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE"


# apply_with_retry
class FakeState:
    def __init__(self):
        self.calls = []

    def add_retry(self, phase, failure, diff):
        self.calls.append((phase, failure, diff))


def run_retry(repo, first, second, new_ok=frozenset()):
    state, asked = FakeState(), []

    def ask(exc):
        asked.append(exc)
        if isinstance(second, Exception):
            raise second
        return second

    apply_with_retry(repo, state, "coder", first, EDITABLE, set(new_ok), ask)
    return state, asked


def test_retry_success_records_once(repo):
    state, asked = run_retry(repo, sr("src/calc.py", "q", "r"), sr("src/calc.py", "x = 1", "x = 2"))
    assert len(asked) == 1 and asked[0].reason == "SEARCH matched 0 times"
    assert (repo / "src/calc.py").read_bytes() == b"x = 2\ny = 2\n"
    assert len(state.calls) == 1
    phase, failure, diff = state.calls[0]
    assert (phase, failure) == ("coder", "SEARCH matched 0 times")
    assert "-x = 1" in diff and "+x = 2" in diff and "a/src/calc.py" in diff


def test_first_ok_no_retry(repo):
    state, asked = run_retry(repo, VALID, "unused")
    assert asked == [] and state.calls == []


def test_retry_fails_halts(repo):
    with pytest.raises(Halt) as ei:
        run_retry(repo, sr("src/calc.py", "q", "r"), sr("src/calc.py", "q", "r"))
    assert (ei.value.status, ei.value.detail) == ("FAILED_PATCH", "src/calc.py")
    assert (repo / "src/calc.py").read_bytes() == CALC


def test_retry_no_block_twice_detail(repo):
    with pytest.raises(Halt) as ei:
        run_retry(repo, "no", "still no")
    assert (ei.value.status, ei.value.detail) == ("FAILED_PATCH", "no parsable block")


def test_ask_again_exception_propagates(repo):
    halt = Halt("BUDGET_EXCEEDED", "coder")
    with pytest.raises(Halt) as ei:
        run_retry(repo, "no", halt)
    assert ei.value is halt


def test_orphan_block_ignored():
    """TC-37 a SEARCH block with no path line is noise; a later block still parses."""
    text = "Here is a change:\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n\n" + sr("src/calc.py", "x = 1", "x = 2")
    blocks = parse_blocks(text)
    assert [(b.path, b.search) for b in blocks] == [("src/calc.py", "x = 1")]


def test_prose_fence_ignored():
    """TC-38 a fenced sample after prose is not a new-file block."""
    with pytest.raises(PatchRejected) as ei:
        parse_blocks("Example code:\n```\nx = 1\n```\n")
    assert ei.value.reason == "no parsable block"


def test_wrapper_fence_missing_close_accepted():
    """TC-38 a wrapper fence without a closing fence is accepted."""
    blocks = parse_blocks("src/calc.py\n```\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n")
    assert len(blocks) == 1 and blocks[0].search == "x = 1"


def test_backslash_and_dot_path_normalised():
    """TC-36 path with backslashes and leading ./ is normalised."""
    blocks = parse_blocks(sr(".\\src\\calc.py", "x = 1", "x = 2"))
    assert blocks[0].path == "src/calc.py"


def test_empty_new_file(repo):
    """TC-38 an empty fenced body creates an empty file."""
    apply(repo, parse_blocks("src/e.py\n```\n```\n"), set(), {"src/e.py"})
    assert (repo / "src/e.py").read_bytes() == b""


def test_retry_with_real_runstate(repo):
    """TC-37 retry is recorded in a real RunState."""
    from code_runner.state import RunState

    state = RunState(repo)
    apply_with_retry(repo, state, "coder", "no", EDITABLE, set(), lambda e: sr("src/calc.py", "x = 1", "x = 2"))
    (entry,) = RunState(repo).load()["retries"]
    assert (entry["phase"], entry["failure"]) == ("coder", "no parsable block")
    assert "+x = 2" in entry["diff"]


def test_retry_new_file_diff(repo):
    state, _ = run_retry(repo, "no", new("src/n.py", "a\n"), new_ok={"src/n.py"})
    diff = state.calls[0][2]
    assert "/dev/null" in diff and "b/src/n.py" in diff
