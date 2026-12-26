import re
import subprocess
from pathlib import Path

import tree_sitter_language_pack

from code_runner import repomap
from code_runner.config import load_ignore


def _repo(tmp_path, files, untracked=None):
    root = tmp_path / "repo"
    root.mkdir()
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A", "-f"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init"],
                   cwd=root, check=True)
    for rel, text in (untracked or {}).items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


CALC = "class Calc:\n    def add(self, a, b):\n        return a + BODYMARK\n\n\ndef helper(x: int) -> int:\n    return x\n"


def _build(root, scope=None):
    return repomap.build(root, scope, load_ignore(root))


def test_tc21_signatures_no_bodies(tmp_path):
    """TC-21 repo map signatures."""
    root = _repo(tmp_path, {"src/calc.py": CALC, "tests/unit/test_calc.py": "def test_add():\n    assert 1\n",
                            "node_modules/x.js": "function z() {}\n"},
                 untracked={"src/untracked.py": "def u():\n    pass\n"})
    m = _build(root)
    for s in ("src/calc.py", "class Calc", "def add(self, a, b):", "def helper(x: int) -> int:",
              "tests/unit/test_calc.py", "def test_add():"):
        assert s in m, s
    for s in ("BODYMARK", "return", "node_modules", "untracked"):
        assert s not in m, s


def test_tc22_scope_whole_segment(tmp_path):
    """TC-22 scope whole segment."""
    root = _repo(tmp_path, {"src/module/a.py": "x = 1\n", "src/module2/a.py": "y = 1\n"})
    results = {_build(root, s) for s in ("src/module", "src/module/", "src\\module")}
    assert len(results) == 1
    m = results.pop()
    assert "src/module/a.py" in m
    assert "src/module2/a.py" not in m


def test_agentignore_excluded(tmp_path):
    root = _repo(tmp_path, {".agentignore": "legacy/\n", "legacy/old.py": "a = 1\n", "secrets.json": "{}",
                            "keys/server.pem": "x", ".env": "K=V\n", "src/ok.py": "b = 1\n"})
    m = _build(root)
    assert "src/ok.py" in m
    for s in ("legacy/old.py", "secrets.json", "server.pem", ".env"):
        assert s not in m, s


def test_indentation_and_multiline_signature(tmp_path):
    root = _repo(tmp_path, {"src/calc.py": CALC + "\n\ndef g(a,\n      b=2):\n    return a\n"})
    lines = _build(root).splitlines()
    assert "  def g(a, b=2):" in lines
    assert "    def add(self, a, b):" in lines


def test_csharp_and_typescript(tmp_path):
    root = _repo(tmp_path, {
        "src/C.cs": "public class C { public int M(int a) { return a; } }\n",
        "src/h.ts": "function h(x: number): number { return x; }\n",
    })
    lines = [ln.strip() for ln in _build(root).splitlines()]
    assert "public class C" in lines
    assert "public int M(int a)" in lines
    assert "function h(x: number): number" in lines


def test_non_code_file_path_only(tmp_path):
    root = _repo(tmp_path, {"README.md": "# hi\n", "notes.txt": "def x():\n"})
    assert _build(root) == "README.md\nnotes.txt\n"


def test_parser_failure_keeps_path(tmp_path, monkeypatch):
    root = _repo(tmp_path, {"src/calc.py": CALC})

    def boom(*a, **k):
        raise RuntimeError("no parser")

    monkeypatch.setattr(tree_sitter_language_pack, "process", boom)
    assert _build(root) == "src/calc.py\n"


def test_deleted_tracked_file_skipped(tmp_path):
    root = _repo(tmp_path, {"src/gone.py": "a = 1\n", "src/keep.py": "b = 1\n"})
    (root / "src" / "gone.py").unlink()
    m = _build(root)
    assert "gone" not in m
    assert "src/keep.py" in m


def test_empty_scope_values():
    for s in (None, "", "."):
        assert repomap.in_scope("a/b.py", s)
    assert not repomap.in_scope("src/module2/a.py", "src/module")
    assert repomap.in_scope("src/module", "src/module")


def test_tc32_tree_sitter_pinned():
    """TC-32 pinned."""
    req = Path(__file__).parents[2] / "requirements.txt"
    lines = req.read_text(encoding="utf-8").splitlines()
    assert any(re.match(r"^tree-sitter-language-pack==\S+$", ln.strip()) for ln in lines)
