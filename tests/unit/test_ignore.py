from code_runner.config import IgnoreRules, load_ignore


def test_defaults_apply_without_agentignore(tmp_path):
    rules = load_ignore(tmp_path)
    for p in (".env", ".env.local", "a/server.pem", "keys/x.key", "secrets.json", "node_modules/x.js",
              "web/node_modules/y.js", ".venv/lib/z.py", "bin/a.dll", "src/obj/b.o"):
        assert rules.match(p), p
    for p in ("src/calc.py", "binary.py", "objects/x.py", "README.md"):
        assert not rules.match(p), p


def test_agentignore_adds_dir(tmp_path):
    (tmp_path / ".agentignore").write_text("legacy/\n", encoding="utf-8")
    rules = load_ignore(tmp_path)
    assert rules.match("legacy/old.py")
    assert not rules.match("src/legacy.py")


def test_comments_blank_and_bom(tmp_path):
    (tmp_path / ".agentignore").write_text("# comment\n\n*.log\n", encoding="utf-8-sig")
    rules = load_ignore(tmp_path)
    assert rules.match("a.log")
    assert not rules.match("# comment")


def test_negation_last_rule_wins():
    rules = IgnoreRules(["*.log", "!keep.log"])
    assert rules.match("x.log")
    assert not rules.match("keep.log")


def test_anchored_pattern():
    rules = IgnoreRules(["/build"])
    assert rules.match("build/x")
    assert not rules.match("src/build/x")
    rules = IgnoreRules(["docs/*.md"])
    assert rules.match("docs/a.md")
    assert not rules.match("docs/sub/a.md")


def test_double_star():
    rules = IgnoreRules(["**/gen/*.py"])
    assert rules.match("gen/a.py")
    assert rules.match("x/y/gen/a.py")
    assert IgnoreRules(["logs/**"]).match("logs/a/b.txt")


def test_dir_only_does_not_match_file():
    rules = IgnoreRules(["out/"])
    assert not rules.match("out")
    assert rules.match("out/a")


def test_question_mark_and_class():
    rules = IgnoreRules(["file?.txt"])
    assert rules.match("file1.txt")
    assert not rules.match("file10.txt")
    rules = IgnoreRules(["[ab].py"])
    assert rules.match("a.py")
    assert not rules.match("c.py")


def test_backslash_path_and_escape(tmp_path):
    assert load_ignore(tmp_path).match("node_modules\\x.js")
    assert IgnoreRules(["\\#lit"]).match("#lit")
