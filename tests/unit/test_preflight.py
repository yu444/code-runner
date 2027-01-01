import os
import subprocess

import litellm
import pytest

from code_runner import cli, halt, pipeline, preflight
from code_runner.cli import parse_args
from code_runner.halt import PreconditionError
from tests.support.repo_factory import make_repo

ENV_KEYS = ("PLANNER_MODEL", "CODER_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE")
GOOD_ENV = ("OPENAI_API_KEY=sk-fake\nOPENAI_API_BASE=http://127.0.0.1:9/v1\n"
            "PLANNER_MODEL=openai/fake-planner\nCODER_MODEL=openai/fake-coder\n")
FULL_CFG = {"server_start_cmd": 'server_start_cmd = "x"', "health_url": 'health_url = "http://127.0.0.1:1/"',
            "port": "port = 8123"}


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
    for k in list(os.environ):
        if k.upper().startswith(("ANTHROPIC_", "OPENAI_", "AZURE_", "GEMINI_", "GOOGLE_", "LITELLM_")):
            monkeypatch.delenv(k)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = make_repo(tmp_path / "repo")
    monkeypatch.chdir(r)
    return r


def commit(repo, msg="change"):
    git(repo, "add", "-A")
    git(repo, "commit", "-m", msg)


def set_env(repo, drop=(), extra=""):
    lines = [ln for ln in GOOD_ENV.splitlines() if ln.split("=")[0] not in drop]
    write(repo / ".env", "\n".join(lines) + "\n" + extra)


def fail(args_list, repo):
    with pytest.raises(PreconditionError) as e:
        preflight.check(parse_args(args_list), repo)
    return e.value.message


P = ["run", "--prompt", "x", "--skip-uat"]


def test_ok_spec(repo, tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text("do it", encoding="utf-8")
    exclude = (repo / ".git" / "info" / "exclude").read_bytes()
    assert preflight.check(parse_args(["run", "--spec", str(spec), "--skip-uat"]), repo) is None
    assert not (repo / ".agent_run").exists()
    assert git(repo, "status", "--porcelain") == ""
    assert (repo / ".git" / "info" / "exclude").read_bytes() == exclude


def test_ok_prompt(repo):
    assert preflight.check(parse_args(["run", "--prompt", "fix add", "--skip-uat"]), repo) is None


def test_spec_missing(repo, tmp_path):
    s = str(tmp_path / "nope.md")
    assert fail(["run", "--spec", s, "--skip-uat"], repo) == f"spec file not found: {s}"


def test_spec_is_folder(repo, tmp_path):
    d = tmp_path / "folder"
    d.mkdir()
    assert fail(["run", "--spec", str(d), "--skip-uat"], repo).startswith("cannot read spec file:")


def test_not_git_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    d = tmp_path / "plain"
    write(d / ".env", GOOD_ENV)
    assert fail(P, d).startswith("not a git repository")


def test_env_missing(repo):
    (repo / ".env").unlink()
    assert fail(P, repo) == ".env file is missing"


def test_env_not_ignored(repo):
    write(repo / ".gitignore", "")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-m", "empty ignore")
    assert fail(P, repo) == ".env is not git-ignored"


def test_env_tracked(repo):
    git(repo, "add", "-f", ".env")
    git(repo, "commit", "-m", "track env")
    assert fail(P, repo) == ".env is not git-ignored"


def test_dirty_modified(repo):
    write(repo / "src" / "calc.py", "x = 1\n")
    assert fail(P, repo).startswith("working tree is dirty")


def test_dirty_untracked(repo):
    write(repo / "notes.txt", "n\n")
    assert fail(P, repo).startswith("working tree is dirty")


def test_agent_run_not_dirty(repo):
    write(repo / ".agent_run" / "x.txt", "x")
    preflight.check(parse_args(P), repo)


def test_planner_model_missing(repo):
    set_env(repo, drop=("PLANNER_MODEL",))
    assert fail(P, repo) == "PLANNER_MODEL is missing in .env"


def test_planner_model_blank(repo):
    set_env(repo, drop=("PLANNER_MODEL",), extra="PLANNER_MODEL=   \n")
    assert fail(P, repo) == "PLANNER_MODEL is missing in .env"


def test_coder_model_missing(repo):
    set_env(repo, drop=("CODER_MODEL",))
    assert fail(P, repo) == "CODER_MODEL is missing in .env"


def test_api_key_missing(repo):
    set_env(repo, drop=("OPENAI_API_KEY",))
    assert fail(P, repo) == "API key missing: OPENAI_API_KEY (needed by openai/fake-planner)"


def test_coder_api_key_missing(repo, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    set_env(repo, drop=("CODER_MODEL",), extra="CODER_MODEL=anthropic/fake-coder\n")
    assert fail(P, repo) == "API key missing: ANTHROPIC_API_KEY (needed by anthropic/fake-coder)"


def test_api_key_order_planner_first(repo, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    set_env(repo, drop=("CODER_MODEL", "OPENAI_API_KEY"), extra="CODER_MODEL=anthropic/fake-coder\n")
    assert fail(P, repo) == "API key missing: OPENAI_API_KEY (needed by openai/fake-planner)"


def test_env_value_from_environment_wins(repo, monkeypatch):
    set_env(repo, drop=("OPENAI_API_KEY",))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    preflight.check(parse_args(P), repo)


def test_config_invalid_toml(repo):
    write(repo / ".agent" / "config.toml", "port = \n")
    commit(repo)
    assert fail(P, repo).startswith("invalid .agent/config.toml")


def test_config_bad_type(repo):
    write(repo / ".agent" / "config.toml", 'port = "x"\n')
    commit(repo)
    assert fail(P, repo).startswith("invalid .agent/config.toml")


def test_uat_keys_missing_no_config(repo):
    msg = fail(["run", "--prompt", "x"], repo)
    assert msg.startswith("missing in .agent/config.toml: server_start_cmd, health_url, port")


@pytest.mark.parametrize("key", list(FULL_CFG))
def test_uat_key_missing_each(repo, key):
    write(repo / ".agent" / "config.toml", "\n".join(v for k, v in FULL_CFG.items() if k != key) + "\n")
    commit(repo)
    msg = fail(["run", "--prompt", "x"], repo)
    assert msg == f"missing in .agent/config.toml: {key} (or use --skip-uat)"


def test_uat_keys_missing_skip_uat(repo):
    preflight.check(parse_args(P), repo)


def test_no_runner(repo):
    git(repo, "rm", "-q", "requirements.txt")
    git(repo, "commit", "-m", "no runner")
    assert fail(P, repo).startswith("no test runner detected")


def test_order_spec_before_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    d = tmp_path / "plain"
    d.mkdir()
    assert fail(["run", "--spec", str(tmp_path / "nope.md"), "--skip-uat"], d).startswith("spec file not found")


def test_order_repo_before_env(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    d = tmp_path / "plain"
    d.mkdir()
    assert fail(P, d).startswith("not a git repository")


def _dirty(repo):
    write(repo / "notes.txt", "n\n")


def _no_model(repo):
    set_env(repo, drop=("PLANNER_MODEL",))


def _no_key(repo):
    set_env(repo, drop=("OPENAI_API_KEY",))


def _bad_cfg(repo):
    write(repo / ".agent" / "config.toml", "port = \n")
    commit(repo)


def _no_runner(repo):
    git(repo, "rm", "-q", "requirements.txt")
    git(repo, "commit", "-m", "no runner")


def _env_missing(repo):
    (repo / ".env").unlink()


def _env_tracked(repo):
    git(repo, "add", "-f", ".env")
    git(repo, "commit", "-m", "track env")


def _no_coder(repo):
    set_env(repo, drop=("CODER_MODEL",))


FAILING = [_dirty, _no_model, _no_key, _bad_cfg, _no_runner, _env_missing, _env_tracked, _no_coder]


@pytest.mark.parametrize(("setup", "argv", "message"), [
    (_bad_cfg, P, "invalid .agent/config.toml"),
    (None, ["run", "--prompt", "x"], "missing in .agent/config.toml: server_start_cmd, health_url, port"),
    (_no_runner, P, "no test runner detected"),
], ids=["config", "uat_keys", "runner"])
def test_config_errors_before_key_error(repo, setup, argv, message):
    _no_key(repo)
    if setup:
        setup(repo)
    assert fail(argv, repo).startswith(message)


def test_check_no_provider_noise(repo, monkeypatch, capsys):
    monkeypatch.setattr(litellm, "suppress_debug_info", False)
    set_env(repo, drop=("PLANNER_MODEL", "CODER_MODEL"), extra="PLANNER_MODEL=nosuchmodel\nCODER_MODEL=nosuchmodel\n")
    capsys.readouterr()
    assert preflight.check(parse_args(P), repo) is None
    assert capsys.readouterr().out == ""
    assert litellm.suppress_debug_info is True


@pytest.mark.parametrize("setup", FAILING)
def test_message_single_line_no_secret(repo, setup):
    setup(repo)
    msg = fail(P, repo)
    assert "\n" not in msg
    assert "sk-fake" not in msg
    assert "127.0.0.1:9" not in msg


@pytest.mark.parametrize("setup", [_dirty, _no_model, _no_key, _bad_cfg, _no_runner])
def test_writes_nothing(repo, setup):
    setup(repo)
    branches = git(repo, "branch", "--list")
    log = git(repo, "log", "--all", "--oneline")
    exclude = (repo / ".git" / "info" / "exclude").read_bytes()
    fail(P, repo)
    assert not (repo / ".agent_run").exists()
    assert git(repo, "branch", "--list") == branches
    assert git(repo, "log", "--all", "--oneline") == log
    assert (repo / ".git" / "info" / "exclude").read_bytes() == exclude
    assert not (repo / ".agent" / "pitfalls.md").exists()


def test_litellm_not_imported_at_module_top():
    with open(preflight.__file__, encoding="utf-8") as f:
        src = f.read()
    assert not any(ln.startswith(("import litellm", "from litellm")) for ln in src.splitlines())


def test_prompt_ignores_spec_checks(repo):
    assert preflight.check(parse_args(P), repo) is None


def test_env_not_ignored_wins_over_other_dirt(repo):
    write(repo / ".gitignore", "")
    commit(repo)
    write(repo / "notes.txt", "x")
    assert fail(P, repo) == ".env is not git-ignored"


UAT = "tests/uat/test_a.py"
UAT_B = "tests/uat/test_b.py"
UAT_WIN = UAT.replace("/", "\\")


@pytest.fixture
def prepo(repo):
    """`repo` with two committed files under tests/uat/."""
    for name in (UAT, UAT_B):
        write(repo / name, "def test_x():\n    pass\n")
    commit(repo)
    return repo


def prompt(text):
    return ["run", "--prompt", text, "--skip-uat"]


def only_msg(paths):
    return (f"the task names only {paths}, which code-runner never edits; "
            "if other code must change so that it passes, name that file in the task too")


@pytest.mark.parametrize("form", [
    UAT, UAT_WIN, f'"{UAT}"', f"'{UAT}'", f"`{UAT}`", f"({UAT})", f"[x]({UAT})", f"{UAT}::test_x",
    f"{UAT}::test_x[a-b]", f'"{UAT}::test_x"', f"{UAT}:12", f"{UAT}:", f"{UAT}.", f"{UAT},", f"./{UAT}",
])
def test_protected_only_forms(prepo, form):
    assert fail(prompt(f"make {form} pass"), prepo) == only_msg(UAT)


@pytest.mark.parametrize("quote", ["", '"'], ids=["plain", "quoted"])
def test_protected_only_absolute(prepo, quote):
    assert fail(prompt(f"make {quote}{prepo / UAT}{quote} pass"), prepo) == only_msg(UAT)


def test_protected_only_list(prepo):
    text = f"fix {UAT_B} and {UAT} and " + UAT_B.replace("/", "\\") + " and requirements.txt"
    assert fail(prompt(text), prepo) == only_msg(f"{UAT_B}, {UAT}, requirements.txt")


@pytest.mark.parametrize("name", ["requirements.txt", "requirements.txt:", ".agent/config.toml", ".git/config"])
def test_protected_only_kinds(prepo, name):
    if name.startswith(".agent"):
        write(prepo / name, "port = 8123\n")
        commit(prepo)
    assert fail(prompt(f"fix {name} now"), prepo) == only_msg(name.rstrip(":"))


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_protected_only_spec(prepo, tmp_path, encoding):
    spec = tmp_path / "spec.md"
    spec.write_text(f"{UAT} must pass\n", encoding=encoding)
    assert fail(["run", "--spec", str(spec), "--skip-uat"], prepo) == only_msg(UAT)


def test_spec_invalid_utf8_goes_on(repo, tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_bytes(b"\xff\xfe fix add")
    assert preflight.check(parse_args(["run", "--spec", str(spec), "--skip-uat"]), repo) is None


@pytest.mark.parametrize("text", [
    f"fix {UAT} and src/calc.py", f"fix {UAT} and src\\calc.py", f"fix {UAT} and src/calc.py:3",
    f"fix {UAT} and src/calc.py.", f'fix {UAT} and "src/calc.py"', f"fix {UAT} and tests/uat/../../src/calc.py",
    f"fix src/calc.py and {UAT}", f"fix {UAT},src/calc.py",
])
def test_protected_and_editable_goes_on(prepo, text):
    assert preflight.check(parse_args(prompt(text)), prepo) is None


def test_protected_and_bracket_path_goes_on(prepo):
    write(prepo / "app" / "[id]" / "page.tsx", "x\n")
    commit(prepo)
    assert preflight.check(parse_args(prompt(f"fix {UAT} and app/[id]/page.tsx")), prepo) is None


def test_protected_and_outside_file_goes_on(prepo, tmp_path):
    write(tmp_path / "out.py", "x = 1\n")
    assert preflight.check(parse_args(prompt(f"fix {UAT} and ../out.py")), prepo) is None


@pytest.mark.parametrize("text", ["fix .env", f"fix {UAT} and .env"])
def test_ignored_file_goes_on(prepo, text):
    assert (prepo / ".env").is_file()
    assert preflight.check(parse_args(prompt(text)), prepo) is None


def test_protected_only_on_agent_branch(prepo, monkeypatch, capsys):
    git(prepo, "checkout", "-q", "-b", "agent/task-old")
    monkeypatch.setattr(pipeline, "run", lambda *a: pytest.fail("pipeline.run was called"))
    monkeypatch.setattr(halt, "install_interrupt_handler", lambda: None)
    capsys.readouterr()
    assert cli.main(prompt(f"fix {UAT}")) == 2
    out, err = capsys.readouterr()
    assert err == f"error: {only_msg(UAT)}\n"
    assert out == ""


@pytest.mark.parametrize("text", ["fix add", "tests/uat/", "tests/uat/none.py", "test_a.py", "fix a\0b.py", "a" * 5000, ""],
                         ids=["no_path", "folder", "missing", "bare_name", "null", "long", "empty"])
def test_no_existing_file_goes_on(prepo, text):
    assert preflight.check(parse_args(prompt(text)), prepo) is None


@pytest.mark.parametrize("other", ["src/nope.py", "src/", "https://example.invalid/src/calc.py"],
                         ids=["missing", "folder", "url"])
def test_protected_and_not_a_file_is_refused(prepo, other):
    assert fail(prompt(f"fix {UAT} and {other}"), prepo) == only_msg(UAT)


def test_protected_only_comma_list(prepo):
    assert fail(prompt(f"fix {UAT},{UAT_B}"), prepo) == only_msg(f"{UAT}, {UAT_B}")


def test_protected_only_multiline_prompt(prepo):
    assert fail(prompt(f"fix these:\n- {UAT}\n\t- {UAT_B}\n"), prepo) == only_msg(f"{UAT}, {UAT_B}")


def test_spec_protected_and_editable_goes_on(prepo, tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text(f"# Task\n\n{UAT} must pass.\nChange `src/calc.py`.\n", encoding="utf-8")
    assert preflight.check(parse_args(["run", "--spec", str(spec), "--skip-uat"]), prepo) is None


def test_protected_only_after_uat_keys_error(prepo):
    assert fail(["run", "--prompt", f"fix {UAT}"], prepo).startswith("missing in .agent/config.toml:")


def test_url_is_not_looked_up(tmp_path, monkeypatch):
    seen = []

    def isfile(path):
        seen.append(str(path).replace("\\", "/"))
        return False

    with monkeypatch.context() as m:
        m.setattr(preflight.os.path, "isfile", isfile)
        result = preflight._protected_only(r"see https://example.invalid/a.py and \\srv.invalid\s\a.py", tmp_path)
    assert result == []
    assert seen
    assert [p for p in seen if p.startswith("//")] == []


@pytest.mark.parametrize(("setup", "message"), [
    (_dirty, "working tree is dirty"),
    (_no_model, "PLANNER_MODEL is missing in .env"),
    (_bad_cfg, "invalid .agent/config.toml"),
    (_no_runner, "no test runner detected"),
], ids=["dirty", "no_model", "bad_cfg", "no_runner"])
def test_protected_only_after_config_errors(prepo, setup, message):
    setup(prepo)
    assert fail(prompt(f"fix {UAT}"), prepo).startswith(message)


def test_protected_only_before_key_error(prepo):
    _no_key(prepo)
    assert fail(prompt(f"fix {UAT}"), prepo) == only_msg(UAT)


def test_protected_only_writes_nothing(prepo):
    branches = git(prepo, "branch", "--list")
    log = git(prepo, "log", "--all", "--oneline")
    exclude = (prepo / ".git" / "info" / "exclude").read_bytes()
    assert fail(prompt(f"fix {UAT}"), prepo) == only_msg(UAT)
    assert not (prepo / ".agent_run").exists()
    assert git(prepo, "branch", "--list") == branches
    assert git(prepo, "log", "--all", "--oneline") == log
    assert (prepo / ".git" / "info" / "exclude").read_bytes() == exclude
    assert not (prepo / ".agent" / "pitfalls.md").exists()


@pytest.fixture
def srepo(tmp_path, monkeypatch):
    """A repository below a folder whose name has spaces, with one file under tests/uat/."""
    r = make_repo(tmp_path / "dir with space" / "repo")
    monkeypatch.chdir(r)
    write(r / UAT, "def test_x():\n    pass\n")
    commit(r)
    return r


def slashes(path, style):
    text = str(path)
    if style == "forward":
        return text.replace("\\", "/")
    if style == "mixed":  # the root as the system writes it, the part below it with "/"
        return f"{path.parents[2]}/{path.parent.parent.name}/{path.parent.name}/{path.name}"
    return text


@pytest.mark.parametrize("style", ["native", "forward", "mixed"])
@pytest.mark.parametrize("form", [
    "{}", '"{}"', "'{}'", "`{}`", "({})", "[x]({})", "{}::test_x", '"{}::test_x"', "{}:12", "{},", "{}.", "{}:", "{};",
])
def test_protected_only_space_path(srepo, form, style):
    path = form.format(slashes(srepo / UAT, style))
    assert fail(prompt(f"make {path} pass"), srepo) == only_msg(UAT)


@pytest.mark.parametrize("quote", ["", '"', "'"], ids=["plain", "double", "single"])
@pytest.mark.parametrize("text", [
    "fix {q}{uat}{q} and {q}{src}{q}", "fix {q}{src}{q} and {q}{uat}{q}",
    "fix {uat_rel} and {q}{src}{q}", "fix {q}{uat}{q} and src/calc.py",
], ids=["full_full", "source_first", "rel_full", "full_rel"])
def test_protected_and_editable_space_path_goes_on(srepo, text, quote):
    text = text.format(q=quote, uat=srepo / UAT, src=srepo / "src" / "calc.py", uat_rel=UAT)
    assert preflight.check(parse_args(prompt(text)), srepo) is None
