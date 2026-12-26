import os
import re
import subprocess

import pytest

from code_runner import gitops
from code_runner.gitops import GitError
from code_runner.halt import Halt

ENV = {**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}


def git(repo, *args, check=True):
    return subprocess.run(["git", *args], cwd=repo, env=ENV, capture_output=True, text=True,
                          encoding="utf-8", check=check)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-b", "main")
    git(r, "config", "user.name", "Test User")
    git(r, "config", "user.email", "test@example.com")
    git(r, "config", "core.autocrlf", "false")
    write(r / "a.py", "a = 1\n")
    git(r, "add", "-A")
    git(r, "commit", "-m", "init")
    return r


def failing_hook(repo):
    hook = repo / ".git" / "hooks" / "pre-commit"
    write(hook, "#!/bin/sh\nexit 1\n")
    os.chmod(hook, 0o755)


def subject(repo):
    return git(repo, "log", "-1", "--format=%s").stdout.strip()


def test_is_git_repo_true_false(repo, tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert gitops.is_git_repo(repo) is True
    assert gitops.is_git_repo(plain) is False
    assert gitops.is_git_repo(tmp_path / "missing") is False


def test_status_dirty(repo):
    assert gitops.status_dirty(repo) is False
    write(repo / "a.py", "a = 2\n")
    assert gitops.status_dirty(repo) is True
    git(repo, "checkout", "--", "a.py")
    write(repo / "new.py", "x\n")
    assert gitops.status_dirty(repo) is True


def test_current_branch_and_head_sha(repo):
    assert gitops.current_branch(repo) == "main"
    sha = gitops.head_sha(repo)
    assert re.fullmatch(r"[0-9a-f]{40}", sha)
    assert sha == git(repo, "rev-parse", "HEAD").stdout.strip()


def test_tracked_files_posix_and_spaces(repo):
    write(repo / "sub dir" / "b.py", "b\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "b")
    write(repo / "c.py", "c\n")
    assert set(gitops.tracked_files(repo)) == {"a.py", "sub dir/b.py"}


def test_is_ignored(repo):
    write(repo / ".gitignore", "*.log\n")
    write(repo / "x.log", "x\n")
    write(repo / "x.py", "x\n")
    assert gitops.is_ignored(repo, "x.log") is True
    assert gitops.is_ignored(repo, "x.py") is False


def test_create_branch_and_checkout(repo):
    gitops.create_branch(repo, "agent/task-1")
    assert gitops.current_branch(repo) == "agent/task-1"
    gitops.checkout(repo, "main")
    assert gitops.current_branch(repo) == "main"


def test_checkpoint_commits_with_no_verify(repo):
    failing_hook(repo)
    before = gitops.head_sha(repo)
    write(repo / "a.py", "a = 3\n")
    assert gitops.checkpoint(repo, "wip: one") is True
    assert gitops.head_sha(repo) != before
    assert subject(repo) == "wip: one"


def test_checkpoint_nothing_to_commit(repo):
    before = gitops.head_sha(repo)
    assert gitops.checkpoint(repo, "wip") is False
    assert gitops.head_sha(repo) == before


def test_squash_one_commit_on_base(repo):
    base = gitops.head_sha(repo)
    write(repo / "a.py", "a = 10\n")
    gitops.checkpoint(repo, "wip 1")
    write(repo / "b.py", "b\n")
    gitops.checkpoint(repo, "wip 2")
    write(repo / "c.py", "c\n")
    gitops.squash(repo, base, "feat: x")
    assert git(repo, "rev-parse", "HEAD~1").stdout.strip() == base
    assert subject(repo) == "feat: x"
    assert "c.py" in gitops.tracked_files(repo)
    assert gitops.status_dirty(repo) is False


def test_squash_hook_failure_halts_and_stays_staged(repo):
    base = gitops.head_sha(repo)
    write(repo / "a.py", "a = 11\n")
    gitops.checkpoint(repo, "wip")
    failing_hook(repo)
    with pytest.raises(Halt) as ei:
        gitops.squash(repo, base, "feat: x")
    assert ei.value.status == "FAILED_COMMIT_HOOK"
    assert ei.value.detail == "feat: x"
    assert git(repo, "diff", "--cached", "--quiet", check=False).returncode == 1
    assert gitops.head_sha(repo) == base


def test_squash_nothing_to_commit(repo):
    base = gitops.head_sha(repo)
    gitops.squash(repo, base, "feat: x")
    assert gitops.head_sha(repo) == base


def test_reset_hard_and_clean(repo):
    write(repo / ".gitignore", "*.log\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "ignore")
    base = gitops.head_sha(repo)
    write(repo / "a.py", "changed\n")
    gitops.checkpoint(repo, "wip")
    write(repo / "a.py", "changed again\n")
    write(repo / "untracked.py", "u\n")
    write(repo / "keep.log", "k\n")
    gitops.reset_hard_and_clean(repo, base)
    assert gitops.head_sha(repo) == base
    assert (repo / "a.py").read_text("utf-8") == "a = 1\n"
    assert not (repo / "untracked.py").exists()
    assert (repo / "keep.log").exists()


def test_delete_branch_existing_and_missing(repo):
    git(repo, "branch", "agent/x")
    gitops.delete_branch(repo, "agent/x")
    assert git(repo, "rev-parse", "--verify", "--quiet", "refs/heads/agent/x", check=False).returncode != 0
    gitops.delete_branch(repo, "agent/x")


def test_ensure_excluded_idempotent(repo):
    path = repo / ".git" / "info" / "exclude"
    write(path, "# existing\n*.bak\n")
    gitops.ensure_excluded(repo)
    gitops.ensure_excluded(repo)
    lines = path.read_text("utf-8").splitlines()
    assert lines.count(".agent_run/") == 1
    assert "# existing" in lines and "*.bak" in lines


def test_ensure_excluded_no_trailing_newline(repo):
    path = repo / ".git" / "info" / "exclude"
    write(path, "*.bak")
    gitops.ensure_excluded(repo)
    assert path.read_text("utf-8").splitlines() == ["*.bak", ".agent_run/"]


def test_ensure_excluded_in_worktree(repo, tmp_path):
    wt = tmp_path / "wt"
    git(repo, "worktree", "add", "-b", "wtb", str(wt))
    gitops.ensure_excluded(wt)
    rel = git(wt, "rev-parse", "--git-path", "info/exclude").stdout.strip()
    path = wt / rel
    assert ".agent_run/" in path.read_text("utf-8").splitlines()
    write(wt / ".agent_run" / "x", "x\n")
    assert gitops.is_ignored(wt, ".agent_run/x") is True


def test_git_error_on_failure(repo):
    with pytest.raises(GitError) as ei:
        gitops.checkout(repo, "no-such-branch")
    msg = str(ei.value)
    assert "checkout" in msg
    assert re.search(r"exit \d+", msg)


def test_message_with_quotes_and_spaces(repo):
    write(repo / "a.py", "a = 99\n")
    msg = 'wip: "a b" $x'
    assert gitops.checkpoint(repo, msg) is True
    assert subject(repo) == msg


def test_status_dirty_ignores_agent_run(repo):
    write(repo / ".agent_run" / "run_meta.json", "{}")
    assert gitops.status_dirty(repo) is False
    write(repo / "x.py", "x = 1\n")
    assert gitops.status_dirty(repo) is True


def test_status_dirty_agent_run_lookalike_counts(repo):
    write(repo / ".agent_runner.txt", "x")
    assert gitops.status_dirty(repo) is True


def test_status_dirty_quoted_path_counts(repo):
    write(repo / "a b é.txt", "x")
    assert gitops.status_dirty(repo) is True


def test_changed_files(repo):
    base = gitops.head_sha(repo)
    assert gitops.changed_files(repo, base) == []
    write(repo / "a.py", "a = 2\n")
    write(repo / "b" / "c.txt", "c\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "change")
    assert sorted(gitops.changed_files(repo, base)) == ["a.py", "b/c.txt"]


# ---- T28 ----

def test_hidden_now_lists_files_and_folders(repo):
    gitops.ensure_excluded(repo)
    write(repo / ".gitignore", ".env\nnode_modules/\n")
    for name in ("sub/.env", "node_modules/a.js", "ok.txt", ".agent_run/x"):
        write(repo / name, "x\n")
    assert sorted(gitops.hidden_now(repo)) == ["node_modules/", "sub/.env"]


def test_hidden_now_leaves_out_tracked_ignored_file(repo):
    write(repo / ".gitignore", ".env\n")
    write(repo / "sub" / ".env", "x\n")
    git(repo, "add", "-f", "sub/.env")
    git(repo, "commit", "-m", "forced")
    write(repo / "own" / ".env", "x\n")
    before = git(repo, "status", "--porcelain").stdout
    assert gitops.hidden_now(repo) == ["own/.env"]
    assert git(repo, "status", "--porcelain").stdout == before


def test_commit_tree_long_message(repo):
    message = "x" * 40000
    sha = gitops.commit_tree(repo, gitops.worktree_tree(repo), message)
    assert gitops.commit_message(repo, sha).strip() == message


def test_ignored_among(repo):
    write(repo / ".gitignore", "*.log\n")
    assert gitops.ignored_among(repo, ["sub/é x.log", "a.py"]) == {"sub/é x.log"}
    assert gitops.ignored_among(repo, ["a.py"]) == set()
    assert gitops.ignored_among(repo, []) == set()


def test_ignored_among_error(tmp_path):
    with pytest.raises(GitError):
        gitops.ignored_among(tmp_path, ["a.py"])


def test_diff_trees_paths(repo):
    old = gitops.worktree_tree(repo)
    write(repo / "a.py", "a = 2\n")
    write(repo / "b.py", "b = 1\n")
    new = gitops.worktree_tree(repo)
    one = gitops.diff_trees(repo, old, new, ["b.py"])
    assert "b/b.py" in one and "a.py" not in one
    assert gitops.diff_trees(repo, old, new, []) == ""
    both = gitops.diff_trees(repo, old, new)
    assert "b/a.py" in both and "b/b.py" in both


def test_diff_trees_over_100_paths(repo):
    old = gitops.worktree_tree(repo)
    names = [f"many/f{i:03}.txt" for i in range(101)]
    for name in names:
        write(repo / name, name + "\n")
    diff = gitops.diff_trees(repo, old, gitops.worktree_tree(repo), names)
    assert sum(line.startswith("diff --git ") for line in diff.splitlines()) == 101


# ---- T30: tracked files that match an ignore rule (DEF-6) ----

def tree_files(repo, tree):
    out = git(repo, "ls-tree", "-r", "-z", "--name-only", tree).stdout
    return {p for p in out.split("\0") if p}


def track_ignored(repo, *names):
    """Commit the rules `*.cfg` and `build/`, and each name with `git add -f`."""
    write(repo / ".gitignore", "*.cfg\nbuild/\n")
    git(repo, "add", ".gitignore")
    for name in names:
        write(repo / name, "one\n")
        git(repo, "add", "-f", name)
    git(repo, "commit", "-m", "tracked and ignored")


def test_worktree_tree_has_tracked_ignored_files(repo):
    names = {"app.cfg", "build/keep.txt", "é x.cfg"}
    track_ignored(repo, *names)
    write(repo / "app.cfg", "two\n")
    write(repo / "own.cfg", "own\n")
    write(repo / "build" / "x.o", "own\n")
    before = (repo / ".git" / "index").read_bytes()
    tree = gitops.worktree_tree(repo)
    assert tree_files(repo, tree) == names | {"a.py", ".gitignore"}
    assert git(repo, "show", f"{tree}:app.cfg").stdout == "two\n"
    assert (repo / ".git" / "index").read_bytes() == before


def test_worktree_tree_staged_only_ignored_file(repo):
    track_ignored(repo)
    write(repo / "app.cfg", "one\n")
    git(repo, "add", "-f", "app.cfg")
    assert "app.cfg" in tree_files(repo, gitops.worktree_tree(repo))


def test_worktree_tree_deleted_tracked_ignored_file(repo):
    track_ignored(repo, "app.cfg")
    (repo / "app.cfg").unlink()
    assert "app.cfg" not in tree_files(repo, gitops.worktree_tree(repo))


def test_worktree_tree_empty_index(tmp_path):
    git(tmp_path, "init", "-b", "main")
    write(tmp_path / "a.txt", "a\n")
    assert tree_files(tmp_path, gitops.worktree_tree(tmp_path)) == {"a.txt"}
    assert not (tmp_path / ".git" / "index").exists()


def test_worktree_tree_during_conflict(repo):
    track_ignored(repo, "app.cfg")
    git(repo, "checkout", "-b", "other")
    write(repo / "app.cfg", "other\n")
    git(repo, "commit", "-am", "other")
    git(repo, "checkout", "main")
    write(repo / "app.cfg", "main\n")
    git(repo, "commit", "-am", "main")
    assert git(repo, "merge", "other", check=False).returncode != 0
    assert "<<<<" in git(repo, "show", f"{gitops.worktree_tree(repo)}:app.cfg").stdout


def test_worktree_tree_assume_unchanged_edit(repo):
    git(repo, "update-index", "--assume-unchanged", "a.py")
    write(repo / "a.py", "a = 2\n")
    assert git(repo, "show", f"{gitops.worktree_tree(repo)}:a.py").stdout == "a = 2\n"


def test_worktree_tree_keeps_exec_mode(repo):
    git(repo, "update-index", "--chmod=+x", "a.py")
    git(repo, "commit", "-m", "exec")
    git(repo, "config", "core.fileMode", "false")
    assert gitops.name_status(repo, "HEAD", gitops.worktree_tree(repo)) == []


def test_worktree_tree_tracked_agent_run_left_out(repo):
    write(repo / ".agent_run" / "t.txt", "x\n")
    git(repo, "add", "-f", ".agent_run/t.txt")
    git(repo, "commit", "-m", "forced")
    assert tree_files(repo, gitops.worktree_tree(repo)) == {"a.py"}


def test_hidden_now_keeps_index(repo):
    before = (repo / ".git" / "index").read_bytes()
    os.utime(repo / "a.py", (1_000_000_000, 1_000_000_000))
    gitops.hidden_now(repo)
    assert (repo / ".git" / "index").read_bytes() == before


@pytest.mark.parametrize("change", ["edited", "deleted"])
def test_commit_paths_tracked_in_ignored_folder(repo, change):
    track_ignored(repo, "build/keep.txt")
    if change == "edited":
        write(repo / "build" / "keep.txt", "two\n")
    else:
        (repo / "build" / "keep.txt").unlink()
    assert gitops.commit_paths(repo, ["build/keep.txt"], "x")[0] is True
    letter = "M" if change == "edited" else "D"
    assert gitops.name_status(repo, "HEAD~1", "HEAD") == [(letter, "build/keep.txt")]
    assert git(repo, "status", "--porcelain").stdout == ""


def test_commit_paths_tracked_ignored_with_new_and_unknown(repo):
    """One list with a tracked file in an ignored folder, a new file, a force-added file and an unknown path."""
    track_ignored(repo, "build/keep.txt")
    write(repo / "build" / "keep.txt", "two\n")
    write(repo / "new.txt", "n\n")
    write(repo / "new.cfg", "n\n")
    git(repo, "add", "-f", "new.cfg")
    write(repo / "own.txt", "not in the list\n")
    assert gitops.commit_paths(repo, ["build/keep.txt", "gone.txt", "new.cfg", "new.txt"], "x")[0] is True
    assert sorted(gitops.name_status(repo, "HEAD~1", "HEAD")) == [
        ("A", "new.cfg"), ("A", "new.txt"), ("M", "build/keep.txt")]
    assert git(repo, "status", "--porcelain").stdout == "?? own.txt\n"


def test_hidden_file_next_to_tracked_one_in_ignored_folder(repo):
    track_ignored(repo, "build/keep.txt")
    write(repo / "build" / "x.o", "own\n")
    assert gitops.hidden_now(repo) == ["build/x.o"]
    assert "build/x.o" not in tree_files(repo, gitops.worktree_tree(repo))


def test_head_or_empty(repo, tmp_path):
    assert gitops.head_or_empty(repo) == gitops.head_sha(repo)
    new = tmp_path / "new"
    new.mkdir()
    git(new, "init")
    assert git(new, "ls-tree", gitops.head_or_empty(new)).stdout == ""


def test_head_or_empty_rev(repo):
    first = gitops.head_sha(repo)
    assert git(repo, "ls-tree", gitops.head_or_empty(repo, "HEAD~1")).stdout == ""
    write(repo / "a.py", "a = 2\n")
    git(repo, "commit", "-am", "second")
    assert gitops.head_or_empty(repo, "HEAD~1") == first
