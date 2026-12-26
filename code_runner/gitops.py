"""Thin git subprocess wrappers (HLD 4.2). Never uses a shell."""

import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

from code_runner.halt import Halt, shielded


class GitError(RuntimeError):
    """A git command exited non-zero."""


def _git(repo: Path, *args: str, check: bool = True,
         env: dict[str, str] | None = None, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    # Once a halt ignores Ctrl-C, its git commands must not be ended by it either (P-124).
    extra = shielded() if signal.getsignal(signal.SIGINT) is signal.SIG_IGN else {}
    proc = subprocess.run(
        ["git", *args], check=False, cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1", **(env or {})}, input=stdin, **extra,
    )
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}")
    return proc


def is_git_repo(repo: Path) -> bool:
    try:
        proc = _git(repo, "rev-parse", "--is-inside-work-tree", check=False)
    except OSError:
        return False
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def repo_root(path: Path) -> Path:
    return Path(_git(path, "rev-parse", "--show-toplevel").stdout.strip()).resolve()


def worktree_tree(repo: Path) -> str:
    """Tree sha of the working tree, built in a temporary index outside the repo (no side effects)."""
    tmp = tempfile.mkdtemp(prefix="code_runner_idx_")
    try:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        # Start from the entries of the real index: in an empty one the ignore rules hide tracked files too (P-116).
        _git(repo, "update-index", "-z", "--index-info", env=env, stdin=_git(repo, "ls-files", "-s", "-z").stdout)
        # An explicit ":(exclude).agent_run" pathspec makes `git add` exit 1 once `.agent_run/` is in
        # .git/info/exclude ("paths are ignored"), so add everything, then drop .agent_run from the temp index.
        _git(repo, "add", "-A", "--", ".", env=env)
        _git(repo, "rm", "-r", "--cached", "-q", "--ignore-unmatch", "--", ".agent_run", env=env)
        return _git(repo, "write-tree", env=env).stdout.strip()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def hidden_now(repo: Path) -> list[str]:
    """Existing untracked paths the ignore rules hide; a folder that matches a rule is one entry ending in "/"."""
    # Not `ls-files --directory`: it reports a folder as ignored when all its present files are.
    out = _git(repo, "--no-optional-locks", "status", "--porcelain", "-z", "--no-renames", "--untracked-files=all",
               "--ignored=matching").stdout
    return [e[3:] for e in out.split("\0") if e.startswith("!! ") and not e.startswith("!! .agent_run/")]


def commit_tree(repo: Path, tree: str, message: str) -> str:
    args = ["commit-tree", tree]
    if _git(repo, "rev-parse", "--verify", "--quiet", "HEAD", check=False).returncode == 0:
        args += ["-p", "HEAD"]
    # Through stdin: a snapshot message can exceed the Windows command-line limit.
    return _git(repo, *args, "-F", "-", stdin=message).stdout.strip()


def commit_message(repo: Path, sha: str) -> str:
    return _git(repo, "show", "-s", "--no-show-signature", "--format=%B", sha).stdout


def _literal(paths: list[str]) -> list[str]:
    return [f":(literal){p}" for p in paths]


def diff_trees(repo: Path, old: str, new: str, paths: list[str] | None = None) -> str:
    """The diff of two trees, limited to `paths` when given (100 per call: Windows command-line limit)."""
    base = ["diff", "--no-color", "--no-ext-diff", old, new]
    if paths is None:
        return _git(repo, *base).stdout
    return "".join(_git(repo, *base, "--", *_literal(paths[i:i + 100])).stdout for i in range(0, len(paths), 100))


def name_status(repo: Path, old: str, new: str) -> list[tuple[str, str]]:
    parts = [p for p in _git(repo, "diff", "--name-status", "--no-renames", "-z", old, new).stdout.split("\0") if p]
    return [(parts[i][0], parts[i + 1]) for i in range(0, len(parts) - 1, 2)]


def blob_bytes(repo: Path, commit: str, path: str) -> bytes:
    proc = subprocess.run(["git", "cat-file", "--filters", f"{commit}:{path}"], check=False, cwd=repo,
                          capture_output=True, env={**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"})
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise GitError(f"git cat-file --filters {commit}:{path} failed (exit {proc.returncode}): {err}")
    return proc.stdout


def tree_modes(repo: Path, commit: str) -> dict[str, str]:
    modes: dict[str, str] = {}
    for entry in _git(repo, "ls-tree", "-r", "-z", commit).stdout.split("\0"):
        if entry:
            meta, _, path = entry.partition("\t")
            modes[path] = meta.split()[0]
    return modes


def status_short(repo: Path) -> str:
    return _git(repo, "-c", "color.status=false", "status", "--short").stdout


def commit_paths(repo: Path, paths: list[str], message: str) -> tuple[bool, str, str]:
    # git add fails for the whole list when one path is unknown or ignored (P-113). Tracked paths need -u:
    # -A also refuses a tracked file in an ignored folder.
    for option, kind in (("-u", ["--cached"]), ("-A", ["--others", "--exclude-standard"])):
        listing = _git(repo, "ls-files", "-z", *kind).stdout
        known = {p.rstrip("/") for p in listing.split("\0") if p}
        addable = [p for p in paths if p in known]
        if addable:
            _git(repo, "add", option, "--", *_literal(addable))
    # Not `known`: a deletion that is already staged is no longer in the index but must be committed.
    staged = set(_git(repo, "diff", "--cached", "--name-only", "--no-renames", "-z").stdout.split("\0"))
    changed = [p for p in paths if p in staged]
    if not changed:
        return False, "", "nothing to commit"
    proc = _git(repo, "commit", "-m", message, "--", *_literal(changed), check=False)
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        return False, "", out
    return True, head_sha(repo), out


def status_dirty(repo: Path) -> bool:
    for line in _git(repo, "status", "--porcelain").stdout.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip('"')
        if path == ".agent_run/" or path.startswith(".agent_run/"):
            continue
        return True
    return False


def current_branch(repo: Path) -> str:
    return _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


def head_sha(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def head_or_empty(repo: Path, rev: str = "HEAD") -> str:
    """The sha of `rev`, or of the empty tree when there is no such commit."""
    proc = _git(repo, "rev-parse", "--verify", "--quiet", rev, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else _git(repo, "mktree", stdin="").stdout.strip()


def changed_files(repo: Path, base_sha: str) -> list[str]:
    out = _git(repo, "diff", "--name-only", base_sha, "HEAD").stdout
    return [p.strip() for p in out.splitlines() if p.strip()]


def tracked_files(repo: Path) -> list[str]:
    return [p for p in _git(repo, "ls-files", "-z").stdout.split("\0") if p]


def is_ignored(repo: Path, path: str) -> bool:
    proc = _git(repo, "check-ignore", "-q", "--", path, check=False)
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    raise GitError(f"git check-ignore -q -- {path} failed (exit {proc.returncode}): {proc.stderr.strip()}")


def ignored_among(repo: Path, paths: list[str]) -> set[str]:
    """The given paths that the current ignore rules hide, tracked or not (one git process)."""
    if not paths:
        return set()
    proc = _git(repo, "check-ignore", "--no-index", "-z", "--stdin", check=False,
                stdin="".join(p + "\0" for p in paths))
    if proc.returncode not in (0, 1):
        raise GitError(f"git check-ignore failed (exit {proc.returncode}): {proc.stderr.strip()}")
    return {p for p in proc.stdout.split("\0") if p}


def create_branch(repo: Path, name: str) -> None:
    _git(repo, "checkout", "-b", name)


def _staged_changes(repo: Path) -> bool:
    return _git(repo, "diff", "--cached", "--quiet", check=False).returncode != 0


def checkpoint(repo: Path, message: str) -> bool:
    _git(repo, "add", "-A")
    if not _staged_changes(repo):
        return False
    _git(repo, "commit", "--no-verify", "-m", message)
    return True


def squash(repo: Path, base_sha: str, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "reset", "--soft", base_sha)
    if not _staged_changes(repo):
        return
    if _git(repo, "commit", "-m", message, check=False).returncode != 0:
        raise Halt("FAILED_COMMIT_HOOK", message)


def reset_hard_and_clean(repo: Path, base_sha: str) -> None:
    _git(repo, "reset", "--hard", base_sha)
    _git(repo, "clean", "-fd")


def checkout(repo: Path, branch: str) -> None:
    _git(repo, "checkout", branch)


def delete_branch(repo: Path, name: str) -> None:
    if _git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}", check=False).returncode != 0:
        return
    _git(repo, "branch", "-D", name)


def ensure_excluded(repo: Path) -> None:
    rel = _git(repo, "rev-parse", "--git-path", "info/exclude").stdout.strip()
    path = Path(repo) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text("utf-8") if path.exists() else ""
    if any(line.strip() == ".agent_run/" for line in text.splitlines()):
        return
    prefix = "\n" if text and not text.endswith("\n") else ""
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{prefix}.agent_run/\n")
