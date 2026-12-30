"""Request snapshots, the session diff, /undo and /commit (UC-12)."""

import json
import os
import stat
from collections.abc import Callable
from pathlib import Path

from code_runner import chat_llm, gitops, runners
from code_runner.prompts import COMMIT_MESSAGE_SYSTEM

SNAPSHOT_SUBJECT = "code-runner snapshot"
NOTHING_TO_UNDO = "nothing to undo"
UNDO_NOTE = "(note: request {n} was undone by the developer; its file changes were reverted)"


def _yes(answer: str | None) -> bool:
    return answer is not None and answer.strip().lower().startswith("y")


def take_snapshot(root: Path) -> str:
    """Commit object of the working tree; its message body lists the paths that were ignored at that moment."""
    hidden = json.dumps(gitops.hidden_now(root))
    return gitops.commit_tree(root, gitops.worktree_tree(root), f"{SNAPSHOT_SUBJECT}\n\n{hidden}\n")


def was_hidden(root: Path, shas: list[str]) -> Callable[[str], bool]:
    """A test for paths that were ignored when one of these snapshots was taken."""
    names: set[str] = set()
    for sha in shas:
        subject, _, body = gitops.commit_message(root, sha).partition("\n\n")
        if subject == SNAPSHOT_SUBJECT and body.strip():  # a snapshot of an older version has no body
            names.update(json.loads(body))

    def hidden(path: str) -> bool:
        parts = path.split("/")
        return path in names or any("/".join(parts[:i]) + "/" in names for i in range(1, len(parts) + 1))

    return hidden


def base_sha(session) -> str:
    """First snapshot sha, or "": without a snapshot the session has no changes; HEAD is never the base (P-110)."""
    for entry in session.snapshots:
        if entry.get("sha"):
            return entry["sha"]
    return ""


def session_changes(session, tree: str) -> list[tuple[str, str]]:
    """(letter, path) from the first snapshot to `tree`, without files that only stopped being ignored (P-114)."""
    base = base_sha(session)
    if not base:
        return []
    changes = gitops.name_status(session.root, base, tree)
    if not any(c == "A" for c, _ in changes):
        return changes
    hidden = was_hidden(session.root, [e["sha"] for e in session.snapshots if e.get("sha")])
    return [(c, p) for c, p in changes if c != "A" or not hidden(p)]


def session_diff(session) -> str:
    base = base_sha(session)
    if not base:
        return ""
    tree = gitops.worktree_tree(session.root)
    return gitops.diff_trees(session.root, base, tree, [p for _, p in session_changes(session, tree)])


def model_diff(session) -> tuple[str, list[str]]:
    """What /commit would commit, without the files the tools refuse to read, and the paths left out (P-115)."""
    from code_runner import chat_tools  # chat_tools imports this module

    sent: list[str] = []
    left_out: list[str] = []
    for path in session_files(session):
        try:
            chat_tools.check_path(session.root, path)
            sent.append(path)
        except chat_tools.ToolError:
            left_out.append(path)
    if not sent:
        return "", left_out
    root = session.root
    return gitops.diff_trees(root, gitops.head_or_empty(root), gitops.worktree_tree(root), sent), left_out


def record_after(session) -> None:
    """Store the tree at the end of the request, or drop its entry when the request changed nothing."""
    if not session.snapshots:
        return
    entry = session.snapshots[-1]
    if entry.get("request") != session.request_no or not entry.get("sha"):
        return
    try:
        after = gitops.worktree_tree(session.root)
        changed = gitops.name_status(session.root, entry["sha"], after)
    except gitops.GitError:
        return
    if changed:
        entry["after"] = after
    else:
        session.snapshots.pop()
    session.save()


def _inside(root: Path, path: str) -> Path:
    base = Path(root).resolve()
    full = (base / path).resolve()
    if full == base or base not in full.parents:
        raise gitops.GitError(f"path outside the repository: {path}")
    return Path(root) / path


def _delete(root: Path, full: Path) -> None:
    try:
        full.unlink()
    except PermissionError:
        os.chmod(full, stat.S_IWRITE | stat.S_IREAD)
        full.unlink()
    base = Path(root).resolve()
    parent = full.parent
    while parent.resolve() != base and base in parent.resolve().parents:
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _write(full: Path, data: bytes) -> None:
    full.parent.mkdir(parents=True, exist_ok=True)
    read_only = full.exists() and not os.access(full, os.W_OK)
    if read_only:
        os.chmod(full, stat.S_IWRITE | stat.S_IREAD)
    with open(full, "wb") as f:
        f.write(data)
    if read_only:
        os.chmod(full, stat.S_IREAD)


def restore_snapshot(root: Path, sha: str, paths: set[str] | None = None) -> tuple[int, int]:
    """Make the working tree equal the snapshot (not ignored files, not .agent_run/), limited to `paths` when
    given. Return (written, deleted); kept paths are not counted."""
    root = Path(root)
    current = gitops.worktree_tree(root)
    changes = gitops.name_status(root, sha, current)
    if paths is not None:
        changes = [(c, p) for c, p in changes if p in paths]
    modes = gitops.tree_modes(root, sha) if any(c != "A" for c, _ in changes) else {}
    # Every .gitignore first (restore, then delete), so the ignore check uses the rules from before the request;
    # then delete before restoring, so a file and a folder can swap places.
    rules = sorted((x for x in changes if x[1].split("/")[-1] == ".gitignore"), key=lambda x: x[0] == "A")
    others = sorted((x for x in changes if x[1].split("/")[-1] != ".gitignore"), key=lambda x: x[0] != "A")
    hidden = was_hidden(root, [sha] if any(c == "A" for c, _ in changes) else [])
    ignored: set[str] = set()
    written = deleted = 0
    for i, (letter, path) in enumerate(rules + others):
        if rules and i == len(rules):
            ignored = gitops.ignored_among(root, [p for c, p in others if c == "A"])
        full = _inside(root, path)
        mode = modes.get(path, "100644")
        real_dir = full.is_dir() and not full.is_symlink()
        if mode == "160000" or (letter == "A" and real_dir):
            print(f"kept {path} (nested repository)")
            continue
        if letter == "A":
            if path in ignored or hidden(path):
                print(f"kept {path} (ignored by git)")
                continue
            _delete(root, full)
            deleted += 1
            continue
        if mode == "120000":
            print(f"skipped symlink {path}")
            continue
        if real_dir:
            full.rmdir()  # raises for a folder that is not empty: its content may be ignored files
        _write(full, gitops.blob_bytes(root, sha, path))
        if os.name != "nt":
            cur = os.stat(full).st_mode
            os.chmod(full, cur | 0o111 if mode == "100755" else cur & ~0o111)
        written += 1
    return written, deleted


def committed_paths(root: Path, sha: str, after: str) -> set[str]:
    """The paths a request changed (`sha` to `after`) that a commit has changed since the request began (P-120).
    Only these can leave a difference from HEAD that is not the developer's own."""
    hidden = was_hidden(root, [sha])
    touched = {p for c, p in gitops.name_status(root, sha, after) if c != "A" or not hidden(p)}
    start, head = gitops.head_or_empty(root, f"{sha}~1"), gitops.head_or_empty(root)
    return touched & {p for _, p in gitops.name_status(root, start, head)}


def undo(session) -> None:
    if not session.snapshots:
        print(NOTHING_TO_UNDO)
        return
    entry = session.snapshots[-1]
    n = entry.get("request")
    sha = entry.get("sha")
    if not sha:
        print(f"request {n} has no snapshot (it ran without one); /undo cannot go back past it")
        return
    root = Path(session.root)
    after = entry.get("after")
    paths = None
    if after:
        changes = gitops.name_status(root, sha, after)
        paths = {p for _, p in changes}
        hidden = was_hidden(root, [sha])
        kept = {p for c, p in changes if c == "A" and hidden(p)}  # restore_snapshot keeps these anyway
        current = gitops.worktree_tree(root)
        outside = [(c, p) for c, p in gitops.name_status(root, after, current) if p in paths - kept] \
            if current != after else []
        # A file the request made ignored is in no later tree, so compare it on disk.
        listed = {p for _, p in outside}
        outside += [("M", p) for c, p in changes if c == "D" and p not in listed and (root / p).is_file()
                    and (root / p).read_bytes() != gitops.blob_bytes(root, sha, p)]
        if outside:
            print(f"changed outside the session since request {n}:")
            for letter, path in outside:
                print(f"  {letter} {path}")
            if not _yes(session.read_line("Overwrite these changes? [y/n] ")):
                print("undo cancelled; nothing changed")
                return
    committed = committed_paths(root, sha, after or gitops.worktree_tree(root))  # before the restore
    written, deleted = restore_snapshot(root, sha, paths)
    session.snapshots.pop()
    session.undone_paths = sorted(committed.union(session.undone_paths))
    session.messages.append({"role": "user", "content": UNDO_NOTE.format(n=n)})
    session.save()
    text = (entry.get("text") or "")[:60]
    print(f'undone: request {n} ("{text}"); restored {written} file(s), deleted {deleted} file(s)')


def session_files(session) -> list[str]:
    """The paths for /commit: changed since the session start, touched by any request (P-117) or left by an undone
    request that was committed (P-120), and different from HEAD now."""
    root = session.root
    entries = [e for e in session.snapshots if e.get("sha")]
    if not entries and not session.undone_paths:
        return []
    tree = gitops.worktree_tree(root)
    hidden = was_hidden(root, [e["sha"] for e in entries])
    paths = {p for _, p in session_changes(session, tree)} | set(session.undone_paths)
    ends = [*[e["sha"] for e in entries], tree][1:]  # for an entry whose request did not finish
    for entry, end in zip(entries, ends, strict=True):
        changes = gitops.name_status(root, entry["sha"], entry.get("after") or end)
        paths.update(p for c, p in changes if c != "A" or not hidden(p))
    return [p for c, p in gitops.name_status(root, gitops.head_or_empty(root), tree)
            if p in paths and not (c == "A" and hidden(p))]


def generate_message(session, diff: str) -> str | None:
    messages = [{"role": "system", "content": COMMIT_MESSAGE_SYSTEM},
                {"role": "user", "content": runners.truncate(diff, 6000)}]
    try:
        result = chat_llm.stream_turn(session, messages, [])
    except Exception as err:  # noqa: BLE001 - includes Halt for a limit
        print(f"error: {chat_llm.error_text(err, session.root, '/commit')}")
        return None
    if result.cut:
        print(f"\nerror: the reply was cut off at {chat_llm.MAX_REPLY_TOKENS} tokens")
        return None
    for line in (result.text or "").splitlines():
        subject = line.strip().strip("\"'`").strip()
        if subject:
            return subject[:72]
    return None


def commit_session(session, msg: str) -> None:
    files = session_files(session)
    if not files:
        print("nothing to commit")
        return
    root = Path(session.root)
    print(gitops.status_short(root).rstrip())
    message = msg.strip()
    if not message:
        answer = session.read_line("Commit message ([g]enerate, empty to cancel): ")
        if answer is None or not answer.strip():
            print("commit cancelled")
            return
        if answer.strip().lower() == "g":
            diff, left_out = model_diff(session)
            if left_out:
                print(f"not sent to the model (ignored): {', '.join(left_out)}")
            subject = generate_message(session, diff) if diff else None
            if subject is None:
                print("commit cancelled")
                return
            print(f"proposed: {subject}")
            if not _yes(session.read_line("Use this message? [y/n] ")):
                print("commit cancelled")
                return
            message = subject
        else:
            message = answer.strip()
    ok, sha, out = gitops.commit_paths(root, files, message)
    if ok:
        print(f"committed {sha}")
        session.undone_paths = []  # all of them equal HEAD now
        session.save()
    elif out == "nothing to commit":
        print("nothing to commit")
    else:
        print(out.rstrip())
        print("commit failed; the changes stay staged")
