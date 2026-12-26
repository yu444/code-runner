"""Exact SEARCH/REPLACE patcher: parse model output, apply all-or-nothing, one retry."""

from __future__ import annotations

import difflib
import fnmatch
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from code_runner.halt import Halt

if TYPE_CHECKING:
    from code_runner.state import RunState

SEARCH_MARK = "<<<<<<< SEARCH"
DIVIDER = "======="
REPLACE_MARK = ">>>>>>> REPLACE"
FENCE = "```"
PROTECTED_NAMES = (
    "requirements*.txt", "pyproject.toml", "package.json", "*.csproj", "package-lock.json", "yarn.lock",
    "pnpm-lock.yaml", "poetry.lock", "uv.lock", "Pipfile.lock",
)
TMP_SUFFIX = ".code_runner.tmp"


@dataclass(frozen=True)
class Block:
    path: str
    search: str | None
    replace: str
    raw: str


class PatchRejected(Exception):
    def __init__(self, reason: str, path: str | None, block: str | None) -> None:
        self.reason = reason
        self.path = path
        self.block = block
        super().__init__(f"{reason}: {path}")


def _norm(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def is_protected(path: str) -> bool:
    path = _norm(path)
    parts = path.split("/")
    if parts[0] in (".git", ".agent") or path.startswith("tests/uat/"):
        return True
    return any(fnmatch.fnmatchcase(parts[-1], pat) for pat in PROTECTED_NAMES)


def _outside(path: str) -> bool:
    return path.startswith("/") or (len(path) >= 2 and path[1] == ":") or ".." in path.split("/")


def _is_candidate(line: str) -> bool:
    s = line.strip()
    if not s or any(c.isspace() for c in s):
        return False
    return not s.startswith((FENCE, "<<<<<<<", "=======", ">>>>>>>"))


def parse_blocks(text: str) -> list[Block]:
    lines = text.replace("\r\n", "\n").split("\n")
    blocks: list[Block] = []
    candidate: str | None = None
    cand_start = 0
    fresh = False
    i = 0
    n = len(lines)

    def read_sr(marker: int, start: int, path: str | None) -> tuple[str, str, int]:
        """Read a SEARCH/REPLACE body from the marker line; return search, replace, REPLACE line index."""
        j = marker + 1
        search: list[str] = []
        while j < n and lines[j].rstrip() != DIVIDER:
            search.append(lines[j])
            j += 1
        if j >= n:
            raise PatchRejected("unterminated block", path, "\n".join(lines[start:]))
        j += 1
        replace: list[str] = []
        while j < n and lines[j].rstrip() != REPLACE_MARK:
            replace.append(lines[j])
            j += 1
        if j >= n:
            raise PatchRejected("unterminated block", path, "\n".join(lines[start:]))
        return "\n".join(search), "\n".join(replace), j

    def add_sr(marker: int, own_start: int) -> int:
        nonlocal fresh
        if candidate is None:
            j = marker + 1
            while j < n and lines[j].rstrip() != REPLACE_MARK:
                j += 1
            return j
        path = _norm(candidate)
        start = cand_start if fresh else own_start
        search, replace, end = read_sr(marker, start, path)
        raw = "\n".join(lines[start:end + 1])
        if not search.strip():
            raise PatchRejected("empty SEARCH", path, raw)
        blocks.append(Block(path, search, replace, raw))
        fresh = False
        return end

    while i < n:
        line = lines[i]
        if line.rstrip() == SEARCH_MARK:
            i = add_sr(i, i) + 1
            continue
        if line.startswith(FENCE):
            if i + 1 < n and lines[i + 1].rstrip() == SEARCH_MARK:
                end = add_sr(i + 1, i)
                k = end + 1
                while k < n and not lines[k].strip():
                    k += 1
                i = k + 1 if k < n and lines[k].rstrip() == FENCE else end + 1
                continue
            if candidate is not None:
                path = _norm(candidate)
                j = i + 1
                while j < n and lines[j].rstrip() != FENCE:
                    j += 1
                if j >= n:
                    raise PatchRejected("unterminated block", path, "\n".join(lines[cand_start:]))
                body = lines[i + 1:j]
                content = "\n".join(body) + "\n" if body else ""
                blocks.append(Block(path, None, content, "\n".join(lines[cand_start:j + 1])))
                candidate, fresh = None, False
                i = j + 1
                continue
            i += 1
            continue
        if line.strip():
            if _is_candidate(line):
                candidate, cand_start, fresh = line.strip(), i, True
            else:
                candidate, fresh = None, False
        i += 1
    if not blocks:
        raise PatchRejected("no parsable block", None, None)
    return blocks


def _check_path(block: Block, editable: set[str], new_ok: set[str]) -> None:
    path = block.path
    if _outside(path):
        raise PatchRejected("path outside repository", path, block.raw)
    if is_protected(path):
        raise PatchRejected("protected path", path, block.raw)
    if block.search is None:
        if path in new_ok:
            return
        if path in editable:
            raise PatchRejected("full content for a file not flagged new", path, block.raw)
        raise PatchRejected("outside editable set", path, block.raw)
    if path not in editable and path not in new_ok:
        raise PatchRejected("outside editable set", path, block.raw)


def apply(repo: Path, blocks: list[Block], editable: set[str], new_ok: set[str]) -> list[Path]:
    repo = Path(repo)
    pending: dict[str, tuple[bytes | None, str, bool]] = {}
    for block in blocks:
        path = block.path
        _check_path(block, editable, new_ok)
        if block.search is None:
            if path in pending or (repo / path).exists():
                raise PatchRejected("new file already exists", path, block.raw)
            pending[path] = (None, block.replace, False)
            continue
        if path not in pending:
            target = repo / path
            if not target.is_file():
                raise PatchRejected("file does not exist", path, block.raw)
            data = target.read_bytes()
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                raise PatchRejected("file is not UTF-8 text", path, block.raw) from None
            crlf = "\r\n" in text
            pending[path] = (data, text.replace("\r\n", "\n"), crlf)
        original, text, crlf = pending[path]
        count = text.count(block.search)
        if count != 1:
            raise PatchRejected(f"SEARCH matched {count} times", path, block.raw)
        pending[path] = (original, text.replace(block.search, block.replace, 1), crlf)

    tmps: list[tuple[Path, Path]] = []
    try:
        for rel, (original, text, crlf) in pending.items():
            final = repo / rel
            if original is None:
                final.parent.mkdir(parents=True, exist_ok=True)
            out = text.replace("\n", "\r\n") if crlf else text
            tmp = final.with_name(final.name + TMP_SUFFIX)
            tmps.append((tmp, final))
            tmp.write_bytes(out.encode("utf-8"))
    except BaseException:
        for tmp, _ in tmps:
            tmp.unlink(missing_ok=True)
        raise
    for tmp, final in tmps:
        os.replace(tmp, final)
    return [repo / p for p in pending]


def _read_lf(path: Path) -> str | None:
    try:
        return path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError):
        return None


def apply_with_retry(repo: Path, state: RunState, phase: str, text: str,
                     editable: set[str], new_ok: set[str],
                     ask_again: Callable[[PatchRejected], str]) -> None:
    repo = Path(repo)
    try:
        apply(repo, parse_blocks(text), editable, new_ok)
        return
    except PatchRejected as first_exc:
        first = first_exc
    text2 = ask_again(first)
    try:
        blocks2 = parse_blocks(text2)
        before: dict[str, str | None] = {}
        for b in blocks2:
            if b.path in before or _outside(b.path) or is_protected(b.path):
                continue
            target = repo / b.path
            before[b.path] = _read_lf(target) if target.is_file() else None
        written = apply(repo, blocks2, editable, new_ok)
    except PatchRejected as second:
        raise Halt("FAILED_PATCH", second.path or first.path or second.reason) from second
    state.add_retry(phase, first.reason, unified_diff(repo, before, written))


def unified_diff(repo: Path, before: dict[str, str | None], written: list[Path]) -> str:
    repo = Path(repo)
    parts = []
    for file in written:
        rel = file.relative_to(repo).as_posix()
        old = before.get(rel)
        new = _read_lf(file) or ""
        before_lines = [] if old is None else old.splitlines(keepends=True)
        parts.append("".join(difflib.unified_diff(
            before_lines, new.splitlines(keepends=True),
            fromfile="/dev/null" if old is None else f"a/{rel}", tofile=f"b/{rel}")))
    return "".join(parts)
