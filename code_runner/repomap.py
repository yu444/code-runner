"""Scoped repo map: tracked file paths plus class names and signatures (tree-sitter)."""

from pathlib import Path

import tree_sitter_language_pack as tslp

from code_runner import gitops
from code_runner.config import IgnoreRules

_LANGUAGES = {
    ".py": "python", ".cs": "csharp", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".ts": "typescript", ".tsx": "tsx",
}


def in_scope(path: str, scope: str | None) -> bool:
    if scope in (None, "", ".", "./"):
        return True
    s = scope.replace("\\", "/")
    s = s.removeprefix("./")
    s = s.rstrip("/")
    if not s:
        return True
    return path == s or path.startswith(s + "/")


def _symbol_lines(items, depth: int, out: list[str]) -> None:
    for item in items or []:
        sig = " ".join((item.signature or "").split())
        if not sig:
            sig = f"{item.kind} {item.name}"
        out.append("  " * depth + sig)
        _symbol_lines(item.children, depth + 1, out)


def _symbols(path: Path, language: str) -> list[str]:
    text = path.read_bytes().decode("utf-8", errors="replace")
    structure = tslp.process(text, tslp.ProcessConfig(language)).structure
    out: list[str] = []
    _symbol_lines(structure, 1, out)
    return out


def build(repo: Path, scope: str | None, ignore: IgnoreRules) -> str:
    repo = Path(repo)
    lines: list[str] = []
    for rel in gitops.tracked_files(repo):
        if not in_scope(rel, scope) or ignore.match(rel) or not (repo / rel).is_file():
            continue
        lines.append(rel)
        language = _LANGUAGES.get(Path(rel).suffix.lower())
        if language is None:
            continue
        try:
            symbols = _symbols(repo / rel, language)
        except Exception:  # noqa: BLE001 - parser failure (e.g. offline download) keeps the path only
            symbols = []
        lines.extend(symbols)
    return "\n".join(lines) + "\n" if lines else ""
