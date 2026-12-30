"""Run state files under .agent_run/: atomic JSON saves, call log, crash-safe archive."""

import csv
import json
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

RUN_DIR = ".agent_run"
RUN_FILES = ("task_spec.md", "plan.json", "run_log.csv", "uat_errors.log", "run_meta.json")  # run_meta.json LAST
LOG_HEADER = ["timestamp", "phase", "model", "prompt_tokens", "completion_tokens", "cost_usd", "status"]


class RunState:
    """Owns the files in <repo>/.agent_run/."""

    def __init__(self, repo: Path) -> None:
        self.repo = Path(repo)
        self.dir = self.repo / RUN_DIR
        self.meta: dict = {}
        self.tests_passed: int | None = None  # in memory only, never saved

    def load(self) -> dict:
        self.meta = json.loads((self.dir / "run_meta.json").read_text("utf-8"))
        return self.meta

    def save(self) -> None:
        self.write_json("run_meta.json", self.meta)

    def write_json(self, name: str, data: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        final = self.dir / name
        tmp = self.dir / f"{name}.tmp"
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        for attempt in range(20):  # Windows refuses the replace while a reader has the file open
            try:
                os.replace(tmp, final)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)

    def log_call(self, phase: str, model: str, prompt_tokens: int, completion_tokens: int,
                 cost_usd: float | None, status: str) -> None:
        if status not in ("ok", "error", "cut"):
            raise ValueError(f"bad status: {status}")
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / "run_log.csv"
        need_header = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if need_header:
                writer.writerow(LOG_HEADER)
            writer.writerow([
                datetime.now(UTC).isoformat(), phase, model, prompt_tokens, completion_tokens,
                "" if cost_usd is None else str(float(cost_usd)), status,
            ])

    def add_retry(self, phase: str, failure: str, diff: str) -> None:
        self.meta.setdefault("retries", []).append({"phase": phase, "failure": failure, "diff": diff})
        self.save()

    def archive(self) -> Path:
        root = self.dir / "archive"
        if root.is_dir():
            for leftover in root.glob("*.tmp"):
                if leftover.is_dir():
                    shutil.rmtree(leftover)
        root.mkdir(parents=True, exist_ok=True)
        base = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        stamp, n = base, 0
        while (root / stamp).exists():
            n += 1
            stamp = f"{base}-{n}"
        tmp = root / f"{stamp}.tmp"
        tmp.mkdir()
        copied = []
        for name in RUN_FILES:
            src = self.dir / name
            if src.is_file():
                shutil.copy2(src, tmp / name)
                copied.append(src)
        final = root / stamp
        os.rename(tmp, final)
        for src in copied:
            src.unlink()
        return final
