"""Precondition checks for `code-runner run` (UC-01). Reads only; writes no file."""

import argparse
import os
from pathlib import Path

from code_runner import config, gitops, runners
from code_runner.halt import PreconditionError


def unknown_model(model: str) -> str:
    """The error text for a name whose provider litellm cannot tell, else ""."""
    import litellm

    litellm.suppress_debug_info = True  # else litellm prints "Provider List: ..." for an unknown provider
    try:
        litellm.get_llm_provider(model)
    except Exception:  # noqa: BLE001 - any failure means the provider is unknown
        return (f"unknown model: {model} (provider not recognised); write the name as <provider>/<model>, "
                "for example openai/gpt-4o-mini")
    return ""


def check_chat(args: argparse.Namespace, cwd: Path) -> tuple[Path, str]:
    """Chat preconditions (UC-08); returns (root, model). Writes no file."""
    if not gitops.is_git_repo(cwd):
        raise PreconditionError(f'not a git repository: {cwd}; run "git init" in your project folder, then start again')
    root = gitops.repo_root(cwd)
    settings = config.settings_path(root)
    in_repo = settings == root / ".env"
    if not settings.is_file():
        raise PreconditionError(f".env file is missing; create {settings} with the lines CODER_MODEL=<model name> "
                                "and OPENAI_API_KEY=<your key> (or the key your provider needs)")
    if in_repo and not gitops.is_ignored(root, ".env"):
        raise PreconditionError(".env is not git-ignored; add the line .env to .gitignore "
                                '(if Git already tracks the file, also run "git rm --cached .env")')
    try:
        if in_repo:
            config.load_env(root)
        else:
            config.load_user_env()
    except (OSError, ValueError):  # ValueError: not UTF-8, or a null character in a value
        raise PreconditionError(f"cannot read {settings}; save it as plain text with UTF-8 encoding") from None
    candidates = (
        (getattr(args, "model", None) or "").strip(),
        os.environ.get("CHAT_MODEL", "").strip(),
        os.environ.get("CODER_MODEL", "").strip(),
    )
    model = next((m for m in candidates if m), "")
    if not model:
        raise PreconditionError("CODER_MODEL or CHAT_MODEL is missing in .env; "
                                f"add the line CODER_MODEL=<model name> to {settings}")
    try:
        config.load_config(root)
    except PreconditionError as err:
        raise PreconditionError(f"{err}; correct that file, then start again") from None
    import litellm

    litellm.suppress_debug_info = True  # else litellm prints "Provider List: ..." for an unknown provider
    missing = litellm.validate_environment(model=model)["missing_keys"]
    if missing:
        lines = ", ".join(f"{name}=<value>" for name in missing)
        raise PreconditionError(f"API key missing: {', '.join(missing)} (needed by {model}); add {lines} to {settings}")
    problem = unknown_model(model)
    if problem:
        raise PreconditionError(f"{problem} (--model, or CHAT_MODEL or CODER_MODEL in {settings})")
    return root, model


def check(args: argparse.Namespace, repo: Path) -> None:
    """Raise PreconditionError for the first failed precondition. Writes no file.
    Side effect allowed: config.load_env puts .env values into os.environ."""
    if args.spec:
        spec = Path(args.spec)
        if not spec.exists():
            raise PreconditionError(f"spec file not found: {args.spec}")
        try:
            spec.read_bytes()
        except OSError:
            raise PreconditionError(f"cannot read spec file: {args.spec}") from None
    if not gitops.is_git_repo(repo):
        raise PreconditionError(f"not a git repository: {repo}")
    if not (repo / ".env").is_file():
        raise PreconditionError(".env file is missing")
    if not gitops.is_ignored(repo, ".env"):
        raise PreconditionError(".env is not git-ignored")
    if gitops.status_dirty(repo):
        raise PreconditionError("working tree is dirty; commit or stash your changes first")
    config.load_env(repo)
    models = []
    for key in ("PLANNER_MODEL", "CODER_MODEL"):
        value = os.environ.get(key, "").strip()
        if value == "":
            raise PreconditionError(f"{key} is missing in .env")
        models.append(value)
    cfg = config.load_config(repo)
    if not args.skip_uat:
        cfg.require_uat()
    runners.detect(repo, cfg)
    import litellm

    litellm.suppress_debug_info = True  # else litellm prints "Provider List: ..." for an unknown provider
    for model in models:
        missing = litellm.validate_environment(model=model)["missing_keys"]
        if missing:
            raise PreconditionError(f"API key missing: {', '.join(missing)} (needed by {model})")
