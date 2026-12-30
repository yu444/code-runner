"""One stateless LLM call: one system and one user message, no tools, no history."""

import threading

from code_runner.budget import Budget
from code_runner.halt import Halt


def _complete(**kwargs):
    """litellm.completion in a daemon thread, so Ctrl-C is not held back until the provider answers (P-123)."""
    import litellm

    box: dict = {}

    def work() -> None:
        try:
            box["resp"] = litellm.completion(**kwargs)
        except BaseException as err:  # noqa: BLE001 - raised again in the main thread
            box["err"] = err

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.1)  # with no time limit Windows would hold Ctrl-C back
    if "err" in box:
        raise box["err"]
    return box["resp"]


def call(budget: Budget, phase: str, model: str, system: str, user: str, max_tokens: int) -> str:
    """The reply text. A cut reply is never returned: it is asked for once more with four times the limit (UC-02)."""
    import litellm

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt_tokens = litellm.token_counter(model=model, messages=messages)
    limit = max_tokens
    while True:
        budget.check(phase, model, prompt_tokens, limit)
        if limit != max_tokens:
            print(f"note: {phase} reply cut off at {max_tokens} tokens; asking again with {limit}", flush=True)
        try:
            resp = _complete(model=model, messages=messages, max_tokens=limit)
        except (Exception, KeyboardInterrupt):
            budget.state.log_call(phase, model, prompt_tokens, 0, None, "error")
            raise
        choice = resp.choices[0]
        if getattr(choice, "finish_reason", None) != "length":
            budget.record(model, resp, phase)
            return choice.message.content or ""
        budget.record(model, resp, phase, "cut")
        if phase == "pitfall":
            return ""  # optional line: not repeated, and half a line is not stored
        if limit != max_tokens:
            raise Halt("REPLY_CUT_OFF", f"{phase} reply cut off at {limit} tokens")
        limit = 4 * max_tokens
