"""One stateless LLM call: one system and one user message, no tools, no history."""

import threading

from code_runner.budget import Budget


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
    import litellm

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt_tokens = litellm.token_counter(model=model, messages=messages)
    budget.check(phase, model, prompt_tokens, max_tokens)
    try:
        resp = _complete(model=model, messages=messages, max_tokens=max_tokens)
    except (Exception, KeyboardInterrupt):
        budget.state.log_call(phase, model, prompt_tokens, 0, None, "error")
        raise
    budget.record(model, resp, phase)
    return resp.choices[0].message.content or ""
