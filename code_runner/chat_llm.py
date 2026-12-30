"""One streamed model turn with tools, under the session budget."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from code_runner import chat_ui, config
from code_runner.halt import Halt

MAX_REPLY_TOKENS = 4096
SEEN_TOOLS = ("read_file", "search", "list_files")
SEEN_LIMIT = 2_000   # characters; a longer result is cut once the model has seen it
SEEN_HEAD = 300
SEEN_LINE = "... (seen earlier, not resent; read again only the lines you need)"
LIBRARY_NAME = re.compile(r"litellm|[Ee]xception|\wError\b")  # never shown (UC-14 rule 2)
NO_ANSWER = "the provider sent no answer that can be read (is OPENAI_API_BASE right?)"


@dataclass
class TurnResult:
    text: str
    tool_calls: list[dict]
    usage: dict
    cut: bool = False  # the provider stopped the reply at MAX_REPLY_TOKENS


def sent_messages(messages: list[dict]) -> list[dict]:
    """The messages as sent: long file results older than the latest assistant message are cut."""
    latest = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    names: dict = {}  # call id -> tool name so far; some providers reuse ids, so this is filled in order
    out = []
    for i, m in enumerate(messages):
        for call in m.get("tool_calls") or []:
            names[call.get("id")] = call.get("function", {}).get("name", "")
        content = m.get("content")
        if i < latest and m.get("role") == "tool" and names.get(m.get("tool_call_id")) in SEEN_TOOLS \
                and isinstance(content, str) and len(content) > SEEN_LIMIT:
            m = {**m, "content": f"{content[:SEEN_HEAD]}\n{SEEN_LINE}"}
        out.append(m)
    return out


def _plain(text: str) -> str:
    """text without the words that name a library class; "" when no word is left."""
    text = re.sub(r"[\w.]+(?::| -(?!\S))?", lambda m: "" if LIBRARY_NAME.search(m[0]) else m[0], text)
    text = " ".join(text.split()).rstrip(" .:")
    return text if re.search(r"\w", text) else ""


def _reason(err: BaseException) -> str:
    """First line of the error without the library's class names and without key values."""
    text = next((ln.strip() for ln in str(err).splitlines() if ln.strip()), "")
    for name, value in os.environ.items():  # first: a key can hold a word that _plain removes
        if name.endswith("_API_KEY") and len(value) >= 6:
            text = text.replace(value, f"<{name}>")
    text = re.sub(r"\s*Handle with `litellm\.\w+`\.?", "", text)
    head, _, tail = text.partition("Original exception:")  # litellm repeats the reason after it (P-122)
    return _plain(head) or _plain(tail) or "no reason given"


def _unreachable(err: BaseException) -> str | None:
    """The address when a network failure is behind err, else None. litellm's own type does not tell (guide T31)."""
    import httpx

    seen: set[int] = set()
    cause: BaseException | None = err
    while cause is not None and id(cause) not in seen:
        if isinstance(cause, httpx.TransportError):
            try:
                url = cause.request.url
            except RuntimeError:  # httpx: no request attached
                return "the model provider"
            return f"{url.scheme}://{url.netloc.decode()}{url.path}"  # no user info, no query: they can hold a key
        seen.add(id(cause))
        cause = cause.__cause__ or cause.__context__
    return None


def error_text(err: Exception, root: Path, again: str = "/retry") -> str:
    """One plain line for a failed model call: what happened and the next step (UC-14 rule 2)."""
    if isinstance(err, Halt):
        return str(err)
    import litellm

    settings = config.settings_path(root)
    if isinstance(err, litellm.AuthenticationError):
        key = f"{str(err.llm_provider).upper()}_API_KEY"
        key = key if key in os.environ else "the API key"
        return f"the provider rejected the API key; correct {key} in {settings}, then start again with --continue"
    if isinstance(err, litellm.RateLimitError):
        return f"rate limit reached ({_reason(err)}); wait a moment, then type {again}"
    address = _unreachable(err)
    if address:
        return (f"cannot connect to {address}; check the network and OPENAI_API_BASE in {settings}, then type {again} "
                "(after a settings change start again with --continue)")
    return f"{_reason(err)}; type {again} to try again"


def stream_turn(session, messages: list[dict], tools: list[dict]) -> TurnResult:
    import litellm

    litellm.suppress_debug_info = True  # else litellm prints "Provider List: ..." for an unpriced model
    model = session.model
    messages = sent_messages(messages)
    prompt_tokens = litellm.token_counter(model=model, messages=messages)
    session.budget.check("chat", model, prompt_tokens, 0)  # no reply reserve (T18)
    chunks = []
    chat_ui.status("thinking...")
    try:
        stream = litellm.completion(
            model=model, messages=messages, tools=tools or None, stream=True,
            stream_options={"include_usage": True}, max_tokens=MAX_REPLY_TOKENS, num_retries=0,
        )
        for chunk in stream:
            chunks.append(chunk)
            if chunk.choices:
                content = getattr(chunk.choices[0].delta, "content", None)
                if content:
                    chat_ui.clear_status()
                    print(content, end="", flush=True)
    finally:
        chat_ui.clear_status()
    resp = litellm.stream_chunk_builder(chunks, messages=messages)
    message = resp.choices[0].message
    calls = [
        {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments or "{}"}
        for tc in (getattr(message, "tool_calls", None) or [])
    ]
    if not (message.content or calls or any(c.choices and c.choices[0].delta.role for c in chunks)):
        raise RuntimeError(NO_ANSWER)  # a 200 body that is not a stream: litellm reports an empty reply
    session.budget.record(model, resp, "chat")
    usage = {"prompt_tokens": resp.usage.prompt_tokens or 0, "completion_tokens": resp.usage.completion_tokens or 0}
    cut = getattr(resp.choices[0], "finish_reason", None) == "length"
    return TurnResult(text=message.content or "", tool_calls=calls, usage=usage, cut=cut)
