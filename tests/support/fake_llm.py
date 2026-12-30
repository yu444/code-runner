"""Fake OpenAI-compatible chat-completions server used by tests (standard library only).

Script answers: a str (text), or a dict with any of "text", "tool_calls" ([{"name", "args"}]),
"status" (+ "error"), "usage" ({"prompt_tokens", "completion_tokens"}), "stall" (seconds to wait before the text),
"finish_reason" (default: "tool_calls" or "stop"; "length" marks a reply cut off at the token limit).
Failures inside a 200 answer: "body" (this text is the whole body, for any request; other keys are ignored) and,
streaming only, after "text": "stream_error" (the message of an error event; without "text" it is the first event)
or "cut" (True: the connection ends before the answer is complete).
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Self

_DISCONNECT = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class FakeLLM:
    """Answers POST .../chat/completions from a fixed script; HTTP 500 when the script is exhausted."""

    def __init__(self, answers: list | dict[str, list]) -> None:
        if isinstance(answers, dict):
            self._answers: list | dict[str, list] = {k: list(v) for k, v in answers.items()}
        else:
            self._answers = list(answers)
        self.requests: list[dict] = []
        self.auth: list[str] = []  # the Authorization header of each request
        self.url = ""
        self.release = threading.Event()
        self._lock = threading.Lock()
        self._count = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _next(self, model: str) -> tuple[int, object] | None:
        with self._lock:
            if isinstance(self._answers, dict):
                queue = self._answers.get(model)
            else:
                queue = self._answers
            if not queue:
                return None
            self._count += 1
            return self._count, queue.pop(0)

    def start(self) -> "FakeLLM":
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send(self, code: int, body: dict) -> None:
                self._send_text(code, json.dumps(body))

            def _send_text(self, code: int, text: str) -> None:
                data = text.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _event(self, obj) -> None:
                data = obj if isinstance(obj, str) else json.dumps(obj)
                self.wfile.write(f"data: {data}\n\n".encode())
                self.wfile.flush()

            def _stream(self, number: int, model: str, text: str, calls: list[dict], usage: dict,
                        stall: float, error: str | None, cut: bool, finish: str) -> None:
                base = {"id": f"fake-{number}", "object": "chat.completion.chunk", "created": int(time.time()),
                        "model": model}

                def chunk(delta: dict, finish: str | None = None) -> dict:
                    return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                if cut:
                    self.send_header("Content-Length", "1000000")  # more than is sent, so the client sees a cut
                self.end_headers()
                if error is None or text:
                    self._event(chunk({"role": "assistant", "content": ""}))
                if stall:
                    fake.release.wait(stall)
                for i in range(0, len(text), 20):
                    self._event(chunk({"content": text[i:i + 20]}))
                if error is not None:
                    self._event({"error": {"message": error}})
                if error is not None or cut:
                    return
                for i, call in enumerate(calls):
                    self._event(chunk({"tool_calls": [{"index": i, **call}]}))
                self._event(chunk({}, finish))
                self._event({**base, "choices": [], "usage": usage})
                self._event("[DONE]")

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    body = {}
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    self._send(404, {"error": {"message": "not found"}})
                    return
                with fake._lock:
                    fake.requests.append(body)
                    fake.auth.append(self.headers.get("Authorization", ""))
                model = body.get("model", "") if isinstance(body, dict) else ""
                stream = bool(body.get("stream")) if isinstance(body, dict) else False
                nxt = fake._next(model)
                if nxt is None:
                    self._send(500, {"error": {"message": "fake LLM script exhausted"}})
                    return
                number, answer = nxt
                try:
                    self._answer(number, model, answer, stream)
                except _DISCONNECT:
                    pass

            def _answer(self, number: int, model: str, answer, stream: bool) -> None:
                if isinstance(answer, str):
                    answer = {"text": answer}
                if "status" in answer:
                    self._send(int(answer["status"]), {"error": {"message": answer.get("error", "fake error")}})
                    return
                if "body" in answer:
                    self._send_text(200, answer["body"])
                    return
                text = answer.get("text") or ""
                calls = []
                for i, call in enumerate(answer.get("tool_calls") or []):
                    args = call.get("args", {})
                    calls.append({"id": f"call_{number}_{i}", "type": "function", "function": {
                        "name": call["name"], "arguments": args if isinstance(args, str) else json.dumps(args)}})
                u = answer.get("usage") or {}
                pt, ct = u.get("prompt_tokens", 10), u.get("completion_tokens", 5)
                usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
                finish = answer.get("finish_reason") or ("tool_calls" if calls else "stop")
                if stream:
                    self._stream(number, model, text, calls, usage, float(answer.get("stall") or 0),
                                 answer.get("stream_error"), bool(answer.get("cut")), finish)
                    return
                if answer.get("stall"):
                    fake.release.wait(float(answer["stall"]))
                message: dict = {"role": "assistant", "content": text}
                if calls:
                    message["tool_calls"] = calls
                self._send(200, {
                    "id": f"fake-{fake._count}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": message,
                        "finish_reason": finish,
                    }],
                    "usage": usage,
                })

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.release.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
