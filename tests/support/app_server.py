"""Stdlib sample app server used by UAT tests: GET /health and GET /."""

import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_PAGE = b"<!doctype html><html><head><title>Sample</title></head><body><h1>Sample app</h1></body></html>"


def _html(script: str) -> bytes:
    return f"<!doctype html><html><head><title>Test</title></head><body>{script}</body></html>".encode()


_TEST_PAGES = {
    "/console-error": _html('<script>console.error("x")</script>'),
    "/throw": _html('<script>throw new Error("boom")</script>'),
    "/warn-and-fail": _html('<script>console.warn("w1")</script><img src="http://127.0.0.1:1/missing.png">'),
}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, b"ok", "text/plain")
        elif self.path == "/":
            self._send(200, _PAGE, "text/html")
        elif self.path in _TEST_PAGES:
            self._send(200, _TEST_PAGES[self.path], "text/html")
        else:
            self._send(404, b"not found", "text/plain")


def serve(port: int) -> None:
    """Serve on 127.0.0.1:port until killed."""
    ThreadingHTTPServer(("127.0.0.1", port), _Handler).serve_forever()


if __name__ == "__main__":
    serve(int(sys.argv[1]))
