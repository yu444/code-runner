import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "support"))

from fake_llm import FakeLLM
from repo_factory import make_repo

ENV = {**os.environ, "FORCE_COLOR": "0", "NO_COLOR": "1"}


def _post(url, model):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5})
    req = urllib.request.Request(url + "/chat/completions", data=body.encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def test_fake_llm_roundtrip():
    llm = FakeLLM(["a", "b"]).start()
    try:
        r1 = _post(llm.url, "m")
        r2 = _post(llm.url, "m")
        assert r1["choices"][0]["message"]["content"] == "a"
        assert r2["choices"][0]["message"]["content"] == "b"
        assert r1["usage"]["prompt_tokens"] == 10
        assert len(llm.requests) == 2
        assert llm.requests[0]["max_tokens"] == 5
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(llm.url, "m")
        assert e.value.code == 500
    finally:
        llm.stop()


def test_fake_llm_per_model():
    with FakeLLM({"p": ["x"], "c": ["y"]}) as llm:
        assert _post(llm.url, "c")["choices"][0]["message"]["content"] == "y"
        assert _post(llm.url, "p")["choices"][0]["message"]["content"] == "x"
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(llm.url, "unknown")
        assert e.value.code == 500


def test_fake_llm_records_auth():
    with FakeLLM(["a", "b"]) as llm:
        body = json.dumps({"model": "m", "messages": []}).encode()
        req = urllib.request.Request(llm.url + "/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer k"})
        with urllib.request.urlopen(req, timeout=5):
            pass
        _post(llm.url, "m")
        assert llm.auth == ["Bearer k", ""]
        assert len(llm.requests) == 2


@pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")
def test_make_repo(tmp_path):
    root = make_repo(tmp_path)

    def git(*args):
        return subprocess.run(["git", *args], check=False, cwd=root, env=ENV, capture_output=True, text=True)

    assert git("status", "--porcelain").stdout == ""
    assert git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "main"
    assert "return a - b" in (root / "src" / "calc.py").read_text(encoding="utf-8")
    assert git("check-ignore", ".env").returncode == 0


def test_app_server_health():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, str(ROOT / "tests" / "support" / "app_server.py"), str(port)],
                            cwd=ROOT, env=ENV)
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 5
        body = None
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(base + "/health", timeout=1) as r:
                    if r.status == 200:
                        body = r.read().decode()
                        break
            except OSError:
                time.sleep(0.1)  # not ready yet
        assert body == "ok"
        with urllib.request.urlopen(base + "/", timeout=2) as r:
            assert "Sample app" in r.read().decode()
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/x", timeout=2)
        assert e.value.code == 404
    finally:
        proc.terminate()
        proc.wait()


def _start_app_server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, str(ROOT / "tests" / "support" / "app_server.py"), str(port)],
                            cwd=ROOT, env=ENV)
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 5
    status = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=1) as r:
                status = r.status
                break
        except OSError:
            time.sleep(0.1)  # not ready yet
    return proc, base, status


def test_app_server_test_pages():
    proc, base, status = _start_app_server()
    try:
        assert status == 200
        expected = {
            "/console-error": ['console.error("x")'],
            "/throw": ['throw new Error("boom")'],
            "/warn-and-fail": ['console.warn("w1")', "127.0.0.1:1/missing.png"],
        }
        for path, parts in expected.items():
            with urllib.request.urlopen(base + path, timeout=2) as r:
                assert r.status == 200
                assert r.headers["Content-Type"] == "text/html"
                body = r.read().decode()
            for part in parts:
                assert part in body, path
    finally:
        proc.terminate()
        proc.wait()


def test_app_server_existing_routes_unchanged():
    proc, base, status = _start_app_server()
    try:
        assert status == 200
        with urllib.request.urlopen(base + "/health", timeout=2) as r:
            assert r.status == 200
            assert r.read().decode() == "ok"
        with urllib.request.urlopen(base + "/", timeout=2) as r:
            assert r.status == 200
            assert "Sample app" in r.read().decode()
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/nope", timeout=2)
        assert e.value.code == 404
    finally:
        proc.terminate()
        proc.wait()
