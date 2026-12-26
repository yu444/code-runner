import signal
import sys

import pytest

from code_runner import halt


@pytest.fixture(autouse=True)
def restore_signals():
    """A halted run ignores Ctrl-C until the process ends; give it back to pytest."""
    signals = [signal.SIGINT] + ([signal.SIGBREAK] if sys.platform == "win32" else [])
    old = [(s, signal.getsignal(s)) for s in signals]
    yield
    halt.interrupted = False
    for s, handler in old:
        signal.signal(s, handler)
