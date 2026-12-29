"""Shared by every test file."""

import os
import sys

import pytest

_status = {"code": 0}


def pytest_sessionfinish(session, exitstatus):
    _status["code"] = int(exitstatus)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    """Linux and macOS: once pytest has written its report, the process ends
    with its result and skips Qt's own clean up at exit. With Qt WebEngine
    loaded, that clean up crashes on Linux ("pure virtual method called")
    although every test passed. Windows exits cleanly as it is (and there an
    early exit is what crashes), so it is left alone."""
    if sys.platform == "win32":
        return
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_status["code"])
