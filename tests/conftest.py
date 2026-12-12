"""Default test execution cannot send data over the network.

Submission-only edit: copied from the research checkout's tests/conftest.py, keeping
only the network guard. Live-model and real-data options and fixtures for modules
not distributed here were removed; this package has no live or real-data tests.
"""

import socket
from contextvars import ContextVar

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    original = socket.socket.connect
    fallback_socketpair = socket._fallback_socketpair
    constructing_socketpair = ContextVar("constructing_socketpair", default=False)

    def local_socketpair(*args, **kwargs):
        # Windows uses loopback TCP for asyncio's internal wakeup socket pair.
        # Scope the exception to this stdlib call, never ordinary localhost traffic.
        token = constructing_socketpair.set(True)
        try:
            return fallback_socketpair(*args, **kwargs)
        finally:
            constructing_socketpair.reset(token)

    def guarded(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            internal_pair = constructing_socketpair.get() and address[0] in ("127.0.0.1", "::1")
            if not internal_pair:
                raise AssertionError("network access is disabled in offline tests")
        return original(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket, "_fallback_socketpair", local_socketpair)
    if socket.socketpair is fallback_socketpair:
        monkeypatch.setattr(socket, "socketpair", local_socketpair)
