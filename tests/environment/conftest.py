"""Environment tests: autouse network guard.

Every test here runs with ``OWM_API_KEY`` removed and with ``urllib.request.urlopen``,
``socket.socket.connect``, ``socket.create_connection`` and ``socket.getaddrinfo`` replaced by a
function that raises ``RuntimeError`` (not caught by the fail-soft fetch, so a leak fails loudly).
"""
from __future__ import annotations

import socket
import urllib.request

import pytest


def _blocked(*args, **kwargs):
    raise RuntimeError("network blocked in tests/environment (conftest guard)")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.delenv("OWM_API_KEY", raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", _blocked)
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
    return _blocked
