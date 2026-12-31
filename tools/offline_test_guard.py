"""Prove accidental network and credential lookup cannot satisfy core tests."""
from __future__ import annotations

import os
import socket
import sys
# stdlib ssl subclasses socket.socket at import time; initialize that class
# before replacing constructors. The original SSL paths still deny transport.
import ssl  # noqa: F401


class OfflineViolation(RuntimeError):
    pass


class DeniedSocket(socket.socket):
    # Preserve connect/connect_ex and constants for tests that patch those
    # attributes, while never creating an actual descriptor.
    def __init__(self, *args, **kwargs):
        raise OfflineViolation("core validation is explicitly offline")


def deny_network(*args, **kwargs):
    raise OfflineViolation("core validation is explicitly offline")


socket.socket = DeniedSocket
socket.create_connection = deny_network
socket.getaddrinfo = deny_network
os.environ.pop("FTSHARE_API_KEY", None)
print("offline guard armed; credential variable removed; testing remains in this process")
if not sys.argv[1:]:
    raise SystemExit("usage: offline_test_guard.py <pytest arguments>")
import pytest

raise SystemExit(pytest.main(sys.argv[1:]))
