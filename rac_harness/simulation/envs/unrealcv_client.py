"""Process-local bounded UnrealCV client behavior shared by train and eval."""

from __future__ import annotations

import math
import queue
import socket
import time
from contextlib import contextmanager


_default_timeout_s = 30.0
_CAPABILITY_COMMANDS = ("vget /unrealcv/commands", "vget /unrealcv/version",
                        b"vget /unrealcv/commands", b"vget /unrealcv/version")


def wait_for_camera_registry(client, timeout_s=120.0, poll_interval_s=0.1):
    """Wait for a real camera registry before SDK map initialization.

    The server may already accept TCP requests while its world is loading.
    In that interval ``vget /cameras`` can return ``ok`` instead of camera IDs;
    the SDK otherwise mistakes it for an ID and queries ``/camera/ok``.
    Requests are sequential and use a bounded startup timeout, leaving normal
    control and image deadlines unchanged.
    """
    timeout_s = _validate_timeout(timeout_s)
    poll_interval_s = _validate_timeout(poll_interval_s)
    started = time.monotonic()
    deadline = started + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("UE camera registry was not ready before map initialization")
        reply = client.request("vget /cameras", timeout=remaining)
        if isinstance(reply, bytes):
            reply = reply.decode("utf-8")
        cameras = reply.split() if isinstance(reply, str) else []
        if cameras and all(camera.isdecimal() or
                           (camera.startswith("CID-") and len(camera) > 4)
                           for camera in cameras):
            return {"wait_s": time.monotonic() - started, "camera_ids": cameras}
        time.sleep(min(poll_interval_s, max(0.0, deadline - time.monotonic())))


def _validate_timeout(timeout_s: float) -> float:
    value = float(timeout_s)
    if value <= 0.0 or not math.isfinite(value):
        raise ValueError("UnrealCV request timeout must be finite and positive")
    return value


def install_unrealcv_timeout(timeout_s: float) -> None:
    """Install one bounded Client implementation and set its default timeout."""
    global _default_timeout_s

    from unrealcv import Client

    _default_timeout_s = _validate_timeout(timeout_s)
    if getattr(Client.request, "_racnav_bounded", False):
        return

    original_connect = Client.connect

    def bounded_connect(self, timeout=1):
        previous_timeout = socket.getdefaulttimeout()
        socket.setdefaulttimeout(_default_timeout_s)
        try:
            connected = bool(original_connect(self, timeout=_default_timeout_s))
            if connected and getattr(self, "sock", None) is not None:
                self.sock.settimeout(None)
            return connected
        finally:
            socket.setdefaulttimeout(previous_timeout)

    def bounded_request(self, message, timeout=None):
        wait_timeout_s = _default_timeout_s if timeout is None else float(timeout)
        if wait_timeout_s < 0:
            if isinstance(message, list):
                self.request_batch_async(message)
            else:
                self.request_async(message)
            return True

        # SDK capability probes have their own short default even while a cold
        # map is initializing. Give only these two queries a bounded grace
        # period; control/image deadlines and disconnect-on-timeout stay intact.
        if isinstance(message, (str, bytes)) and message in _CAPABILITY_COMMANDS:
            wait_timeout_s = max(wait_timeout_s, min(_default_timeout_s, 30.0))

        batch = message if isinstance(message, list) else [message]
        for item in batch:
            payload = item if isinstance(item, bytes) else item.encode("utf-8")
            raw_message = b"%d:%s" % (self.send_message_id, payload)
            if not self.send(raw_message):
                raise ConnectionError("Failed to send: UnrealCV socket is closed")
            self.send_message_id += 1
        self.recv_num_q.put(-len(batch))
        responses = []
        try:
            for _ in batch:
                responses.append(self.recv_data_q.get(timeout=wait_timeout_s))
        except queue.Empty as exc:
            try:
                self.disconnect()
            finally:
                raise TimeoutError(
                    f"UnrealCV response timed out after {wait_timeout_s:g}s"
                ) from exc
        return responses if isinstance(message, list) else responses[0]

    bounded_connect._racnav_bounded = True
    bounded_request._racnav_bounded = True
    def bounded_internal_request(self, message, timeout=15):
        # Client.connect() loads capabilities through this private method,
        # bypassing request(). Its SDK timeout leaves the late reply queued.
        return bounded_request(self, message, timeout=timeout)

    Client.connect = bounded_connect
    Client.request = bounded_request
    if hasattr(Client, "_request_without_capability_check"):
        Client._request_without_capability_check = bounded_internal_request


@contextmanager
def unrealcv_timeout(timeout_s: float):
    """Temporarily override the default timeout during a slow operation."""
    global _default_timeout_s

    value = _validate_timeout(timeout_s)
    previous = _default_timeout_s
    _default_timeout_s = value
    try:
        yield
    finally:
        _default_timeout_s = previous
