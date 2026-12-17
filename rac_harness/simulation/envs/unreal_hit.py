"""Read UnrealZoo's Blueprint physical-hit flag exactly once per control step."""

from __future__ import annotations

import json
from typing import Any


_NO_PRELOADED_RESPONSE = object()


def parse_unreal_hit_response(response: Any) -> bool | None:
    """Parse current UE JSON and legacy bare boolean/0/1 responses."""
    if isinstance(response, dict):
        payload = response
        text = ""
    else:
        if isinstance(response, bytes):
            text = response.decode("utf-8", errors="replace").strip()
        else:
            text = str(response).strip()
        try:
            payload = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            payload = None
    value: Any = payload.get("Hit") if isinstance(payload, dict) else text
    normalized = str(value).strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    return None


def _response_summary(response: Any) -> str:
    if isinstance(response, bytes):
        return f"bytes(len={len(response)},head={response[:16].hex()})"
    text = str(response).strip().replace("\n", " ")
    return f"{type(response).__name__}={text[:160]!r}"


def query_robot_unreal_hit(
    sim: Any, *, response: Any = _NO_PRELOADED_RESPONSE
) -> dict[str, Any]:
    """Return one non-throwing physical-hit telemetry sample.

    ``get_hit`` may be transient/read-sensitive, so this function never retries
    a sample. A failed query is recorded as invalid instead of being silently
    converted to a no-collision observation.
    """
    actor = getattr(sim, "robot_name", None)
    drive = getattr(getattr(sim, "base_env", None), "swept_box_drive", None)
    if drive is not None:
        return dict(valid=True, hit=drive.window_hit, actor=drive.actor, command="UE swept box",
                    response=str(drive.window_hit), error="")
    api = getattr(sim, "api", None)
    client = getattr(api, "client", None)
    command = None if not actor else f"vbp {actor} get_hit"
    if client is None or command is None:
        return {
            "valid": False,
            "hit": False,
            "actor": actor,
            "command": command,
            "response": "",
            "error": "unreal_get_hit_client_or_actor_unavailable",
        }
    if response is _NO_PRELOADED_RESPONSE:
        try:
            response = client.request(command)
        except Exception as exc:  # telemetry failure must remain visible, not end navigation
            return {
                "valid": False,
                "hit": False,
                "actor": actor,
                "command": command,
                "response": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
    parsed = parse_unreal_hit_response(response)
    return {
        "valid": parsed is not None,
        "hit": bool(parsed) if parsed is not None else False,
        "actor": actor,
        "command": command,
        "response": _response_summary(response),
        "error": "" if parsed is not None else "unparseable_unreal_get_hit_response",
    }
