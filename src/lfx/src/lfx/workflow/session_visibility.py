"""Translate private serving session namespaces back to client-visible IDs."""

from __future__ import annotations

import json
from typing import Any


def publicize_session_ids(value: Any, *, execution_session_id: str, public_session_id: str) -> Any:
    """Copy JSON-like data, replacing matching ``session_id`` fields recursively.

    Structured ``session_id`` fields are replaced, and any exact occurrence in a
    serialized diagnostic string is redacted as well, so errors cannot reveal the
    private namespace.
    """
    if isinstance(value, dict):
        return {
            key: (
                public_session_id
                if key == "session_id" and item == execution_session_id
                else publicize_session_ids(
                    item,
                    execution_session_id=execution_session_id,
                    public_session_id=public_session_id,
                )
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            publicize_session_ids(
                item,
                execution_session_id=execution_session_id,
                public_session_id=public_session_id,
            )
            for item in value
        ]
    if isinstance(value, str):
        return value.replace(execution_session_id, public_session_id)
    return value


def publicize_event_bytes(value: bytes, *, execution_session_id: str, public_session_id: str) -> bytes:
    """Rewrite session fields in one EventManager JSON frame."""
    try:
        payload = json.loads(value)
    except (TypeError, ValueError, UnicodeDecodeError):
        return value
    public_payload = publicize_session_ids(
        payload,
        execution_session_id=execution_session_id,
        public_session_id=public_session_id,
    )
    return (json.dumps(public_payload) + "\n\n").encode()
