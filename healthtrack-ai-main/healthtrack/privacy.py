"""Anonymous session identity and data-retention settings.

The owner id is random and created by the server. It is never derived from
anything the user types, and it carries no personal information.
"""

from __future__ import annotations

import secrets
from collections.abc import MutableMapping

DEFAULT_RETENTION_DAYS = 30
SESSION_KEY = "owner"


def owner_id(session: MutableMapping) -> str:
    """The anonymous owner id for this session, created on first use."""
    if SESSION_KEY not in session:
        session[SESSION_KEY] = secrets.token_urlsafe(16)
    return session[SESSION_KEY]


def retention_days(raw: object) -> int:
    """Validate the RETENTION_DAYS setting: a whole number of days, at least 1."""
    try:
        days = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"RETENTION_DAYS must be a whole number, got {raw!r}") from None
    if days < 1:
        raise ValueError("RETENTION_DAYS must be at least 1")
    return days
