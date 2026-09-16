"""Demo user directory. Credentials come from env, never hardcoded secrets.

Two roles share one session model:
  - examiner: sees the claims assigned to them
  - claimant: sees only their own claim(s)

This is the multi-claim model (C) from day one: a login maps to a user, and a
user maps to a set of ClaimGrants (see app/acl.py). Adding the other 39 claims
is a data change, not a code change.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.config import (
    CLAIMANT_EMAIL,
    CLAIMANT_NAME,
    CLAIMANT_PASS,
    CLAIMANT_USER,
    EXAMINER_EMAIL,
    EXAMINER_NAME,
    NORTHSTAR_PASS,
    NORTHSTAR_USER,
)


@dataclass(frozen=True)
class User:
    id: str
    role: str  # "examiner" | "claimant"
    display_name: str
    email: str | None = None        # where notifications are sent
    examiner_name: str | None = None
    claimant_name: str | None = None


def _seed_users() -> dict[str, tuple[User, str]]:
    """Map username -> (User, password). Passwords are read from env only."""
    users: dict[str, tuple[User, str]] = {}

    if NORTHSTAR_USER and NORTHSTAR_PASS:
        users[NORTHSTAR_USER] = (
            User(
                id=NORTHSTAR_USER,
                role="examiner",
                display_name=f"{EXAMINER_NAME} (examiner)",
                email=EXAMINER_EMAIL or None,
                examiner_name=EXAMINER_NAME,
            ),
            NORTHSTAR_PASS,
        )

    if CLAIMANT_USER and CLAIMANT_PASS:
        users[CLAIMANT_USER] = (
            User(
                id=CLAIMANT_USER,
                role="claimant",
                display_name=f"{CLAIMANT_NAME} (claimant)",
                email=CLAIMANT_EMAIL or None,
                claimant_name=CLAIMANT_NAME,
            ),
            CLAIMANT_PASS,
        )

    return users


_USERS = _seed_users()


def authenticate(username: str, password: str) -> User | None:
    """Constant-ish credential check against the env-seeded directory."""
    record = _USERS.get((username or "").strip())
    if not record:
        return None
    user, expected = record
    if password != expected:
        return None
    return user


def get_user(user_id: str) -> User | None:
    record = _USERS.get(user_id)
    return record[0] if record else None


def login_usernames() -> list[str]:
    return sorted(_USERS)
