"""Per-user, per-claim chat transcripts. Isolated by user_id + claim_id."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from rag.config import DATA_DIR

CHAT_DIR = DATA_DIR / "chats"
MAX_MESSAGES = 100
PROMPT_TURNS = 12


def _safe(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value or "").strip("._")
    return cleaned or "unknown"


def history_path(user_id: str, claim_id: str) -> Path:
    return CHAT_DIR / _safe(user_id) / f"{_safe(claim_id)}.json"


def load_history(user_id: str, claim_id: str) -> list[dict]:
    path = history_path(user_id, claim_id)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [row for row in data if isinstance(row, dict) and row.get("role") in {"user", "assistant"}]


def save_history(user_id: str, claim_id: str, messages: list[dict]) -> None:
    path = history_path(user_id, claim_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(messages[-MAX_MESSAGES:], indent=2), encoding="utf-8")


def append_messages(user_id: str, claim_id: str, messages: list[dict]) -> list[dict]:
    history = load_history(user_id, claim_id)
    now = datetime.now(timezone.utc).isoformat()
    for item in messages:
        history.append({
            "role": item["role"],
            "text": item["text"],
            "created_at": item.get("created_at") or now,
            "sources": item.get("sources") or [],
        })
    save_history(user_id, claim_id, history)
    return history


def recent_for_prompt(user_id: str | None, claim_id: str | None) -> list[dict]:
    if not user_id or not claim_id:
        return []
    return load_history(user_id, claim_id)[-PROMPT_TURNS:]


def format_history(messages: list[dict]) -> str:
    if not messages:
        return ""
    lines = [
        "Recent conversation on this same claim. Use it only to resolve follow-ups "
        "(like 'that payment' or 'what about the date'). Facts must still come from the claim notes."
    ]
    for row in messages:
        speaker = "User" if row.get("role") == "user" else "Assistant"
        text = " ".join(str(row.get("text") or "").split())
        if text:
            lines.append(f"{speaker}: {text}")
    return "\n".join(lines)
