"""Per-user like/dislike memory. Used only for writing style, never as claim facts."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rag.config import DATA_DIR

FEEDBACK_PATH = DATA_DIR / "feedback.jsonl"
_PENDING: dict[str, dict] = {}
_MAX_PENDING = 200


def remember_pending(user_id: str, claim_id: str, question: str, answer: str) -> str:
    message_id = str(uuid.uuid4())
    _PENDING[message_id] = {
        "user_id": user_id,
        "claim_id": claim_id,
        "question": question,
        "answer": answer,
    }
    while len(_PENDING) > _MAX_PENDING:
        _PENDING.pop(next(iter(_PENDING)))
    return message_id


def save_rating(user_id: str, message_id: str, rating: str) -> bool:
    if rating not in {"up", "down"}:
        return False
    pending = _PENDING.get(message_id)
    if not pending or pending["user_id"] != user_id:
        return False
    record = {
        **pending,
        "id": message_id,
        "rating": rating,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    _PENDING.pop(message_id, None)
    return True


def _load_user_feedback(user_id: str) -> list[dict]:
    if not FEEDBACK_PATH.exists():
        return []
    rows = []
    for line in FEEDBACK_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("user_id") == user_id and row.get("rating") in {"up", "down"}:
            rows.append(row)
    return rows[-200:]


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0 or nb == 0:
        return 0.0
    return float(va @ vb / (na * nb))


def similar_feedback(user_id: str, question: str, limit: int = 3) -> dict[str, list[dict]]:
    """Rank this user's past ratings by embedding similarity to the new question."""
    rows = _load_user_feedback(user_id)
    if not rows:
        return {"up": [], "down": []}
    from rag.embeddings import get_embedder

    try:
        embedder = get_embedder()
        query = embedder.embed([question])[0]
        texts = [f"{row.get('question') or ''}\n{row.get('answer') or ''}" for row in rows]
        vectors = embedder.embed(texts)
    except Exception:
        return {"up": [], "down": []}

    scored = []
    for row, vector in zip(rows, vectors):
        scored.append((_cosine(query, vector), row))
    scored.sort(key=lambda item: item[0], reverse=True)

    liked, disliked = [], []
    for score, row in scored:
        if score < 0.05:
            continue
        bucket = liked if row["rating"] == "up" else disliked
        if len(bucket) < limit:
            bucket.append(row)
        if len(liked) >= limit and len(disliked) >= limit:
            break
    return {"up": liked, "down": disliked}


def preference_prompt(user_id: str | None, question: str) -> str:
    if not user_id:
        return ""
    memory = similar_feedback(user_id, question)
    if not memory["up"] and not memory["down"]:
        return ""
    lines = [
        "User preference memory — copy the writing style only.",
        "Do not take claim facts from memory. Facts must come from the claim file notes.",
    ]
    if memory["up"]:
        lines.append("The user liked answers like these:")
        for row in memory["up"]:
            lines.append(f"- Question: {row['question']}\n  Answer: {row['answer']}")
    if memory["down"]:
        lines.append("The user disliked answers like these. Avoid those problems:")
        for row in memory["down"]:
            lines.append(f"- Question: {row['question']}\n  Answer: {row['answer']}")
    return "\n".join(lines)
