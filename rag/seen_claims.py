"""Track which claim IDs have already been processed so new IDs can email once."""

from __future__ import annotations

import json

from rag.config import DATA_DIR, SCRAPED_DIR

SEEN_PATH = DATA_DIR / "seen_claim_ids.json"


def current_claim_ids() -> set[str]:
    ids: set[str] = set()
    for path in sorted(SCRAPED_DIR.glob("*.json")):
        if path.name in {"mrr_eval.json", "index_manifest.json"}:
            continue
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if data.get("claim_id"):
            ids.add(data["claim_id"])
    return ids


def load_seen() -> set[str] | None:
    if not SEEN_PATH.exists():
        return None
    try:
        payload = json.loads(SEEN_PATH.read_text())
    except json.JSONDecodeError:
        return None
    if isinstance(payload, list):
        return set(str(item) for item in payload)
    return None


def save_seen(ids: set[str]) -> None:
    SEEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEEN_PATH.write_text(json.dumps(sorted(ids), indent=2))


def bootstrap_seen(existing: set[str] | None = None) -> set[str]:
    """If we have never tracked IDs, remember today's files without emailing them."""
    seen = load_seen()
    if seen is not None:
        return seen
    seeded = set(existing or current_claim_ids())
    save_seen(seeded)
    print(f"[notify] seeded {len(seeded)} known claim id(s) — no welcome blast")
    return seeded
