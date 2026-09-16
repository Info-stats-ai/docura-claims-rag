"""Load scraped claim files. Multi-claim ready: any claim JSON is picked up."""

from __future__ import annotations

import json
from functools import lru_cache

from app.acl import allowed_claim_ids
from app.users import User
from rag.config import SCRAPED_DIR


@lru_cache(maxsize=1)
def load_all_claims() -> dict[str, dict]:
    claims: dict[str, dict] = {}
    if not SCRAPED_DIR.exists():
        return claims
    for path in sorted(SCRAPED_DIR.glob("*.json")):
        if path.name in {"mrr_eval.json", "index_manifest.json"}:
            continue
        data = json.loads(path.read_text())
        claim_id = data.get("claim_id")
        if claim_id:
            claims[claim_id] = data
    return claims


def get_claim(claim_id: str) -> dict | None:
    return load_all_claims().get(claim_id)


def claims_for(user: User) -> list[dict]:
    allowed = set(allowed_claim_ids(user))
    return [claim for cid, claim in load_all_claims().items() if cid in allowed]
