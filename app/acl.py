"""Access control: the only allowlist the retriever trusts.

Every retrieval passes through allowed_claim_ids(user). Unauthorized claim IDs
are rejected BEFORE the vector query, not "hoped" via prompt instructions.
"""

from __future__ import annotations

import json

from app.users import User
from rag.config import SCRAPED_DIR


def _scraped_claims() -> list[dict]:
    claims = []
    for path in sorted(SCRAPED_DIR.glob("*.json")):
        if path.name in {"mrr_eval.json", "index_manifest.json"}:
            continue
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if data.get("claim_id"):
            claims.append(data)
    return claims


def _claimant_name(claim: dict) -> str:
    detail = claim.get("detail_fields") or {}
    table = claim.get("table_row") or {}
    return str(detail.get("claimant_name") or table.get("claimant_name") or "").strip()


def allowed_claim_ids(user: User) -> list[str]:
    """Claims this user is authorized to view/query. Empty if none."""
    claims = _scraped_claims()
    if user.role == "examiner":
        return sorted(claim["claim_id"] for claim in claims)

    claimant_name = (user.claimant_name or user.display_name or "").strip().casefold()
    return sorted(
        claim["claim_id"]
        for claim in claims
        if claimant_name and _claimant_name(claim).casefold() == claimant_name
    )


def can_access(user: User, claim_id: str) -> bool:
    return claim_id in set(allowed_claim_ids(user))
