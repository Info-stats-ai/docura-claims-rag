"""LLM summary of one claim from retrieved / stored chunks."""

from __future__ import annotations

import json
import re

from rag.ask import retrieve
from rag.config import SCRAPED_DIR
from rag.llm import backend_name, complete
from rag.store import get_store

SYSTEM = (
    "You write grounded claim-file summaries. Only state facts present in the chunks. "
    "Every bullet must end with (source: chunk_id). If two chunks disagree, write CONFLICT "
    "and show both values. Do not invent payments, dates, or statuses."
)


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_").lower()


def _default_claim_id() -> str:
    for path in sorted(SCRAPED_DIR.glob("*.json")):
        if path.name in {"mrr_eval.json", "index_manifest.json"}:
            continue
        data = json.loads(path.read_text())
        if data.get("claim_id"):
            return data["claim_id"]
    raise FileNotFoundError(f"No scraped claim JSON files found in {SCRAPED_DIR}")


def summarize_claim(claim_id: str | None = None) -> str:
    claim_id = claim_id or _default_claim_id()
    hits = retrieve(
        f"Full file summary for claim {claim_id}: claimant, status, loss, notes, "
        f"payments, requirements, and attached PDF contents.",
        top_k=8,
        allowed_claim_ids=[claim_id],
    )
    if not hits:
        store, _ = get_store()
        if hasattr(store, "metadatas"):
            hits = [
                {"id": i, "score": 1.0, "metadata": m}
                for i, m in zip(store.ids, store.metadatas)
            ]
    blocks = []
    for hit in hits:
        meta = hit.get("metadata") or {}
        blocks.append(f"chunk_id={hit['id']}\n{meta.get('title')}\n{meta.get('text')}")
    prompt = (
        f"Summarize claim {claim_id} for an examiner. Cover identity, loss, diary notes, "
        f"financial transactions, requirements, and PDF substance.\n\n"
        + "\n\n".join(blocks)
    )
    summary = complete(prompt, system=SYSTEM, temperature=0.0, max_tokens=500).strip()
    header = f"# LLM claim summary ({backend_name()})\n\n{summary}\n"
    summary_path = SCRAPED_DIR / f"{_safe_filename(claim_id)}_llm_summary.md"
    summary_path.write_text(header)
    print(header)
    print(f"[done] wrote {summary_path}")
    return header


if __name__ == "__main__":
    summarize_claim()
