"""Turn scraped claims (UI fields + PDF pages) into retrievable chunks."""

from __future__ import annotations

import json
from pathlib import Path

from extract_pdf import extract_pdf

from rag.config import ROOT, SCRAPED_DIR


def _chunk(chunk_id: str, claim_id: str, source: str, title: str, text: str, extra: dict | None = None) -> dict:
    text = " ".join((text or "").split())
    meta = {
        "chunk_id": chunk_id,
        "claim_id": claim_id,
        "source": source,
        "title": title,
        "text": text,
    }
    if extra:
        meta.update(extra)
    return {
        "id": chunk_id,
        "text": f"{title}\n{text}",
        "metadata": meta,
    }


def claim_json_paths() -> list[Path]:
    paths = sorted(SCRAPED_DIR.glob("*.json"))
    return [
        path for path in paths
        if path.name not in {"mrr_eval.json", "index_manifest.json"}
    ]


def build_claim_chunks(claim_path: Path) -> list[dict]:
    path = claim_path
    scraped = json.loads(path.read_text())
    claim_id = scraped["claim_id"]
    chunks: list[dict] = []

    table = scraped.get("table_row") or {}
    detail = scraped.get("detail_fields") or {}
    chunks.append(_chunk(
        f"{claim_id.lower()}-header",
        claim_id,
        "claim_file",
        "Claim header and status",
        (
            f"Claim number {table.get('claim_number') or detail.get('claim_number')}. "
            f"Claimant {table.get('claimant_name') or detail.get('claimant_name')}. "
            f"Current status {table.get('status') or detail.get('status')}. "
            f"Policy {table.get('policy_number') or detail.get('policy_number')}. "
            f"Line/cause {table.get('line_cause') or detail.get('line_cause')}. "
            f"Date of loss {table.get('date_of_loss') or detail.get('date_of_loss')}. "
            f"Date reported {detail.get('date_reported')}. "
            f"Assigned examiner {table.get('examiner') or detail.get('examiner')}."
        ),
    ))
    chunks.append(_chunk(
        f"{claim_id.lower()}-contact",
        claim_id,
        "claim_file",
        "Claimant contact",
        (
            f"Claimant {detail.get('claimant_name')} telephone {detail.get('telephone')}, "
            f"email {detail.get('email')}, mailing address {detail.get('mailing_address')}."
        ),
    ))
    chunks.append(_chunk(
        f"{claim_id.lower()}-loss",
        claim_id,
        "claim_file",
        "Loss description",
        (
            f"Loss description: {detail.get('loss_description')}. "
            f"Adjuster assignment: {detail.get('adjuster_assignment')}."
        ),
    ))

    for i, note in enumerate(scraped.get("notes") or [], 1):
        chunks.append(_chunk(
            f"{claim_id.lower()}-note-{i}",
            claim_id,
            "notes",
            f"Claim diary note {i}",
            (
                f"On {note.get('Entry Date/Time')} {note.get('Entered By')} wrote: "
                f"{note.get('Narrative')}"
            ),
            extra={"note_index": i},
        ))

    for i, pay in enumerate(scraped.get("payments") or [], 1):
        chunks.append(_chunk(
            f"{claim_id.lower()}-payment-{i}",
            claim_id,
            "payments",
            f"Payment {i}",
            (
                f"{pay.get('Payment Type')} payment of {pay.get('Amount')} to {pay.get('Payee')} "
                f"on {pay.get('Transaction Date')}, status {pay.get('Status')}."
            ),
            extra={"payment_index": i},
        ))

    for i, req in enumerate(scraped.get("requirements") or [], 1):
        chunks.append(_chunk(
            f"{claim_id.lower()}-requirement-{i}",
            claim_id,
            "requirements",
            f"Requirement {i}",
            (
                f"Requirement '{req.get('Requirement')}' created {req.get('Created')}, "
                f"due {req.get('Due Date')}, activity status {req.get('Activity Status')}."
            ),
            extra={"requirement_index": i},
        ))

    docs = scraped.get("documents") or []
    pdf_paths = scraped.get("pdf_paths") or []
    for i, pdf_path in enumerate(pdf_paths):
        p = Path(pdf_path)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            continue
        extracted = extract_pdf(str(p))
        doc_meta = docs[i] if i < len(docs) else {}
        image_name = doc_meta.get("Image Name") or p.name
        category = doc_meta.get("Category") or "attachment"
        for page in extracted["pages"]:
            if not page.get("text"):
                continue
            page_no = page["page"]
            chunks.append(_chunk(
                f"{claim_id.lower()}-pdf-{i}-p{page_no}",
                claim_id,
                "pdf",
                f"{category} {image_name} page {page_no}",
                page["text"],
                extra={
                    "pdf_path": str(p),
                    "page": page_no,
                    "image_name": image_name,
                    "category": category,
                },
            ))

    return chunks


def build_chunks(claim_path: Path | None = None) -> list[dict]:
    if claim_path is not None:
        return build_claim_chunks(claim_path)

    chunks: list[dict] = []
    for path in claim_json_paths():
        chunks.extend(build_claim_chunks(path))
    return chunks


if __name__ == "__main__":
    built = build_chunks()
    print(f"{len(built)} chunks")
    for c in built:
        print(c["id"], c["metadata"]["title"], len(c["text"]))
