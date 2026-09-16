"""
Run this after automate.py has produced scraped claim JSON files and any
downloaded PDFs. Ties extraction + merge + summary together for every claim.
"""

import json
from pathlib import Path
from extract_pdf import extract_pdf
from merge_and_summarize import build_unified_record, grounded_summary
from app.notify import send_all_users
from rag.seen_claims import bootstrap_seen, save_seen

SCRAPED_DIR = Path("scraped_claims")


def flatten_tabs(scraped: dict) -> dict:
    extra = {}
    for i, note in enumerate(scraped.get("notes") or [], 1):
        extra[f"note_{i}"] = (
            f"{note.get('Entry Date/Time')} | {note.get('Entered By')} | "
            f"{note.get('Narrative')}"
        )
    for i, doc in enumerate(scraped.get("documents") or [], 1):
        extra[f"document_{i}"] = (
            f"{doc.get('Document Date')} | {doc.get('Category')} | "
            f"{doc.get('Image Name')} | pages={doc.get('Pages')}"
        )
    for i, pay in enumerate(scraped.get("payments") or [], 1):
        extra[f"payment_{i}"] = (
            f"{pay.get('Transaction Date')} | {pay.get('Payment Type')} | "
            f"{pay.get('Payee')} | {pay.get('Status')} | {pay.get('Amount')}"
        )
    for i, req in enumerate(scraped.get("requirements") or [], 1):
        extra[f"requirement_{i}"] = (
            f"{req.get('Created')} | due {req.get('Due Date')} | "
            f"{req.get('Requirement')} | {req.get('Activity Status')}"
        )
    return extra


def main():
    claim_paths = sorted(SCRAPED_DIR.glob("*.json"))
    claim_paths = [
        path for path in claim_paths
        if path.name not in {"mrr_eval.json"} and path.name != "index_manifest.json"
    ]
    if not claim_paths:
        print(f"[error] no claim JSON files found in {SCRAPED_DIR} — run automate.py first.")
        return

    seen = bootstrap_seen()
    processed_ids: set[str] = set()

    for claim_path in claim_paths:
        scraped = json.loads(claim_path.read_text())
        claim_id = scraped["claim_id"]
        processed_ids.add(claim_id)

        pdf_results = []
        for pdf_path in scraped.get("pdf_paths", []):
            if Path(pdf_path).exists():
                pdf_results.append(extract_pdf(pdf_path, claim_id=scraped["claim_id"]))
            else:
                print(f"[warn] {pdf_path} listed but not found on disk")

        detail_view = dict(scraped.get("detail_fields") or {})
        detail_view.update(flatten_tabs(scraped))

        record = build_unified_record(
            claim_id=claim_id,
            table_row=scraped.get("table_row") or {},
            detail_view=detail_view,
            pdf_results=pdf_results,
        )

        unified = json.dumps(record.to_dict(), indent=2)
        summary = grounded_summary(record)

        print(f"=== Unified Claim Record: {claim_id} ===")
        print(unified)
        print("\n=== Grounded Summary ===")
        print(summary)

        report_path = claim_path.with_name(f"{claim_path.stem}_report.md")
        report_path.write_text(
            "# Claim summary report\n\n"
            f"{summary}\n\n"
            "## Unified Claim Record\n\n"
            f"```json\n{unified}\n```\n"
        )
        print(f"\n[done] wrote {report_path}")

        if claim_id not in seen:
            print(f"[notify] new claim id {claim_id} — emailing granted users")
            send_all_users(
                claim_id=claim_id,
                summary=summary,
                report_path=str(report_path),
                scraped=scraped,
            )
        else:
            print(f"[notify] {claim_id} already known — skip auto email")

    save_seen(seen | processed_ids)


if __name__ == "__main__":
    main()
