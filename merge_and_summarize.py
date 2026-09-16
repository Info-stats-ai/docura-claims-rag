"""
Unified Claim Record builder + grounded summarizer.

Every field is tagged with the source it came from (table / detail view / a
specific PDF+page). Conflicting values across sources are surfaced, never
silently merged. The summarizer only ever states what's in the record.
"""

import json
import re
from dataclasses import dataclass, field


@dataclass
class FieldValue:
    value: str
    source: str          # e.g. "table_row", "detail_view", "pdf:sample_claim_note.pdf#p1"
    as_of: str = None


@dataclass
class UnifiedClaimRecord:
    claim_id: str
    fields: dict = field(default_factory=dict)   # field_name -> list[FieldValue]
    conflicts: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)

    def add(self, name: str, value: str, source: str, as_of: str = None):
        if value is None:
            return
        self.fields.setdefault(name, []).append(FieldValue(value, source, as_of))

    def detect_conflicts(self):
        for name, entries in self.fields.items():
            distinct_values = {e.value for e in entries}
            if len(distinct_values) > 1:
                self.conflicts.append({
                    "field": name,
                    "values": [{"value": e.value, "source": e.source, "as_of": e.as_of} for e in entries],
                })

    def to_dict(self):
        return {
            "claim_id": self.claim_id,
            "fields": {
                k: [e.__dict__ for e in v] for k, v in self.fields.items()
            },
            "conflicts": self.conflicts,
            "unresolved": self.unresolved,
        }


def extract_fields_from_pdf_text(pdf_result: dict):
    """Returns (field_name, value, source_ref) tuples."""
    out = []
    field_map = {
        "claim_number": r"Claim:\s*(\S+)",
        "claimant_name": r"Claimant:\s*(.+?)\s+Policy:",
        "policy_number": r"Policy:\s*(\S+)",
        "status": r"^Status:\s*(.+)$",
        "note_date": r"^Date:\s*(.+)$",
        "claim_id_in_doc": r"Claim ID:\s*(.+)",
    }
    pages_with_text = [p for p in pdf_result["pages"] if p.get("text")]
    for page in pages_with_text[:1]:
        source_ref = f"pdf:{pdf_result['path']}#p{page['page']}"
        for field_name, pattern in field_map.items():
            m = re.search(pattern, page["text"], re.M)
            if m:
                out.append((field_name, m.group(1).strip(), source_ref))
    if pages_with_text:
        last = pages_with_text[-1]
        source_ref = f"pdf:{pdf_result['path']}#p{last['page']}"
        m = re.search(
            r"SUBSTANTIVE RECORD\s*(.+?)(?:\nSOURCE REVIEW NOTES|\Z)",
            last["text"],
            re.S,
        )
        if m:
            title_m = re.search(r"\n([A-Z][A-Z /]+)\nImage name:", last["text"])
            field_name = "substantive_record"
            if title_m:
                slug = re.sub(r"[^a-z0-9]+", "_", title_m.group(1).strip().lower()).strip("_")
                field_name = f"{slug}_substantive"
            out.append((field_name, m.group(1).strip(), source_ref))
    return out


def build_unified_record(claim_id: str, table_row: dict, detail_view: dict, pdf_results: list) -> UnifiedClaimRecord:
    record = UnifiedClaimRecord(claim_id=claim_id)

    for k, v in table_row.items():
        record.add(k, v, source="table_row")

    for k, v in detail_view.items():
        record.add(k, v, source="detail_view")

    for pdf_result in pdf_results:
        for field_name, value, source_ref in extract_fields_from_pdf_text(pdf_result):
            record.add(field_name, value, source=source_ref, as_of=None)

    record.detect_conflicts()

    expected_fields = {"status", "claimant_name", "loss_description"}
    missing = expected_fields - set(record.fields.keys())
    if missing:
        record.unresolved.append(f"No source provided a value for: {sorted(missing)}")

    return record


def grounded_summary(record: UnifiedClaimRecord) -> str:
    """Deterministic, template-based summary — stands in for an LLM
    summarization call. Same grounding rule applies: only state what's in
    the record, cite the source, flag conflicts and gaps explicitly."""
    lines = [f"Claim {record.claim_id} — summary"]

    for name, entries in record.fields.items():
        distinct_values = {e.value for e in entries}
        if len(distinct_values) == 1:
            e = entries[0]
            sources = ", ".join(x.source for x in entries)
            lines.append(f"- {name}: {e.value} (source: {sources})")
        else:
            lines.append(f"- {name}: CONFLICT across sources —")
            for e in entries:
                lines.append(f"    - {e.value} (source: {e.source})")

    if record.unresolved:
        lines.append("- Unresolved:")
        for u in record.unresolved:
            lines.append(f"    - {u}")

    return "\n".join(lines)


if __name__ == "__main__":
    from extract_pdf import extract_pdf

    table_row = {"status": "Open", "claimant_name": "R. Martinez"}
    detail_view = {"injury_description": "Lumbar strain, lifting incident"}

    pdf_result = extract_pdf("sample_claim_note.pdf")
    record = build_unified_record(
        claim_id="C-4471",
        table_row=table_row,
        detail_view=detail_view,
        pdf_results=[pdf_result],
    )

    print("=== Unified Claim Record ===")
    print(json.dumps(record.to_dict(), indent=2))
    print("\n=== Grounded Summary ===")
    print(grounded_summary(record))
