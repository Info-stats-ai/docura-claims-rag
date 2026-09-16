"""Anthropic-written claim emails. Facts come from the claim JSON only."""

from __future__ import annotations

import json
import re

from rag.llm import complete


SYSTEM_EXAMINER = (
    "You write examiner claim briefings. Output a HTML fragment only. "
    "Allowed tags: h3, p, ul, li, table, thead, tbody, tr, th, td, strong. "
    "Use this section order: Snapshot, What happened, Payments, Diary notes, "
    "Documents, Requirements, Outcome. "
    "Use a payments table with Date, Type, Payee, Status, Amount. "
    "Write in clear professional English. "
    "Use only facts in the JSON. Never invent amounts, dates, or statuses. "
    "Never mention sources, chunk ids, file paths, PDFs on disk, or JSON. "
    "Do not use markdown. Do not wrap in html or body."
)

SYSTEM_CLAIMANT = (
    "You write a polite status email to a claimant. Output a HTML fragment only. "
    "Allowed tags: h3, p, ul, li, table, thead, tbody, tr, th, td, strong. "
    "Start with a greeting using their name. Then Status, What happened in plain language, "
    "Payments table (Date, Type, Amount, Status), and a short closing. "
    "Do not mention diary notes, adjuster comments, internal requirements, or other claimants. "
    "Use only facts in the JSON. Never invent amounts or dates. "
    "Never mention sources, chunk ids, or file paths. No markdown. No html/body wrapper."
)


def _header(scraped: dict) -> dict:
    return dict(scraped.get("detail_fields") or scraped.get("table_row") or {})


def claim_payload(scraped: dict, role: str) -> dict:
    header = _header(scraped)
    payload = {
        "claim_number": header.get("claim_number") or scraped.get("claim_id"),
        "claimant_name": header.get("claimant_name"),
        "status": header.get("status"),
        "policy_number": header.get("policy_number"),
        "line_cause": header.get("line_cause"),
        "date_of_loss": header.get("date_of_loss"),
        "date_reported": header.get("date_reported"),
        "loss_description": header.get("loss_description"),
        "payments": scraped.get("payments") or [],
    }
    if role == "examiner":
        payload.update({
            "examiner": header.get("examiner"),
            "telephone": header.get("telephone"),
            "email": header.get("email"),
            "mailing_address": header.get("mailing_address"),
            "notes": scraped.get("notes") or [],
            "documents": [
                {
                    "date": doc.get("Document Date"),
                    "category": doc.get("Category"),
                    "name": doc.get("Image Name"),
                    "pages": doc.get("Pages"),
                }
                for doc in (scraped.get("documents") or [])
            ],
            "requirements": scraped.get("requirements") or [],
        })
    return payload


def _fallback_html(role: str, payload: dict, greeting_name: str) -> str:
    payments = payload.get("payments") or []
    pay_rows = "".join(
        "<tr>"
        f"<td style='padding:8px;border-bottom:1px solid #d7dee6;'>{p.get('Transaction Date','')}</td>"
        f"<td style='padding:8px;border-bottom:1px solid #d7dee6;'>{p.get('Payment Type','')}</td>"
        f"<td style='padding:8px;border-bottom:1px solid #d7dee6;'>{p.get('Payee','') if role == 'examiner' else ''}</td>"
        f"<td style='padding:8px;border-bottom:1px solid #d7dee6;'>{p.get('Status','')}</td>"
        f"<td style='padding:8px;border-bottom:1px solid #d7dee6;'>{p.get('Amount','')}</td>"
        "</tr>"
        for p in payments
    )
    table = f"""
    <table style="border-collapse:collapse;width:100%;">
      <thead><tr style="background:#eef3f8;">
        <th style="text-align:left;padding:8px;">Date</th>
        <th style="text-align:left;padding:8px;">Type</th>
        {"<th style='text-align:left;padding:8px;'>Payee</th>" if role == "examiner" else ""}
        <th style="text-align:left;padding:8px;">Status</th>
        <th style="text-align:left;padding:8px;">Amount</th>
      </tr></thead>
      <tbody>{pay_rows}</tbody>
    </table>
    """
    if role != "examiner":
        table = table.replace("<th style='text-align:left;padding:8px;'>Payee</th>", "")
        # claimant rows already have empty payee cell — rebuild simpler
        pay_rows = "".join(
            "<tr>"
            f"<td style='padding:8px;border-bottom:1px solid #d7dee6;'>{p.get('Transaction Date','')}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #d7dee6;'>{p.get('Payment Type','')}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #d7dee6;'>{p.get('Amount','')}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #d7dee6;'>{p.get('Status','')}</td>"
            "</tr>"
            for p in payments
        )
        table = f"""
        <table style="border-collapse:collapse;width:100%;">
          <thead><tr style="background:#eef3f8;">
            <th style="text-align:left;padding:8px;">Date</th>
            <th style="text-align:left;padding:8px;">Type</th>
            <th style="text-align:left;padding:8px;">Amount</th>
            <th style="text-align:left;padding:8px;">Status</th>
          </tr></thead>
          <tbody>{pay_rows}</tbody>
        </table>
        """
    if role == "claimant":
        return f"""
        <p>Dear {greeting_name},</p>
        <h3>Claim {payload.get('claim_number')}</h3>
        <p>Current status: <strong>{payload.get('status') or '—'}</strong></p>
        <p>{payload.get('loss_description') or ''}</p>
        <h3>Payments</h3>
        {table}
        <p>If you have questions, sign in to the Docura workspace and ask the claim chatbot.</p>
        """
    notes = "".join(
        f"<li>{n.get('Entry Date/Time')} — {n.get('Entered By')}: {n.get('Narrative')}</li>"
        for n in (payload.get("notes") or [])
    )
    return f"""
    <h3>Snapshot</h3>
    <p><strong>Claim:</strong> {payload.get('claim_number')}<br>
    <strong>Claimant:</strong> {payload.get('claimant_name')}<br>
    <strong>Status:</strong> {payload.get('status')}<br>
    <strong>Policy:</strong> {payload.get('policy_number')}<br>
    <strong>Examiner:</strong> {payload.get('examiner')}</p>
    <h3>What happened</h3>
    <p>Date of loss {payload.get('date_of_loss')}. {payload.get('loss_description') or ''}</p>
    <h3>Payments</h3>
    {table}
    <h3>Diary notes</h3>
    <ul>{notes}</ul>
    """


def _clean_html(raw: str) -> str:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:html)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"<(script|style)[\s\S]*?</\1>", "", text, flags=re.I)
    text = re.sub(r"\son\w+=\"[^\"]*\"", "", text, flags=re.I)
    return text.strip()


def compose_email_html(role: str, scraped: dict, greeting_name: str | None = None) -> str:
    """LLM briefing from claim JSON; falls back to a structured template."""
    payload = claim_payload(scraped, role)
    name = greeting_name or payload.get("claimant_name") or "there"
    fallback = _fallback_html(role, payload, name)
    system = SYSTEM_EXAMINER if role == "examiner" else SYSTEM_CLAIMANT
    prompt = (
        f"Recipient name: {name}\n"
        f"Write the email body for this claim file:\n"
        f"{json.dumps(payload, indent=2)}\n"
    )
    try:
        html = _clean_html(complete(prompt, system=system, temperature=0.0, max_tokens=900))
        if "<" in html and len(html) > 80:
            return html
    except Exception as exc:  # noqa: BLE001
        print(f"[notify] LLM email brief failed ({exc.__class__.__name__}); using template")
    return fallback
