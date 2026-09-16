"""
Email notifications via Resend (https://resend.com).

How to set up (one-time, free):
  1. Create a free account at https://resend.com
  2. Get your API key from https://resend.com/api-keys
  3. Add to .env:
       RESEND_API_KEY=re_xxxxxxxxxxxx
       NOTIFY_EMAIL_FROM=onboarding@resend.dev    # free test sender, no domain needed
       EXAMINER_EMAIL=examiner@gmail.com          # per-user email addresses
       CLAIMANT_EMAIL=claimant@gmail.com

Per-user emails:
  - Examiners get the full summary + grounded report (all fields, notes, payments)
  - Claimants get a shorter status-only email (no internal diary notes)

If RESEND_API_KEY is not set, all send functions are a no-op.
"""

from __future__ import annotations

import os
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

RESEND_API_KEY = os.getenv("RESEND_API_KEY", "").strip()
NOTIFY_FROM = os.getenv("NOTIFY_EMAIL_FROM", "").strip()


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------

def _base_html(claim_id: str, body_html: str, now: str) -> str:
    return f"""
    <html><body style="font-family:Georgia,serif;max-width:720px;margin:auto;padding:24px;color:#1b2430;">
      <h2 style="border-bottom:2px solid #1f4e79;padding-bottom:8px;color:#1f4e79;">
        Docura — Claim {claim_id}
      </h2>
      <p style="color:#777;font-size:0.9em;">Generated automatically on {now}.</p>
      <hr style="border:0;border-top:1px solid #ddd;">
      {body_html}
      <hr style="border:0;border-top:1px solid #ddd;margin-top:32px;">
      <p style="color:#aaa;font-size:0.78em;">
        This email was sent automatically by Docura.
        All answers are grounded in the claim file only — no AI memory or inference.
      </p>
    </body></html>
    """


def _send(to_email: str, subject: str, html: str) -> bool:
    """Core send — returns True on success, False on any failure (never raises)."""
    if not RESEND_API_KEY:
        print(
            "[notify] RESEND_API_KEY not set — email skipped. "
            "Add it to .env to enable notifications."
        )
        return False
    if not NOTIFY_FROM:
        print("[notify] NOTIFY_EMAIL_FROM not set — email skipped.")
        return False
    if not to_email:
        print("[notify] No recipient address — email skipped.")
        return False
    try:
        import resend
        resend.api_key = RESEND_API_KEY
        response = resend.Emails.send({
            "from": NOTIFY_FROM,
            "to": [to_email],
            "subject": subject,
            "html": html,
        })
        print(f"[notify] ✉ Sent to {to_email} — id: {response.get('id') or response}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[notify] Failed to send to {to_email}: {exc.__class__.__name__}: {exc}")
        return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def send_examiner_summary(
    claim_id: str,
    summary: str,
    to_email: str,
    report_path: str | None = None,
) -> bool:
    """
    Full claim summary for the examiner — includes all fields, notes, payments,
    requirements, and PDF-sourced content.
    """
    now = datetime.now().strftime("%B %d, %Y at %I:%M %p")
    subject = f"[Examiner] Claim {claim_id} — automated summary ({now})"
    summary_html = summary.replace("\n", "<br>")
    report_note = (
        f"<p style='color:#555;font-size:0.9em;'>Full report: <code>{report_path}</code></p>"
        if report_path else ""
    )
    body = f"""
    <p><strong>Full claim summary — examiner view</strong></p>
    <div style="background:#f9f8f5;padding:16px;border-radius:8px;line-height:1.8;">
      {summary_html}
    </div>
    {report_note}
    """
    return _send(to_email, subject, _base_html(claim_id, body, now))


def send_claimant_status(
    claim_id: str,
    status: str,
    claimant_name: str,
    to_email: str,
    payments: list[dict] | None = None,
) -> bool:
    """
    Shorter status-only email for the claimant.
    Does NOT include internal diary notes or adjuster comments.
    """
    now = datetime.now().strftime("%B %d, %Y at %I:%M %p")
    subject = f"Your claim {claim_id} — status update"

    pay_rows = ""
    if payments:
        rows = "".join(
            f"<tr>"
            f"<td style='padding:6px 8px;'>{p.get('Transaction Date','')}</td>"
            f"<td style='padding:6px 8px;'>{p.get('Payment Type','')}</td>"
            f"<td style='padding:6px 8px;'>{p.get('Amount','')}</td>"
            f"<td style='padding:6px 8px;'>{p.get('Status','')}</td>"
            f"</tr>"
            for p in payments
        )
        pay_rows = f"""
        <p><strong>Payments on your claim:</strong></p>
        <table style="border-collapse:collapse;width:100%;font-size:0.95em;">
          <thead style="background:#eef3f8;">
            <tr>
              <th style="padding:6px 8px;text-align:left;">Date</th>
              <th style="padding:6px 8px;text-align:left;">Type</th>
              <th style="padding:6px 8px;text-align:left;">Amount</th>
              <th style="padding:6px 8px;text-align:left;">Status</th>
            </tr>
          </thead>
          <tbody>{rows}</tbody>
        </table>
        """

    body = f"""
    <p>Dear {claimant_name},</p>
    <p>Here is the latest status of your claim <strong>{claim_id}</strong>:</p>
    <p style="font-size:1.1em;padding:12px;background:#eef3f8;border-radius:8px;">
      <strong>Status: {status}</strong>
    </p>
    {pay_rows}
    <p style="color:#555;">
      If you have questions about your claim, you can log in to the Docura portal
      at <a href="http://127.0.0.1:8000">http://127.0.0.1:8000</a> and ask the claim chatbot.
    </p>
    """
    return _send(to_email, subject, _base_html(claim_id, body, now))


def send_to_user(
    user,
    claim_id: str,
    summary: str = "",
    report_path: str | None = None,
    scraped: dict | None = None,
) -> bool:
    """Send one role-appropriate email. Claude writes the body from the claim file."""
    if not user.email:
        print(f"[notify] {user.id} has no email address — skipping")
        return False
    if not scraped:
        print("[notify] No claim file provided — email skipped.")
        return False
    from rag.email_brief import compose_email_html

    body_html = compose_email_html(
        role=user.role,
        scraped=scraped,
        greeting_name=user.claimant_name or user.display_name,
    )
    now = datetime.now().strftime("%B %d, %Y at %I:%M %p")
    if user.role == "examiner":
        subject = f"[Examiner] Claim {claim_id} — briefing ({now})"
    else:
        subject = f"Your claim {claim_id} — status update"
    return _send(user.email, subject, _base_html(claim_id, body_html, now))


def send_all_users(
    claim_id: str,
    summary: str,
    report_path: str | None = None,
    scraped: dict | None = None,
) -> None:
    """
    Email every user who is granted this claim.
    Used when a *new* claim ID is scraped, not on every pipeline run.
    """
    from app.acl import allowed_claim_ids
    from app.users import _USERS

    sent = 0
    for _user_id, (user, _) in _USERS.items():
        if claim_id not in set(allowed_claim_ids(user)):
            continue
        if send_to_user(user, claim_id, summary, report_path, scraped):
            sent += 1

    print(f"[notify] Sent {sent} email(s) for claim {claim_id}")


# ---------------------------------------------------------------------------
# Backwards-compatible single-address function (kept for direct calls)
# ---------------------------------------------------------------------------

def send_claim_summary(
    claim_id: str,
    summary: str,
    report_path: str | None = None,
    to_email: str | None = None,
) -> bool:
    """
    Send to one explicit address (or falls back to NOTIFY_EMAIL_TO env var).
    For per-user dispatch use send_all_users() instead.
    """
    recipient = to_email or os.getenv("NOTIFY_EMAIL_TO", "").strip()
    if not recipient:
        print("[notify] No recipient — set NOTIFY_EMAIL_TO or pass to_email=")
        return False
    return send_examiner_summary(claim_id, summary, recipient, report_path)
