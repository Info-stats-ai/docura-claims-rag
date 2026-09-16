"""
Robust PDF text extraction — five-stage cascade:

1. PyMuPDF text layer  — fast, free; covers ~80% of system-generated PDFs.
2. pdfplumber          — table-aware; catches two-column / complex layouts.
3. Claude vision       — LLM reads the page as an image; handles anything
                         messy, scanned, or structurally complex.
                         Only fires when stages 1-2 return weak text AND
                         ANTHROPIC_API_KEY is set. Zero cost on clean pages.
4. Tesseract OCR       — offline fallback if Anthropic is unavailable.
5. failed              — corrupt / encrypted page; flagged for manual review.

Every page records which stage produced its text and a confidence level.
"""

from __future__ import annotations

import base64
import io
import re
import warnings

import pymupdf as fitz  # PyMuPDF


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Normalise whitespace, strip PDF boilerplate headers/footers."""
    if not text:
        return ""
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.splitlines()]
    cleaned = []
    for line in lines:
        if re.fullmatch(r"(PAGE\s+\d+\s+OF\s+\d+|DOCUMENT IMAGING|\d+)", line, re.I):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def _is_garbage(text: str, threshold: float = 0.15) -> bool:
    """Return True when too many characters look like encoding artefacts."""
    if not text:
        return True
    non_printable = sum(
        1 for c in text
        if ord(c) > 127 or (ord(c) < 32 and c not in "\n\t")
    )
    return (non_printable / max(len(text), 1)) > threshold


def _has_real_text(text: str, min_chars: int = 30) -> bool:
    return bool(text) and len(text.strip()) >= min_chars and not _is_garbage(text)


def _page_to_png_b64(fitz_page, dpi: int = 144) -> str:
    """Rasterise a PyMuPDF page to a base64-encoded PNG string."""
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = fitz_page.get_pixmap(matrix=mat)
    return base64.standard_b64encode(pix.tobytes("png")).decode()


# ---------------------------------------------------------------------------
# Stage 2: pdfplumber (table-aware)
# ---------------------------------------------------------------------------

def _extract_with_pdfplumber(path: str, page_index: int) -> str | None:
    """Extract one page with pdfplumber; returns None on any error."""
    try:
        import pdfplumber
        with pdfplumber.open(path) as doc:
            if page_index >= len(doc.pages):
                return None
            page = doc.pages[page_index]
            parts: list[str] = []
            for table in page.extract_tables() or []:
                for row in table:
                    row_text = "  |  ".join(cell or "" for cell in row if cell is not None)
                    if row_text.strip():
                        parts.append(row_text)
            plain = page.extract_text() or ""
            if plain.strip():
                parts.append(plain)
            return "\n".join(parts).strip() or None
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Stage 3: Claude vision (LLM extraction)
# ---------------------------------------------------------------------------

def _extract_with_claude(fitz_page, claim_id: str = "") -> str | None:
    """
    Ask Claude to read the page as an image and return clean extracted text.

    Uses claude-haiku-4-5 (fast, cheap). Falls back to None on any API error
    so the cascade continues to Tesseract without crashing.
    """
    try:
        import anthropic
        from dotenv import load_dotenv
        import os
        load_dotenv()
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        model = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
        if not api_key:
            return None

        img_b64 = _page_to_png_b64(fitz_page, dpi=144)
        context = f" from insurance claim {claim_id}" if claim_id else ""
        system = (
            "You are a precise document transcription assistant for insurance claims. "
            "Extract text exactly as it appears. Never add commentary or summaries."
        )
        prompt = (
            f"This is a page{context}. "
            "Extract ALL text exactly as it appears on this page. "
            "Preserve table structure using ' | ' between columns. "
            "Skip decorative borders and pure page-number lines like 'PAGE 1 OF 4'. "
            "Return only the extracted text — no preamble, no explanations."
        )

        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": img_b64,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        text = "".join(
            block.text for block in resp.content if getattr(block, "text", None)
        ).strip()
        return text or None

    except Exception as exc:  # noqa: BLE001
        print(f"[pdf] Claude vision failed ({exc.__class__.__name__}): {exc} — falling back")
        return None


# ---------------------------------------------------------------------------
# Stage 4: Tesseract OCR (offline fallback)
# ---------------------------------------------------------------------------

def _ocr_page(fitz_page) -> str | None:
    """Rasterise at 300 dpi and run Tesseract. Returns None on failure."""
    try:
        import pytesseract
        from PIL import Image

        mat = fitz.Matrix(300 / 72, 300 / 72)
        pix = fitz_page.get_pixmap(matrix=mat)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img, lang="eng")
        return text.strip() or None
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def extract_pdf(path: str, claim_id: str = "") -> dict:
    """
    Extract text from every page of *path* using the five-stage cascade.

    Args:
        path:     Path to the PDF file.
        claim_id: Optional claim ID passed to Claude for better context.

    Returns::
        {
          "path":        str,
          "num_pages":   int,
          "needs_review": bool,   # True if any page fell through to stage 5
          "pages": [
            {
              "page":       int,   # 1-based
              "text":       str | None,
              "source":     "text_layer" | "pdfplumber" | "claude_vision"
                            | "ocr" | "failed",
              "confidence": "high" | "medium" | "low",
            }
          ]
        }
    """
    doc = fitz.open(path)
    pages_out: list[dict] = []

    for i, fitz_page in enumerate(doc):
        page_no = i + 1
        result: dict = {
            "page": page_no,
            "text": None,
            "source": "failed",
            "confidence": "low",
        }

        # --- Stage 1: PyMuPDF text layer ---
        raw = fitz_page.get_text()
        if _has_real_text(raw):
            result["text"] = _clean_text(raw)
            result["source"] = "text_layer"
            result["confidence"] = "high"
            pages_out.append(result)
            continue

        # --- Stage 2: pdfplumber (tables / complex layout) ---
        plumber_text = _extract_with_pdfplumber(path, i)
        if plumber_text and _has_real_text(plumber_text):
            result["text"] = _clean_text(plumber_text)
            result["source"] = "pdfplumber"
            result["confidence"] = "medium"
            pages_out.append(result)
            continue

        # --- Stage 3: Claude vision (LLM; only when API key is set) ---
        claude_text = _extract_with_claude(fitz_page, claim_id=claim_id)
        if claude_text and _has_real_text(claude_text):
            result["text"] = _clean_text(claude_text)
            result["source"] = "claude_vision"
            result["confidence"] = "high"   # LLM understands context — high confidence
            pages_out.append(result)
            continue

        # --- Stage 4: Tesseract OCR (offline fallback) ---
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ocr_text = _ocr_page(fitz_page)
        if ocr_text and _has_real_text(ocr_text):
            result["text"] = _clean_text(ocr_text)
            result["source"] = "ocr"
            result["confidence"] = "medium"
            pages_out.append(result)
            continue

        # --- Stage 5: Give up — flag for manual review ---
        result["text"] = None
        result["source"] = "failed"
        result["confidence"] = "low"
        pages_out.append(result)

    doc.close()
    return {
        "path": path,
        "num_pages": len(pages_out),
        "pages": pages_out,
        "needs_review": any(p["confidence"] == "low" for p in pages_out),
    }


# ---------------------------------------------------------------------------
# CLI: python extract_pdf.py path/to/file.pdf [claim_id]
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python extract_pdf.py <path/to/file.pdf> [claim_id]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    cid = sys.argv[2] if len(sys.argv) > 2 else ""
    result = extract_pdf(pdf_path, claim_id=cid)

    print(f"Pages: {result['num_pages']}  |  needs_review: {result['needs_review']}")
    for page in result["pages"]:
        preview = (page["text"] or "")[:150].replace("\n", " ")
        print(f"  p{page['page']} [{page['source']} / {page['confidence']}]: {preview}")
    print("\n--- Full JSON ---")
    print(json.dumps(result, indent=2))
