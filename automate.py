"""
Claims click-automation, all visible claims, self-discovering.

Two modes:

  --discover   Logs in, walks as far as the current (placeholder) selectors
               allow, and DUMPS the real page HTML + a screenshot at every
               stage into debug/. Never guesses past a failure — it stops
               and shows you exactly what's on screen at the point it broke.

  (default)    Full run: login -> list -> open each claim ->
               extract fields -> download PDFs -> save JSON per claim.

Fill in ARTIFACT below using what debug/ shows you after each --discover run.
Re-run --discover after each fix. This loop is meant to be run by an agent
(Cursor) that can actually see the dumped HTML/screenshots, not guessed blind.
"""

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from playwright.async_api import async_playwright, Page, TimeoutError as PWTimeout

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEBUG_DIR = Path("debug")
OUTPUT_DIR = Path("scraped_claims")
DEBUG_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

BASE_URL = os.environ.get("NORTHSTAR_BASE_URL", "").strip().rstrip("/")

LIST_COLUMNS = [
    "claim_number",
    "claimant_name",
    "date_of_loss",
    "line_cause",
    "policy_number",
    "status",
    "examiner",
]

FIELD_NAME_MAP = {
    "Claim Number": "claim_number",
    "Claim No.": "claim_number",
    "Claimant": "claimant_name",
    "Claimant Name": "claimant_name",
    "Status": "status",
    "Loss Status": "status",
    "Assigned Examiner": "examiner",
    "Policy Number": "policy_number",
    "Line / Cause": "line_cause",
    "Date of Loss": "date_of_loss",
    "Date Reported": "date_reported",
    "Telephone": "telephone",
    "E-mail Address": "email",
    "Mailing Address": "mailing_address",
    "Loss Description": "loss_description",
    "Adjuster Assignment": "adjuster_assignment",
}


# ---------------------------------------------------------------------------
# Recorded artifact — the ONLY place selectors live. Update this after
# reading debug/*.html and debug/*.png. Never hardcode a selector elsewhere.
# ---------------------------------------------------------------------------
ARTIFACT = {
    "version": 1,
    "base_url": BASE_URL,
    "login": {
        "path": "/",
        "user_field": "input#username",
        "pass_field": "input#password",
        "submit": "form.login-panel button:has-text('Log On')",
    },
    "claims_list": {
        "path": "/claims",
        "row_selector": "table.data-table tbody tr",
        "claim_link_selector": "a[href^='/claims/']",
        "next_page_selector": ".pager button:has-text('Next >')",
    },
    "claim_detail": {
        "trigger": "link",
        "expand_selector": None,
        "link_selector": "a[href^='/claims/']",
        "ready_selector": "dl.field-grid",
        "tabs_selector": "nav.tabs button",
        "field_selectors": {
            "Claim Number": ".claim-banner div:nth-child(1) b",
            "Claimant": ".claim-banner div:nth-child(2) b",
            "Status": ".claim-banner div:nth-child(3) b",
            "Assigned Examiner": ".claim-banner div:nth-child(4) b",
            "Claim No.": "dl.field-grid dt:has-text('Claim No.') + dd",
            "Loss Status": "dl.field-grid dt:has-text('Loss Status') + dd",
            "Policy Number": "dl.field-grid dt:has-text('Policy Number') + dd",
            "Line / Cause": "dl.field-grid dt:has-text('Line / Cause') + dd",
            "Date of Loss": "dl.field-grid dt:has-text('Date of Loss') + dd",
            "Date Reported": "dl.field-grid dt:has-text('Date Reported') + dd",
            "Claimant Name": "dl.field-grid dt:has-text('Claimant Name') + dd",
            "Telephone": "dl.field-grid dt:has-text('Telephone') + dd",
            "E-mail Address": "dl.field-grid dt:has-text('E-mail Address') + dd",
            "Mailing Address": "dl.field-grid dt:has-text('Mailing Address') + dd",
            "Loss Description": ".sub-panel:has-text('Loss Description') p",
            "Adjuster Assignment": ".sub-panel:has-text('Adjuster Assignment') p",
        },
        "pdf_link_selector": "a.small-button[href*='/api/documents/']",
        "tab_names": ["Claim Summary", "Notes", "Documents", "Payments", "Requirements"],
    },
}


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_").lower()


def clean_previous_claim_outputs() -> None:
    for path in OUTPUT_DIR.glob("*.json"):
        if path.name in {"mrr_eval.json", "index_manifest.json"}:
            continue
        path.unlink()
    for path in OUTPUT_DIR.glob("*_doc_*.pdf"):
        path.unlink()


async def dump(page: Page, name: str):
    """Save both HTML and a screenshot — HTML for exact selectors, screenshot
    for a human/agent to sanity-check what it actually looks like."""
    (DEBUG_DIR / f"{name}.html").write_text(await page.content())
    await page.screenshot(path=str(DEBUG_DIR / f"{name}.png"), full_page=True)
    print(f"[dump] wrote debug/{name}.html and debug/{name}.png")


async def wait_text_gone(page: Page, needle: str, timeout: int = 20000):
    await page.wait_for_function(
        """(text) => !(document.body && document.body.innerText.includes(text))""",
        arg=needle,
        timeout=timeout,
    )


async def login(page: Page, user: str, password: str):
    cfg = ARTIFACT["login"]
    if not ARTIFACT["base_url"]:
        print("[stop] NORTHSTAR_BASE_URL must be set in .env")
        return False
    await page.goto(ARTIFACT["base_url"] + cfg["path"])
    await dump(page, "00_login_page_before")
    user_el = await page.query_selector(cfg["user_field"])
    pass_el = await page.query_selector(cfg["pass_field"])
    submit_el = await page.query_selector(cfg["submit"])
    if not user_el:
        print(f"[stop] waiting for selector '{cfg['user_field']}' — "
              f"check debug/00_login_page_before.html")
        return False
    if not pass_el:
        print(f"[stop] waiting for selector '{cfg['pass_field']}' — "
              f"check debug/00_login_page_before.html")
        return False
    if not submit_el:
        print(f"[stop] waiting for selector '{cfg['submit']}' — "
              f"check debug/00_login_page_before.html")
        return False
    await page.fill(cfg["user_field"], user)
    await page.fill(cfg["pass_field"], password)
    await page.click(cfg["submit"])
    try:
        await page.wait_for_selector(ARTIFACT["claims_list"]["row_selector"], timeout=20000)
    except PWTimeout:
        await dump(page, "01_after_login")
        print("[stop] login did not reach the claims list — "
              "check debug/01_after_login.html")
        return False
    await dump(page, "01_after_login")
    return True


async def go_to_claims_list(page: Page):
    cfg = ARTIFACT["claims_list"]
    if cfg["path"] not in page.url or await page.query_selector(cfg["row_selector"]) is None:
        await page.goto(ARTIFACT["base_url"] + cfg["path"])
        await page.wait_for_selector(cfg["row_selector"], timeout=20000)
    await dump(page, "02_list")


async def extract_table_row(row) -> dict:
    cells = await row.query_selector_all("td")
    out = {}
    for i, key in enumerate(LIST_COLUMNS):
        if i >= len(cells):
            print(f"[warn] claims list row missing column for '{key}'")
            continue
        out[key] = (await cells[i].inner_text()).strip()
    return out


async def collect_claim_rows(page: Page) -> list[dict]:
    cfg = ARTIFACT["claims_list"]
    rows = await page.query_selector_all(cfg["row_selector"])
    claims = []
    for row in rows:
        table_row = await extract_table_row(row)
        link = await row.query_selector(cfg["claim_link_selector"])
        href = await link.get_attribute("href") if link else None
        if not href:
            print(f"[warn] no claim link found for row: {table_row}")
            continue
        claims.append({"table_row": table_row, "href": href})
    return claims


async def collect_all_claim_rows(page: Page) -> list[dict]:
    cfg = ARTIFACT["claims_list"]
    claims = []
    seen_hrefs = set()

    while True:
        page_claims = await collect_claim_rows(page)
        for claim in page_claims:
            if claim["href"] in seen_hrefs:
                continue
            seen_hrefs.add(claim["href"])
            claims.append(claim)

        next_button = await page.query_selector(cfg["next_page_selector"])
        if not next_button or await next_button.is_disabled():
            break

        previous_first_href = page_claims[0]["href"] if page_claims else ""
        await next_button.click()
        try:
            await page.wait_for_function(
                """({ selector, previous }) => {
                    const link = document.querySelector(selector);
                    return link && link.getAttribute('href') !== previous;
                }""",
                arg={
                    "selector": cfg["claim_link_selector"],
                    "previous": previous_first_href,
                },
                timeout=20000,
            )
        except PWTimeout:
            await dump(page, "02_list_pagination_timeout")
            print("[warn] pagination did not advance; stopping list collection")
            break

    await dump(page, "02_list_all_pages_done")
    return claims


async def open_claim(page: Page, href: str, dump_name: str = "03_detail") -> bool:
    detail_cfg = ARTIFACT["claim_detail"]
    url = href if href.startswith("http") else ARTIFACT["base_url"] + href
    await page.goto(url)
    try:
        await wait_text_gone(page, "Opening claim file")
        await page.wait_for_selector(detail_cfg["ready_selector"], timeout=20000)
    except PWTimeout:
        await dump(page, dump_name)
        print(f"[stop] claim detail did not load selector "
              f"'{detail_cfg['ready_selector']}' for {url}")
        return False

    await dump(page, dump_name)
    return True


async def open_first_claim(page: Page):
    cfg = ARTIFACT["claims_list"]
    detail_cfg = ARTIFACT["claim_detail"]
    rows = await page.query_selector_all(cfg["row_selector"])
    if not rows:
        print(f"[warn] no rows matched selector '{cfg['row_selector']}' — "
              f"check debug/02_list.html for the real table markup.")
        return None, {}
    row = rows[0]
    table_row = await extract_table_row(row)

    if detail_cfg["trigger"] == "row_click":
        await row.click()
    elif detail_cfg["trigger"] == "expand_icon":
        icon = await row.query_selector(detail_cfg["expand_selector"])
        if not icon:
            print(f"[stop] expand_selector '{detail_cfg['expand_selector']}' "
                  f"matched nothing")
            return None, table_row
        await icon.click()
    elif detail_cfg["trigger"] == "link":
        link = await row.query_selector(detail_cfg["link_selector"])
        if not link:
            print(f"[stop] link selector '{detail_cfg['link_selector']}' "
                  f"matched nothing in the first row")
            return None, table_row
        href = await link.get_attribute("href")
        if not href:
            print("[stop] first row link has no href")
            return None, table_row
        ok = await open_claim(page, href)
        return (row if ok else None), table_row
    else:
        print(f"[stop] unknown claim_detail.trigger '{detail_cfg['trigger']}'")
        return None, table_row


async def extract_detail_fields(page: Page) -> dict:
    cfg = ARTIFACT["claim_detail"]
    out = {}
    for label, selector in cfg["field_selectors"].items():
        el = await page.query_selector(selector)
        if el is None:
            print(f"[warn] field selector '{selector}' for '{label}' matched nothing")
            value = None
        else:
            value = (await el.inner_text()).strip()
        key = FIELD_NAME_MAP.get(label, label)
        if value is None:
            if key not in out:
                out[key] = None
            continue
        if key in out and out[key] not in (None, value):
            print(f"[warn] '{key}' already set to a different detail value; "
                  f"keeping both via label '{label}'")
            out[label] = value
        else:
            out[key] = value
    return out


async def click_tab(page: Page, name: str):
    button = await page.query_selector(f"nav.tabs button:has-text('{name}')")
    if not button:
        print(f"[warn] tab button '{name}' matched nothing")
        return False
    await button.click()
    try:
        await wait_text_gone(page, f"Loading {name.lower()}")
    except PWTimeout:
        print(f"[warn] timed out waiting for tab '{name}' to finish loading")
    return True


async def scrape_table_rows(page: Page) -> list:
    return await page.evaluate(
        """() => {
          const table = document.querySelector('.detail-panel table.data-table');
          if (!table) return [];
          const headers = [...table.querySelectorAll('thead th')].map(th => th.innerText.trim());
          return [...table.querySelectorAll('tbody tr')].map(tr => {
            const cells = [...tr.querySelectorAll('td')].map(td => td.innerText.trim());
            const row = {};
            headers.forEach((h, i) => { row[h] = cells[i] ?? null; });
            const link = tr.querySelector('a');
            if (link) {
              row['href'] = link.getAttribute('href');
              row['link_text'] = link.innerText.trim();
            }
            return row;
          });
        }"""
    )


async def scrape_tabs(page: Page) -> dict:
    tabs = {}
    for name in ["Notes", "Documents", "Payments", "Requirements"]:
        ok = await click_tab(page, name)
        if not ok:
            tabs[name.lower()] = []
            continue
        await dump(page, f"03_detail_{name.lower()}")
        tabs[name.lower()] = await scrape_table_rows(page)
    await click_tab(page, "Claim Summary")
    return tabs


async def download_pdfs(page: Page, file_prefix: str) -> list:
    cfg = ARTIFACT["claim_detail"]
    await click_tab(page, "Documents")
    links = await page.query_selector_all(cfg["pdf_link_selector"])
    if not links:
        print(f"[warn] no PDF links matched selector '{cfg['pdf_link_selector']}'")
        return []
    paths = []
    for i, link in enumerate(links):
        dest = OUTPUT_DIR / f"{file_prefix}_doc_{i}.pdf"
        href = await link.get_attribute("href")
        saved = False
        try:
            async with page.expect_download(timeout=4000) as dl_info:
                await link.click()
            download = await dl_info.value
            await download.save_as(str(dest))
            saved = True
        except PWTimeout:
            if not href:
                print(f"[warn] click on PDF link did not trigger a download "
                      f"(href={href}) — it may open in a new tab/viewer instead. "
                      f"Check debug/03_detail.html.")
                continue
            url = href if href.startswith("http") else ARTIFACT["base_url"] + href
            response = await page.request.get(url)
            if not response.ok:
                print(f"[warn] PDF fetch failed for '{url}' "
                      f"(status={response.status})")
                continue
            body = await response.body()
            dest.write_bytes(body)
            cd = response.headers.get("content-disposition", "")
            match = re.search(r'filename="?([^"]+)"?', cd)
            if match:
                named = OUTPUT_DIR / match.group(1)
                named.write_bytes(body)
            saved = True
            print(f"[pdf] fetched {dest} from {href} (viewer/new-tab fallback)")
        if saved:
            paths.append(str(dest))
            if dest.exists() and dest.stat().st_size:
                print(f"[pdf] saved {dest}")
    return paths


async def scrape_current_claim(page: Page, table_row: dict, claim_index: int) -> dict:
    detail_fields = await extract_detail_fields(page)
    tabs = await scrape_tabs(page)
    claim_id = (
        detail_fields.get("claim_number")
        or table_row.get("claim_number")
        or f"claim_{claim_index}"
    )
    pdf_paths = await download_pdfs(page, safe_filename(claim_id))

    return {
        "claim_id": claim_id,
        "table_row": table_row,
        "detail_fields": detail_fields,
        "notes": tabs.get("notes", []),
        "documents": tabs.get("documents", []),
        "payments": tabs.get("payments", []),
        "requirements": tabs.get("requirements", []),
        "pdf_paths": pdf_paths,
    }


async def run(mode: str, user: str, password: str):
    async with async_playwright() as p:
        # headed + slowed down on purpose: this is meant to be watched,
        # by you or by an agent reading the trace, while selectors are wrong.
        browser = await p.chromium.launch(headless=False, slow_mo=150)
        page = await browser.new_page()

        ok = await login(page, user, password)
        if not ok:
            await browser.close()
            return

        await go_to_claims_list(page)
        claims = await collect_all_claim_rows(page)
        print(f"[list] found {len(claims)} claim row(s)")
        if not claims:
            print("[stop] no claim links found — check debug/02_list.html")
            await browser.close()
            return []

        if mode == "discover":
            row, _table_row = await open_first_claim(page)
            if row is None:
                print("[stop] could not open a claim — fix claims_list.row_selector "
                      "using debug/02_list.html and re-run.")
                await browser.close()
                return []

            print("[discover] stopped after opening the first claim. "
                  "Inspect debug/03_detail.html, fill in "
                  "claim_detail.field_selectors and pdf_link_selector, "
                  "then re-run without --discover.")
            await browser.close()
            return []

        clean_previous_claim_outputs()
        written = []
        for claim_index, item in enumerate(claims, 1):
            print(f"[claim {claim_index}/{len(claims)}] opening {item['href']}")
            ok = await open_claim(page, item["href"], dump_name=f"03_detail_claim_{claim_index}")
            if not ok:
                continue

            record = await scrape_current_claim(page, item["table_row"], claim_index)
            out_path = OUTPUT_DIR / f"{safe_filename(record['claim_id'])}.json"
            out_path.write_text(json.dumps(record, indent=2))
            written.append(str(out_path))
            print(f"[done] wrote {out_path} ({record['claim_id']})")

        await browser.close()
        return written


async def main(mode: str = "full"):
    user = os.environ.get("NORTHSTAR_USER")
    password = os.environ.get("NORTHSTAR_PASS")
    if not user or not password:
        print("[stop] NORTHSTAR_USER and NORTHSTAR_PASS must be set "
              "(via .env or the environment). Values are not printed.")
        sys.exit(1)

    return await run(mode=mode, user=user, password=password)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--discover", action="store_true")
    args = parser.parse_args()

    asyncio.run(main(mode="discover" if args.discover else "full"))
