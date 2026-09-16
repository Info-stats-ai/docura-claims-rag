"""
Docura automated pipeline scheduler.

Runs three jobs on a configurable schedule:

  1. scrape   — Playwright scrapes the claims portal → scraped_claims/*.json
  2. process  — PDF extraction + merge + summary; email only for brand-new claim IDs
  3. index    — Re-chunk and re-upsert all chunks into Pinecone

Default schedule (all times are local):
  - scrape + process + index: every day at 02:00 AM
  - Also runs once immediately on startup (so you can test without waiting)

Override via env:
  SCHEDULE_HOUR=2          # hour to run (0-23, default 2)
  SCHEDULE_MINUTE=0        # minute (default 0)
  SCHEDULE_RUN_NOW=true    # run immediately on start (default true)

Usage:
  python scheduler.py             — run forever (daily at 02:00)
  python scheduler.py --now       — run the full pipeline once right now, then exit
  python scheduler.py --status    — show next scheduled run and exit
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
log_file = LOG_DIR / f"scheduler_{datetime.now().strftime('%Y%m%d')}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ],
)
log = logging.getLogger("docura.scheduler")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SCHEDULE_HOUR = int(os.getenv("SCHEDULE_HOUR", "2"))
SCHEDULE_MINUTE = int(os.getenv("SCHEDULE_MINUTE", "0"))
RUN_NOW = os.getenv("SCHEDULE_RUN_NOW", "true").lower() == "true"

SCRAPED_DIR = Path("scraped_claims")


def claim_json_paths() -> list[Path]:
    return [
        path for path in sorted(SCRAPED_DIR.glob("*.json"))
        if path.name not in {"mrr_eval.json", "index_manifest.json"}
    ]


# ---------------------------------------------------------------------------
# Step 1 — Scrape (Playwright)
# ---------------------------------------------------------------------------

def step_scrape() -> bool:
    """
    Run automate.py in full mode to scrape the claims portal.
    Returns True on success, False on failure.
    """
    log.info("=== STEP 1: Scraping claims portal ===")
    from automate import main as automate_main
    try:
        asyncio.run(automate_main())
        claim_paths = claim_json_paths()
        if claim_paths:
            ids = [json.loads(path.read_text()).get("claim_id") for path in claim_paths]
            log.info("Scrape OK — %d claim(s): %s", len(ids), ", ".join(filter(None, ids)))
            return True
        else:
            log.error("Scrape completed but no claim JSON files were written")
            return False
    except Exception:
        log.error("Scrape failed:\n%s", traceback.format_exc())
        return False


# ---------------------------------------------------------------------------
# Step 2 — Process (PDF extraction + summary + email)
# ---------------------------------------------------------------------------

def step_process() -> bool:
    """
    Run run_pipeline.py: extract PDFs, merge, summarise, email.
    Returns True on success.
    """
    log.info("=== STEP 2: Processing claim (PDF extraction + summary + email) ===")
    try:
        from run_pipeline import main as pipeline_main
        pipeline_main()
        log.info("Process OK")
        return True
    except Exception:
        log.error("Process failed:\n%s", traceback.format_exc())
        return False


# ---------------------------------------------------------------------------
# Step 3 — Index (re-embed and upsert into Pinecone)
# ---------------------------------------------------------------------------

def step_index() -> bool:
    """
    Re-chunk and re-upsert all claim vectors into Pinecone.
    Returns True on success.
    """
    log.info("=== STEP 3: Re-indexing into Pinecone ===")
    try:
        from rag.index import index_claim
        manifest = index_claim()
        log.info(
            "Index OK — %d chunks via %s (%s, %d-d)",
            manifest["n_chunks"],
            manifest["backend"],
            manifest["embedder"],
            manifest["dim"],
        )
        return True
    except Exception:
        log.error("Index failed:\n%s", traceback.format_exc())
        return False


# ---------------------------------------------------------------------------
# Full pipeline (all 3 steps)
# ---------------------------------------------------------------------------

def run_full_pipeline(skip_scrape: bool = False) -> dict:
    """
    Run all three steps in sequence. Each step is independent — a failure
    in step 1 skips step 2 but step 3 still runs on the existing index.
    Returns a summary dict.
    """
    started = datetime.now()
    log.info("━━━ Docura pipeline starting — %s ━━━", started.strftime("%Y-%m-%d %H:%M:%S"))

    results: dict[str, bool | str] = {}

    if skip_scrape:
        log.info("Skipping scrape (--skip-scrape flag set)")
        results["scrape"] = "skipped"
        scrape_ok = bool(claim_json_paths())
    else:
        results["scrape"] = step_scrape()
        scrape_ok = bool(results["scrape"])

    if scrape_ok:
        results["process"] = step_process()
    else:
        log.warning("Skipping process step because scrape failed or was skipped without data")
        results["process"] = "skipped"

    # Always attempt re-index — keeps Pinecone fresh even on partial failures
    results["index"] = step_index()

    elapsed = (datetime.now() - started).total_seconds()
    results["elapsed_seconds"] = round(elapsed, 1)
    results["finished_at"] = datetime.now().isoformat()

    status = "OK" if all(v is True or v == "skipped" for v in results.values() if v != "skipped") else "PARTIAL"
    log.info(
        "━━━ Pipeline %s in %.1fs — scrape=%s process=%s index=%s ━━━",
        status, elapsed,
        results["scrape"], results["process"], results["index"],
    )

    # Write a run log
    run_log = LOG_DIR / "last_run.json"
    run_log.write_text(json.dumps(results, indent=2, default=str))
    return results


# ---------------------------------------------------------------------------
# Scheduler (APScheduler)
# ---------------------------------------------------------------------------

def start_scheduler(skip_scrape: bool = False) -> None:
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    scheduler = BlockingScheduler(timezone="local")

    scheduler.add_job(
        lambda: run_full_pipeline(skip_scrape=skip_scrape),
        trigger=CronTrigger(hour=SCHEDULE_HOUR, minute=SCHEDULE_MINUTE),
        id="docura_pipeline",
        name="Docura daily claims pipeline",
        misfire_grace_time=3600,   # if the machine was asleep, run within 1 hr
        replace_existing=True,
    )

    next_run = scheduler.get_job("docura_pipeline").next_run_time
    log.info(
        "Scheduler started — daily at %02d:%02d. Next run: %s",
        SCHEDULE_HOUR, SCHEDULE_MINUTE,
        next_run.strftime("%Y-%m-%d %H:%M:%S") if next_run else "unknown",
    )
    log.info("Log file: %s", log_file)
    log.info("Press Ctrl-C to stop.")

    if RUN_NOW:
        log.info("RUN_NOW=true — running pipeline immediately before entering schedule loop")
        run_full_pipeline(skip_scrape=skip_scrape)

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Scheduler stopped.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Docura automated pipeline scheduler",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scheduler.py                   Run forever — daily at 02:00 AM
  python scheduler.py --now             Run full pipeline once right now, then exit
  python scheduler.py --now --skip-scrape  Process + index only (reuse existing scraped data)
  python scheduler.py --status          Show schedule config and exit
        """,
    )
    parser.add_argument("--now", action="store_true", help="Run once immediately then exit")
    parser.add_argument("--skip-scrape", action="store_true", help="Skip Playwright scraping (use existing data)")
    parser.add_argument("--status", action="store_true", help="Show schedule config and exit")
    args = parser.parse_args()

    if args.status:
        print(f"Schedule:    daily at {SCHEDULE_HOUR:02d}:{SCHEDULE_MINUTE:02d}")
        print(f"Run on start: {RUN_NOW}")
        print(f"Log file:    {log_file}")
        print(f"Data dir:    {SCRAPED_DIR.resolve()}")
        print("\nOverride env vars:")
        print("  SCHEDULE_HOUR=<0-23>")
        print("  SCHEDULE_MINUTE=<0-59>")
        print("  SCHEDULE_RUN_NOW=true|false")
        return

    if args.now:
        log.info("--now flag: running pipeline once then exiting")
        results = run_full_pipeline(skip_scrape=args.skip_scrape)
        ok = all(v is True or v == "skipped" for k, v in results.items()
                 if k not in ("elapsed_seconds", "finished_at"))
        sys.exit(0 if ok else 1)

    start_scheduler(skip_scrape=args.skip_scrape)


if __name__ == "__main__":
    main()
