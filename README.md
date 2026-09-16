# docura-claims-rag

Personalized claims workspace on top of a Northstar-style portal: scrape every claim and PDF, index with `claim_id` ACL, then chat and email only from granted files.

## Local app

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env   # fill keys locally; never commit .env
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000

Demo logins come from `.env` (`NORTHSTAR_USER` examiner, `CLAIMANT_USER` claimant).

## Pipeline

```bash
.venv/bin/python automate.py              # scrape all list pages + PDFs
.venv/bin/python run_pipeline.py          # extract, summarize; email only new claim IDs
.venv/bin/python -m rag.index             # upsert chunks to Pinecone
.venv/bin/python scheduler.py --now --skip-scrape
```

## Layout

- `automate.py` — Playwright scrape
- `extract_pdf.py` — PDF text cascade
- `app/` — FastAPI login, ACL, workspace, notify
- `rag/` — embeddings, Pinecone, Claude chat, eval
- `.env.example` — placeholders only
