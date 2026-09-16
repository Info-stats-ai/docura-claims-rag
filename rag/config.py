"""Shared paths and env for the claims RAG pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "rag_data"
DATA_DIR.mkdir(exist_ok=True)

SCRAPED_DIR = ROOT / "scraped_claims"
GOLD_PATH = ROOT / "eval" / "gold_questions.json"
EVAL_REPORT = SCRAPED_DIR / "mrr_eval_report.md"

# --- Vector store ---
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip()
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "docura-claims")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "claims")

# --- LLMs ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")

# OpenAI text-embedding-3-small is 1536-d; the local TF-IDF fallback uses 384.
# The active dimension must match the Pinecone index dimension.
OPENAI_EMBED_DIM = 1536
LOCAL_EMBED_DIM = int(os.getenv("EMBED_DIM", "384"))
EMBED_DIM = OPENAI_EMBED_DIM if OPENAI_API_KEY else LOCAL_EMBED_DIM

TOP_K = int(os.getenv("RAG_TOP_K", "5"))

# --- App demo users (never hardcode secrets in source) ---
NORTHSTAR_BASE_URL = os.getenv("NORTHSTAR_BASE_URL", "").strip().rstrip("/")
NORTHSTAR_USER = os.getenv("NORTHSTAR_USER", "").strip()
NORTHSTAR_PASS = os.getenv("NORTHSTAR_PASS", "")
EXAMINER_NAME = os.getenv("EXAMINER_NAME", NORTHSTAR_USER or "examiner")
EXAMINER_EMAIL = os.getenv("EXAMINER_EMAIL", "").strip()
CLAIMANT_USER = os.getenv("CLAIMANT_USER", "").strip()
CLAIMANT_PASS = os.getenv("CLAIMANT_PASS", "")
CLAIMANT_NAME = os.getenv("CLAIMANT_NAME", CLAIMANT_USER)
CLAIMANT_EMAIL = os.getenv("CLAIMANT_EMAIL", "").strip()
SESSION_SECRET = os.getenv("SESSION_SECRET", "dev-session-secret")
