"""Application configuration loaded from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Application
APP_NAME = os.getenv("APP_NAME", "Appliance Repair Voice AI Agent").strip()
DEFAULT_TIMEZONE = os.getenv("DEFAULT_TIMEZONE", "Asia/Kolkata").strip()

# LLM (Google Gemini via langchain-google-genai)
GOOGLE_API_KEY = (os.getenv("GOOGLE_API_KEY") or "").strip()
GEMINI_MODEL = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
GEMINI_EMBEDDING_MODEL = (
    os.getenv("GEMINI_EMBEDDING_MODEL") or "models/gemini-embedding-001"
).strip()

# PostgreSQL (structured operational data + optional LangGraph checkpointer)
DATABASE_URL = (
    os.getenv("DATABASE_URL")
    or "postgresql+psycopg://postgres:postgres@127.0.0.1:5432/voice_agent"
).strip()
CHECKPOINT_DATABASE_URL = (
    os.getenv("CHECKPOINT_DATABASE_URL")
    or DATABASE_URL.replace("postgresql+psycopg://", "postgresql://").replace(
        "postgresql+psycopg2://", "postgresql://"
    )
).strip()

# MongoDB (unstructured transcripts, extracted JSON, decision logs, escalations)
MONGODB_URI = (os.getenv("MONGODB_URI") or "mongodb://127.0.0.1:27017").strip()
MONGODB_DB_NAME = (os.getenv("MONGODB_DB_NAME") or "voice_agent").strip()

# LangSmith tracing
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").lower() in (
    "1",
    "true",
    "yes",
)
LANGSMITH_API_KEY = (os.getenv("LANGSMITH_API_KEY") or "").strip()
LANGSMITH_PROJECT = (
    os.getenv("LANGSMITH_PROJECT") or "appliance-repair-voice-agent"
).strip()
LANGSMITH_ENDPOINT = (
    os.getenv("LANGSMITH_ENDPOINT") or "https://api.smith.langchain.com"
).strip()

# Knowledge base / RAG
KB_PATH = (
    os.getenv("KB_PATH") or "data/kb/appliance_faq_and_pricing.md"
).strip()
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
RAG_SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.55"))

# Fixed daily service slots
TIME_SLOTS: tuple[str, ...] = (
    "09:00-11:00",
    "11:00-13:00",
    "14:00-16:00",
    "16:00-18:00",
)

# Propagate LangSmith env vars cleanly for LangChain/LangGraph tracing
if LANGSMITH_TRACING and LANGSMITH_API_KEY:
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", LANGSMITH_API_KEY)
    os.environ.setdefault("LANGSMITH_PROJECT", LANGSMITH_PROJECT)
    os.environ.setdefault("LANGSMITH_ENDPOINT", LANGSMITH_ENDPOINT)
