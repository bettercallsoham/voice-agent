"""Minimal FastAPI entrypoint for the Appliance Repair Voice AI Agent.

Phase 1 exposes only health/foundation checks.
Phase 2 will add the CLI/runner workflow (and optional API endpoints)
over the same LangGraph orchestration graph.
"""
from __future__ import annotations

import logging

from fastapi import FastAPI

from backend.config import (
    APP_NAME,
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    LANGSMITH_PROJECT,
    LANGSMITH_TRACING,
)
from backend.db import ping_postgres
from backend.mongo import ping_mongo

logger = logging.getLogger(__name__)

app = FastAPI(title=APP_NAME)


@app.get("/health")
def health() -> dict:
    """Report basic application, LLM config, tracing, and database connectivity."""
    return {
        "status": "ok",
        "app": APP_NAME,
        "phase": 3,
        "gemini_model": GEMINI_MODEL,
        "gemini_api_key_configured": bool(GOOGLE_API_KEY),
        "langsmith_tracing": LANGSMITH_TRACING,
        "langsmith_project": LANGSMITH_PROJECT,
        "postgres_reachable": ping_postgres(),
        "mongodb_reachable": ping_mongo(),
    }


@app.get("/graph/status")
def graph_status() -> dict:
    """Confirm the 3-agent LangGraph workflow compiles cleanly."""
    from backend.agent.graph import compile_graph

    graph = compile_graph(use_checkpointer=False)
    nodes = [n for n in graph.nodes.keys() if not n.startswith("__")]
    return {
        "compiled": True,
        "nodes": nodes,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=True)
