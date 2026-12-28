"""MongoDB client helper for transcripts, extracted JSON, decision logs, and escalations."""
from __future__ import annotations

from typing import Any

from backend.config import MONGODB_DB_NAME, MONGODB_URI

_client: Any = None


def get_mongo_client():
    """Lazily initialize and return a PyMongo MongoClient."""
    global _client
    if _client is None:
        from pymongo import MongoClient

        _client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=2000)
    return _client


def get_mongo_db():
    """Return the configured MongoDB database handle."""
    return get_mongo_client()[MONGODB_DB_NAME]


def ping_mongo() -> bool:
    """Return True if MongoDB responds to a ping command."""
    try:
        get_mongo_client().admin.command("ping")
        return True
    except Exception:  # noqa: BLE001
        return False
