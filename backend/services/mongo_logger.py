"""MongoDB persistence for unstructured transcripts, extracted JSON, decision logs, and escalations."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from backend.mongo import get_mongo_db

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_insert(collection_name: str, document: dict[str, Any]) -> str | None:
    """Insert a document into MongoDB; return string ID or None if Mongo is unavailable."""
    try:
        db = get_mongo_db()
        payload = {"created_at": _utc_now_iso(), **document}
        res = db[collection_name].insert_one(payload)
        return str(res.inserted_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("MongoDB insert into '%s' failed: %s", collection_name, exc)
        return None


def log_call_transcript(
    *,
    visit_id: int | None,
    customer_name: str,
    phone: str,
    transcript: list[dict[str, str]],
    call_outcome: str,
    escalated_to_human: bool = False,
) -> str | None:
    return _safe_insert(
        "call_transcripts",
        {
            "visit_id": visit_id,
            "customer_name": customer_name,
            "phone": phone,
            "call_outcome": call_outcome,
            "escalated_to_human": escalated_to_human,
            "transcript": transcript,
        },
    )


def log_extracted_details(
    *,
    visit_id: int | None,
    customer_name: str,
    raw_text: str,
    extracted_json: dict[str, Any],
) -> str | None:
    return _safe_insert(
        "extracted_details",
        {
            "visit_id": visit_id,
            "customer_name": customer_name,
            "raw_text": raw_text,
            "language": extracted_json.get("language", "unknown"),
            "extracted_json": extracted_json,
        },
    )


def log_decision(
    *,
    visit_id: int | None,
    customer_name: str,
    decision: str,
    reason: str,
    escalated_to_human: bool,
    escalation_reason: str = "",
    assigned_technician: str | None = None,
    assigned_slot: str | None = None,
    waitlist_filled: dict[str, Any] | None = None,
    error: str | None = None,
) -> str | None:
    return _safe_insert(
        "decision_logs",
        {
            "visit_id": visit_id,
            "customer_name": customer_name,
            "decision": decision,
            "reason": reason,
            "escalated_to_human": escalated_to_human,
            "escalation_reason": escalation_reason,
            "assigned_technician": assigned_technician,
            "assigned_slot": assigned_slot,
            "waitlist_filled": waitlist_filled,
            "error": error,
        },
    )


def log_human_escalation(
    *,
    visit_id: int | None,
    customer_name: str,
    phone: str,
    reason: str,
    urgency: str = "normal",
    transcript_excerpt: list[dict[str, str]] | None = None,
    extracted_json: dict[str, Any] | None = None,
) -> str | None:
    return _safe_insert(
        "human_escalations",
        {
            "visit_id": visit_id,
            "customer_name": customer_name,
            "phone": phone,
            "reason": reason,
            "urgency": urgency,
            "escalated_to_human": True,
            "status": "pending_review",
            "transcript_excerpt": transcript_excerpt or [],
            "extracted_json": extracted_json or {},
        },
    )


def get_sample_document(collection_name: str = "decision_logs") -> dict[str, Any] | None:
    """Return the most recent saved document in a collection (JSON-safe)."""
    db = get_mongo_db()
    doc = db[collection_name].find_one(sort=[("created_at", -1)])
    if doc and "_id" in doc:
        doc["_id"] = str(doc["_id"])
    return doc


def find_human_escalations(limit: int = 20) -> list[dict[str, Any]]:
    """Query MongoDB for cases sent to a human (required assignment demo query)."""
    db = get_mongo_db()
    docs = list(
        db["decision_logs"]
        .find({"escalated_to_human": True})
        .sort("created_at", -1)
        .limit(limit)
    )
    for d in docs:
        d["_id"] = str(d["_id"])
    return docs
