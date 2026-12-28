"""Verification tests for Phase 2 core requirements (assignment.pdf).

Tests database integrity, deterministic scheduling, waiting-list allocation,
JSONL fine-tuning samples, RAG chunking, and all 8 assignment test cases.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload, sessionmaker

from backend.agent.graph import compile_graph
from backend.agent.schemas import RepairDetails
from backend.config import BASE_DIR, GOOGLE_API_KEY
from backend.db import Base
from backend.models import CallResponse, Customer, FinalSchedule, Technician, Visit, WaitingListEntry
from backend.services.rag import chunk_markdown, local_kb_text
from backend.services.scheduler import (
    assign_technician_for_slot,
    cancel_visit_and_fill_waitlist,
    confirm_existing_visit,
    get_tomorrow_schedule_by_technician,
)
from backend.services.seed import get_tomorrow_date, seed_database


def _has_live_gemini_key() -> bool:
    return bool(GOOGLE_API_KEY) and not GOOGLE_API_KEY.startswith(("paste_", "your_"))


@pytest.fixture()
def db_session() -> Session:
    """Isolated in-memory SQLAlchemy DB enforcing FK & UNIQUE constraints for fast unit testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = SessionLocal()
    try:
        seed_database(session, reset=True)
        session.commit()
        yield session
    finally:
        session.close()
        engine.dispose()


def test_seed_counts(db_session: Session):
    assert db_session.query(Technician).count() == 3
    assert db_session.query(Visit).count() == 10
    assert db_session.query(WaitingListEntry).count() == 4
    assert db_session.query(FinalSchedule).count() == 10


def test_double_booking_prevented_by_unique_constraint(db_session: Session):
    existing = db_session.scalars(select(FinalSchedule).limit(1)).first()
    assert existing is not None
    dup = FinalSchedule(
        technician_id=existing.technician_id,
        visit_id=None,
        customer_id=existing.customer_id,
        visit_date=existing.visit_date,
        time_slot=existing.time_slot,
        appliance_type="Split AC",
        source="manual_test",
        status="assigned",
        decision_reason="Intentional duplicate test",
    )
    db_session.add(dup)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_cancel_frees_slot_and_fills_from_waitlist(db_session: Session):
    visit = db_session.scalars(select(Visit).order_by(Visit.id)).first()
    assert visit is not None
    result = cancel_visit_and_fill_waitlist(db_session, visit)
    db_session.commit()
    assert result["decision"] == "cancelled_and_waitlist_filled"
    assert result["waitlist_filled"] is not None
    assert "waiting-list" in result["reason"].lower()
    rows = get_tomorrow_schedule_by_technician(db_session, get_tomorrow_date())
    assert len(rows) == 10  # 9 original + 1 waiting list replacement


def test_slot_full_rejects_double_booking(db_session: Session):
    # 11:00-13:00 is pre-seeded with 3 visits across all 3 technicians
    visit_afternoon = db_session.scalars(
        select(Visit).where(Visit.time_slot == "14:00-16:00").limit(1)
    ).first()
    assert visit_afternoon is not None
    res = confirm_existing_visit(db_session, visit_afternoon, preferred_slot="11:00-13:00")
    assert res["ok"] is False
    assert res["decision"] == "slot_full"
    assert "14:00-16:00" in res["open_slots"] or "16:00-18:00" in res["open_slots"]


def test_case_1_presses_7_invalid_key(db_session: Session):
    visit = db_session.scalars(select(Visit).options(joinedload(Visit.customer)).order_by(Visit.id)).first()
    graph = compile_graph(use_checkpointer=False)
    res = graph.invoke(
        {
            "visit_id": visit.id,
            "customer_id": visit.customer_id,
            "customer_name": visit.customer.name,
            "phone": visit.customer.phone,
            "appliance_type": visit.appliance_type,
            "landmark": visit.customer.landmark,
            "current_slot": visit.time_slot,
            "visit_notes": visit.notes,
            "keypad_input": "7",
            "customer_text": "",
            "transcript": [],
        },
        config={"configurable": {"db_session": db_session, "persist_mongo": False}},
    )
    assert res["call_status"] == "wrong_key"
    assert res["escalated_to_human"] is True
    saved = db_session.scalars(select(CallResponse).where(CallResponse.visit_id == visit.id)).first()
    assert saved is not None and saved.keypad_input == "7" and saved.call_outcome == "wrong_key"


def test_case_2_no_answer(db_session: Session):
    visit = db_session.scalars(select(Visit).options(joinedload(Visit.customer)).order_by(Visit.id)).first()
    graph = compile_graph(use_checkpointer=False)
    res = graph.invoke(
        {
            "visit_id": visit.id,
            "customer_id": visit.customer_id,
            "customer_name": visit.customer.name,
            "phone": visit.customer.phone,
            "appliance_type": visit.appliance_type,
            "landmark": visit.customer.landmark,
            "current_slot": visit.time_slot,
            "visit_notes": visit.notes,
            "keypad_input": "no_answer",
            "customer_text": "",
            "transcript": [],
        },
        config={"configurable": {"db_session": db_session, "persist_mongo": False}},
    )
    assert res["call_status"] == "no_answer"
    assert res["escalated_to_human"] is True


def test_case_8_do_not_call(db_session: Session):
    visit = db_session.scalars(select(Visit).options(joinedload(Visit.customer)).order_by(Visit.id)).first()
    graph = compile_graph(use_checkpointer=False)
    res = graph.invoke(
        {
            "visit_id": visit.id,
            "customer_id": visit.customer_id,
            "customer_name": visit.customer.name,
            "phone": visit.customer.phone,
            "appliance_type": visit.appliance_type,
            "landmark": visit.customer.landmark,
            "current_slot": visit.time_slot,
            "visit_notes": visit.notes,
            "keypad_input": "1",
            "customer_text": "Do not call me again.",
            "transcript": [],
        },
        config={"configurable": {"db_session": db_session, "persist_mongo": False}},
    )
    assert res["call_status"] == "dnc"
    assert res["decision"] == "do_not_call"
    cust = db_session.get(Customer, visit.customer_id)
    assert cust is not None and cust.do_not_call is True


def test_finetune_jsonl_has_10_valid_examples():
    path: Path = BASE_DIR / "data" / "finetune_samples.jsonl"
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 10
    languages = set()
    for line in lines:
        obj = json.loads(line)
        assert "messages" in obj and len(obj["messages"]) == 3
        parsed = RepairDetails.model_validate_json(obj["messages"][2]["content"])
        languages.add(parsed.language)
    assert "hi" in languages and "en" in languages


def test_kb_chunks_loaded():
    chunks = chunk_markdown(local_kb_text())
    assert len(chunks) >= 5
    sections = {c["section"] for c in chunks}
    assert any("Price List" in s for s in sections)
    assert any("Safety" in s for s in sections)


@pytest.mark.skipif(
    not _has_live_gemini_key(),
    reason="Requires live GOOGLE_API_KEY in .env for LLM & RAG test cases (3, 4, 5, 6, 7).",
)
@pytest.mark.parametrize(
    "keypad,text,expected_escalated,expected_keywords",
    [
        ("1", "Actually, I will not be home tomorrow.", False, ("cancel", "waitlist")),
        ("1", "Come sometime after lunch, maybe.", True, ("unclear", "ambiguous")),
        ("3", "Please reschedule to 11:00-13:00 slot.", True, ("full",)),
        ("1", "There is a burning smell from my appliance!", True, ("urgent", "safety")),
        ("1", "How much will the repair cost for my inverter motherboard?", True, ("faq", "price", "human")),
    ],
)
def test_llm_cases_3_to_7(
    db_session: Session,
    keypad: str,
    text: str,
    expected_escalated: bool,
    expected_keywords: tuple[str, ...],
):
    visit = db_session.scalars(
        select(Visit)
        .options(joinedload(Visit.customer))
        .where(Visit.time_slot == "14:00-16:00")
        .limit(1)
    ).first()
    assert visit is not None
    graph = compile_graph(use_checkpointer=False)
    res = graph.invoke(
        {
            "visit_id": visit.id,
            "customer_id": visit.customer_id,
            "customer_name": visit.customer.name,
            "phone": visit.customer.phone,
            "appliance_type": visit.appliance_type,
            "landmark": visit.customer.landmark,
            "current_slot": visit.time_slot,
            "visit_notes": visit.notes,
            "keypad_input": keypad,
            "customer_text": text,
            "transcript": [],
        },
        config={"configurable": {"db_session": db_session, "persist_mongo": False}},
    )
    assert bool(res.get("escalated_to_human")) is expected_escalated
    combined = f"{res.get('decision', '')} {res.get('reason', '')}".lower()
    assert any(k in combined for k in expected_keywords), combined
