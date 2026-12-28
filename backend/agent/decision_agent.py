"""Decision Agent (Task 3): deterministic scheduling, waitlist allocation, and human handoff."""
from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from backend.db import session_scope
from backend.models import Customer, Visit
from backend.services.scheduler import (
    cancel_visit_and_fill_waitlist,
    confirm_existing_visit,
)


def _with_session(db_session: Session | None, fn):
    if db_session is not None:
        return fn(db_session)
    with session_scope() as s:
        return fn(s)


def run_decision_agent(
    state: dict[str, Any],
    *,
    db_session: Session | None = None,
) -> dict[str, Any]:
    """Decide the final outcome for a visit with a clear one-line reason."""
    visit_id = state.get("visit_id")
    customer_id = state.get("customer_id")
    call_status = str(state.get("call_status") or "")
    details: dict[str, Any] = dict(state.get("extracted_details") or {})
    rag_result: dict[str, Any] = dict(state.get("rag_result") or {})

    # 1. Do Not Call (highest non-safety preference)
    if call_status == "dnc" or details.get("is_dnc"):
        def _mark_dnc(s: Session) -> None:
            if customer_id is not None:
                c = s.get(Customer, customer_id)
                if c is not None:
                    c.do_not_call = True
            if visit_id is not None:
                v = s.get(Visit, visit_id)
                if v is not None:
                    v.status = "dnc"
            s.flush()

        _with_session(db_session, _mark_dnc)
        return {
            "decision": "do_not_call",
            "reason": "Customer requested no further calls; marked do_not_call=true and stopped outreach.",
            "escalated_to_human": False,
        }

    # 2. Safety / Urgent hazard (always escalate, never auto-schedule)
    if details.get("is_urgent") or details.get("intent") == "urgent":
        def _flag_urgent(s: Session) -> None:
            if visit_id is not None:
                v = s.get(Visit, visit_id)
                if v is not None:
                    v.status = "escalated_urgent"
            s.flush()

        _with_session(db_session, _flag_urgent)
        urgency_note = details.get("urgency_reason") or "Safety hazard reported"
        return {
            "decision": "escalated_urgent",
            "reason": f"Urgent safety issue ({urgency_note}); halted auto-scheduling and escalated to human.",
            "escalated_to_human": True,
            "escalation_reason": urgency_note,
        }

    # 3. Invalid keypad or no answer
    if call_status == "wrong_key":
        return {
            "decision": "needs_retry_or_human",
            "reason": f"Invalid keypad input '{state.get('keypad_input')}'; logged response and flagged for follow-up.",
            "escalated_to_human": True,
            "escalation_reason": f"Invalid keypad input '{state.get('keypad_input')}'.",
        }

    if call_status == "no_answer":
        return {
            "decision": "no_answer_followup",
            "reason": "Customer did not answer confirmation call; logged response and queued for human/retry.",
            "escalated_to_human": True,
            "escalation_reason": "No answer on confirmation call.",
        }

    # 4. RAG unknown answer -> escalate to human
    if rag_result and rag_result.get("needs_human"):
        def _flag_rag(s: Session) -> None:
            if visit_id is not None:
                v = s.get(Visit, visit_id)
                if v is not None:
                    v.status = "escalated_faq"
            s.flush()

        _with_session(db_session, _flag_rag)
        return {
            "decision": "escalated_unknown_faq",
            "reason": "Question/price not present in FAQ or price list; refused to guess and escalated to human.",
            "escalated_to_human": True,
            "escalation_reason": f"Unknown FAQ/price question: {state.get('faq_question') or state.get('customer_text')}",
        }

    # 5. Cancellation (either pressed 2 OR pressed 1 then changed mind in text)
    if call_status == "cancelled" or details.get("intent") == "cancel":
        if visit_id is None:
            return {
                "decision": "cancelled",
                "reason": "Customer cancelled visit (no visit_id attached).",
                "escalated_to_human": False,
            }

        prefix = (
            "Customer pressed 1 then cancelled in follow-up message"
            if call_status == "confirmed"
            else "Customer pressed 2 to cancel"
        )
        res = _with_session(
            db_session,
            lambda s: cancel_visit_and_fill_waitlist(
                s, s.get(Visit, visit_id), reason_prefix=prefix
            ),
        )
        return {
            "decision": res["decision"],
            "reason": res["reason"],
            "agent_reply": res["reason"],
            "waitlist_filled": res.get("waitlist_filled"),
            "escalated_to_human": False,
        }

    # 6. Ambiguous / vague time slot -> ask follow-up & escalate to human
    if details.get("is_ambiguous") or details.get("intent") == "unclear":
        def _flag_unclear(s: Session) -> None:
            if visit_id is not None:
                v = s.get(Visit, visit_id)
                if v is not None:
                    v.status = "needs_clarification"
            s.flush()

        _with_session(db_session, _flag_unclear)
        amb_reason = details.get("ambiguity_reason") or "Unclear preferred time slot"
        return {
            "decision": "escalated_unclear",
            "reason": f"Ambiguous details ({amb_reason}); asked follow-up and routed to human.",
            "escalated_to_human": True,
            "escalation_reason": amb_reason,
        }

    # 7. Confirm / Reschedule with deterministic PostgreSQL slot check
    if visit_id is None:
        return {
            "decision": "no_visit",
            "reason": "No visit record linked to this request.",
            "escalated_to_human": True,
            "escalation_reason": "Missing visit_id for scheduling.",
        }

    res = _with_session(
        db_session,
        lambda s: confirm_existing_visit(
            s,
            s.get(Visit, visit_id),
            preferred_slot=details.get("preferred_time_slot"),
            problem=details.get("appliance_problem"),
            landmark=details.get("address_landmark"),
        ),
    )

    if res["ok"]:
        return {
            "decision": res["decision"],
            "assigned_technician": res["technician"],
            "assigned_slot": res["time_slot"],
            "waitlist_filled": res.get("waitlist_filled"),
            "reason": res["reason"],
            "escalated_to_human": False,
        }

    # Requested slot is full or invalid -> escalate with open alternatives
    return {
        "decision": res["decision"],
        "open_slots": res.get("open_slots", []),
        "reason": res["reason"],
        "agent_reply": res["reason"],
        "escalated_to_human": True,
        "escalation_reason": res["reason"],
    }
