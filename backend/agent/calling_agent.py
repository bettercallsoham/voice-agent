"""Calling Agent (Task 1): IVR prompt simulation and response persistence."""
from __future__ import annotations

import re
from typing import Any

from sqlalchemy.orm import Session

from backend.agent.prompts import CALLING_PROMPT_TEXT
from backend.db import session_scope
from backend.models import CallResponse, Customer, Visit

_DNC_PATTERNS = re.compile(
    r"\b(do not call|don't call|dont call|stop calling|never call|remove my number|"
    r"dobara call mat|call mat karna|call mat karo|dobara mat call|कॉल मत करना)\b",
    re.IGNORECASE,
)


def is_dnc_text(text: str) -> bool:
    return bool(_DNC_PATTERNS.search(text or ""))


def _persist_call_response(
    *,
    session: Session | None,
    visit_id: int | None,
    customer_id: int | None,
    keypad_input: str,
    call_outcome: str,
    reply_message: str,
    attempt_number: int = 1,
    mark_dnc: bool = False,
) -> None:
    if customer_id is None:
        return

    def _write(s: Session) -> None:
        if mark_dnc:
            cust = s.get(Customer, customer_id)
            if cust is not None:
                cust.do_not_call = True
        if visit_id is not None and call_outcome in ("no_answer", "wrong_key", "dnc"):
            v = s.get(Visit, visit_id)
            if v is not None:
                v.status = call_outcome
        s.add(
            CallResponse(
                visit_id=visit_id,
                customer_id=customer_id,
                keypad_input=keypad_input or "",
                call_outcome=call_outcome,
                reply_message=reply_message,
                attempt_number=attempt_number,
            )
        )
        s.flush()

    if session is not None:
        _write(session)
    else:
        try:
            with session_scope() as s:
                _write(s)
        except Exception:
            # Propagate cleanly only when DB is configured in strict callers;
            # keep graph error handling observable via decision_logs/LangSmith.
            raise


def run_calling_agent(
    state: dict[str, Any],
    *,
    db_session: Session | None = None,
) -> dict[str, Any]:
    """Execute the simulated IVR calling prompt and classify keypad / call outcome."""
    keypad = str(state.get("keypad_input") if state.get("keypad_input") is not None else "").strip()
    customer_text = str(state.get("customer_text") or "").strip()
    visit_id = state.get("visit_id")
    customer_id = state.get("customer_id")
    attempt_number = int(state.get("attempt_number") or 1)
    customer_name = str(state.get("customer_name") or "Customer")

    transcript: list[dict[str, str]] = [
        {"speaker": "agent", "text": f"Hello {customer_name}. {CALLING_PROMPT_TEXT}"}
    ]

    # Check if customer is already marked Do Not Call in PostgreSQL.
    already_dnc = False
    if customer_id is not None:
        def _check_dnc(s: Session) -> bool:
            c = s.get(Customer, customer_id)
            return bool(c and c.do_not_call)

        if db_session is not None:
            already_dnc = _check_dnc(db_session)
        else:
            with session_scope() as s:
                already_dnc = _check_dnc(s)

    if already_dnc:
        reply = "Skipped outbound call because this customer is on the Do Not Call list."
        transcript.append({"speaker": "agent", "text": reply})
        _persist_call_response(
            session=db_session,
            visit_id=visit_id,
            customer_id=customer_id,
            keypad_input="skipped",
            call_outcome="dnc",
            reply_message=reply,
            attempt_number=attempt_number,
        )
        return {
            "call_status": "dnc",
            "agent_reply": reply,
            "transcript": transcript,
            "escalated_to_human": False,
        }

    # Immediate DNC detection from customer speech/text
    if is_dnc_text(customer_text):
        transcript.append({"speaker": "customer", "text": customer_text})
        reply = (
            "Understood. We have added you to our Do Not Call list and will not call again. "
            "Have a good day."
        )
        transcript.append({"speaker": "agent", "text": reply})
        _persist_call_response(
            session=db_session,
            visit_id=visit_id,
            customer_id=customer_id,
            keypad_input=keypad,
            call_outcome="dnc",
            reply_message=reply,
            attempt_number=attempt_number,
            mark_dnc=True,
        )
        return {
            "call_status": "dnc",
            "agent_reply": reply,
            "transcript": transcript,
            "escalated_to_human": False,
        }

    # No answer
    if keypad.lower() in ("", "no_answer", "none", "timeout"):
        transcript.append({"speaker": "system", "text": "[No answer]"})
        reply = (
            "We could not reach the customer. The response has been logged as no answer "
            "and flagged for follow-up."
        )
        transcript.append({"speaker": "agent", "text": reply})
        _persist_call_response(
            session=db_session,
            visit_id=visit_id,
            customer_id=customer_id,
            keypad_input="no_answer",
            call_outcome="no_answer",
            reply_message=reply,
            attempt_number=attempt_number,
        )
        return {
            "call_status": "no_answer",
            "agent_reply": reply,
            "transcript": transcript,
            "escalated_to_human": True,
            "escalation_reason": "Customer did not answer confirmation call.",
        }

    transcript.append({"speaker": "customer", "text": f"[Pressed {keypad}]"})

    if keypad == "1":
        reply = (
            "Thank you for confirming tomorrow's visit. Please share the appliance problem, "
            "a nearby address landmark, and your preferred time slot (Hindi or English)."
        )
        call_outcome = "confirmed"
    elif keypad == "2":
        reply = (
            "Your visit for tomorrow has been marked for cancellation. We will free this slot "
            "for a waiting-list customer. Thank you for letting us know."
        )
        call_outcome = "cancelled"
    elif keypad == "3":
        reply = (
            "Sure, let's reschedule your visit. Please tell us the appliance problem, a nearby "
            "landmark, and which slot works best: 09:00-11:00, 11:00-13:00, 14:00-16:00, or 16:00-18:00."
        )
        call_outcome = "rescheduled"
    else:
        reply = (
            f"Sorry, '{keypad}' is not a valid option. "
            "Please press 1 to confirm, 2 to cancel, or 3 to reschedule."
        )
        call_outcome = "wrong_key"

    transcript.append({"speaker": "agent", "text": reply})
    _persist_call_response(
        session=db_session,
        visit_id=visit_id,
        customer_id=customer_id,
        keypad_input=keypad,
        call_outcome=call_outcome,
        reply_message=reply,
        attempt_number=attempt_number,
    )

    update: dict[str, Any] = {
        "call_status": call_outcome,
        "agent_reply": reply,
        "transcript": transcript,
    }
    if call_outcome == "wrong_key":
        update["escalated_to_human"] = True
        update["escalation_reason"] = f"Invalid keypad input '{keypad}' received."
    return update
