"""Detail Collection Agent (Task 2): Hindi/English free text -> structured JSON via LangChain + Gemini."""
from __future__ import annotations

import re
from typing import Any

from backend.agent.prompts import DETAIL_EXTRACTION_PROMPT
from backend.agent.schemas import RepairDetails
from backend.config import GEMINI_MODEL, GOOGLE_API_KEY

# Deterministic safety & DNC guardrails layered on top of LLM extraction.
_URGENT_PATTERNS = re.compile(
    r"\b(burning smell|burn smell|smell of burning|smoke|smoking|spark|sparks|sparking|"
    r"electric shock|short circuit|fire|gas leak|jalne ki badboo|jal rahi|jal raha|"
    r"dhua|dhuan|current lag|aag|जलने की बदबू|धुआं|धुआँ|स्पार्क|करंट|आग|गैस लीक)\b",
    re.IGNORECASE,
)

_DNC_PATTERNS = re.compile(
    r"\b(do not call|don't call|dont call|stop calling|never call|remove my number|"
    r"dobara call mat|call mat karna|call mat karo|कॉल मत करना)\b",
    re.IGNORECASE,
)

_SAFETY_ADVICE = (
    "Safety alert: Please switch off and unplug the appliance from the main power socket "
    "immediately (if safe to do so) and keep everyone clear. I am escalating this urgently "
    "to our human emergency coordinator instead of scheduling a routine visit."
)


def _apply_safety_guardrails(details: RepairDetails, raw_text: str) -> RepairDetails:
    """Guarantee urgent hazards and explicit DNC phrases are never missed."""
    if _URGENT_PATTERNS.search(raw_text or ""):
        details.is_urgent = True
        details.intent = "urgent"
        if not details.urgency_reason:
            details.urgency_reason = "Safety hazard keyword detected (burning/smoke/spark/shock/gas)."
    if _DNC_PATTERNS.search(raw_text or ""):
        details.is_dnc = True
        details.intent = "dnc"
    return details


def _build_gemini_llm():
    if not GOOGLE_API_KEY or GOOGLE_API_KEY.startswith("paste_") or GOOGLE_API_KEY.startswith("your_"):
        raise RuntimeError(
            "GOOGLE_API_KEY is not configured in .env. Paste a free Google AI Studio key before running Detail Agent."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )


def extract_details_with_llm(
    customer_text: str,
    *,
    appliance: str = "",
    current_slot: str = "",
    keypad_input: str = "",
) -> RepairDetails:
    """Call Gemini through LangChain with structured Pydantic output."""
    llm = _build_gemini_llm()
    chain = DETAIL_EXTRACTION_PROMPT | llm.with_structured_output(RepairDetails)
    parsed: RepairDetails = chain.invoke(
        {
            "customer_text": customer_text,
            "appliance": appliance or "unknown",
            "current_slot": current_slot or "unknown",
            "keypad_input": keypad_input or "none",
        }
    )
    return _apply_safety_guardrails(parsed, customer_text)


def run_detail_agent(state: dict[str, Any]) -> dict[str, Any]:
    """Extract structured JSON from customer reply and update graph state."""
    customer_text = str(state.get("customer_text") or "").strip()
    transcript: list[dict[str, str]] = []

    if customer_text:
        transcript.append({"speaker": "customer", "text": customer_text})

    # If no follow-up text was provided (e.g. simple keypad-only confirm), keep existing visit info.
    if not customer_text:
        existing_details = {
            "intent": "confirm" if state.get("call_status") == "confirmed" else "reschedule",
            "appliance": state.get("appliance_type"),
            "appliance_problem": state.get("visit_notes"),
            "address_landmark": state.get("landmark"),
            "preferred_time_slot": state.get("current_slot"),
            "raw_slot_phrase": state.get("current_slot"),
            "language": "en",
            "is_ambiguous": False,
            "ambiguity_reason": None,
            "is_urgent": False,
            "urgency_reason": None,
            "is_dnc": False,
            "faq_question": None,
            "needs_follow_up": False,
            "follow_up_question": None,
        }
        return {
            "extracted_details": existing_details,
            "transcript": transcript,
        }

    details = extract_details_with_llm(
        customer_text,
        appliance=str(state.get("appliance_type") or ""),
        current_slot=str(state.get("current_slot") or ""),
        keypad_input=str(state.get("keypad_input") or ""),
    )
    extracted = details.model_dump()

    update: dict[str, Any] = {
        "extracted_details": extracted,
        "transcript": transcript,
    }

    if details.is_urgent:
        update["agent_reply"] = _SAFETY_ADVICE
        update["transcript"] = transcript + [{"speaker": "agent", "text": _SAFETY_ADVICE}]
        update["escalated_to_human"] = True
        update["escalation_reason"] = details.urgency_reason or "Urgent safety hazard reported."
    elif details.is_dnc:
        msg = "Understood. We have marked your profile as Do Not Call and will not contact you again."
        update["agent_reply"] = msg
        update["transcript"] = transcript + [{"speaker": "agent", "text": msg}]
    elif details.needs_follow_up and details.follow_up_question:
        update["agent_reply"] = details.follow_up_question
        update["transcript"] = transcript + [
            {"speaker": "agent", "text": details.follow_up_question}
        ]

    if details.faq_question:
        update["faq_question"] = details.faq_question

    return update
