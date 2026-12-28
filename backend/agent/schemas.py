"""Pydantic schemas for LangChain structured outputs across agents."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class RepairDetails(BaseModel):
    """Structured extraction from Hindi, English, or Hinglish customer replies."""

    intent: Literal["confirm", "cancel", "reschedule", "unclear", "urgent", "dnc", "faq"] = Field(
        description=(
            "Primary intent inferred from the customer reply. "
            "Use 'cancel' if customer says they will not be home or want to cancel even after pressing 1. "
            "Use 'urgent' for safety hazards (burning smell, smoke, sparks, shock, gas leak). "
            "Use 'dnc' for 'do not call me again' requests. "
            "Use 'faq' if customer is mainly asking a question about price/policy/warranty. "
            "Use 'unclear' if time slot or intent is vague/ambiguous."
        )
    )
    appliance: Optional[str] = Field(
        default=None, description="Appliance type (e.g., Split AC, Washing Machine, Refrigerator)."
    )
    appliance_problem: Optional[str] = Field(
        default=None, description="Short description of the problem reported by the customer."
    )
    address_landmark: Optional[str] = Field(
        default=None, description="Nearby landmark mentioned by the customer."
    )
    preferred_time_slot: Optional[
        Literal["09:00-11:00", "11:00-13:00", "14:00-16:00", "16:00-18:00"]
    ] = Field(
        default=None,
        description=(
            "Only set when the customer clearly specifies one of the 4 fixed slots: "
            "09:00-11:00, 11:00-13:00, 14:00-16:00, 16:00-18:00. Leave null if vague "
            "(e.g., 'sometime after lunch, maybe')."
        ),
    )
    raw_slot_phrase: Optional[str] = Field(
        default=None, description="Original time expression from the customer message."
    )
    language: Literal["en", "hi", "mixed", "unknown"] = Field(
        default="en", description="Detected language of the reply."
    )
    is_ambiguous: bool = Field(
        default=False,
        description="True if time slot or essential repair details are vague or uncertain.",
    )
    ambiguity_reason: Optional[str] = Field(
        default=None, description="One-line reason why the reply is ambiguous."
    )
    is_urgent: bool = Field(
        default=False,
        description="True for safety hazards such as burning smell, smoke, sparks, electric shock, or gas leak.",
    )
    urgency_reason: Optional[str] = Field(
        default=None, description="One-line safety/urgency explanation."
    )
    is_dnc: bool = Field(
        default=False,
        description="True if customer asks not to be called again.",
    )
    faq_question: Optional[str] = Field(
        default=None,
        description="Customer's question about pricing, warranty, hours, or policy if present.",
    )
    needs_follow_up: bool = Field(
        default=False,
        description="True if key details (problem, landmark, or exact fixed slot) are missing or vague.",
    )
    follow_up_question: Optional[str] = Field(
        default=None,
        description="Short polite clarifying question to ask the customer if needs_follow_up is True.",
    )


class FaqAnswer(BaseModel):
    """Grounded RAG response schema."""

    found_in_kb: bool = Field(
        description="True ONLY if the retrieved FAQ/price list directly and completely answers the question."
    )
    answer: str = Field(
        description=(
            "Helpful answer grounded strictly in the retrieved context. "
            "If not found, politely state you do not have that exact information/price and "
            "are escalating to a human representative."
        )
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Estimated grounding confidence from 0.0 to 1.0.",
    )
    needs_human: bool = Field(
        description="True if the answer is missing from the KB or requires a human quote/escalation."
    )
