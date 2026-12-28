"""LangGraph orchestration connecting Calling, Detail, RAG, Decision, and Human Handoff."""
from __future__ import annotations

import logging
import operator
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph

from backend.agent.calling_agent import run_calling_agent
from backend.agent.decision_agent import run_decision_agent
from backend.agent.detail_agent import run_detail_agent
from backend.config import CHECKPOINT_DATABASE_URL, GEMINI_MODEL, GOOGLE_API_KEY
from backend.services.mongo_logger import (
    log_call_transcript,
    log_decision,
    log_extracted_details,
    log_human_escalation,
)
from backend.services.rag import answer_faq

logger = logging.getLogger(__name__)

_graph = None


def _merge_lists(a: list[dict[str, str]] | None, b: list[dict[str, str]] | None) -> list[dict[str, str]]:
    return list(a or []) + list(b or [])


class AgentState(TypedDict, total=False):
    """Shared graph state flowing across all agents."""

    visit_id: int | None
    customer_id: int | None
    customer_name: str
    phone: str
    appliance_type: str
    landmark: str
    current_slot: str
    visit_notes: str
    keypad_input: str
    customer_text: str
    attempt_number: int

    # Outputs updated by nodes
    call_status: str
    agent_reply: str
    transcript: Annotated[list[dict[str, str]], _merge_lists]
    extracted_details: dict[str, Any]
    faq_question: str
    rag_result: dict[str, Any]
    decision: str
    reason: str
    assigned_technician: str | None
    assigned_slot: str | None
    open_slots: list[str]
    waitlist_filled: dict[str, Any] | None
    escalated_to_human: bool
    escalation_reason: str
    error: str | None


def build_chat_llm():
    """Return the configured free-tier Google Gemini model via LangChain."""
    if not GOOGLE_API_KEY or GOOGLE_API_KEY.startswith("paste_") or GOOGLE_API_KEY.startswith("your_"):
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add your free Google AI Studio API key to .env."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    logger.info("Chat LLM: Google Gemini model=%s", GEMINI_MODEL)
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )


def _get_db_session(config: RunnableConfig | None):
    if config and isinstance(config, dict):
        return config.get("configurable", {}).get("db_session")
    return None


def _get_persist_mongo(config: RunnableConfig | None) -> bool:
    if config and isinstance(config, dict):
        return bool(config.get("configurable", {}).get("persist_mongo", True))
    return True


def calling_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    return run_calling_agent(state, db_session=_get_db_session(config))


def detail_node(state: AgentState) -> dict[str, Any]:
    return run_detail_agent(state)


def rag_node(state: AgentState) -> dict[str, Any]:
    question = str(state.get("faq_question") or state.get("customer_text") or "").strip()
    result = answer_faq(question)
    reply = result["answer"]
    update: dict[str, Any] = {
        "rag_result": result,
        "agent_reply": reply,
        "transcript": [{"speaker": "agent", "text": reply}],
    }
    if result.get("needs_human"):
        update["escalated_to_human"] = True
        update["escalation_reason"] = f"Answer not found in FAQ/price list for: {question}"
    return update


def decision_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    return run_decision_agent(state, db_session=_get_db_session(config))


def human_handoff_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Record human escalation packet in MongoDB and append handoff notice."""
    reason = str(state.get("escalation_reason") or state.get("reason") or "Manual review required.")
    details = state.get("extracted_details") or {}
    urgency = "urgent" if details.get("is_urgent") else "normal"
    if _get_persist_mongo(config):
        log_human_escalation(
            visit_id=state.get("visit_id"),
            customer_name=str(state.get("customer_name") or "Unknown"),
            phone=str(state.get("phone") or ""),
            reason=reason,
            urgency=urgency,
            transcript_excerpt=list(state.get("transcript") or []),
            extracted_json=details,
        )
    handoff_msg = f"[Human Handoff - {urgency.upper()}] Escalated for review: {reason}"
    return {
        "escalated_to_human": True,
        "escalation_reason": reason,
        "transcript": [{"speaker": "system", "text": handoff_msg}],
    }


def persist_logs_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Persist call transcript, extracted JSON, and decision log to MongoDB."""
    if not _get_persist_mongo(config):
        return {}
    visit_id = state.get("visit_id")
    customer_name = str(state.get("customer_name") or "Unknown")
    log_call_transcript(
        visit_id=visit_id,
        customer_name=customer_name,
        phone=str(state.get("phone") or ""),
        transcript=list(state.get("transcript") or []),
        call_outcome=str(state.get("call_status") or "unknown"),
        escalated_to_human=bool(state.get("escalated_to_human")),
    )
    if state.get("extracted_details"):
        log_extracted_details(
            visit_id=visit_id,
            customer_name=customer_name,
            raw_text=str(state.get("customer_text") or ""),
            extracted_json=dict(state.get("extracted_details") or {}),
        )
    log_decision(
        visit_id=visit_id,
        customer_name=customer_name,
        decision=str(state.get("decision") or "unknown"),
        reason=str(state.get("reason") or ""),
        escalated_to_human=bool(state.get("escalated_to_human")),
        escalation_reason=str(state.get("escalation_reason") or ""),
        assigned_technician=state.get("assigned_technician"),
        assigned_slot=state.get("assigned_slot"),
        waitlist_filled=state.get("waitlist_filled"),
        error=state.get("error"),
    )
    return {}


def _route_after_calling(state: AgentState) -> str:
    status = state.get("call_status")
    if status in ("confirmed", "rescheduled"):
        return "detail_agent"
    return "decision_agent"


def _route_after_detail(state: AgentState) -> str:
    details = state.get("extracted_details") or {}
    if details.get("is_urgent") or details.get("is_dnc"):
        return "decision_agent"
    if details.get("faq_question") or details.get("intent") == "faq":
        return "rag_node"
    return "decision_agent"


def _route_after_decision(state: AgentState) -> str:
    if state.get("escalated_to_human"):
        return "human_handoff"
    return "persist_logs"


def _build_checkpointer():
    """Reuse PostgresSaver when PostgreSQL is reachable; otherwise fall back to MemorySaver."""
    if not CHECKPOINT_DATABASE_URL:
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()
    try:
        import atexit

        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            conninfo=CHECKPOINT_DATABASE_URL,
            max_size=5,
            kwargs={"autocommit": True},
        )
        atexit.register(pool.close)
        saver = PostgresSaver(pool)
        saver.setup()
        logger.info("Using PostgresSaver checkpointer")
        return saver
    except Exception as exc:  # noqa: BLE001
        logger.warning("Using MemorySaver (Postgres checkpointer unavailable): %s", exc)
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()


def compile_graph(use_checkpointer: bool = True):
    """Build and compile the full 3-agent LangGraph workflow."""
    workflow = StateGraph(AgentState)

    workflow.add_node("calling_agent", calling_node)
    workflow.add_node("detail_agent", detail_node)
    workflow.add_node("rag_node", rag_node)
    workflow.add_node("decision_agent", decision_node)
    workflow.add_node("human_handoff", human_handoff_node)
    workflow.add_node("persist_logs", persist_logs_node)

    workflow.set_entry_point("calling_agent")
    workflow.add_conditional_edges(
        "calling_agent",
        _route_after_calling,
        {"detail_agent": "detail_agent", "decision_agent": "decision_agent"},
    )
    workflow.add_conditional_edges(
        "detail_agent",
        _route_after_detail,
        {"rag_node": "rag_node", "decision_agent": "decision_agent"},
    )
    workflow.add_edge("rag_node", "decision_agent")
    workflow.add_conditional_edges(
        "decision_agent",
        _route_after_decision,
        {"human_handoff": "human_handoff", "persist_logs": "persist_logs"},
    )
    workflow.add_edge("human_handoff", "persist_logs")
    workflow.add_edge("persist_logs", END)

    checkpointer = _build_checkpointer() if use_checkpointer else None
    return workflow.compile(checkpointer=checkpointer)


def get_graph():
    """Return the singleton compiled LangGraph instance."""
    global _graph
    if _graph is None:
        _graph = compile_graph()
    return _graph
