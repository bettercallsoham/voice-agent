"""LangChain tools exposing RAG search and schedule lookup helpers."""
from __future__ import annotations

from langchain_core.tools import tool

from backend.services.rag import answer_faq


@tool
def search_appliance_faq(question: str) -> dict:
    """Answer customer questions from the appliance repair FAQ and price list.

    Returns needs_human=True when the exact answer or price is not in the KB.
    """
    return answer_faq(question)


TOOLS = [search_appliance_faq]
