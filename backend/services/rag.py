"""RAG service over the appliance repair FAQ & price list using Gemini embeddings + FAISS."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import (
    BASE_DIR,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    KB_PATH,
    RAG_SIMILARITY_THRESHOLD,
    RAG_TOP_K,
)

logger = logging.getLogger(__name__)

INDEX_PATH = BASE_DIR / "data" / "kb_index.faiss"
META_PATH = BASE_DIR / "data" / "kb_chunks.json"

_cached_index = None
_cached_chunks: list[dict[str, str]] | None = None


def local_kb_path() -> Path:
    raw = Path(KB_PATH)
    if raw.is_file():
        return raw
    return BASE_DIR / KB_PATH


def local_kb_text() -> str:
    path = local_kb_path()
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return f"[error] Could not read knowledge base file {path}: {exc}"


def chunk_markdown(text: str) -> list[dict[str, str]]:
    """Split markdown knowledge base into clean section-based chunks."""
    chunks: list[dict[str, str]] = []
    current_title = "Overview"
    current_lines: list[str] = []

    for line in text.splitlines():
        if line.startswith("## "):
            body = "\n".join(current_lines).strip()
            if body:
                chunks.append({"section": current_title, "content": f"## {current_title}\n{body}"})
            current_title = line[3:].strip()
            current_lines = []
        elif line.startswith("# "):
            continue
        else:
            current_lines.append(line)

    body = "\n".join(current_lines).strip()
    if body:
        chunks.append({"section": current_title, "content": f"## {current_title}\n{body}"})
    return chunks


def _get_embeddings():
    if not GOOGLE_API_KEY or GOOGLE_API_KEY.startswith("paste_") or GOOGLE_API_KEY.startswith("your_"):
        raise RuntimeError(
            "GOOGLE_API_KEY is not configured in .env. Add a valid Google AI Studio API key for RAG embeddings."
        )
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype("float32")


def build_or_load_index(force_rebuild: bool = False):
    """Build or load the local FAISS cosine-similarity index for the FAQ & price list."""
    global _cached_index, _cached_chunks
    import faiss

    if not force_rebuild and _cached_index is not None and _cached_chunks is not None:
        return _cached_index, _cached_chunks

    kb_file = local_kb_path()
    kb_mtime = kb_file.stat().st_mtime if kb_file.exists() else 0.0

    if (
        not force_rebuild
        and INDEX_PATH.exists()
        and META_PATH.exists()
        and INDEX_PATH.stat().st_mtime >= kb_mtime
    ):
        index = faiss.read_index(str(INDEX_PATH))
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        _cached_index, _cached_chunks = index, meta
        return index, meta

    text = local_kb_text()
    if text.startswith("[error]"):
        raise RuntimeError(text)

    chunks = chunk_markdown(text)
    if not chunks:
        raise RuntimeError("Knowledge base produced no chunks.")

    embedder = _get_embeddings()
    raw_vecs = embedder.embed_documents([c["content"] for c in chunks])
    matrix = _normalize(np.array(raw_vecs, dtype="float32"))

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    META_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    _cached_index, _cached_chunks = index, chunks
    logger.info("Built FAISS KB index with %d chunks (%d dims)", len(chunks), matrix.shape[1])
    return index, chunks


def retrieve_chunks(query: str, top_k: int | None = None) -> list[dict[str, Any]]:
    """Retrieve top-k relevant FAQ chunks with cosine similarity scores."""
    q = (query or "").strip()
    if not q:
        return []
    k = top_k or RAG_TOP_K
    index, chunks = build_or_load_index()
    embedder = _get_embeddings()
    q_vec = _normalize(np.array([embedder.embed_query(q)], dtype="float32"))
    scores, indices = index.search(q_vec, min(k, len(chunks)))
    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append(
            {
                "section": chunks[idx]["section"],
                "content": chunks[idx]["content"],
                "score": float(score),
            }
        )
    return results


def retrieve(query: str) -> str:
    """Return formatted retrieved context string."""
    chunks = retrieve_chunks(query)
    if not chunks:
        return ""
    return "\n\n".join(
        f"[Section: {c['section']} | score={c['score']:.2f}]\n{c['content']}"
        for c in chunks
    )


def answer_faq(query: str) -> dict[str, Any]:
    """Answer a customer question strictly from the FAQ/price list; escalate if unknown."""
    from backend.agent.prompts import RAG_ANSWER_PROMPT
    from backend.agent.schemas import FaqAnswer

    q = (query or "").strip()
    if not q:
        return {
            "found_in_kb": False,
            "answer": "I didn't receive a question. Let me connect you with a human agent.",
            "confidence": 0.0,
            "needs_human": True,
            "sources": [],
            "top_score": 0.0,
        }

    chunks = retrieve_chunks(q)
    top_score = chunks[0]["score"] if chunks else 0.0

    # Fast threshold gate so unrelated queries never hallucinate
    if not chunks or top_score < RAG_SIMILARITY_THRESHOLD:
        return {
            "found_in_kb": False,
            "answer": (
                "I do not have that exact information in our FAQ or price list. "
                "I am passing your question to a human representative who will follow up."
            ),
            "confidence": round(max(0.0, top_score), 3),
            "needs_human": True,
            "sources": [c["section"] for c in chunks],
            "top_score": round(top_score, 3),
        }

    from langchain_google_genai import ChatGoogleGenerativeAI

    context = "\n\n".join(c["content"] for c in chunks)
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )
    chain = RAG_ANSWER_PROMPT | llm.with_structured_output(FaqAnswer)
    parsed: FaqAnswer = chain.invoke({"context": context, "question": q})
    return {
        "found_in_kb": parsed.found_in_kb,
        "answer": parsed.answer,
        "confidence": parsed.confidence,
        "needs_human": parsed.needs_human or (not parsed.found_in_kb),
        "sources": [c["section"] for c in chunks],
        "top_score": round(top_score, 3),
    }
