# System Flow Diagram — Appliance Repair Voice AI Agent

This document illustrates the exact runtime execution flow implemented in [backend/agent/graph.py](../backend/agent/graph.py), including conditional routing, safety/DNC guardrails, RAG gating, deterministic scheduling, waitlist promotion, and dual-database persistence.

> Related docs: [README.md](../README.md) | [Integration Design](integration_design.md)

---

## 1. End-to-End LangGraph Orchestration Flow

```mermaid
flowchart TD
    START(["Start: Visit Confirmation Request\n(CLI / Streamlit UI / Batch Runner)"])
    START --> CALL["calling_agent\nCheck DNC, simulate IVR keypad\n(1 confirm / 2 cancel / 3 reschedule / invalid / no_answer)"]

    CALL --> PG_CALL[("PostgreSQL\nread customers.do_not_call\nwrite call_responses & visits.status")]
    CALL --> R1{"_route_after_calling\ncall_status"}

    R1 -->|"confirmed or rescheduled"| DETAIL["detail_agent\nExtract Hindi/EN/Hinglish text\nvia Gemini -> RepairDetails JSON\n+ regex safety & DNC guardrails"]
    R1 -->|"cancelled / dnc / no_answer / wrong_key"| DEC["decision_agent\nPriority-ordered deterministic routing"]

    DETAIL --> R2{"_route_after_detail\nextracted_details"}
    R2 -->|"is_urgent or is_dnc"| DEC
    R2 -->|"faq_question or intent == faq"| RAG["rag_node\nGemini embeddings -> FAISS top-k\nSimilarity threshold >= 0.55\nGrounded FaqAnswer JSON"]
    R2 -->|"otherwise"| DEC

    RAG --> DEC
    DEC --> PG_DEC[("PostgreSQL Transaction\nassign/reassign final_schedule\nUNIQUE(technician_id, visit_date, time_slot)\npromote waiting_list if cancelled")]

    DEC --> R3{"_route_after_decision\nescalated_to_human"}
    R3 -->|"true"| HANDOFF["human_handoff\nWrite escalation packet\n(urgency: urgent | normal)"]
    R3 -->|"false"| LOGS["persist_logs\nSave call_transcripts,\nextracted_details, decision_logs"]

    HANDOFF --> MG_ESC[("MongoDB\nhuman_escalations")]
    HANDOFF --> LOGS
    LOGS --> MG_ALL[("MongoDB\ncall_transcripts\nextracted_details\ndecision_logs")]
    LOGS --> DONE(["END"])

    classDef agent fill:#1e293b,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    classDef gate fill:#312e81,stroke:#a78bfa,stroke-width:1.5px,color:#f8fafc
    classDef store fill:#064e3b,stroke:#34d399,stroke-width:1.5px,color:#f8fafc
    classDef term fill:#3f3f46,stroke:#e4e4e7,stroke-width:1.5px,color:#ffffff

    class CALL,DETAIL,RAG,DEC,HANDOFF,LOGS agent
    class R1,R2,R3 gate
    class PG_CALL,PG_DEC,MG_ESC,MG_ALL store
    class START,DONE term
```

---

## 2. Decision Priority Order (`backend/agent/decision_agent.py`)

When execution reaches `decision_agent`, rules are evaluated strictly in this order so safety and opt-outs always win:

| Priority | Condition | Decision | Escalated? | Side Effect |
| :---: | --- | --- | :---: | --- |
| 1 | `call_status == "dnc"` or `is_dnc` | `do_not_call` | No | Sets `customers.do_not_call = true`, `visits.status = 'dnc'` |
| 2 | `is_urgent` or `intent == "urgent"` | `escalated_urgent` | **Yes (urgent)** | Advises unplugging appliance; sets `visits.status = 'escalated_urgent'` |
| 3 | `call_status == "wrong_key"` | `needs_retry_or_human` | **Yes (normal)** | Logs invalid keypad digit and queues follow-up |
| 4 | `call_status == "no_answer"` | `no_answer_followup` | **Yes (normal)** | Logs unanswered attempt and queues retry/human follow-up |
| 5 | `rag_result.needs_human == true` | `escalated_unknown_faq` | **Yes (normal)** | Sets `visits.status = 'escalated_faq'`; refuses to guess price |
| 6 | `call_status == "cancelled"` or `intent == "cancel"` | `cancelled_and_waitlist_filled` (or `cancelled`) | No | Frees technician slot and promotes top matching `waiting_list` entry |
| 7 | `is_ambiguous` or `intent == "unclear"` | `escalated_unclear` | **Yes (normal)** | Asks clarifying slot question; sets `visits.status = 'needs_clarification'` |
| 8 | Confirm / Reschedule request | `confirmed` / `rescheduled` (or `slot_full`) | Only if `slot_full` | Assigns conflict-free slot in `final_schedule`, or returns open alternatives |

---

## 3. Runtime Sequence Diagram (Example: FAQ / Escalation Call)

```mermaid
sequenceDiagram
    autonumber
    actor Caller as Customer / Simulator
    participant UI as CLI or Streamlit UI
    participant LG as LangGraph StateGraph
    participant GEM as Google Gemini LLM
    participant FAISS as FAISS KB Index
    participant PG as PostgreSQL
    participant MG as MongoDB
    participant LS as LangSmith

    Caller->>UI: Keypad input + Hindi/English reply
    UI->>LG: invoke(initial_state, thread_id)
    LG-->>LS: Start root trace (LangGraph)

    LG->>PG: Check customers.do_not_call
    LG->>PG: Insert call_responses & update visit status
    LG->>GEM: Extract RepairDetails JSON (structured output)
    GEM-->>LG: intent, slot, problem, safety & DNC flags

    opt Customer asked a FAQ or price question
        LG->>GEM: Embed query (gemini-embedding-001)
        LG->>FAISS: Top-k cosine similarity search
        FAISS-->>LG: Matched KB sections + similarity score
        alt score >= 0.55
            LG->>GEM: Grounded FaqAnswer generation
            GEM-->>LG: found_in_kb / needs_human / answer
        else score < 0.55
            LG->>LG: Refuse to guess & set needs_human = true
        end
    end

    LG->>PG: Deterministic slot check / waitlist fill / status update
    opt escalated_to_human == true
        LG->>MG: Insert human_escalations packet
    end
    LG->>MG: Insert call_transcripts, extracted_details, decision_logs
    LG-->>LS: Complete trace with latency & outputs
    LG-->>UI: Final AgentState (reply, decision, reason, schedule)
```

---

## 4. Node-to-Code Reference

| Graph Node | Source File | Responsibility |
| --- | --- | --- |
| `calling_agent` | [backend/agent/calling_agent.py](../backend/agent/calling_agent.py) | Checks DNC flag, detects inline DNC phrases, classifies keypad input (`1`/`2`/`3`/invalid/`no_answer`), writes `call_responses`. |
| `detail_agent` | [backend/agent/detail_agent.py](../backend/agent/detail_agent.py) | Parses English, Hindi, or Hinglish text into `RepairDetails` via Gemini structured output + regex safety/DNC guardrails. |
| `rag_node` | [backend/services/rag.py](../backend/services/rag.py) | Retrieves FAQ/price chunks from `data/kb_index.faiss` (`RAG_SIMILARITY_THRESHOLD=0.55`) and produces grounded `FaqAnswer` JSON. |
| `decision_agent` | [backend/agent/decision_agent.py](../backend/agent/decision_agent.py) | Applies priority-ordered business logic and delegates scheduling/waitlist promotion to [backend/services/scheduler.py](../backend/services/scheduler.py). |
| `human_handoff` | [backend/agent/graph.py](../backend/agent/graph.py) | Builds and stores an escalation packet in MongoDB `human_escalations` (`status: "pending_review"`). |
| `persist_logs` | [backend/agent/graph.py](../backend/agent/graph.py) | Appends transcript, extracted JSON, and decision audit logs via [backend/services/mongo_logger.py](../backend/services/mongo_logger.py). |
| Checkpointer | [backend/agent/graph.py](../backend/agent/graph.py) | Uses `PostgresSaver` when `CHECKPOINT_DATABASE_URL` is reachable, with automatic fallback to `MemorySaver`. |
