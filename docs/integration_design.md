# Integration Design Page: Plugging into an Existing Booking Platform

This one-page design explains how the **Appliance Repair Voice AI Agent** integrates with an existing home-services booking platform without replacing core dispatch software. *(Design specification for production integration — the current repository implements the orchestration, databases, RAG, CLI, Streamlit demo UI, and health endpoints.)*

> Related docs: [README.md](../README.md) | [Detailed Flow Diagram](flow_diagram.md)

---

## 1. Architecture & Event Flow

```mermaid
flowchart LR
    BP["Existing Booking Platform\n(CRM / Dispatch / Cron)"] -->|"POST /api/v1/campaigns/confirm"| ORCH["Voice AI Orchestrator\n(FastAPI + LangGraph)"]
    ORCH -->|"Outbound Call API"| TEL["Telephony Provider\n(Twilio / Exotel)"]
    TEL -->|"Webhook: DTMF / STT / Status"| ORCH
    ORCH -->|"LLM & Embeddings"| GEM["Google Gemini\n+ FAISS RAG"]
    ORCH -->|"SQL Transactions\n(UNIQUE tech+date+slot)"| PG[("PostgreSQL\nBookings, Schedule, DNC")]
    ORCH -->|"Append-Only Docs"| MG[("MongoDB\nTranscripts, JSON, Logs")]
    ORCH -->|"Traces & Latency"| LS["LangSmith\nObservability"]
    ORCH -->|"POST /webhooks/visit-outcome"| BP
    ORCH -->|"Failed Webhook Retry"| DLQ["Dead-Letter Queue\n(Replay Worker)"]
    ORCH -->|"P1 / Normal Escalation"| HD["Human Support /\nOps Queue"]
```

---

## 2. API Contracts

### Currently Implemented Endpoints (`backend/app.py`)

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Reports app status, Gemini model/key presence, LangSmith config, and live PostgreSQL + MongoDB connectivity |
| `GET` | `/graph/status` | Confirms the LangGraph `StateGraph` compiles cleanly and lists active nodes |

### Proposed Platform Integration Endpoints (`Platform ↔ Voice AI Service`)

| Direction | Endpoint | Purpose | Key Request / Response Fields |
| --- | --- | --- | --- |
| Platform → Agent | `POST /api/v1/campaigns/confirm` | Trigger next-day confirmation batch (e.g., 6:00 PM cron) | `visit_date`, `visits[]` (`visit_id`, `customer`, `phone`, `appliance`, `slot`) → `campaign_id`, `queued_count` |
| Platform → Agent | `POST /api/v1/calls/{visit_id}/simulate` | Trigger or replay a single visit confirmation | `keypad_input`, `customer_text` (or audio URL), `attempt_number` → final `decision`, `reason`, `escalated_to_human` |
| Agent → Platform | `POST /api/v1/schedule/commit` | Commit confirmed, rescheduled, or waitlist assignments | `visit_id`, `technician_id`, `visit_date`, `time_slot`, `source`, `decision`, `reason` |
| Ops UI → Agent | `GET /api/v1/escalations?status=pending_review` | Fetch urgent/unclear/unknown-FAQ packets for human agents | Paginated list from MongoDB `human_escalations` sorted by `urgency`, `created_at` |
| Ops UI → Agent | `PATCH /api/v1/escalations/{id}` | Resolve escalation & apply final scheduling action | `resolution`, `final_slot`, `technician_id`, `operator_id` |

**Transport & Security:** TLS 1.2+, bearer/API-key auth (`X-API-Key` or OAuth2 service token), and `Idempotency-Key` headers formatted as `{visit_id}:{attempt_number}`.

---

## 3. Webhooks (Asynchronous Events)

| Event Name | Direction | Verification & Payload Summary |
| --- | --- | --- |
| `telephony.dtmf_received` | Telephony → Agent | HMAC signature (`X-Twilio-Signature` / Exotel secret). Carries `CallSid`, `visit_id`, and DTMF digit (`1`, `2`, `3`, or invalid key such as `7`). |
| `telephony.call_completed` | Telephony → Agent | Final status (`completed`, `no_answer`, `busy`, `failed`), duration, recording URL, and STT transcript (English/Hindi). |
| `voice.visit_outcome` | Agent → Platform | Emitted after `decision_agent` finishes: `confirmed`, `cancelled_and_waitlist_filled`, `rescheduled`, `do_not_call`, `escalated_urgent`, `escalated_unclear`, `slot_full`, or `escalated_unknown_faq`. |
| `waitlist.slot_offered` | Agent → Platform | Notifies the booking platform to send SMS/WhatsApp confirmation when a freed slot is auto-assigned from `waiting_list`. |

---

## 4. Database Ownership & Mapping

| Store | Tables / Collections | Owned Data & Consistency Guarantees |
| --- | --- | --- |
| **PostgreSQL** *(Relational / Transactional)* | `customers` (`do_not_call`), `technicians`, `visits`, `waiting_list`, `call_responses`, `final_schedule` | Authoritative operational state with foreign keys and ACID transactions. Constraint `uq_tech_date_slot` — `UNIQUE (technician_id, visit_date, time_slot)` — prevents double-booking even under concurrent retries or duplicate webhooks. |
| **MongoDB** *(Flexible / Append-Heavy)* | `call_transcripts`, `extracted_details`, `decision_logs`, `human_escalations` | Unstructured call transcripts, multilingual extracted JSON, human-readable decision audit trails, and ops escalation packets without rigid schema migrations. |
| **LangGraph Checkpoints** | `PostgresSaver` tables *(fallback: `MemorySaver`)* | Persists per-thread graph execution state (`thread_id`) for traceability and future multi-turn pause/resume calls. |

---

## 5. Failure Handling, Safety & Resilience

| Failure / Edge Case | Handling Strategy |
| --- | --- |
| **No answer / Busy / Timeout** | Persist `no_answer` in `call_responses`; retry up to 2× with exponential backoff (+30 min, +2 hr), then escalate to human follow-up without cancelling the visit prematurely. |
| **Duplicate webhook delivery** | Deduplicate using `Idempotency-Key` / provider `CallSid`; PostgreSQL `uq_tech_date_slot` rejects any duplicate technician slot write. |
| **LLM or RAG timeout / 5xx** | Retry once with backoff; deterministic regex safety & DNC guardrails still execute. If Gemini remains unavailable, route the visit to `human_handoff` instead of guessing. |
| **Unknown FAQ / missing price** | Similarity gate (`RAG_SIMILARITY_THRESHOLD=0.55`) + grounded `FaqAnswer` schema return `needs_human=true` and escalate — never hallucinate hardware repair prices. |
| **PostgreSQL unavailable** | Transaction rollback guarantees no partial schedule updates; return non-2xx so upstream caller retries safely. |
| **MongoDB unavailable** | `mongo_logger._safe_insert()` logs a warning without crashing scheduling; in production, buffer failed logs and outbound webhooks to a Dead-Letter Queue (DLQ) for replay. |
| **Urgent safety hazard** | Burning smell, smoke, sparks, shock, or gas leak triggers immediate unplug/safety advice, halts auto-scheduling, and pushes a `urgency: "urgent"` P1 escalation packet to Ops. |
| **Do Not Call (DNC)** | Immediately sets `customers.do_not_call = true` before ending the call; campaign scheduler filters out DNC records prior to dialing. |

---

## 6. Human Escalation Handoff Packet

Every escalated visit inserts a document matching `backend/services/mongo_logger.py` into MongoDB `human_escalations`:

```json
{
  "created_at": "2026-12-28T15:50:12.345678+00:00",
  "visit_id": 5,
  "customer_name": "Example Customer",
  "phone": "+91-98XXXXXXXX",
  "reason": "Safety hazard keyword detected (burning/smoke/spark/shock/gas).",
  "urgency": "urgent",
  "escalated_to_human": true,
  "status": "pending_review",
  "transcript_excerpt": [
    { "speaker": "customer", "text": "There is a burning smell from the microwave!" }
  ],
  "extracted_json": {
    "intent": "urgent",
    "is_urgent": true,
    "language": "en"
  }
}
```

Support operators can query pending escalations directly from MongoDB (`{ status: "pending_review" }`) or via the proposed `GET /api/v1/escalations` endpoint, inspect the full conversation and extracted fields, and resolve the case without re-contacting the customer for already-provided details.

---

## 7. Observability & Rollout Plan

- **Tracing:** Every LangGraph invocation and Gemini/RAG call is traced in LangSmith (`appliance-repair-voice-agent`), tracking latency, token usage, node transitions, and error traces.
- **Shadow Mode Rollout:** (1) Run against cloned next-day bookings with outbound calls disabled → (2) Enable 10% pilot cohort with live Ops monitoring → (3) Full nightly campaign with DLQ alerting and daily DNC audit.
