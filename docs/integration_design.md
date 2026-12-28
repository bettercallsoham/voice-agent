# One-Page Integration Design: Plugging into an Existing Booking Platform

This document describes how the **Appliance Repair Voice AI Agent** plugs into an existing home-services booking platform without modifying core dispatch software. *(Design only — no third-party integration code required.)*

## Architecture & Event Flow

```mermaid
flowchart LR
    BP["Existing Booking Platform"] -->|POST /api/v1/campaigns/confirm| ORCH["Voice AI Orchestrator (LangGraph)"]
    ORCH -->|Outbound Call API| TEL["Telephony Provider (Twilio / Exotel)"]
    TEL -->|Webhook: DTMF / STT / Status| ORCH
    ORCH -->|LLM & Embeddings| GEM["Google Gemini + FAISS RAG"]
    ORCH -->|SQL Transactions| PG[("PostgreSQL (Bookings, Schedule, DNC)")]
    ORCH -->|Document Writes| MG[("MongoDB (Transcripts, JSON, Logs)")]
    ORCH -->|Traces| LS["LangSmith Observability"]
    ORCH -->|POST /webhooks/visit-outcome| BP
    ORCH -->|High-Priority Alert| HD["Human Support / Ops Queue"]
```

## 1. APIs (Platform ↔ Voice AI Service)

| Direction | Endpoint | Purpose | Key Payload |
| --- | --- | --- | --- |
| Platform → Agent | `POST /api/v1/campaigns/confirm` | Trigger next-day confirmation run (e.g., 6 PM cron) | `visit_date`, list of `visit_id`, `customer`, `slot`, `appliance` |
| Platform → Agent | `POST /api/v1/calls/{visit_id}/simulate` | Trigger or replay a single visit confirmation | `keypad_input`, `customer_text` (or audio URL) |
| Agent → Platform | `POST /api/v1/schedule/commit` | Commit confirmed/rescheduled/waitlist assignments | `visit_id`, `technician_id`, `slot`, `decision`, `reason` |
| Ops UI → Agent | `GET /api/v1/escalations?status=pending` | Fetch urgent/unclear/unknown-FAQ cases for humans | Paginated escalation packets from MongoDB |
| Ops UI → Agent | `PATCH /api/v1/escalations/{id}` | Mark human escalation resolved & trigger final slot update | `resolution`, `final_slot`, `operator_id` |

All requests use bearer/API-key auth (`X-API-Key`), `Idempotency-Key` headers (keyed by `visit_id + attempt_number`), and TLS.

## 2. Webhooks (Asynchronous Events)

- **`telephony.dtmf_received`** — Keypad press (`1`, `2`, `3`, or invalid key like `7`). Verified via provider HMAC signature (`X-Twilio-Signature` / Exotel secret).
- **`telephony.call_completed`** — Final call status (`completed`, `no_answer`, `busy`, `failed`) + recording/transcript URL.
- **`voice.visit_outcome`** (Agent → Booking Platform) — Fired after `decision_agent` completes:
  - `confirmed` / `cancelled_and_waitlist_filled` / `rescheduled` / `do_not_call` / `escalated_urgent` / `escalated_unclear` / `slot_full` / `escalated_unknown_faq`.
- **`waitlist.slot_offered`** — Notifies platform to send SMS/WhatsApp confirmation to a promoted waiting-list customer.

## 3. Database Mapping (Shared Ownership)

| Store | Tables / Collections | Owned Data & Guarantees |
| --- | --- | --- |
| **PostgreSQL** | `customers` (`do_not_call`), `technicians`, `visits`, `waiting_list`, `call_responses`, `final_schedule` | Transactional source of truth; `UNIQUE (technician_id, visit_date, time_slot)` prevents double-booking even under concurrent retries. |
| **MongoDB** | `call_transcripts`, `extracted_details`, `decision_logs`, `human_escalations` | Flexible append-only audit trail, Hindi/English extracted JSON, decision explanations, and ops escalation queue. |

## 4. Failure Handling & Resilience

| Failure Scenario | Handling Strategy |
| --- | --- |
| **No answer / Busy / Timeout** | Log `no_answer` in `call_responses`; retry up to 2 times with exponential backoff (e.g., +30 min, +2 hr), then route to human follow-up without cancelling prematurely. |
| **Duplicate webhook delivery** | Deduplicate via `Idempotency-Key` / provider `CallSid`; PostgreSQL `UNIQUE` constraint rejects any duplicate slot assignment. |
| **LLM or RAG timeout / 5xx** | Retry once with backoff; deterministic safety & DNC regex guardrails still run; if LLM remains down, queue visit for human review instead of guessing. |
| **Invalid or missing KB price** | Threshold check + grounded prompt return `found_in_kb=False` and route to `human_handoff` — never hallucinate pricing. |
| **DB unavailable during call** | Wrap PostgreSQL writes in transactions; queue failed outbound platform webhooks to a Dead-Letter Queue (DLQ) with replay alert. |
| **Urgent safety hazard (burning smell/smoke/shock)** | Immediate safety instruction to unplug appliance; bypass automated scheduling; push P1 alert to human emergency queue + SMS/Slack webhook. |
| **Do Not Call (DNC)** | Persist `customers.do_not_call = true` before ending call; campaign scheduler filters out DNC rows before dialing. |

## 5. Human Escalation Handoff

Every escalated case writes a packet to MongoDB `human_escalations` containing `visit_id`, `customer_name`, `phone`, `urgency` (`urgent` / `normal`), `reason`, `extracted_json`, and `transcript_excerpt`, enabling a support agent to resolve the issue in seconds with full context.
