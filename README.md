# Appliance Repair Voice AI Agent

A LangGraph + LangChain + Gemini + RAG + PostgreSQL + MongoDB system that simulates next-day confirmation calls for a home appliance repair service, collects repair details in English or Hindi, builds tomorrow's conflict-free technician schedule, fills freed slots from a waiting list, and escalates urgent/unclear/unknown-price cases to a human.

---

## Architecture

```text
CLI (backend/cli.py)  /  Streamlit Demo UI (streamlit_app.py)  /  FastAPI Health (backend/app.py)
                                      │
                                      ▼
                    LangGraph StateGraph (backend/agent/graph.py)
  calling_agent ──► detail_agent ──► rag_node ──► decision_agent ──► human_handoff ──► persist_logs
   (Press 1/2/3,     (HI/EN text      (FAISS +      (Deterministic     (MongoDB          (Transcripts,
    no answer,        → Pydantic       Gemini        scheduling +       escalation        extracted JSON,
    wrong key, DNC)   JSON + safety)   FAQ/prices)   waitlist fill)     packet)           decision logs)
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
            PostgreSQL (SQLAlchemy)              MongoDB (PyMongo)
            - customers (do_not_call)            - call_transcripts
            - technicians (3)                    - extracted_details
            - visits (10 tomorrow)               - decision_logs
            - waiting_list (4)                   - human_escalations
            - call_responses
            - final_schedule (UNIQUE tech+date+slot)
```

### Tech Stack
- **Orchestration:** LangGraph (`StateGraph`, shared `AgentState`, conditional routing, `PostgresSaver` with `MemorySaver` fallback)
- **LLM & Structured Output:** LangChain + Google Gemini (`gemini-3.5-flash-lite` via `langchain-google-genai`) + Pydantic (`RepairDetails`, `FaqAnswer`)
- **RAG:** Markdown section chunking + Gemini embeddings (`models/gemini-embedding-001`) + local FAISS cosine index (`faiss-cpu`)
- **Databases:** PostgreSQL 17 (SQLAlchemy 2 + psycopg 3) & MongoDB 8.0 (PyMongo)
- **Observability:** LangSmith tracing
- **UI & Tooling:** CLI (`backend/cli.py`), Streamlit demo UI (`streamlit_app.py`), pytest

---

## Prerequisites & Setup

1. **Install prerequisites:** Python 3.11+ (verified on 3.13.5), PostgreSQL, MongoDB (`mongodb://localhost:27017/`).
2. **Install Python dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
   | Variable | Purpose |
   | --- | --- |
   | `GOOGLE_API_KEY` | Google AI Studio key for Gemini chat & embeddings |
   | `GEMINI_MODEL` | Default: `gemini-3.5-flash-lite` |
   | `GEMINI_EMBEDDING_MODEL` | Default: `models/gemini-embedding-001` |
   | `DATABASE_URL` | PostgreSQL SQLAlchemy URL (`postgresql+psycopg://...`) |
   | `CHECKPOINT_DATABASE_URL` | Plain `postgresql://...` URL for LangGraph `PostgresSaver` |
   | `MONGODB_URI` | MongoDB URI (e.g. `mongodb://localhost:27017/`) |
   | `MONGODB_DB_NAME` | Default: `voice_agent` |
   | `LANGSMITH_TRACING` | `true` / `false` |
   | `LANGSMITH_API_KEY` | LangSmith API key (`lsv2_pt_...` or `lsv2_sk_...`) |
   | `LANGSMITH_PROJECT` | Default: `appliance-repair-voice-agent` |
   | `LANGSMITH_ENDPOINT` | Default: `https://api.smith.langchain.com` |
4. **Create PostgreSQL tables & seed mock data:**
   ```powershell
   python -m backend.cli init-db
   ```

---

## Running the Application

```powershell
# Interactive Streamlit demo UI (6 tabs)
python -m streamlit run streamlit_app.py

# CLI: Run all 8 required test cases against live DBs & Gemini
python -m backend.cli run-tests

# CLI: Run full 10-visit confirmation batch & print schedule
python -m backend.cli run-all

# CLI: Run a single call simulation
python -m backend.cli run-call --visit-id 1 --keypad 1 --text "AC not cooling, near Metro Gate 2, 09:00-11:00"

# CLI: Query RAG FAQ / price list directly
python -m backend.cli ask-faq "How much is AC gas refill?"

# CLI: Inspect PostgreSQL schedule query & MongoDB escalation query
python -m backend.cli show-schedule
python -m backend.cli show-mongo

# CLI: Trigger an intentional failed run for LangSmith failed-trace demo
python -m backend.cli trace-fail

# Automated pytest suite (14 tests)
python -m pytest -v

# Optional health API
uvicorn backend.app:app --reload --port 8000
```

---

## Why Each Kind of Data Belongs in Its Database

- **PostgreSQL (Structured / Relational / Transactional):**
  Stores `customers`, `technicians`, `visits`, `waiting_list`, `call_responses`, and `final_schedule`. These records have strict schemas, foreign keys, relational joins (schedule by technician), and transactional invariants — critically, `UNIQUE (technician_id, visit_date, time_slot)` (`uq_tech_date_slot`) guarantees at the database level that **the same technician slot can never be booked twice**.
- **MongoDB (Unstructured / Flexible / Append-Heavy):**
  Stores `call_transcripts`, `extracted_details` (raw Hindi/English text + variable extracted JSON), `decision_logs`, and `human_escalations`. Conversation transcripts vary in length, extracted payloads evolve across languages/edge cases, and ops escalation packets benefit from fast document reads/queries without rigid schema migrations.

### Required SQL & MongoDB Demo Queries

Full DDL & SQL query: [sql/schema_and_queries.sql](sql/schema_and_queries.sql).

```sql
-- Tomorrow's schedule ordered by technician
SELECT t.name AS technician_name, t.specialty, fs.visit_date, fs.time_slot,
       c.name AS customer_name, c.landmark, fs.appliance_type, fs.source, fs.status, fs.decision_reason
FROM final_schedule fs
JOIN technicians t ON t.id = fs.technician_id
JOIN customers c ON c.id = fs.customer_id
WHERE fs.visit_date = CURRENT_DATE + INTERVAL '1 day'
  AND fs.status = 'assigned'
ORDER BY t.name, fs.time_slot;
```

```javascript
// MongoDB: find all cases sent to a human
db.decision_logs.find({ escalated_to_human: true }).sort({ created_at: -1 })
```

---

## RAG Implementation

- Source KB: [data/kb/appliance_faq_and_pricing.md](data/kb/appliance_faq_and_pricing.md) (hours, slots, inspection fees, standard prices, warranty, cancellation, safety, DNC, supported appliances — deliberately omitting hardware quotes like motherboard/PCB/compressor repair).
- Pipeline ([backend/services/rag.py](backend/services/rag.py)):
  1. Markdown section-based chunking (8 chunks).
  2. Google Gemini embeddings (`models/gemini-embedding-001`) normalized and stored in `data/kb_index.faiss`.
  3. Cosine similarity retrieval + threshold gate (`RAG_SIMILARITY_THRESHOLD=0.55`).
  4. Grounded answer via `ChatGoogleGenerativeAI` + structured `FaqAnswer`. If missing, explicitly refuses to guess and sets `needs_human=True`.
- **Verified live results:**
  - `"How much is AC gas refill?"` → `found_in_kb: true`, `top_score: 0.703`, `"An AC gas top-up or full refill (R32 / R410A) costs INR 2,200 after a leak check."`
  - `"How much will the repair cost for my dishwasher motherboard?"` → `found_in_kb: false`, `needs_human: true`, `top_score: 0.661`, escalated to human representative.

---

## Executed Test Case Results (Live PostgreSQL + MongoDB + Gemini + FAISS)

Executed with `python -m backend.cli run-tests` on 2026-12-26 (and `python -m pytest -v`: **14 passed, 0 failed**):

| Case | Scenario | `call_status` | `decision` | Escalated | One-Line Reason / Outcome |
| --- | --- | --- | --- | --- | --- |
| 1 | Presses `7` | `wrong_key` | `needs_retry_or_human` | `True` | Invalid keypad input `'7'`; logged response and flagged for follow-up. |
| 2 | Does not answer | `no_answer` | `no_answer_followup` | `True` | Customer did not answer confirmation call; logged response and queued for human/retry. |
| 3 | Presses `1`, then `"Actually, I will not be home"` | `confirmed` | `cancelled_and_waitlist_filled` | `False` | Freed `09:00-11:00` assigned to waiting-list customer **Manish Tiwari (Amit Verma)**. |
| 4 | `"Come sometime after lunch, maybe"` | `confirmed` | `escalated_unclear` | `True` | Ambiguous vague time expression; asked clarifying follow-up (`14:00-16:00` or `16:00-18:00`) and routed to human. |
| 5 | Asks for a slot that is already full (`11:00-13:00`) | `rescheduled` | `slot_full` | `True` | `11:00-13:00` full across all 3 technicians; open alternatives listed (`14:00-16:00, 16:00-18:00`). |
| 6 | Reports a burning smell from the appliance | `confirmed` | `escalated_urgent` | `True` | Advised immediate unplug/safety step; halted auto-scheduling and escalated urgently to human. |
| 7 | Asks `"How much will the repair cost?"` (inverter motherboard, not in KB) | `confirmed` | `escalated_unknown_faq` | `True` | Refused to guess PCB/motherboard cost; escalated to human for inspection quote. |
| 8 | `"Do not call me again"` | `dnc` | `do_not_call` | `False` | Set `customers.do_not_call = true` in PostgreSQL and stopped outreach. |

**Real PostgreSQL double-booking check:** Inserting a duplicate `(technician_id, visit_date, time_slot)` into `final_schedule` raised:
`duplicate key value violates unique constraint "uq_tech_date_slot"`.

**Fine-tuning JSONL samples:** [data/finetune_samples.jsonl](data/finetune_samples.jsonl) contains 10 validated English, Hindi (Devanagari), and Hinglish examples matching `RepairDetails`.

---

## LangSmith Tracing

LangSmith tracing is wired through environment variables (`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`).
- **Successful trace:** run `python -m backend.cli run-tests` (or `run-call`).
- **Failed trace:** run `python -m backend.cli trace-fail` (intentionally triggers a traced `ValueError`).
- **Current status:** During verification, the configured `LANGSMITH_API_KEY` in `.env` returned **`403 Forbidden`** from both `api.smith.langchain.com` and `eu.api.smith.langchain.com` (the pasted key starts with `ak-`, whereas LangSmith API keys normally start with `lsv2_pt_` or `lsv2_sk_`). Replace it with a valid LangSmith key from `https://smith.langchain.com/settings`, re-run `run-tests` and `trace-fail`, and copy the two trace URLs into your submission.

---

## Additional Deliverables

- [docs/integration_design.md](docs/integration_design.md) — One-page integration design & Mermaid architecture diagram.

---

## Design Decisions & Known Limitations

- **Text simulation over real telephony:** Explicitly approved by `assignment.pdf`; avoids trial-account dependencies while preserving full IVR semantics (`1/2/3`, invalid key, no answer, DNC).
- **Deterministic scheduling + safety guardrails:** Technicians are assigned deterministically in PostgreSQL (never left to LLM guessing), and regex safety/DNC guardrails complement Gemini extraction so hazards and opt-outs are never missed.
- **Model selection:** Switched from `gemini-2.5-flash` (returned `404` for new users) to `gemini-3.5-flash-lite` (free tier via Google AI Studio).
- **Limitations:** Speech-to-text microphone upload is not bundled (text simulation used); LangSmith trace upload requires replacing the `403` key in `.env`; single-process local FAISS index (appropriate for small FAQ/price list).
