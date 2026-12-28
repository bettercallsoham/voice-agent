# Appliance Repair Voice AI Agent

A LangGraph + LangChain + Gemini + RAG + PostgreSQL + MongoDB system that simulates next-day confirmation calls for a home appliance repair service, collects repair details in English or Hindi, builds tomorrow's conflict-free technician schedule, fills freed slots from a waiting list, and escalates urgent/unclear/unknown-price cases to a human.

---

## Demo Video

Watch the end-to-end walkthrough and live demonstration:
**[Watch Demo Video on Google Drive](https://drive.google.com/file/d/1f9UB0kk4yyt1fu-WMdhOOVyoLcG1KW_g/view?usp=sharing)**

---

## Screenshots

### Full 10-Visit Confirmation Batch (`Run All 10 Visits`)
Runs English & Hindi confirmations, cancellation with waiting-list backfill, vague time slot escalation, urgent safety hazard alert, unknown PCB pricing escalation, reschedule, Do Not Call opt-out, invalid keypad input, and no-answer handling.

![Full 10-visit confirmation batch run in Streamlit](screenshots/visitConfirmation.png)

### All 8 Required Test Cases (`8 Test Cases`)
Executes all 8 assignment scenarios end-to-end against live PostgreSQL, MongoDB, Google Gemini, and FAISS RAG.

![All 8 required test cases passing in Streamlit](screenshots/8testcases.png)

### LangSmith Observability Traces (`appliance-repair-voice-agent`)
Live tracing showing 185 recorded `LangGraph` and `RunnableSequence` traces with status, inputs, outputs, and latencies.

![LangSmith traces dashboard showing 185 traces](screenshots/langsmithTraces.png)

---

## Architecture & Flow Diagram

```mermaid
flowchart LR
    UI["CLI / Streamlit UI\n(6 Demo Tabs) / FastAPI"] --> CALL["calling_agent\n(DNC check, IVR 1/2/3,\nno answer, wrong key)"]
    CALL -->|"confirmed /\nrescheduled"| DETAIL["detail_agent\n(HI/EN/Hinglish →\nPydantic JSON + Guardrails)"]
    CALL -->|"cancel / dnc /\nno_answer / wrong_key"| DEC["decision_agent\n(Deterministic rules +\nwaitlist promotion)"]
    DETAIL -->|"FAQ question"| RAG["rag_node\n(FAISS cosine >= 0.55\n+ grounded Gemini)"]
    DETAIL -->|"urgent / dnc /\nschedule / unclear"| DEC
    RAG --> DEC
    DEC -->|"escalated"| HANDOFF["human_handoff\n(MongoDB escalation\npacket)"]
    DEC -->|"resolved"| LOGS["persist_logs\n(Transcripts, JSON,\ndecision logs)"]
    HANDOFF --> LOGS
    CALL -.-> PG[("PostgreSQL\nbookings, DNC,\nfinal_schedule")]
    DEC -.-> PG
    HANDOFF -.-> MG[("MongoDB\nescalations, logs,\ntranscripts")]
    LOGS -.-> MG
```

For the full branching diagram, decision priority table, and sequence diagram, see **[docs/flow_diagram.md](docs/flow_diagram.md)**.
For plugging this system into an existing booking platform (APIs, webhooks, DB mapping, failure handling), see **[docs/integration_design.md](docs/integration_design.md)**.

### Tech Stack
- **Orchestration:** LangGraph (`StateGraph`, shared `AgentState`, conditional routing, `PostgresSaver` with `MemorySaver` fallback)
- **LLM & Structured Output:** LangChain + Google Gemini (`gemini-3.5-flash-lite` via `langchain-google-genai`) + Pydantic (`RepairDetails`, `FaqAnswer`)
- **RAG:** Markdown section chunking + Gemini embeddings (`models/gemini-embedding-001`) + local FAISS cosine index (`faiss-cpu`)
- **Databases:** PostgreSQL 17 (SQLAlchemy 2 + psycopg 3) & MongoDB 8.0 (PyMongo)
- **Observability:** LangSmith tracing
- **UI & Tooling:** CLI (`backend/cli.py`), Streamlit demo UI (`streamlit_app.py`), FastAPI health endpoints (`backend/app.py`), pytest

---

## Prerequisites & Setup Steps

### 1. Install Prerequisites
- **Python:** 3.11+ (verified on Python 3.13.5)
- **PostgreSQL:** 14+ (verified on PostgreSQL 17) running locally or remotely
- **MongoDB:** 6+ (verified on MongoDB 8.0) running at `mongodb://localhost:27017/`
- **Google AI Studio API Key:** Free key from [Google AI Studio](https://aistudio.google.com/) for Gemini chat & embeddings
- **LangSmith API Key *(optional, recommended for tracing)*:** Key from [LangSmith Settings](https://smith.langchain.com/settings) (`lsv2_pt_...` or `lsv2_sk_...`)

### 2. Clone the Repository & Create a Virtual Environment

**Windows (PowerShell):**
```powershell
git clone <your-repo-url>
cd voice-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
git clone <your-repo-url>
cd voice-agent
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Start Databases & Create the PostgreSQL Database
Make sure both **PostgreSQL** and **MongoDB** services are running, then create the PostgreSQL database `voice_agent`:

```sql
-- Run in psql or pgAdmin
CREATE DATABASE voice_agent;
```

*(MongoDB creates the `voice_agent` database and collections automatically on first write.)*

### 5. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your credentials:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

| Variable | Required | Example / Default | Purpose |
| --- | :---: | --- | --- |
| `APP_NAME` | No | `Appliance Repair Voice AI Agent` | Application display name |
| `DEFAULT_TIMEZONE` | No | `Asia/Kolkata` | Timezone used when computing tomorrow's date |
| `GOOGLE_API_KEY` | **Yes** | `AIza...` | Google AI Studio key for Gemini chat & embeddings |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Chat model used for extraction & grounded FAQ answers |
| `GEMINI_EMBEDDING_MODEL` | No | `models/gemini-embedding-001` | Embedding model used for FAISS RAG index |
| `DATABASE_URL` | **Yes** | `postgresql+psycopg://postgres:postgres@127.0.0.1:5432/voice_agent` | SQLAlchemy PostgreSQL connection URL |
| `CHECKPOINT_DATABASE_URL` | No | `postgresql://postgres:postgres@127.0.0.1:5432/voice_agent` | Plain psycopg URL for LangGraph `PostgresSaver` (falls back to `MemorySaver` if unavailable) |
| `MONGODB_URI` | **Yes** | `mongodb://127.0.0.1:27017` | MongoDB connection URI |
| `MONGODB_DB_NAME` | No | `voice_agent` | MongoDB database name |
| `LANGSMITH_TRACING` | No | `true` / `false` | Enable LangSmith trace uploads |
| `LANGSMITH_API_KEY` | If tracing | `lsv2_pt_...` | LangSmith API key |
| `LANGSMITH_PROJECT` | No | `appliance-repair-voice-agent` | LangSmith project name |
| `LANGSMITH_ENDPOINT` | No | `https://api.smith.langchain.com` | LangSmith API endpoint (`eu.api.smith.langchain.com` for EU) |
| `KB_PATH` | No | `data/kb/appliance_faq_and_pricing.md` | Markdown knowledge base path for RAG |
| `RAG_TOP_K` | No | `3` | Number of retrieved chunks per FAQ query |
| `RAG_SIMILARITY_THRESHOLD` | No | `0.55` | Minimum cosine similarity required before answering |

### 6. Initialize PostgreSQL Tables & Seed Mock Data
```powershell
python -m backend.cli init-db
```
This creates all 6 relational tables (`customers`, `technicians`, `visits`, `waiting_list`, `call_responses`, `final_schedule`) and seeds 3 technicians, 10 visits for tomorrow, and 4 waiting-list customers.

### 7. Verify Setup & Run the RAG Index
```powershell
# Confirm FAQ/RAG works (auto-builds data/kb_index.faiss if missing or outdated)
python -m backend.cli ask-faq "How much is AC gas refill?"

# Run the automated pytest suite (14 tests)
python -m pytest -v

# Launch the interactive Streamlit demo UI
python -m streamlit run streamlit_app.py
```

When Streamlit opens, check the **System Status** sidebar:
- `PostgreSQL: Connected`
- `MongoDB: Connected`
- `Gemini Key: Configured`
- `Model: gemini-3.5-flash-lite`
- `LangSmith: ON (appliance-repair-voice-agent)`

### Troubleshooting
- **PostgreSQL auth/connection errors:** Double-check that PostgreSQL is running, the `voice_agent` database exists, and `DATABASE_URL` uses the `postgresql+psycopg://` scheme while `CHECKPOINT_DATABASE_URL` uses plain `postgresql://`.
- **MongoDB unavailable:** Start the MongoDB service (`mongod` / Windows Service `MongoDB`). Scheduling continues even if MongoDB is down, but transcripts and escalations won't persist.
- **Dirty demo state:** Run `python -m backend.cli reset-db` (or click **Reset Demo DB (Fresh 10 Visits)** in Streamlit) to wipe and re-seed fresh mock data.
- **LangSmith 403 error:** Ensure `LANGSMITH_API_KEY` is a valid LangSmith key (`lsv2_pt_...` or `lsv2_sk_...`) and matches the region endpoint (`LANGSMITH_ENDPOINT`).

---

## Running the Application

```powershell
# Interactive Streamlit demo UI (6 tabs: Simulate Call, Tomorrow's Schedule,
# Run All 10 Visits, 8 Test Cases, FAQ / RAG, MongoDB & Escalations)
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

# Optional FastAPI health endpoints (/health, /graph/status)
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

Executed with `python -m backend.cli run-tests` (and `python -m pytest -v`: **14 passed, 0 failed**):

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

LangSmith tracing is active and verified under the **`appliance-repair-voice-agent`** project (see screenshot above showing 185 recorded traces across `LangGraph` and `RunnableSequence` runs).

- **Successful traces:** `python -m backend.cli run-tests`, `python -m backend.cli run-all`, or any Streamlit call simulation.
- **Failed trace demo:** `python -m backend.cli trace-fail` (intentionally raises a traced `ValueError` inside a `RunnableLambda`).

---

## Documentation & Additional Deliverables

- [docs/flow_diagram.md](docs/flow_diagram.md) — Detailed LangGraph orchestration flowchart, decision priority order, runtime sequence diagram, and node-to-code reference.
- [docs/integration_design.md](docs/integration_design.md) — One-page integration design page (architecture diagram, API contracts, webhooks, DB mapping, failure handling, escalation packet schema, and rollout plan).
- [sql/schema_and_queries.sql](sql/schema_and_queries.sql) — Full PostgreSQL DDL (`uq_tech_date_slot`) and schedule query.
- [data/finetune_samples.jsonl](data/finetune_samples.jsonl) — 10 multilingual fine-tuning sample records matching `RepairDetails`.

---

## Design Decisions & Known Limitations

- **Text simulation over real telephony:** Preserves full IVR semantics (`1/2/3`, invalid key, no answer, DNC) without trial telephony account dependencies.
- **Deterministic scheduling + safety guardrails:** Technicians are assigned deterministically in PostgreSQL (never left to LLM guessing), and regex safety/DNC guardrails complement Gemini extraction so hazards and opt-outs are never missed.
- **Model selection:** Uses `gemini-3.5-flash-lite` (free tier via Google AI Studio) with `models/gemini-embedding-001` for RAG embeddings.
- **Limitations:** Speech-to-text microphone upload is not bundled (text simulation used); single-process local FAISS index (appropriate for a small FAQ/price list).
