"""Small Streamlit demo UI for the Appliance Repair Voice AI Agent.

Run with:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy import select
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import joinedload

from backend.cli import (
    get_demo_batch_plan,
    get_eight_test_scenarios,
    run_single_visit,
)
from backend.config import GEMINI_MODEL, GOOGLE_API_KEY, LANGSMITH_PROJECT, LANGSMITH_TRACING
from backend.db import ping_postgres, session_scope
from backend.models import Visit, WaitingListEntry
from backend.mongo import ping_mongo
from backend.services.mongo_logger import find_human_escalations, get_sample_document
from backend.services.rag import answer_faq
from backend.services.scheduler import get_tomorrow_schedule_by_technician
from backend.services.seed import get_tomorrow_date, init_and_seed

st.set_page_config(page_title="Appliance Repair Voice AI Agent", layout="wide")
st.title("Appliance Repair Voice AI Agent — Demo")

# Sidebar: live connectivity status & DB bootstrap
with st.sidebar:
    st.header("System Status")
    pg_ok = ping_postgres()
    mg_ok = ping_mongo()
    key_ok = bool(GOOGLE_API_KEY) and not GOOGLE_API_KEY.startswith(("paste_", "your_"))

    st.write(f"PostgreSQL: {'🟢 Connected' if pg_ok else '🔴 Offline / Check .env'}")
    st.write(f"MongoDB: {'🟢 Connected' if mg_ok else '🔴 Offline'}")
    st.write(f"Gemini Key: {'🟢 Configured' if key_ok else '🔴 Missing in .env'}")
    st.write(f"Model: `{GEMINI_MODEL}`")
    st.write(f"LangSmith: `{'ON' if LANGSMITH_TRACING else 'OFF'}` (`{LANGSMITH_PROJECT}`)")

    st.divider()
    if st.button("Initialize / Seed DB"):
        try:
            st.success(f"Ready: {init_and_seed(reset=False)}")
        except Exception as exc:
            st.error(str(exc))
    if st.button("Reset Demo DB (Fresh 10 Visits)"):
        try:
            st.warning(f"Reset complete: {init_and_seed(reset=True)}")
        except Exception as exc:
            st.error(str(exc))


def _load_visits():
    with session_scope() as session:
        rows = list(
            session.scalars(
                select(Visit).options(joinedload(Visit.customer)).order_by(Visit.id)
            ).all()
        )
        return [
            {
                "id": v.id,
                "label": f"Visit #{v.id} — {v.customer.name} ({v.appliance_type}, {v.time_slot}, {v.status})",
            }
            for v in rows
        ]


def _is_missing_table_error(exc: Exception) -> bool:
    return "does not exist" in str(exc).lower() or "undefinedtable" in str(exc).lower()


tab_call, tab_sched, tab_batch, tab_tests, tab_rag, tab_mongo = st.tabs(
    [
        "Simulate Call",
        "Tomorrow's Schedule",
        "Run All 10 Visits",
        "8 Test Cases",
        "FAQ / RAG",
        "MongoDB & Escalations",
    ]
)

with tab_call:
    st.subheader("Interactive Confirmation Call")
    if not pg_ok:
        st.info("Connect PostgreSQL in `.env` and click **Initialize / Seed DB** in the sidebar.")
    else:
        visits = None
        try:
            visits = _load_visits()
        except ProgrammingError as exc:
            if _is_missing_table_error(exc):
                st.warning(
                    "Database tables are not initialized yet. Click **Initialize / Seed DB** "
                    "in the sidebar (or run `python -m backend.cli init-db`)."
                )
            else:
                st.error(str(exc))
        if visits is not None and not visits:
            st.info("No visits found. Click **Initialize / Seed DB** in the sidebar.")
        elif visits:
            selected = st.selectbox(
                "Select visit",
                options=visits,
                format_func=lambda x: x["label"],
            )
            keypad = st.selectbox(
                "Customer keypad choice (IVR: 'Press 1 to confirm, 2 to cancel, 3 to reschedule')",
                options=["1", "2", "3", "7", "no_answer"],
            )
            customer_text = st.text_area(
                "Customer follow-up reply (English, Hindi, or Hinglish)",
                placeholder="e.g., मेरी वॉशिंग मशीन से पानी नहीं निकल रहा, Shiv Temple ke paas, 09:00-11:00",
            )
            if st.button("Run Agent Flow", type="primary"):
                try:
                    res = run_single_visit(selected["id"], keypad, customer_text)
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"**Call status:** `{res.get('call_status')}`")
                        st.markdown(f"**Decision:** `{res.get('decision')}`")
                        st.markdown(f"**Reason:** {res.get('reason')}")
                        st.markdown(f"**Escalated to human:** `{res.get('escalated_to_human')}`")
                        if res.get("agent_reply"):
                            st.info(res["agent_reply"])
                    with col2:
                        st.markdown("**Extracted JSON**")
                        st.json(res.get("extracted_details") or {})
                    if res.get("waitlist_filled"):
                        st.success(f"Waiting list filled: {res['waitlist_filled']}")
                    st.markdown("**Transcript**")
                    for turn in res.get("transcript") or []:
                        st.write(f"**{turn['speaker'].title()}:** {turn['text']}")
                except Exception as exc:
                    st.error(str(exc))

with tab_sched:
    st.subheader("Tomorrow's Technician Schedule (PostgreSQL SQL Query)")
    if not pg_ok:
        st.info("Connect PostgreSQL in `.env` to inspect schedule.")
    else:
        tomorrow = get_tomorrow_date()
        try:
            with session_scope() as session:
                sched_rows = get_tomorrow_schedule_by_technician(session, tomorrow)
                wait_rows = [
                    {
                        "priority": w.priority,
                        "customer": w.customer.name,
                        "preferred_slot": w.preferred_slot,
                        "appliance": w.appliance_type,
                        "status": w.status,
                    }
                    for w in session.scalars(
                        select(WaitingListEntry)
                        .options(joinedload(WaitingListEntry.customer))
                        .order_by(WaitingListEntry.priority)
                    ).all()
                ]
            st.dataframe(pd.DataFrame(sched_rows), width="stretch")
            st.subheader("Waiting List")
            st.dataframe(pd.DataFrame(wait_rows), width="stretch")
        except ProgrammingError as exc:
            if _is_missing_table_error(exc):
                st.warning(
                    "Database tables are not initialized yet. Click **Initialize / Seed DB** "
                    "in the sidebar (or run `python -m backend.cli init-db`)."
                )
            else:
                st.error(str(exc))

with tab_batch:
    st.subheader("Run Full 10-Visit Confirmation Batch")
    if st.button("Reset DB & Run All 10 Visits"):
        try:
            init_and_seed(reset=True)
            with session_scope() as session:
                vids = list(session.scalars(select(Visit.id).order_by(Visit.id)).all())
            records = []
            for step in get_demo_batch_plan():
                vid = vids[step["visit_index"]]
                r = run_single_visit(vid, step["keypad"], step["text"])
                records.append(
                    {
                        "visit_id": vid,
                        "keypad": step["keypad"],
                        "text": step["text"],
                        "decision": r.get("decision"),
                        "escalated": r.get("escalated_to_human"),
                        "reason": r.get("reason"),
                    }
                )
            st.dataframe(pd.DataFrame(records), width="stretch")
        except Exception as exc:
            st.error(str(exc))

with tab_tests:
    st.subheader("Execute All 8 Required Test Cases (assignment.pdf)")
    if st.button("Reset DB & Run All 8 Cases"):
        try:
            init_and_seed(reset=True)
            with session_scope() as session:
                vids = list(session.scalars(select(Visit.id).order_by(Visit.id)).all())
            results = []
            for sc in get_eight_test_scenarios():
                vid = vids[sc["visit_index"]]
                r = run_single_visit(vid, sc["keypad"], sc["text"])
                results.append(
                    {
                        "Case": sc["case"],
                        "Scenario": sc["title"],
                        "Status": r.get("call_status"),
                        "Decision": r.get("decision"),
                        "Escalated": r.get("escalated_to_human"),
                        "Reason": r.get("reason"),
                    }
                )
            st.dataframe(pd.DataFrame(results), width="stretch")
        except Exception as exc:
            st.error(str(exc))

with tab_rag:
    st.subheader("FAQ & Price List RAG")
    q = st.text_input("Ask a customer question", value="How much is AC gas refill?")
    if st.button("Search FAQ / Price List"):
        try:
            st.json(answer_faq(q))
        except Exception as exc:
            st.error(str(exc))

with tab_mongo:
    st.subheader("MongoDB Documents & Human Escalations Query")
    if not mg_ok:
        st.info("Start MongoDB at `mongodb://localhost:27017/` to inspect documents.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Latest Saved Document (`decision_logs`)**")
            st.json(get_sample_document("decision_logs") or {})
        with col2:
            st.markdown("**Query: `decision_logs.find({escalated_to_human: true})`**")
            st.json(find_human_escalations(limit=10))
