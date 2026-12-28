"""CLI entrypoint for initializing DBs, running simulations, executing the 8 test cases, and inspecting outputs.

Examples:
    python -m backend.cli init-db
    python -m backend.cli reset-db
    python -m backend.cli run-call --visit-id 1 --keypad 1 --text "AC not cooling, near Metro Gate 2, 09:00-11:00"
    python -m backend.cli run-all
    python -m backend.cli run-tests
    python -m backend.cli show-schedule
    python -m backend.cli show-mongo
    python -m backend.cli ask-faq "How much is AC gas refill?"
    python -m backend.cli trace-fail
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import joinedload

from backend.agent.graph import get_graph
from backend.db import session_scope
from backend.models import Visit, WaitingListEntry
from backend.services.mongo_logger import find_human_escalations, get_sample_document
from backend.services.rag import answer_faq
from backend.services.scheduler import get_tomorrow_schedule_by_technician
from backend.services.seed import get_tomorrow_date, init_and_seed


def _build_initial_state(visit: Visit, keypad: str, customer_text: str) -> dict[str, Any]:
    return {
        "visit_id": visit.id,
        "customer_id": visit.customer_id,
        "customer_name": visit.customer.name,
        "phone": visit.customer.phone,
        "appliance_type": visit.appliance_type,
        "landmark": visit.customer.landmark,
        "current_slot": visit.time_slot,
        "visit_notes": visit.notes,
        "keypad_input": keypad,
        "customer_text": customer_text,
        "attempt_number": 1,
        "transcript": [],
        "escalated_to_human": False,
    }


def run_single_visit(visit_id: int, keypad: str, customer_text: str = "") -> dict[str, Any]:
    """Execute the full LangGraph workflow for one visit ID against real DBs."""
    with session_scope() as session:
        visit = session.scalars(
            select(Visit)
            .options(joinedload(Visit.customer))
            .where(Visit.id == visit_id)
        ).first()
        if visit is None:
            raise ValueError(f"Visit ID {visit_id} not found. Run `python -m backend.cli init-db` first.")
        init_state = _build_initial_state(visit, keypad, customer_text)

    graph = get_graph()
    result = graph.invoke(
        init_state,
        config={"configurable": {"thread_id": f"visit-{visit_id}-{keypad}"}},
    )
    return result


def get_eight_test_scenarios() -> list[dict[str, Any]]:
    """The 8 required test cases from assignment.pdf (page 2)."""
    return [
        {
            "case": 1,
            "title": "Presses 7",
            "visit_index": 0,
            "keypad": "7",
            "text": "",
        },
        {
            "case": 2,
            "title": "Does not answer",
            "visit_index": 1,
            "keypad": "no_answer",
            "text": "",
        },
        {
            "case": 3,
            "title": 'Presses 1, then says "Actually, I will not be home"',
            "visit_index": 2,
            "keypad": "1",
            "text": "Actually, I will not be home tomorrow.",
        },
        {
            "case": 4,
            "title": 'Says "Come sometime after lunch, maybe"',
            "visit_index": 3,
            "keypad": "1",
            "text": "Come sometime after lunch, maybe.",
        },
        {
            "case": 5,
            "title": "Asks for a slot that is already full",
            "visit_index": 6,
            "keypad": "3",
            "text": "Please reschedule me to the 11:00-13:00 slot. Landmark is Patel Nagar Signal. Loud noise.",
        },
        {
            "case": 6,
            "title": "Reports a burning smell from the appliance",
            "visit_index": 4,
            "keypad": "1",
            "text": "There is a burning smell coming from my microwave!",
        },
        {
            "case": 7,
            "title": 'Asks "How much will the repair cost?" (not in KB)',
            "visit_index": 5,
            "keypad": "1",
            "text": "How much will the repair cost for my AC inverter motherboard?",
        },
        {
            "case": 8,
            "title": 'Says "Do not call me again"',
            "visit_index": 7,
            "keypad": "1",
            "text": "Do not call me again.",
        },
    ]


def get_demo_batch_plan() -> list[dict[str, Any]]:
    """Realistic 10-visit simulation script exercising English, Hindi, cancel, reschedule, urgent, FAQ, DNC."""
    return [
        {"visit_index": 0, "keypad": "1", "text": "AC cooling is weak, near Indiranagar Metro Gate 2, keep 09:00-11:00."},
        {"visit_index": 1, "keypad": "1", "text": "मेरी वॉशिंग मशीन से पानी नहीं निकल रहा, HDFC Bank ATM के पास, सुबह 9 से 11।"},
        {"visit_index": 2, "keypad": "2", "text": ""},
        {"visit_index": 3, "keypad": "1", "text": "Come sometime after lunch, maybe."},
        {"visit_index": 4, "keypad": "1", "text": "There is a burning smell from the microwave!"},
        {"visit_index": 5, "keypad": "1", "text": "How much will the repair cost for my AC inverter PCB?"},
        {"visit_index": 6, "keypad": "3", "text": "Please reschedule to 16:00-18:00. Near Big Bazaar Signal. Spin cycle noise."},
        {"visit_index": 7, "keypad": "1", "text": "Do not call me again."},
        {"visit_index": 8, "keypad": "7", "text": ""},
        {"visit_index": 9, "keypad": "no_answer", "text": ""},
    ]


def _list_visit_ids() -> list[int]:
    with session_scope() as session:
        return list(session.scalars(select(Visit.id).order_by(Visit.id)).all())


def print_schedule() -> None:
    tomorrow = get_tomorrow_date()
    with session_scope() as session:
        rows = get_tomorrow_schedule_by_technician(session, tomorrow)
        waitlist_rows = [
            {
                "priority": w.priority,
                "customer_name": w.customer.name,
                "preferred_slot": w.preferred_slot,
                "appliance_type": w.appliance_type,
                "status": w.status,
            }
            for w in session.scalars(
                select(WaitingListEntry)
                .options(joinedload(WaitingListEntry.customer))
                .order_by(WaitingListEntry.priority)
            ).all()
        ]
    print(f"\n=== Tomorrow's Schedule ({tomorrow}) by Technician ===")
    if not rows:
        print("(No schedule rows yet. Run `python -m backend.cli init-db`.)")
    for r in rows:
        print(
            f"- {r['technician_name']} | {r['time_slot']} | {r['customer_name']} | "
            f"{r['appliance_type']} | [{r['source']}] | {r['decision_reason']}"
        )
    print("\n=== Waiting List ===")
    for w in waitlist_rows:
        print(
            f"- #{w['priority']} {w['customer_name']} | prefers {w['preferred_slot']} | "
            f"{w['appliance_type']} | status={w['status']}"
        )


def _cmd_run_tests() -> None:
    counts = init_and_seed(reset=True)
    print("Reset & seeded DB:", counts)
    visit_ids = _list_visit_ids()
    for sc in get_eight_test_scenarios():
        vid = visit_ids[sc["visit_index"]]
        res = run_single_visit(vid, sc["keypad"], sc["text"])
        print(f"\n--- Case {sc['case']}: {sc['title']} (visit_id={vid}) ---")
        print(f"call_status      : {res.get('call_status')}")
        print(f"decision         : {res.get('decision')}")
        print(f"reason           : {res.get('reason')}")
        print(f"escalated        : {res.get('escalated_to_human')}")
        print(f"agent_reply      : {res.get('agent_reply')}")
        if res.get("waitlist_filled"):
            print(f"waitlist_filled  : {res['waitlist_filled']}")


def _cmd_run_all() -> None:
    counts = init_and_seed(reset=True)
    print("Reset & seeded DB:", counts)
    visit_ids = _list_visit_ids()
    for idx, step in enumerate(get_demo_batch_plan(), start=1):
        vid = visit_ids[step["visit_index"]]
        res = run_single_visit(vid, step["keypad"], step["text"])
        print(
            f"[{idx:02d}] Visit {vid} | keypad={step['keypad']} | "
            f"decision={res.get('decision')} | escalated={res.get('escalated_to_human')} | "
            f"{res.get('reason')}"
        )
    print_schedule()


def _cmd_show_mongo() -> None:
    print("\n=== Sample Saved MongoDB Document (decision_logs) ===")
    print(json.dumps(get_sample_document("decision_logs"), indent=2, default=str))
    print("\n=== Query: Cases Sent to a Human (escalated_to_human: true) ===")
    print(json.dumps(find_human_escalations(), indent=2, default=str))


def _cmd_trace_fail() -> None:
    """Intentionally trigger a traced failure for LangSmith failed-trace requirement."""
    from langchain_core.runnables import RunnableLambda

    def fail_node(payload: dict) -> dict:
        raise ValueError(
            f"Simulated failure for LangSmith trace demo: invalid visit payload {payload}"
        )

    runnable = RunnableLambda(fail_node).with_config({"run_name": "intentional_failed_trace_demo"})
    try:
        runnable.invoke({"visit_id": -999, "keypad": "ERR"})
    except ValueError as exc:
        print(f"Triggered expected failure (check LangSmith project): {exc}")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Appliance Repair Voice AI Agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Create PostgreSQL tables and seed mock data (idempotent)")
    sub.add_parser("reset-db", help="Drop, recreate, and re-seed PostgreSQL mock data")
    sub.add_parser("run-all", help="Reset DB and run all 10 visits through LangGraph")
    sub.add_parser("run-tests", help="Reset DB and execute all 8 assignment test cases")
    sub.add_parser("show-schedule", help="Run SQL query listing tomorrow's schedule by technician")
    sub.add_parser("show-mongo", help="Print sample MongoDB document & human escalation query")
    sub.add_parser("trace-fail", help="Generate an intentional failed trace in LangSmith")

    p_call = sub.add_parser("run-call", help="Run a single visit call simulation")
    p_call.add_argument("--visit-id", type=int, required=True)
    p_call.add_argument("--keypad", type=str, default="1")
    p_call.add_argument("--text", type=str, default="")

    p_faq = sub.add_parser("ask-faq", help="Query the FAQ/price-list RAG pipeline")
    p_faq.add_argument("question", type=str)

    args = parser.parse_args()

    if args.command == "init-db":
        print("Initialized & seeded PostgreSQL:", init_and_seed(reset=False))
    elif args.command == "reset-db":
        print("Reset & seeded PostgreSQL:", init_and_seed(reset=True))
    elif args.command == "run-call":
        res = run_single_visit(args.visit_id, args.keypad, args.text)
        print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    elif args.command == "run-all":
        _cmd_run_all()
    elif args.command == "run-tests":
        _cmd_run_tests()
    elif args.command == "show-schedule":
        print_schedule()
    elif args.command == "show-mongo":
        _cmd_show_mongo()
    elif args.command == "ask-faq":
        print(json.dumps(answer_faq(args.question), indent=2, ensure_ascii=False))
    elif args.command == "trace-fail":
        _cmd_trace_fail()


if __name__ == "__main__":
    main()
