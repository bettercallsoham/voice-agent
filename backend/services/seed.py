"""Seed PostgreSQL with mock technicians, 10 visits for tomorrow, and 4 waiting-list customers."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import BASE_DIR, DEFAULT_TIMEZONE
from backend.db import Base, get_engine, init_db, session_scope
from backend.models import (
    CallResponse,
    Customer,
    FinalSchedule,
    Technician,
    Visit,
    WaitingListEntry,
)
from backend.services.scheduler import assign_technician_for_slot

MOCK_DATA_PATH = BASE_DIR / "data" / "mock_data.json"


def get_tomorrow_date() -> date:
    tz = ZoneInfo(DEFAULT_TIMEZONE)
    return datetime.now(tz).date() + timedelta(days=1)


def load_mock_data(path: Path = MOCK_DATA_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def seed_database(session: Session, reset: bool = False) -> dict[str, int]:
    """Create mock records idempotently (or wipe & re-seed when reset=True)."""
    if reset:
        for model in (
            FinalSchedule,
            CallResponse,
            WaitingListEntry,
            Visit,
            Technician,
            Customer,
        ):
            session.query(model).delete()
        session.flush()

    existing_visits = session.scalars(select(Visit).limit(1)).first()
    if existing_visits is not None and not reset:
        return {
            "customers": session.query(Customer).count(),
            "technicians": session.query(Technician).count(),
            "visits": session.query(Visit).count(),
            "waiting_list": session.query(WaitingListEntry).count(),
            "final_schedule": session.query(FinalSchedule).count(),
        }

    data = load_mock_data()
    tomorrow = get_tomorrow_date()

    # 1. Technicians
    techs: list[Technician] = []
    for t in data["technicians"]:
        tech = session.scalars(
            select(Technician).where(Technician.name == t["name"])
        ).first()
        if tech is None:
            tech = Technician(
                name=t["name"],
                specialty=t["specialty"],
                phone=t["phone"],
                active=True,
            )
            session.add(tech)
            session.flush()
        techs.append(tech)

    # 2. Visits + initial slot reservations (10 visits across 3 techs)
    visits_created = 0
    for v in data["visits"]:
        cust = session.scalars(
            select(Customer).where(Customer.phone == v["phone"])
        ).first()
        if cust is None:
            cust = Customer(
                name=v["customer_name"],
                phone=v["phone"],
                address=v["address"],
                landmark=v["landmark"],
                do_not_call=False,
            )
            session.add(cust)
            session.flush()

        visit = Visit(
            customer_id=cust.id,
            visit_date=tomorrow,
            time_slot=v["time_slot"],
            appliance_type=v["appliance_type"],
            status="scheduled",
            notes=v.get("notes", ""),
        )
        session.add(visit)
        session.flush()
        visits_created += 1

        # Reserve initial technician slot so slot capacity (3 techs/slot) is enforced.
        assign_technician_for_slot(
            session=session,
            visit_date=tomorrow,
            time_slot=v["time_slot"],
            customer_id=cust.id,
            visit_id=visit.id,
            appliance_type=v["appliance_type"],
            source="initial_booking",
            reason="Initial pre-booked visit awaiting confirmation call.",
        )

    # 3. Waiting list (4 customers)
    waitlist_created = 0
    for w in data["waiting_list"]:
        cust = session.scalars(
            select(Customer).where(Customer.phone == w["phone"])
        ).first()
        if cust is None:
            cust = Customer(
                name=w["customer_name"],
                phone=w["phone"],
                address=w["address"],
                landmark=w["landmark"],
                do_not_call=False,
            )
            session.add(cust)
            session.flush()

        entry = WaitingListEntry(
            customer_id=cust.id,
            requested_date=tomorrow,
            preferred_slot=w["preferred_slot"],
            appliance_type=w["appliance_type"],
            problem_summary=w.get("problem_summary", ""),
            priority=int(w.get("priority", 10)),
            status="waiting",
        )
        session.add(entry)
        waitlist_created += 1

    session.flush()
    return {
        "technicians": len(techs),
        "visits": visits_created,
        "waiting_list": waitlist_created,
        "final_schedule": session.query(FinalSchedule).count(),
        "customers": session.query(Customer).count(),
    }


def init_and_seed(reset: bool = False) -> dict[str, int]:
    """Create tables (dropping if reset=True) and seed mock data."""
    if reset:
        import backend.models  # noqa: F401

        Base.metadata.drop_all(bind=get_engine())
    init_db()
    with session_scope() as session:
        return seed_database(session, reset=reset)
