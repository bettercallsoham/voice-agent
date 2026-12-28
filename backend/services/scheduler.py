"""Deterministic PostgreSQL scheduling engine with conflict prevention and waiting-list fill."""
from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from backend.config import TIME_SLOTS
from backend.models import Customer, FinalSchedule, Technician, Visit, WaitingListEntry


def _specialty_score(specialty: str, appliance_type: str) -> int:
    """Prefer technicians whose specialty matches the appliance type (simple deterministic score)."""
    spec = (specialty or "").lower()
    app = (appliance_type or "").lower()
    if not app:
        return 0
    if "ac" in app and "ac" in spec:
        return 2
    if ("wash" in app or "fridge" in app or "refrigerator" in app) and (
        "wash" in spec or "refrigerator" in spec
    ):
        return 2
    if ("micro" in app or "ro" in app or "dish" in app or "geyser" in app) and (
        "micro" in spec or "ro" in spec or "kitchen" in spec
    ):
        return 2
    return 1


def get_free_technicians_for_slot(
    session: Session,
    visit_date: date,
    time_slot: str,
    appliance_type: str = "",
) -> list[Technician]:
    """Return active technicians who do NOT already hold an assigned booking in this slot."""
    booked_ids = set(
        session.scalars(
            select(FinalSchedule.technician_id).where(
                FinalSchedule.visit_date == visit_date,
                FinalSchedule.time_slot == time_slot,
                FinalSchedule.status == "assigned",
            )
        ).all()
    )
    techs = list(
        session.scalars(
            select(Technician).where(Technician.active.is_(True)).order_by(Technician.id)
        ).all()
    )
    free = [t for t in techs if t.id not in booked_ids]
    free.sort(
        key=lambda t: (-_specialty_score(t.specialty, appliance_type), t.id)
    )
    return free


def get_open_slots(
    session: Session,
    visit_date: date,
    appliance_type: str = "",
) -> list[str]:
    """List time slots that still have at least one available technician."""
    return [
        slot
        for slot in TIME_SLOTS
        if get_free_technicians_for_slot(session, visit_date, slot, appliance_type)
    ]


def assign_technician_for_slot(
    *,
    session: Session,
    visit_date: date,
    time_slot: str,
    customer_id: int,
    visit_id: int | None,
    appliance_type: str,
    source: str,
    reason: str,
) -> tuple[FinalSchedule | None, str]:
    """Assign a free technician to (visit_date, time_slot). Never double-books."""
    free_techs = get_free_technicians_for_slot(
        session, visit_date, time_slot, appliance_type
    )
    if not free_techs:
        return None, f"Slot {time_slot} is full across all active technicians."

    tech = free_techs[0]
    row = FinalSchedule(
        technician_id=tech.id,
        visit_id=visit_id,
        customer_id=customer_id,
        visit_date=visit_date,
        time_slot=time_slot,
        appliance_type=appliance_type,
        source=source,
        status="assigned",
        decision_reason=reason,
    )
    try:
        with session.begin_nested():
            session.add(row)
            session.flush()
    except IntegrityError:
        return (
            None,
            f"Conflict prevented: {tech.name} is already booked for {time_slot} on {visit_date}.",
        )
    return row, f"Assigned {tech.name} ({tech.specialty}) for {time_slot}."


def confirm_existing_visit(
    session: Session,
    visit: Visit,
    preferred_slot: str | None = None,
    problem: str | None = None,
    landmark: str | None = None,
) -> dict[str, Any]:
    """Confirm a visit in its current slot or reschedule it if requested."""
    customer = session.get(Customer, visit.customer_id)
    if landmark and customer is not None:
        customer.landmark = landmark
    if problem:
        visit.notes = problem

    target_slot = preferred_slot or visit.time_slot
    existing_row = session.scalars(
        select(FinalSchedule).where(
            FinalSchedule.visit_id == visit.id,
            FinalSchedule.status == "assigned",
        )
    ).first()

    # Case A: Keeping the existing reserved slot
    if target_slot == visit.time_slot and existing_row is not None:
        tech = session.get(Technician, existing_row.technician_id)
        existing_row.source = "confirmed"
        existing_row.decision_reason = (
            f"Confirmed by customer; retained {tech.name if tech else 'technician'} in {target_slot}."
        )
        visit.status = "confirmed"
        session.flush()
        return {
            "ok": True,
            "decision": "confirmed",
            "technician": tech.name if tech else "Unknown",
            "time_slot": target_slot,
            "reason": existing_row.decision_reason,
            "open_slots": [],
        }

    # Case B: Moving to a different slot (reschedule)
    if target_slot not in TIME_SLOTS:
        open_slots = get_open_slots(session, visit.visit_date, visit.appliance_type)
        return {
            "ok": False,
            "decision": "invalid_slot",
            "technician": None,
            "time_slot": target_slot,
            "reason": f"Requested slot '{target_slot}' is not a valid slot. Open slots: {', '.join(open_slots)}.",
            "open_slots": open_slots,
        }

    free_techs = get_free_technicians_for_slot(
        session, visit.visit_date, target_slot, visit.appliance_type
    )
    if not free_techs:
        open_slots = get_open_slots(session, visit.visit_date, visit.appliance_type)
        return {
            "ok": False,
            "decision": "slot_full",
            "technician": None,
            "time_slot": target_slot,
            "reason": (
                f"Requested slot {target_slot} is already full across all 3 technicians; "
                f"open alternatives: {', '.join(open_slots) if open_slots else 'none'}."
            ),
            "open_slots": open_slots,
        }

    # Free old slot before booking new slot
    old_slot = visit.time_slot
    waitlist_fill: dict[str, Any] | None = None
    if existing_row is not None:
        session.delete(existing_row)
        session.flush()
        waitlist_fill = fill_slot_from_waiting_list(
            session, visit.visit_date, old_slot
        )

    new_row, msg = assign_technician_for_slot(
        session=session,
        visit_date=visit.visit_date,
        time_slot=target_slot,
        customer_id=visit.customer_id,
        visit_id=visit.id,
        appliance_type=visit.appliance_type,
        source="rescheduled",
        reason=f"Rescheduled from {old_slot} to {target_slot} per customer request.",
    )
    if new_row is None:
        return {
            "ok": False,
            "decision": "slot_full",
            "technician": None,
            "time_slot": target_slot,
            "reason": msg,
            "open_slots": get_open_slots(session, visit.visit_date, visit.appliance_type),
        }

    visit.time_slot = target_slot
    visit.status = "rescheduled"
    tech = session.get(Technician, new_row.technician_id)
    session.flush()
    reason = f"Rescheduled from {old_slot} to {target_slot} with {tech.name if tech else 'technician'}."
    if waitlist_fill:
        reason += f" Freed {old_slot} filled from waiting list ({waitlist_fill['customer_name']})."
    return {
        "ok": True,
        "decision": "rescheduled",
        "technician": tech.name if tech else "Unknown",
        "time_slot": target_slot,
        "reason": reason,
        "open_slots": [],
        "waitlist_filled": waitlist_fill,
    }


def cancel_visit_and_fill_waitlist(
    session: Session,
    visit: Visit,
    reason_prefix: str = "Cancelled by customer",
) -> dict[str, Any]:
    """Cancel visit, release technician slot, and immediately assign waiting-list customer if eligible."""
    freed_slot = visit.time_slot
    visit_date = visit.visit_date
    visit.status = "cancelled"

    existing_rows = list(
        session.scalars(
            select(FinalSchedule).where(
                FinalSchedule.visit_id == visit.id,
                FinalSchedule.status == "assigned",
            )
        ).all()
    )
    for row in existing_rows:
        session.delete(row)
    session.flush()

    waitlist_fill = fill_slot_from_waiting_list(session, visit_date, freed_slot)
    if waitlist_fill:
        reason = (
            f"{reason_prefix}; freed {freed_slot} assigned to waiting-list customer "
            f"{waitlist_fill['customer_name']} ({waitlist_fill['technician']})."
        )
    else:
        reason = f"{reason_prefix}; freed {freed_slot} (no waiting-list match available)."

    return {
        "ok": True,
        "decision": "cancelled_and_waitlist_filled" if waitlist_fill else "cancelled",
        "freed_slot": freed_slot,
        "waitlist_filled": waitlist_fill,
        "reason": reason,
    }


def fill_slot_from_waiting_list(
    session: Session,
    visit_date: date,
    time_slot: str,
) -> dict[str, Any] | None:
    """Fill a freed slot from the waiting list, preferring matching slot then priority."""
    candidates = list(
        session.scalars(
            select(WaitingListEntry)
            .options(joinedload(WaitingListEntry.customer))
            .where(
                WaitingListEntry.requested_date == visit_date,
                WaitingListEntry.status == "waiting",
            )
            .order_by(WaitingListEntry.priority.asc(), WaitingListEntry.id.asc())
        ).all()
    )
    if not candidates:
        return None

    # Prefer a customer who wanted this exact slot; otherwise take highest priority waiting customer.
    chosen = next((c for c in candidates if c.preferred_slot == time_slot), candidates[0])
    if chosen.customer and chosen.customer.do_not_call:
        return None

    row, msg = assign_technician_for_slot(
        session=session,
        visit_date=visit_date,
        time_slot=time_slot,
        customer_id=chosen.customer_id,
        visit_id=None,
        appliance_type=chosen.appliance_type,
        source="waitlist",
        reason=f"Filled freed {time_slot} slot from waiting list (priority #{chosen.priority}).",
    )
    if row is None:
        return None

    chosen.status = "assigned"
    tech = session.get(Technician, row.technician_id)
    session.flush()
    return {
        "waiting_list_id": chosen.id,
        "customer_name": chosen.customer.name if chosen.customer else f"Customer #{chosen.customer_id}",
        "appliance_type": chosen.appliance_type,
        "time_slot": time_slot,
        "technician": tech.name if tech else "Unknown",
        "note": msg,
    }


def get_tomorrow_schedule_by_technician(
    session: Session, visit_date: date
) -> list[dict[str, Any]]:
    """Run the assignment's required SQL query listing tomorrow's schedule by technician."""
    sql = text(
        """
        SELECT
            t.name AS technician_name,
            t.specialty,
            fs.visit_date,
            fs.time_slot,
            c.name AS customer_name,
            c.landmark,
            fs.appliance_type,
            fs.source,
            fs.status,
            fs.decision_reason
        FROM final_schedule fs
        JOIN technicians t ON t.id = fs.technician_id
        JOIN customers c ON c.id = fs.customer_id
        WHERE fs.visit_date = :visit_date
          AND fs.status = 'assigned'
        ORDER BY t.name, fs.time_slot
        """
    )
    rows = session.execute(sql, {"visit_date": visit_date}).mappings().all()
    return [dict(r) for r in rows]
