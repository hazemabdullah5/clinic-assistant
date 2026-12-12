"""
The agent's tools. The LLM reads each docstring to decide when to call a tool,
so the docstrings are part of the agent's instructions.
"""

import json
import re
from datetime import date, datetime
from typing import Literal

from langchain.tools import tool

from clinic_calendar import RUNTIME_DIR, book_slot, find_free_slots
from retriever import retrieve

Department = Literal[
    "Family Medicine", "Pediatrics", "Women's Health", "Dermatology", "Dental", "Physiotherapy"
]


@tool
def search_clinic_info(query: str) -> str:
    """Search the clinic's official documents (hours, services, doctors, insurance,
    prices, test preparation, pharmacy, telemedicine, policies, facilities).
    Use this for ANY factual question about the clinic before answering.
    The query can be in English or Arabic."""
    hits = retrieve(query, k=4)
    if not hits:
        return "NO_RESULTS"
    blocks = []
    for h in hits:
        blocks.append(
            f"[{h['doc_id']}: {h['section']}] (from '{h['title']}', relevance {h['score']})\n{h['text']}"
        )
    return "\n\n---\n\n".join(blocks)


@tool
def check_available_slots(
    department: Department,
    on_date: str | None = None,
    part_of_day: Literal["morning", "afternoon", "evening", "any"] = "any",
) -> str:
    """Find free appointment slots in the next 14 days.
    on_date: optional, format YYYY-MM-DD. part_of_day: morning (<12:00),
    afternoon (12:00-17:00), evening (17:00+) or any.
    Returns slot IDs that are needed for book_appointment. Never invent slots."""
    day = None
    if on_date:
        try:
            day = date.fromisoformat(on_date)
        except ValueError:
            return "Invalid date. Use the format YYYY-MM-DD."
    slots = find_free_slots(department, day, part_of_day)
    if not slots:
        return "No free slots match. Suggest another day or time of day."
    lines = [
        f"- slot_id {s['slot_id']}: {s['start']:%A %d %B %Y, %H:%M} with {s['doctor']}"
        for s in slots
    ]
    return f"Free slots in {department}:\n" + "\n".join(lines)


@tool
def book_appointment(slot_id: str, patient_name: str, phone: str, reason: str) -> str:
    """Book an appointment slot. Only call this after the patient has chosen a slot
    from check_available_slots and given their full name, a phone number and the
    reason for the visit. The patient is asked to approve the booking before it runs."""
    if len(re.sub(r"\D", "", phone)) < 9:
        return "Invalid phone number. Ask the patient for a full UAE mobile number."
    try:
        b = book_slot(slot_id, patient_name, phone, reason)
    except ValueError as e:
        return f"Booking failed: {e} Offer other slots."
    start = datetime.fromisoformat(b["start"])
    return (
        f"BOOKED. Reference {b['reference']}: {b['patient_name']} with {b['doctor']} "
        f"({b['department']}) on {start:%A %d %B %Y at %H:%M}. "
        "Remind the patient what to bring (see the appointments document)."
    )


@tool
def handoff_to_human(reason: str, conversation_summary: str) -> str:
    """Pass the conversation to the clinic's patient-care team. Use when the patient
    asks for a person, is unhappy or wants to complain, or asks something the
    documents cannot answer and that needs staff (e.g. a billing dispute, a specific
    medical question for their doctor)."""
    RUNTIME_DIR.mkdir(exist_ok=True)
    log = RUNTIME_DIR / "handoffs.jsonl"
    ticket = f"HO-{datetime.now():%m%d%H%M%S}"
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ticket": ticket, "reason": reason,
                            "summary": conversation_summary,
                            "created": datetime.now().isoformat(timespec="seconds")},
                           ensure_ascii=False) + "\n")
    return (f"Handoff ticket {ticket} created. Tell the patient a team member will contact "
            "them, and give the clinic phone number +971 2 555 0140 if it is urgent.")


TOOLS = [search_clinic_info, check_available_slots, book_appointment, handoff_to_human]
