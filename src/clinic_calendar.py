"""
A mock appointment system, standing in for a real clinic booking API.

Slots are generated from the clinic's opening hours for the next 14 days.
About 40% are marked as already taken so the agent sees a realistic calendar.
Confirmed bookings are saved to runtime/bookings.json (ignored by Git).
"""

import hashlib
import json
import random
from datetime import date, datetime, time, timedelta
from pathlib import Path

RUNTIME_DIR = Path(__file__).resolve().parent.parent / "runtime"
BOOKINGS_FILE = RUNTIME_DIR / "bookings.json"

DEPARTMENTS = {
    "Family Medicine": ["Dr. Layla Haddad", "Dr. Rahul Menon"],
    "Pediatrics": ["Dr. Omar Siddiqui"],
    "Women's Health": ["Dr. Hessa Al Mansoori"],
    "Dermatology": ["Dr. Anjali Rao"],
    "Dental": ["Dr. Karim Mansour"],
    "Physiotherapy": ["Physiotherapy Team"],
}

# Opening hours by weekday (Monday = 0), as (start, end) pairs. Matches EN-01.
OPENING_HOURS = {
    0: [(time(8), time(21))],
    1: [(time(8), time(21))],
    2: [(time(8), time(21))],
    3: [(time(8), time(21))],
    4: [(time(8), time(12)), (time(14, 30), time(21))],  # Friday prayer break
    5: [(time(9), time(18))],
    6: [(time(9), time(14))],
}

SLOT_MINUTES = 30
DAYS_AHEAD = 14


DEPARTMENT_CODES = {
    "Family Medicine": "FM", "Pediatrics": "PED", "Women's Health": "WH",
    "Dermatology": "DERM", "Dental": "DENT", "Physiotherapy": "PHYS",
}


def _slot_id(department: str, doctor: str, start: datetime) -> str:
    # e.g. SLOT-DERM-AR-20261214-1030 (department, doctor initials, date, time)
    initials = "".join(w[0] for w in doctor.replace("Dr. ", "").split()).upper()
    return f"SLOT-{DEPARTMENT_CODES[department]}-{initials}-{start:%Y%m%d-%H%M}"


def _taken_in_mock_data(slot_id: str) -> bool:
    # Deterministic "random": the same slot is always free or taken.
    return int(hashlib.md5(slot_id.encode()).hexdigest(), 16) % 10 < 4


def _load_bookings() -> dict:
    if BOOKINGS_FILE.exists():
        return json.loads(BOOKINGS_FILE.read_text(encoding="utf-8"))
    return {}


def _save_bookings(bookings: dict) -> None:
    RUNTIME_DIR.mkdir(exist_ok=True)
    BOOKINGS_FILE.write_text(json.dumps(bookings, indent=2, ensure_ascii=False), encoding="utf-8")


def _all_slots(department: str, today: date) -> list[dict]:
    slots = []
    for offset in range(1, DAYS_AHEAD + 1):
        day = today + timedelta(days=offset)
        for start_t, end_t in OPENING_HOURS[day.weekday()]:
            t = datetime.combine(day, start_t)
            end = datetime.combine(day, end_t)
            while t + timedelta(minutes=SLOT_MINUTES) <= end:
                for doctor in DEPARTMENTS[department]:
                    slots.append({"slot_id": _slot_id(department, doctor, t), "doctor": doctor,
                                  "department": department, "start": t})
                t += timedelta(minutes=SLOT_MINUTES)
    return slots


def find_free_slots(department: str, on_date: date | None = None,
                    part_of_day: str = "any", limit: int = 6,
                    today: date | None = None) -> list[dict]:
    today = today or date.today()
    booked = _load_bookings()
    free = []
    for s in _all_slots(department, today):
        if on_date and s["start"].date() != on_date:
            continue
        hour = s["start"].hour
        if part_of_day == "morning" and hour >= 12:
            continue
        if part_of_day == "afternoon" and not 12 <= hour < 17:
            continue
        if part_of_day == "evening" and hour < 17:
            continue
        if _taken_in_mock_data(s["slot_id"]) or s["slot_id"] in booked:
            continue
        free.append(s)
    # Spread suggestions out instead of returning six consecutive slots.
    if len(free) > limit:
        random.Random(f"{department}{on_date}{part_of_day}").shuffle(free)
        free = sorted(free[:limit], key=lambda s: s["start"])
    return free


def get_slot(slot_id: str, today: date | None = None) -> dict | None:
    today = today or date.today()
    for department in DEPARTMENTS:
        for s in _all_slots(department, today):
            if s["slot_id"] == slot_id:
                return s
    return None


def book_slot(slot_id: str, patient_name: str, phone: str, reason: str) -> dict:
    slot = get_slot(slot_id)
    if slot is None:
        raise ValueError("This slot does not exist.")
    bookings = _load_bookings()
    if _taken_in_mock_data(slot_id) or slot_id in bookings:
        raise ValueError("This slot is no longer available.")
    reference = "GG-" + hashlib.md5(f"{slot_id}{phone}".encode()).hexdigest()[:6].upper()
    bookings[slot_id] = {
        "reference": reference,
        "patient_name": patient_name,
        "phone": phone,
        "reason": reason,
        "doctor": slot["doctor"],
        "department": slot["department"],
        "start": slot["start"].isoformat(),
        "booked_at": datetime.now().isoformat(timespec="seconds"),
    }
    _save_bookings(bookings)
    return bookings[slot_id]
