"""The demo hospital: made-up patients, filled in around today's date so the dashboard looks like a normal working day."""
import json
from datetime import datetime, timedelta
from pathlib import Path

from hospital.departments import TESTS
from hospital.store import Store, iso

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent / "demo"
DOCTORS = ("Dr. Asha Menon", "Dr. Rohan Gupta")


def build(now: datetime) -> Store:
    """now: the visitor's local time (with time zone)."""
    db = Store(); people = json.loads((HERE / "records.json").read_text(encoding="utf-8")); tech = "Sana Qureshi"; ids = []
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for p in sorted(people, key=lambda p: (-p["days"], -p["hour"])):  # oldest first, so the numbers grow with time
        d, n = p["patient"], people.index(p); doctor = DOCTORS[n % 2]
        taken = now - (now - day) * p["hour"] / 5 if p["days"] == 0 else \
            (now - timedelta(days=p["days"])).replace(hour=9 + p["hour"], minute=(n * 13) % 60)
        pid = db.save_patient({**d, "birth_year": now.year - d["age"], "phone": f"00000 {n + 1:05d}", "doctor": doctor, "consent": 1,
                               "created": taken.isoformat()}, tech); ids.append((pid, p, doctor))
        sid = db.add_scan(pid, p["result"], [{"name": q["name"] if len(p["pictures"]) > 1 else "image 1", "caption": q["caption"], "data": (ROOT / q["image"]).read_bytes(),
                                              "map": (HERE / q["map"]).read_bytes()} for q in p["pictures"]], tech, d["symptoms"], iso(taken))
        if p["review"]:
            r = p["review"]; db.sign(sid, r["decision"], r["diagnosis"], r["notes"], doctor, iso(taken + timedelta(hours=3)))
    plan = [(0, 9, 30, "Review of the scan", "Arrived"), (0, 11, 0, "First visit", "Booked"), (0, 15, 30, "Follow-up", "Booked"), (1, 10, 0, "Biopsy result", "Booked"),
            (2, 12, 30, "Follow-up", "Booked"), (5, 9, 0, "Blood tests", "Booked"), (-1, 10, 30, "First visit", "Done")]
    for (pid, p, doctor), (days, h, m, why, status) in zip(reversed(ids), plan):
        db.book(pid, day + timedelta(days=days, hours=h, minutes=m), TESTS[p["result"]["module"]][0], doctor, why, "Neha Patil", status)
    db.run("DELETE FROM log")  # the filling-in itself is not an activity
    db.set_setting("hospital", "City Care Hospital (demo)"); db.set_setting("address", "12 Example Road, Demo City"); db.set_setting("phone", "00000 00000")
    return db
