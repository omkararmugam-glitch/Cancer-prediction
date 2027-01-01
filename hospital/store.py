"""Hospital records in one SQLite database: staff, patients, scans, doctor decisions, appointments and an activity log.

Store()            keeps everything in memory (the demo hospital: one private copy per browser session)
Store("x.db")      keeps everything in a file on this computer (staff sign-in)
"""
from __future__ import annotations

import hashlib, hmac, io, json, os, secrets, sqlite3, threading
from datetime import datetime, timedelta, timezone

from PIL import Image

ROLES = ("Doctor", "Technician", "Reception", "Administrator")
WAITING, SIGNED = "Waiting", "Signed"
DECISIONS = ("Agree with the AI", "Disagree with the AI", "More tests needed")
VISITS = ("Booked", "Arrived", "Done", "Cancelled")

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE COLLATE NOCASE, name TEXT, role TEXT, pw TEXT,
    active INTEGER DEFAULT 1, fails INTEGER DEFAULT 0, locked_until TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS patients(id INTEGER PRIMARY KEY, name TEXT NOT NULL, sex TEXT, birth_year INTEGER, phone TEXT, city TEXT, blood TEXT,
    history TEXT, symptoms TEXT, allergies TEXT, doctor TEXT, consent INTEGER DEFAULT 0, created TEXT, created_by TEXT);
CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY, patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE, module TEXT,
    created TEXT, created_by TEXT, pred TEXT, risk REAL, flagged INTEGER, unsure INTEGER, n_images INTEGER, status TEXT, comment TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS images(id INTEGER PRIMARY KEY, scan_id INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE, rank INTEGER, name TEXT,
    caption TEXT, data BLOB, map BLOB);
CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, scan_id INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE, decision TEXT,
    diagnosis TEXT, notes TEXT, doctor TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS visits(id INTEGER PRIMARY KEY, patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE, at TEXT,
    department TEXT, doctor TEXT, reason TEXT, status TEXT, created_by TEXT);
CREATE TABLE IF NOT EXISTS log(id INTEGER PRIMARY KEY, at TEXT, who TEXT, action TEXT, detail TEXT);
CREATE INDEX IF NOT EXISTS scans_by_patient ON scans(patient_id);
CREATE INDEX IF NOT EXISTS images_by_scan ON images(scan_id);
CREATE INDEX IF NOT EXISTS reviews_by_scan ON reviews(scan_id);
"""
PATIENT_FIELDS = ("name", "sex", "birth_year", "phone", "city", "blood", "history", "symptoms", "allergies", "doctor", "consent")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).isoformat(timespec="seconds")


def patient_code(i: int) -> str:
    return f"OV-{i:05d}"


def scan_code(i: int) -> str:
    return f"SC-{i:05d}"


def hash_password(pw: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    return salt.hex() + "$" + hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1).hex()


def same_password(pw: str, stored: str) -> bool:
    return hmac.compare_digest(hash_password(pw, bytes.fromhex(stored.split("$")[0])), stored)


def jpeg(img, side=1024) -> bytes:
    """Any picture as a JPEG small enough to keep (bytes pass through)."""
    if isinstance(img, bytes):
        return img
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    img = img.convert("RGB"); img.thumbnail((side, side)); b = io.BytesIO(); img.save(b, "JPEG", quality=88)
    return b.getvalue()


class Store:
    def __init__(self, path: str | os.PathLike = ":memory:"):
        self.path = str(path); self.lock = threading.RLock()
        if self.path != ":memory:":
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False); self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON"); self.db.execute("PRAGMA secure_delete=ON"); self.db.executescript(SCHEMA); self.db.commit()
        if self.path != ":memory:":
            os.chmod(self.path, 0o600)  # only the account that runs the app may read the file

    # ------------------------------------------------ basics
    def all(self, sql, *args) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def one(self, sql, *args) -> dict | None:
        rows = self.all(sql, *args)
        return rows[0] if rows else None

    def run(self, sql, *args) -> int:
        with self.lock, self.db:
            return self.db.execute(sql, args).lastrowid

    def note(self, who, action, detail=""):
        self.run("INSERT INTO log(at, who, action, detail) VALUES(?,?,?,?)", iso(utcnow()), who, action, detail)

    def setting(self, key, default=""):
        r = self.one("SELECT value FROM settings WHERE key=?", key)
        return r["value"] if r else default

    def set_setting(self, key, value):
        self.run("INSERT INTO settings VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", key, value)

    # ------------------------------------------------ staff
    def has_staff(self) -> bool:
        return self.one("SELECT 1 x FROM users") is not None

    def add_user(self, username, name, role, pw, by="setup"):
        """Raises ValueError with a plain message when something is missing or taken."""
        username, name = username.strip(), name.strip()
        if not username or not name:
            raise ValueError("Enter a name and a user name.")
        if role not in ROLES:
            raise ValueError("Choose a role.")
        check_password(pw)
        if self.one("SELECT 1 x FROM users WHERE username=?", username):
            raise ValueError("This user name is taken. Choose another one.")
        self.run("INSERT INTO users(username, name, role, pw, created) VALUES(?,?,?,?,?)", username, name, role, hash_password(pw), iso(utcnow()))
        self.note(by, "Added staff", f"{name} ({role})")

    def sign_in(self, username, pw) -> dict:
        """The user, or ValueError. Five wrong passwords lock the account for five minutes."""
        u = self.one("SELECT * FROM users WHERE username=?", username.strip())
        if u and u["locked_until"] and u["locked_until"] > iso(utcnow()):
            raise ValueError("Too many wrong passwords. Wait five minutes and try again.")
        ok = same_password(pw, u["pw"] if u else hash_password("x")) and u is not None  # same work for unknown names
        if not ok or not u["active"]:
            if u:
                fails = u["fails"] + 1; lock = iso(utcnow() + timedelta(minutes=5)) if fails >= 5 else None
                self.run("UPDATE users SET fails=?, locked_until=? WHERE id=?", 0 if lock else fails, lock, u["id"]); self.note(u["name"], "Sign-in refused")
            raise ValueError("The user name or password is not right.")
        self.run("UPDATE users SET fails=0, locked_until=NULL WHERE id=?", u["id"]); self.note(u["name"], "Signed in")
        return {"id": u["id"], "username": u["username"], "name": u["name"], "role": u["role"]}

    def set_password(self, uid, pw, by):
        check_password(pw); self.run("UPDATE users SET pw=?, fails=0, locked_until=NULL WHERE id=?", hash_password(pw), uid)
        self.note(by, "Changed a password", self.one("SELECT name FROM users WHERE id=?", uid)["name"])

    def set_user(self, uid, role, active, by):
        """Change a role or switch an account off; one administrator always stays."""
        u = self.one("SELECT * FROM users WHERE id=?", uid)
        others = self.one("SELECT COUNT(*) n FROM users WHERE role='Administrator' AND active=1 AND id<>?", uid)["n"]
        if u["role"] == "Administrator" and not others and (role != "Administrator" or not active):
            raise ValueError("Keep at least one active administrator.")
        self.run("UPDATE users SET role=?, active=? WHERE id=?", role, int(active), uid)
        self.note(by, "Changed staff", f"{u['name']}: {role}, {'active' if active else 'switched off'}")

    # ------------------------------------------------ patients
    def save_patient(self, data: dict, by: str, pid: int | None = None) -> int:
        d = {k: data.get(k) for k in PATIENT_FIELDS}; d["name"] = " ".join((d["name"] or "").split()); d["consent"] = int(bool(d["consent"]))
        if not d["name"]:
            raise ValueError("Enter the patient's name.")
        if pid:
            self.run(f"UPDATE patients SET {', '.join(f'{k}=?' for k in d)} WHERE id=?", *d.values(), pid); self.note(by, "Changed patient", patient_code(pid))
            return pid
        pid = self.run(f"INSERT INTO patients({', '.join(d)}, created, created_by) VALUES({', '.join('?' * len(d))},?,?)", *d.values(),
                       data.get("created") or iso(utcnow()), by)
        self.note(by, "Registered patient", patient_code(pid))
        return pid

    def same_patient(self, name, phone) -> dict | None:
        """Somebody already registered with this name and phone number."""
        digits = "".join(c for c in phone or "" if c.isdigit())
        return next((p for p in self.all("SELECT * FROM patients WHERE name=? COLLATE NOCASE", " ".join(name.split()))
                     if digits and digits == "".join(c for c in p["phone"] or "" if c.isdigit())), None)

    def patient(self, pid) -> dict | None:
        return self.one("SELECT * FROM patients WHERE id=?", pid)

    def patients(self, text="") -> list[dict]:
        """Newest first, with the number of scans; text matches the name, phone, town or the OV- number."""
        rows = self.all("""SELECT p.*, COUNT(s.id) scans, MAX(s.created) last_scan, SUM(s.status='Waiting') waiting
                           FROM patients p LEFT JOIN scans s ON s.patient_id=p.id GROUP BY p.id ORDER BY p.id DESC""")
        words = text.lower().split()
        return [p for p in rows if all(w in f"{patient_code(p['id'])} {p['name']} {p['phone']} {p['city']}".lower() for w in words)]

    def delete_patient(self, pid, by):
        self.run("DELETE FROM patients WHERE id=?", pid); self.note(by, "Deleted patient and all their records", patient_code(pid))

    # ------------------------------------------------ scans
    def add_scan(self, pid, result: dict, pictures: list[dict], by, comment="", created=None) -> int:
        """result: what the app showed (JSON); pictures: [{name, caption, data, map}], most suspicious first."""
        sid = self.run("INSERT INTO scans(patient_id, module, created, created_by, pred, risk, flagged, unsure, n_images, status, comment, result) "
                       "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", pid, result["module"], created or iso(utcnow()), by, result["pred"], result["risk"],
                       int(result["risk"] >= result["limit"]), int(result["unsure"]), result["n_images"], WAITING, comment, json.dumps(result))
        for rank, p in enumerate(pictures):
            self.run("INSERT INTO images(scan_id, rank, name, caption, data, map) VALUES(?,?,?,?,?,?)", sid, rank, p["name"], p.get("caption", ""),
                     jpeg(p["data"]), jpeg(p["map"]) if p.get("map") is not None else None)
        self.note(by, "Saved scan", f"{scan_code(sid)} for {patient_code(pid)}")
        return sid

    _SCANS = """SELECT s.*, p.name patient, p.birth_year, p.sex, p.doctor patient_doctor, r.decision, r.diagnosis, r.doctor signed_by, r.created signed_at, r.notes
                FROM scans s JOIN patients p ON p.id=s.patient_id
                LEFT JOIN reviews r ON r.id=(SELECT MAX(id) FROM reviews WHERE scan_id=s.id) """

    def scan(self, sid) -> dict | None:
        s = self.one(self._SCANS + "WHERE s.id=?", sid)
        if s:
            s["result"] = json.loads(s["result"])
        return s

    def scans(self, status=None, patient_id=None) -> list[dict]:
        """Waiting scans: suspicious first, then unsure ones, then the oldest. Everything else: newest first."""
        rows = self.all(self._SCANS + "WHERE (? IS NULL OR s.status=?) AND (? IS NULL OR s.patient_id=?) ORDER BY s.created DESC, s.id DESC",
                        status, status, patient_id, patient_id)
        return sorted(rows, key=lambda s: (-s["flagged"], -s["unsure"], s["created"])) if status == WAITING else rows

    def pictures(self, sid, first_only=False) -> list[dict]:
        return self.all("SELECT * FROM images WHERE scan_id=? ORDER BY rank" + (" LIMIT 1" if first_only else ""), sid)

    def sign(self, sid, decision, diagnosis, notes, doctor, created=None):
        """A doctor's decision. Earlier decisions stay in the history."""
        if decision not in DECISIONS:
            raise ValueError("Choose a decision.")
        if not diagnosis.strip():
            raise ValueError("Write the diagnosis or the next step.")
        self.run("INSERT INTO reviews(scan_id, decision, diagnosis, notes, doctor, created) VALUES(?,?,?,?,?,?)", sid, decision, diagnosis.strip(),
                 notes.strip(), doctor, created or iso(utcnow()))
        self.run("UPDATE scans SET status=? WHERE id=?", SIGNED, sid); self.note(doctor, "Signed report", f"{scan_code(sid)}: {decision}")

    def reviews(self, sid) -> list[dict]:
        return self.all("SELECT * FROM reviews WHERE scan_id=? ORDER BY id DESC", sid)

    # ------------------------------------------------ appointments
    def book(self, pid, at: datetime, department, doctor, reason, by, status="Booked") -> int:
        vid = self.run("INSERT INTO visits(patient_id, at, department, doctor, reason, status, created_by) VALUES(?,?,?,?,?,?,?)", pid, iso(at),
                       department, doctor.strip(), reason.strip(), status, by)
        self.note(by, "Booked appointment", patient_code(pid))
        return vid

    def visits(self, patient_id=None) -> list[dict]:
        return self.all("""SELECT v.*, p.name patient, p.phone FROM visits v JOIN patients p ON p.id=v.patient_id
                           WHERE (? IS NULL OR v.patient_id=?) ORDER BY v.at""", patient_id, patient_id)

    def set_visit(self, vid, status, by):
        self.run("UPDATE visits SET status=? WHERE id=?", status, vid); self.note(by, "Changed appointment", status)

    # ------------------------------------------------ backup
    def backup(self) -> bytes:
        with self.lock:
            return self.db.serialize()


def check_password(pw):
    if len(pw) < 8:
        raise ValueError("Use a password with at least 8 characters.")
