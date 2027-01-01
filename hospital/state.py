"""Who is signed in, which records they see, what they may do, and moving between pages."""
import secrets, threading, time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

import rag
from config import ROOT
from hospital import demo
from hospital.store import Store

S = st.session_state
MAY = {  # what each role can open or do
    "Doctor": {"patients", "results", "scan", "sign", "visits", "reports", "assistant", "quality", "settings"},
    "Technician": {"patients", "results", "scan", "reports", "assistant", "quality"},
    "Reception": {"patients", "visits", "assistant"},  # no medical results, in the assistant neither
    "Administrator": {"patients", "results", "scan", "visits", "reports", "assistant", "quality", "settings", "admin"},
}
DEMO_STAFF = {"Doctor": "Dr. Asha Menon", "Technician": "Sana Qureshi", "Reception": "Neha Patil", "Administrator": "Amit Desai"}
IDLE = 30 * 60  # staff are signed out after 30 minutes without a click
DEMO_LIFE, DEMO_MAX = 12 * 3600, 30


def records_file() -> Path | None:
    """Where staff records are kept. Setting ONCO_RECORDS (environment or Streamlit secrets) = a folder, or "off".
    On the public Streamlit hosting there is no safe place for them, so staff sign-in is off there unless the folder is set."""
    folder = rag.secret("ONCO_RECORDS")
    if folder == "off" or not folder and Path("/mount/src").exists():
        return None
    return Path(folder or ROOT / "records") / "oncovision.db"


@st.cache_resource(show_spinner=False)
def staff_records(path: str) -> Store:
    return Store(path)


@st.cache_resource(show_spinner=False)
def _demos():
    return {}, threading.Lock()


def _demo(token):
    """The visitor's own demo hospital, or None when it has expired. It lives in memory only."""
    spaces, lock = _demos()
    with lock:
        for k in [k for k, (_, t) in spaces.items() if time.time() - t > DEMO_LIFE]:
            del spaces[k]
        if token in spaces:
            spaces[token] = (spaces[token][0], time.time())
            return spaces[token][0]


def open_demo():
    spaces, lock = _demos(); token = secrets.token_urlsafe(16); store = demo.build(now())
    with lock:
        if len(spaces) >= DEMO_MAX:  # the one not used for the longest time makes room
            del spaces[min(spaces, key=lambda k: spaces[k][1])]
        spaces[token] = (store, time.time())
    enter("demo", {"name": DEMO_STAFF["Doctor"], "role": "Doctor", "username": "demo"}); S.demo = token


def enter(mode, user):
    for k in ("patient", "case", "chats", "readings", "saved", "about"):
        S.pop(k, None)
    S.mode, S.user, S.seen = mode, user, time.time()


def leave():
    """Sign out: forget everything this browser tab knew."""
    if S.get("mode") == "staff":
        db().note(S.user["name"], "Signed out")
    for k in list(S):
        del S[k]
    st.query_params.clear()


def signed_in() -> bool:
    """Also brings a demo back after the page was refreshed, and ends idle staff sessions."""
    token = st.query_params.get("demo")
    if not S.get("user") and token and _demo(token):
        enter("demo", {"name": DEMO_STAFF["Doctor"], "role": "Doctor", "username": "demo"}); S.demo = token
    if not S.get("user"):
        return False
    if S.mode == "demo":
        if not _demo(S.demo):
            leave(); S.notice = "Your demo hospital expired. Open a new one."
            return False
        st.query_params["demo"] = S.demo
        return True
    u = db().one("SELECT role, active FROM users WHERE id=?", S.user["id"])
    if time.time() - S.seen > IDLE or not u or not u["active"]:
        leave(); S.notice = "You were signed out. Sign in again."
        return False
    S.seen = time.time(); S.user["role"] = u["role"]
    return True


def db() -> Store:
    return _demo(S.demo) if S.mode == "demo" else staff_records(str(records_file()))


def me() -> str:
    return S.user["name"]


def may(what) -> bool:
    return what in MAY[S.user["role"]]


def need(what):
    """Stops the page when this role may not see it, whatever the menu shows."""
    if not may(what):
        st.error("Your role cannot open this page.", icon=":material/lock:"); st.stop()


# ------------------------------------------------ settings that survive a change of page
def cfg(name, default=None):
    return S.setdefault("cfg", {}).get(name, default)


def keep(widget, label, name, default, **kw):
    """A widget whose value is remembered when its page is left (Streamlit forgets widgets that are not on screen)."""
    S.setdefault("cfg", {})[name] = v = widget(label, value=cfg(name, default), key=f"w_{name}", **kw)
    return v


# ------------------------------------------------ time
def zone():
    try:
        return ZoneInfo(st.context.timezone)
    except Exception:
        return datetime.now().astimezone().tzinfo or timezone.utc


def now() -> datetime:
    return datetime.now(zone())


def local(iso_text) -> datetime:
    return datetime.fromisoformat(iso_text).astimezone(zone())


def when(iso_text) -> str:
    t = local(iso_text); days = (now().date() - t.date()).days
    day = {0: "Today", 1: "Yesterday", -1: "Tomorrow"}.get(days) or f"{t.day} {t:%b %Y}"
    return f"{day}, {t:%H:%M}"


def said(iso_text) -> str:
    """when() inside a sentence: "today, 14:05"."""
    t = when(iso_text)
    return t[0].lower() + t[1:]


def stamp(iso_text) -> str:
    """A full date for printed reports, where "today" would soon be wrong."""
    t = local(iso_text)
    return f"{t.day} {t:%b %Y, %H:%M}"


# ------------------------------------------------ pages
def goto(page, **state):
    S.update(state); st.switch_page(S._pages[page])


# ------------------------------------------------ AI assistant engine
def ai():
    """(engine label, key, ready): which service writes answers, and whether it can be used now."""
    engine = cfg("engine") or rag.default_engine(); provider, env, _ = rag.ENGINES[engine]
    key = cfg(f"key_{env}") or rag.secret(env) if env else None
    return engine, key, provider == "ollama" or provider != "kb" and bool(key)
