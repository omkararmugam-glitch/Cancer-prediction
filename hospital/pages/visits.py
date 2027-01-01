"""Appointments: book, see the day, mark who has arrived."""
from datetime import datetime, time, timedelta

import streamlit as st

from hospital.departments import DEPARTMENTS
from hospital.parts import card, esc, head, notices
from hospital.state import S, db, local, me, need, now, when, zone
from hospital.store import VISITS, patient_code


def show():
    need("visits"); notices(); head("Appointments", "Book visits and follow-ups, and mark who has arrived.")
    a, b = st.columns([1, 1.7], gap="medium"); people = {p["id"]: p for p in db().patients()}
    with a, card("book"):
        st.markdown("**Book an appointment**")
        if not people:
            st.info("Register a patient first.", icon=":material/person_add:")
        else:
            book(people)
    with b:
        rows = db().visits(); today = now().date()
        groups = {"Today": [v for v in rows if local(v["at"]).date() == today], "Coming up": [v for v in rows if local(v["at"]).date() > today],
                  "Past": [v for v in rows if local(v["at"]).date() < today][::-1][:30]}
        for tab, (name, vs) in zip(st.tabs([f"{k} ({len(v)})" for k, v in groups.items()]), groups.items()):
            with tab:
                for v in vs:
                    row(v)
                if not vs:
                    st.caption("No appointments.")


def book(people):
    ids = list(people); chosen = S.get("patient")
    with st.form("book", border=False, clear_on_submit=True):
        pid = st.selectbox("Patient", ids, ids.index(chosen) if chosen in people else None, placeholder="Choose a patient",
                           format_func=lambda i: f"{people[i]['name']} ({patient_code(i)})")
        a, b = st.columns(2); start = now() + timedelta(days=1)
        day = a.date_input("Day", start.date(), min_value=now().date(), format="DD/MM/YYYY"); at = b.time_input("Time", time(10, 0), step=900)
        dep = st.selectbox("Department", DEPARTMENTS, None, placeholder="Choose a department"); doctor = st.text_input("Doctor", max_chars=80)
        why = st.text_input("Reason", placeholder="For example: biopsy result", max_chars=200)
        if st.form_submit_button("Book", type="primary", icon=":material/event_available:", width="stretch"):
            t = datetime.combine(day, at, zone())
            if not pid or not dep:
                st.error("Choose a patient and a department."); return
            if t < now():
                st.error("This time has already passed."); return
            clash = next((v for v in db().visits() if doctor.strip() and v["status"] in ("Booked", "Arrived") and local(v["at"]) == t
                          and v["doctor"].lower() == doctor.strip().lower()), None)
            if clash:
                st.error(f"{esc(clash['doctor'])} already sees {esc(clash['patient'])} at this time."); return
            db().book(pid, t, dep, doctor, why, me()); S.notice = f"Booked {esc(people[pid]['name'])} for {t.day} {t:%b, %H:%M}."; st.rerun()


def row(v):
    with card(f"v_{v['id']}"), st.container(horizontal=True, vertical_alignment="center"):
        with st.container(width="stretch", gap=None):
            st.markdown(f"**{when(v['at'])}** · {esc(v['patient'])} :gray[({patient_code(v['patient_id'])})]  \n:gray[{v['department']} · {esc(v['doctor']) or 'any doctor'} · {esc(v['reason']) or 'visit'}]")
        new = st.selectbox("Status", VISITS, VISITS.index(v["status"]), key=f"vs_{v['id']}_{v['status']}", label_visibility="collapsed", width=130)
        if new != v["status"]:
            db().set_visit(v["id"], new, me()); st.rerun()
