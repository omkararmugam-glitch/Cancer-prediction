"""Search, register and open patients."""
import pandas as pd
import streamlit as st

from hospital.parts import card, esc, head, notices, patient_form, person, scan_row
from hospital.state import S, db, goto, may, me, need, said, when
from hospital.store import patient_code


def show():
    need("patients"); notices(); p = db().patient(S.patient) if S.get("patient") else None
    record(p) if p else listing()


def listing():
    def actions():
        if st.button("Register patient", type="primary", icon=":material/person_add:"):
            patient_form()
    head("Patients", "Search by name, phone number, town or patient number.", actions)
    text = st.text_input("Search", placeholder="For example: Meera, Pune or OV-00012", label_visibility="collapsed", icon=":material/search:", key="find_patient")
    rows = db().patients(text)
    if not rows:
        st.info("No patient matches this search." if text else "No patients yet. Register the first one.", icon=":material/person_search:"); return
    df = pd.DataFrame([{"Number": patient_code(p["id"]), "Name": p["name"], "Age, sex, town": person(p).replace("\\", ""), "Phone": p["phone"], "Doctor": p["doctor"],
                        **({"Scans": p["scans"], "Waiting": p["waiting"] or 0, "Last scan": when(p["last_scan"]) if p["last_scan"] else ""} if may("results") else {})}
                       for p in rows])
    st.caption(f"{len(rows)} patient{'s' * (len(rows) != 1)}. Click a row to open it.")
    pick = st.dataframe(df, hide_index=True, width="stretch", height=min(38 + 35 * len(df), 640), on_select="rerun", selection_mode="single-cell", key="patient_table",
                        column_config={"Name": st.column_config.TextColumn(width="medium")})
    cells = pick.selection.cells
    if cells:
        S.patient = rows[cells[0][0]]["id"]; st.rerun()


def record(p):
    if st.button("All patients", icon=":material/arrow_back:", type="tertiary"):
        S.patient = None; st.rerun()

    def actions():
        if may("scan") and st.button("New scan", type="primary", icon=":material/add_photo_alternate:"):
            goto("scan")
        if may("visits") and st.button("Book appointment", icon=":material/event:"):
            goto("visits")
        if st.button("Change details", icon=":material/edit:"):
            patient_form(p)
    head(esc(p["name"]), f"{patient_code(p['id'])} · {person(p)} · registered {said(p['created'])}", actions)
    a, b = st.columns([1, 1.9], gap="medium")
    with a, card("details"):
        for name, field in (("Phone", "phone"), ("Blood group", "blood"), ("Doctor in charge", "doctor"), ("Allergies", "allergies"), ("Symptoms", "symptoms"), ("History", "history")):
            st.markdown(f":gray[{name}]  \n{esc(p[field]) or 'Not given'}")
        st.markdown(":green-badge[:material/check: Agreed to AI reading]" if p["consent"] else ":orange-badge[:material/warning: No agreement to AI reading]")
        if may("admin") and st.button("Delete patient", icon=":material/delete:", type="tertiary"):
            delete(p)
    with b:
        if may("results"):
            scans = db().scans(patient_id=p["id"]); st.subheader(f"Scans ({len(scans)})", anchor=False)
            for s in scans:
                scan_row(s, "patient", show_patient=False)
            if not scans:
                st.info("No scans yet.", icon=":material/image_search:")
        visits = db().visits(p["id"]); st.subheader(f"Appointments ({len(visits)})", anchor=False)
        for v in visits[::-1]:
            with card(f"visit_{v['id']}"):
                st.markdown(f"**{when(v['at'])}** · {v['department']} · {esc(v['doctor']) or 'any doctor'} :gray-badge[{v['status']}]  \n:gray[{esc(v['reason'])}]")
        if not visits:
            st.caption("No appointments.")


@st.dialog("Delete this patient?", icon=":material/delete:")
def delete(p):
    st.markdown(f"This removes **{esc(p['name'])}** ({patient_code(p['id'])}) with all scans, reports and appointments. It can't be undone.")
    if st.button("Delete for good", type="primary"):
        db().delete_patient(p["id"], me()); S.patient = None; S.notice = f"Deleted {patient_code(p['id'])}."; st.rerun()
