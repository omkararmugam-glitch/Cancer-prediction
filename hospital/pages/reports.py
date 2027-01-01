"""Every report in one table, with the PDF of the chosen one."""
from datetime import timedelta

import pandas as pd
import streamlit as st

from hospital.departments import DEPARTMENTS, department, test_name
from hospital.parts import ai_answer, card, esc, head, pdf_button, result_badges, status_badge
from hospital.state import db, goto, local, need, now, when
from hospital.store import SIGNED, WAITING, patient_code, scan_code


def show():
    need("reports"); head("Reports", "Find a report, download it as a PDF, or export the list.")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        text = st.text_input("Patient or number", placeholder="Name, OV- or SC- number", key="rep_text", width=240).lower().split()
        dep = st.selectbox("Department", ["All", *DEPARTMENTS[:-2]], key="rep_dep", width=190); status = st.selectbox("Status", ["All", SIGNED, WAITING], key="rep_status", width=140)
        days = st.selectbox("Taken in", ["Any time", "Last 7 days", "Last 30 days"], key="rep_days", width=150)
    since = now() - timedelta(days={"Last 7 days": 7, "Last 30 days": 30}.get(days, 36500))
    rows = [s for s in db().scans(None if status == "All" else status) if dep in ("All", department(s["module"])) and local(s["created"]) >= since
            and all(w in f"{s['patient']} {scan_code(s['id'])} {patient_code(s['patient_id'])}".lower() for w in text)]
    if not rows:
        st.info("No report matches.", icon=":material/search_off:"); return
    df = pd.DataFrame([{"Report": scan_code(s["id"]), "Patient": s["patient"], "Test": test_name(s["module"]), "Taken": when(s["created"]),
                        "AI answer": ai_answer(s), "AI warning": "Suspicious" if s["flagged"] else "", "Status": s["status"], "Doctor's diagnosis": s["diagnosis"] or "",
                        "Cancer probability": round(s["risk"], 3), "Decision": s["decision"] or "", "Signed by": s["signed_by"] or "", "Patient number": patient_code(s["patient_id"])} for s in rows])
    st.caption(f"{len(rows)} report{'s' * (len(rows) != 1)}. Click a row to choose it.")
    pick = st.dataframe(df, hide_index=True, width="stretch", height=min(38 + 35 * len(df), 460), on_select="rerun", selection_mode="single-cell", key="report_table",
                        column_config={"Cancer probability": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    cells = pick.selection.cells; s = rows[cells[0][0]] if cells and cells[0][0] < len(rows) else rows[0]
    with card("chosen"), st.container(horizontal=True, vertical_alignment="center"):
        with st.container(width="stretch", gap=None):
            st.markdown(f"**{scan_code(s['id'])}** · {esc(s['patient'])} · {test_name(s['module'])}  \n{result_badges(s)} {status_badge(s)}")
        full = db().scan(s["id"])
        pdf_button("rep", full["result"], db().pictures(s["id"]), patient=db().patient(s["patient_id"]), scan=full, reviews=db().reviews(s["id"]), name=f"{scan_code(s['id'])}_report")
        if st.button("Open", icon=":material/open_in_full:", key="rep_open"):
            goto("review", case=s["id"])
    st.download_button("Export the list as CSV", df.to_csv(index=False).encode("utf-8-sig"), "reports.csv", "text/csv", icon=":material/download:", type="tertiary")
