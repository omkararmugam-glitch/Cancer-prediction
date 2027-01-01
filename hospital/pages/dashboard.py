"""What needs attention now, today's appointments, and how much was done."""
from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st

from hospital.departments import TESTS
from hospital.parts import BLUE, RED, card, draw, esc, head, patient_form, scan_row
from hospital.state import db, goto, local, may, now
from hospital.store import WAITING


def show():
    d, today = db(), now().date()

    def actions():
        if may("scan") and st.button("New scan", type="primary", icon=":material/add_photo_alternate:"):
            goto("scan", patient=None)
        if st.button("Register patient", icon=":material/person_add:"):
            patient_form(then="patients")

    head("Dashboard", f"{now():%A}, {now().day} {now():%B %Y}", actions)
    patients, visits = d.patients(), d.visits(); scans = d.scans() if may("results") else []
    todays = [v for v in visits if local(v["at"]).date() == today and v["status"] != "Cancelled"]; waiting = d.scans(WAITING) if may("results") else []
    new = sum(local(p["created"]).date() > today - timedelta(days=7) for p in patients)
    c = st.container(key="kpis").columns(4)
    c[0].metric("Patients", len(patients), f"{new} new this week" if new else None, delta_color="off", delta_arrow="off", border=True, height="stretch")
    if may("results"):
        c[1].metric("Waiting for a doctor", len(waiting), border=True, height="stretch")
        c[2].metric("Suspicious and waiting", sum(s["flagged"] for s in waiting), border=True, height="stretch")
        c[3].metric("Scans today", sum(local(s["created"]).date() == today for s in scans), border=True, height="stretch")
    else:
        c[1].metric("Appointments today", len(todays), border=True, height="stretch")
        c[2].metric("Arrived", sum(v["status"] == "Arrived" for v in todays), border=True, height="stretch")
        c[3].metric("Still to come", sum(v["status"] == "Booked" for v in todays), border=True, height="stretch")

    a, b = st.columns([1.9, 1], gap="medium") if may("results") and may("visits") else (st.container(), None) if may("results") else (None, st.container())
    if a:
        with a:
            st.subheader("Needs a doctor first", anchor=False)
            for s in waiting[:4]:
                scan_row(s, "dash")
            if not waiting:
                st.success("Every scan has been checked and signed.", icon=":material/check_circle:")
            elif len(waiting) > 4 and st.button(f"See all {len(waiting)} waiting scans", icon=":material/arrow_forward:", type="tertiary"):
                goto("review", case=None)
    if b:
        with b:
            st.subheader("Appointments today", anchor=False)
            with card("today"):
                for v in todays:
                    st.markdown(f"**{local(v['at']):%H:%M}** {esc(v['patient'])}  \n:gray[{v['department']}, {esc(v['reason']) or 'visit'}] :gray-badge[{v['status']}]")
                if not todays:
                    st.caption("No appointments today.")
                if st.button("All appointments", type="tertiary", icon=":material/arrow_forward:"):
                    goto("visits")
    if scans:
        charts(scans, today)


def charts(scans, today):
    a, b = st.columns(2, gap="medium"); days = [today - timedelta(days=i) for i in range(13, -1, -1)]; names = ("Suspicious", "Not flagged")
    n = {(t, k): 0 for t in days for k in names}
    for s in scans:
        k = (local(s["created"]).date(), names[0 if s["flagged"] else 1])
        if k in n:
            n[k] += 1
    df = pd.DataFrame([{"Day": f"{t.day} {t:%b}", "Result": k, "Scans": v, "order": names.index(k)} for (t, k), v in n.items()])
    with a, card("days"):
        st.markdown("**Scans in the last 14 days**")
        draw(alt.Chart(df).mark_bar(size=16, stroke="#ffffff", strokeWidth=1).encode(
            x=alt.X("Day:N", sort=[f"{t.day} {t:%b}" for t in days], title=None, axis=alt.Axis(labelAngle=0, labelOverlap="parity", ticks=False)),
            y=alt.Y("Scans:Q", title=None, axis=alt.Axis(tickMinStep=1, format="d", gridColor="#e6edf0", domain=False)),
            color=alt.Color("Result:N", scale=alt.Scale(domain=list(names), range=[RED, BLUE]), legend=alt.Legend(orient="top", title=None)),
            order="order:Q", tooltip=["Day", "Result", "Scans"]).properties(height=230))
    per = pd.DataFrame([{"Test": TESTS[k][1], "Scans": sum(s["module"] == k for s in scans)} for k in TESTS])
    with b, card("tests"):
        st.markdown("**Scans by test, all time**")
        base = alt.Chart(per).encode(y=alt.Y("Test:N", sort="-x", title=None, axis=alt.Axis(ticks=False, domain=False, labelLimit=160)),
                                     x=alt.X("Scans:Q", axis=None), tooltip=["Test", "Scans"])
        draw((base.mark_bar(color=BLUE, size=14, cornerRadiusEnd=4) + base.mark_text(align="left", dx=5).encode(text="Scans:Q"))
                        .properties(height=252))
