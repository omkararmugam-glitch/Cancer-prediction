"""The doctor's worklist, and one scan with the decision form."""
import streamlit as st

from hospital.departments import DEPARTMENTS, department, test_name
from hospital.parts import card, esc, head, notices, patient_information, pdf_button, person, pictures, scan_row, status_badge, table, verdict
from hospital.state import S, db, goto, may, me, need, said
from hospital.store import DECISIONS, SIGNED, WAITING, patient_code, scan_code

PAGE = 10


def show():
    need("results"); notices(); s = db().scan(S.case) if S.get("case") else None
    case(s) if s else listing()


def listing():
    head("Review list", "Suspicious scans come first, then the ones the AI is not sure about.")
    with st.container(horizontal=True, vertical_alignment="center"):
        which = st.segmented_control("Show", [WAITING, SIGNED, "All"], default=WAITING, key="review_show", label_visibility="collapsed", required=True) or WAITING
        dep = st.selectbox("Department", ["All departments", *DEPARTMENTS[:-2]], key="review_dep", label_visibility="collapsed", width=230)
    rows = [s for s in db().scans(None if which == "All" else which) if dep == "All departments" or department(s["module"]) == dep]
    st.caption(f"{len(rows)} scan{'s' * (len(rows) != 1)}")
    if not rows:
        st.info("No scans here." if which != WAITING else "Nothing is waiting. Every scan has been checked.", icon=":material/task_alt:"); return
    pages = (len(rows) - 1) // PAGE + 1; n = st.number_input(f"Page (of {pages})", 1, pages, 1, key=f"review_page_{which}_{dep}", width=140) if pages > 1 else 1
    for s in rows[(n - 1) * PAGE:n * PAGE]:
        scan_row(s, "review")


def case(s):
    d = db(); r = s["result"]; p = d.patient(s["patient_id"]); pics = d.pictures(s["id"]); reviews = d.reviews(s["id"])
    if st.button("Review list", icon=":material/arrow_back:", type="tertiary"):
        S.case = None; st.rerun()

    def actions():
        if st.button("Open patient", icon=":material/person:"):
            goto("patients", patient=p["id"])
        if may("assistant") and st.button("Ask the assistant", icon=":material/chat:"):
            goto("assistant", about=s["id"])
        pdf_button(f"case_{s['id']}", r, pics, patient=p, scan=s, reviews=reviews, name=f"{scan_code(s['id'])}_report")
    head(f"{test_name(s['module'])}: {esc(p['name'])}", f"{scan_code(s['id'])} · {patient_code(p['id'])} · {person(p)} · taken {said(s['created'])} by {esc(s['created_by'])}", actions)
    st.markdown(status_badge(s) + (f" :gray[Reason: {esc(s['comment'])}]" if s["comment"] else ""))
    a, b = st.columns([1.7, 1], gap="medium")
    with a:
        pictures(pics)
        if r.get("proof"):
            st.caption(f"How good is this? {r['proof']}")
        st.caption(" · ".join(x for x in (p["history"] and f"History: {esc(p['history'])}", p["allergies"] and f"Allergies: {esc(p['allergies'])}") if x))
        with card("ai"):
            st.markdown("**AI reading**"); verdict(r, wide=True)
            for w in [r["note"]] * bool(r["note"]) + r["warnings"]:
                st.caption(w)
    with b:
        decision(s, reviews)
    if r["rows"]:
        with st.expander(f"Every image on its own ({len(r['rows'])})", icon=":material/table_rows:"):
            table(r["rows"], f"{scan_code(s['id'])}_images.csv", "csv_case")
    if not (reviews and reviews[0]["decision"] == DECISIONS[1]):  # text about a wrong answer would mislead
        patient_information(r, f"case_{s['id']}")
    others = [x for x in d.scans(patient_id=p["id"]) if x["id"] != s["id"]]
    if others:
        st.subheader("Other scans of this patient", anchor=False)
        for x in others:
            scan_row(x, "other", show_patient=False)


def decision(s, reviews):
    with card("decision"):
        st.markdown("**Doctor's decision**"); last = reviews[0] if reviews else None
        if last:
            st.markdown(f"#### {esc(last['diagnosis'])}")
            if last["notes"]:
                st.markdown(esc(last["notes"]))
            st.caption(f"{last['decision']}. Signed by {esc(last['doctor'])}, {said(last['created'])}.")
        if not may("sign"):
            if not last:
                st.info("A doctor has to check and sign this scan.", icon=":material/schedule:")
            return
        box = st.expander("Change the decision", icon=":material/edit:") if last else st.container()
        with box, st.form(f"sign_{s['id']}", border=False, clear_on_submit=False):
            what = st.radio("Do you agree with the AI?", DECISIONS, None, key=f"dec_{s['id']}_{len(reviews)}")
            diagnosis = st.text_input("Diagnosis or next step *", key=f"dia_{s['id']}_{len(reviews)}", max_chars=200)
            notes = st.text_area("Notes for the report", key=f"note_{s['id']}_{len(reviews)}", height=80, max_chars=2000)
            if st.form_submit_button(f"Sign as {esc(me())}", type="primary", icon=":material/draw:", width="stretch"):
                try:
                    db().sign(s["id"], what, diagnosis, notes, me()); S.notice = f"Signed {scan_code(s['id'])}."; st.rerun()
                except ValueError as e:
                    st.error(str(e))
        for old in reviews[1:]:
            st.caption(f"Earlier: {esc(old['diagnosis'])} ({old['decision']}, {esc(old['doctor'])}, {said(old['created'])})")
    if last and may("sign"):
        nxt = db().scans(WAITING)
        if nxt and st.button(f"Next waiting scan: {esc(nxt[0]['patient'])}", icon=":material/arrow_forward:", width="stretch"):
            S.case = nxt[0]["id"]; st.rerun()
