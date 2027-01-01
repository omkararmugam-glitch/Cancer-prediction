"""OncoVision hospital system: patients, AI-read scans, doctor review and reports (research demo).

Run:  streamlit run app.py
The screens are in hospital/pages, the AI reading in hospital/engine.py, the records in hospital/store.py.
"""
import streamlit as st

from hospital.pages import about, assistant, dashboard, patients, quality, reports, review, scan, settings, start, visits
from hospital.parts import CSS, SAFETY, esc
from hospital.state import DEMO_STAFF, S, db, leave, may, signed_in
from hospital.store import WAITING

st.set_page_config(page_title="OncoVision hospital system", page_icon="assets/icon.svg", layout="wide")
st.html(CSS)

if not signed_in():
    st.navigation([st.Page(start.show, title="OncoVision hospital system", url_path="start")], position="hidden").run()
    st.stop()

waiting = sum(s["status"] == WAITING for s in db().scans()) if may("results") else 0
MENU = {  # section: (page, name, title, icon, what the role must be allowed to do)
    "Hospital": [(dashboard.show, "dashboard", "Dashboard", "dashboard", None), (patients.show, "patients", "Patients", "groups", "patients"),
                 (visits.show, "visits", "Appointments", "calendar_month", "visits")],
    "Diagnosis": [(scan.show, "scan", "New scan", "add_photo_alternate", "scan"), (review.show, "review", f"Review list ({waiting})" if waiting else "Review list", "fact_check", "results"),
                  (reports.show, "reports", "Reports", "description", "reports"), (assistant.show, "assistant", "Assistant", "chat", "assistant")],
    "System": [(quality.show, "quality", "Model quality", "monitoring", "quality"), (settings.show, "settings", "Settings", "settings", "assistant"), (about.show, "help", "Help", "help", None)],
}
pages = {section: [st.Page(f, title=title, icon=f":material/{icon}:", url_path=name, default=name == "dashboard") for f, name, title, icon, what in items if not what or may(what)]
         for section, items in MENU.items()}
S._pages = {p.url_path or "dashboard": p for ps in pages.values() for p in ps}
st.logo("assets/logo.svg", icon_image="assets/icon.svg", size="large")
page = st.navigation({k: v for k, v in pages.items() if v})
if S.get("_goto") in S._pages:  # used by tests/hospital_app.py
    st.switch_page(S._pages[S.pop("_goto")])

with st.sidebar:
    if S.mode == "demo":
        role = st.selectbox("Demo: work as", list(DEMO_STAFF), list(DEMO_STAFF).index(S.user["role"]), key="demo_role", help="Each role sees different pages.")
        if role != S.user["role"]:
            S.user = {"name": DEMO_STAFF[role], "role": role, "username": "demo"}; st.switch_page(S._pages["dashboard"])  # the page on screen may not be in the new role's menu
    st.markdown(f"**{esc(S.user['name'])}**  \n{S.user['role']}, {esc(db().setting('hospital'))}")
    if st.button("Leave the demo" if S.mode == "demo" else "Sign out", icon=":material/logout:", key="sign_out"):
        leave(); st.rerun()
    st.caption(SAFETY + (" All patients here are made up." if S.mode == "demo" else ""))
page.run()
