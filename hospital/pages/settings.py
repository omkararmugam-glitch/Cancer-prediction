"""Assistant, hospital name, staff accounts, activity and backup."""
import pandas as pd
import streamlit as st

import rag
from hospital.parts import card, esc, head, notices
from hospital.state import S, ai, db, may, me, need, now, when
from hospital.store import ROLES


def show():
    need("assistant"); notices(); head("Settings")
    tabs = ["Assistant"] + ["Hospital", "Staff", "Activity", "Backup"] * may("admin"); draw = [lambda: engine_choice("set"), hospital, staff, activity, backup]
    for tab, f in zip(st.tabs(tabs), draw):
        with tab:
            f()
    if not may("admin"):
        st.caption("Only an administrator can change the hospital, staff and backup settings.")


def engine_choice(place):
    """Which service writes the assistant's answers. The choice and the key stay in this browser tab only."""
    names = list(rag.ENGINES); cfg = S.setdefault("cfg", {})
    cfg["engine"] = pick = st.selectbox("Who writes the answers?", names, names.index(ai()[0]), key=f"w_engine_{place}",
                                        help="Free mode needs nothing. Groq and Gemini give free keys. Ollama runs on your own computer.")
    _, env, needs = rag.ENGINES[pick]
    if needs:
        typed = st.text_input(f"{pick.split(' (')[0]} key", cfg.get(f"key_{env}") or "", type="password", key=f"w_{env}_{place}",
                              help=f"Kept only until you close this tab. To keep it, set {env} in the Streamlit secrets.")
        cfg[f"key_{env}"] = typed.strip()
        st.caption("A key is set." if typed or rag.secret(env) else "Add a key to turn this on. Until then answers come from our medical text.")


def hospital():
    st.caption("This header is printed on every PDF report."); d = db()
    with st.form("hospital", border=False, width=560):
        v = {k: st.text_input(t, d.setting(k), max_chars=120) for k, t in (("hospital", "Hospital name"), ("address", "Address"), ("phone", "Phone"))}
        if st.form_submit_button("Save", type="primary"):
            for k, x in v.items():
                d.set_setting(k, x.strip())
            d.note(me(), "Changed hospital details"); st.success("Saved.")


def staff():
    d = db()
    if S.mode == "demo":
        st.info("The demo has no accounts: switch between roles in the sidebar. On your own computer, sign-in is on the first screen.", icon=":material/info:"); return
    for u in d.all("SELECT * FROM users ORDER BY id"):
        with card(f"u_{u['id']}"), st.container(horizontal=True, vertical_alignment="bottom"):
            st.markdown(f"**{esc(u['name'])}**  \n:gray[{esc(u['username'])}]", width="stretch")
            role = st.selectbox("Role", ROLES, ROLES.index(u["role"]), key=f"role_{u['id']}", width=170); active = st.toggle("Active", bool(u["active"]), key=f"act_{u['id']}")
            if st.button("Save", key=f"su_{u['id']}", disabled=role == u["role"] and active == bool(u["active"])):
                try:
                    d.set_user(u["id"], role, active, me()); S.notice = f"Changed {esc(u['name'])}."; st.rerun()
                except ValueError as e:
                    st.error(str(e))
            with st.popover("New password"):
                with st.form(f"pw_{u['id']}", border=False, clear_on_submit=True):
                    pw = st.text_input("New password", type="password", autocomplete="new-password")
                    if st.form_submit_button("Change"):
                        try:
                            d.set_password(u["id"], pw, me()); st.success("Changed.")
                        except ValueError as e:
                            st.error(str(e))
    with card("new_user"), st.form("new_user", border=False, clear_on_submit=False):
        st.markdown("**Add a staff member**"); a, b, c = st.columns(3)
        name = a.text_input("Name"); user = b.text_input("User name", autocomplete="off"); role = c.selectbox("Role", ROLES, None, placeholder="Choose")
        pw = st.text_input("First password (at least 8 characters)", type="password", autocomplete="new-password")
        if st.form_submit_button("Add", type="primary"):
            try:
                d.add_user(user, name, role, pw, me()); S.notice = f"Added {esc(name)}."; st.rerun()
            except ValueError as e:
                st.error(str(e))


def activity():
    rows = db().all("SELECT * FROM log ORDER BY id DESC LIMIT 500"); st.caption("Who did what. The newest 500 entries.")
    if rows:
        st.dataframe(pd.DataFrame([{"When": when(r["at"]), "Who": r["who"], "Action": r["action"], "Detail": r["detail"]} for r in rows]), hide_index=True, width="stretch")
    else:
        st.caption("Nothing yet.")


def backup():
    st.markdown("Download all records as one SQLite file. It holds patient data, so keep it in a safe place." +
                ("" if S.mode == "demo" else f"  \nThe live file is `{db().path}` on the computer that runs the app. To restore a backup, stop the app and put the file there."))
    if st.button("Prepare the backup", icon=":material/database:"):
        db().note(me(), "Made a backup")
        st.download_button("Download", db().backup(), f"oncovision_{now():%Y-%m-%d}.db", "application/octet-stream", icon=":material/download:", type="primary")
