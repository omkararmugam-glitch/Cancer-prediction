"""First screen: open the demo hospital, or sign in as staff."""
import streamlit as st

from hospital.parts import SAFETY, card
from hospital.state import S, enter, open_demo, records_file, staff_records


def show():
    if S.get("notice"):
        st.info(S.pop("notice"), icon=":material/info:")
    left, right = st.columns([1.15, 1], gap="large", vertical_alignment="center")
    with left:
        st.image("assets/icon.svg", width=56)
        st.title("OncoVision hospital system", anchor=False)
        st.markdown("Register patients, let the AI read their scans, and have a doctor check and sign every result.")
        st.markdown(":material/radiology: Brain MRI, lung CT, kidney CT, breast ultrasound  \n:material/photo_camera: Skin and mouth photos  \n"
                    ":material/biotech: Lung and colon tissue slides")
        st.caption(SAFETY)
    with right:
        with card("demo"):
            st.subheader("Try it", anchor=False)
            st.markdown("A demo hospital with 16 made-up patients. Only you can see it, and it is deleted after 12 hours without use.")
            if st.button("Open the demo hospital", type="primary", width="stretch", icon=":material/local_hospital:", key="open_demo"):
                open_demo(); st.rerun()
        path = records_file()
        if path:
            _staff(staff_records(str(path)))


def _staff(db):
    with card("staff"):
        if db.has_staff():
            st.subheader("Staff sign-in", anchor=False)
            with st.form("sign_in", border=False):
                name = st.text_input("User name", autocomplete="username"); pw = st.text_input("Password", type="password", autocomplete="current-password")
                if st.form_submit_button("Sign in", width="stretch"):
                    try:
                        enter("staff", db.sign_in(name, pw)); st.rerun()
                    except ValueError as e:
                        st.error(str(e))
            return
        st.subheader("Use it for your own hospital", anchor=False)
        st.markdown("Create the first administrator account. Patients you add are kept on this computer.")
        with st.expander("Create the administrator"), st.form("set_up", border=False):
            hospital = st.text_input("Hospital name", max_chars=80); name = st.text_input("Your name", max_chars=80)
            user = st.text_input("User name", max_chars=40, autocomplete="username")
            pw = st.text_input("Password (at least 8 characters)", type="password", autocomplete="new-password")
            if st.form_submit_button("Create", width="stretch"):
                try:
                    if db.has_staff():  # somebody else was faster
                        raise ValueError("An administrator already exists. Reload the page and sign in.")
                    db.add_user(user, name, "Administrator", pw); db.set_setting("hospital", hospital.strip() or "My hospital")
                    enter("staff", db.sign_in(user, pw)); st.rerun()
                except ValueError as e:
                    st.error(str(e))
