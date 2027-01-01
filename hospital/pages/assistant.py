"""The assistant: one chat for the hospital's records, for help with the system and for medical questions."""
import streamlit as st

from hospital import engine, medical
from hospital.departments import label, test_name
from hospital.desk import Desk, without_names
from hospital.pages.settings import engine_choice
from hospital.parts import esc, head, person, result_badges, status_badge, support_note
from hospital.state import S, ai, db, goto, may, need, now, said, when
from hospital.store import scan_code

ME, BOT = ":material/person:", ":material/health_and_safety:"
START = {  # suggestions in an empty chat: group -> [(question, the right it needs)]
    "The hospital today": [("What is happening today?", None), ("Who should I see first?", "results"), ("How many scans are waiting?", "results"), ("Who is coming today?", "visits"), ("How many patients do we have?", "patients")],
    "Using the system": [("How do I register a patient?", "patients"), ("How do I book an appointment?", "visits"), ("How do I read a new scan?", "scan"), ("How accurate is the AI?", "quality")],
    "Medical questions": [("What are the symptoms of lung cancer?", None), ("Does a biopsy hurt?", None), ("Who pays for treatment in India?", None)],
}
SCAN_START = {
    "About this scan": [("What did the AI find?", None), ("How sure is the AI?", None), ("What do the colours mean?", None), ("Summarise this patient", None)],
    "For the patient": [("What does this result mean?", None), ("Why does this happen?", None), ("What are the next steps?", None), ("Which doctor should they see?", None)],
}


def show():
    need("assistant"); kb = engine.knowledge_base(); s = db().scan(S.about) if S.get("about") and may("results") else None
    chat = S.setdefault("chats", {}).setdefault((S.user["role"], s["id"] if s else None), {"log": [], "memory": {}}); log = chat["log"]

    def actions():
        if log and st.button("New chat", icon=":material/add_comment:"):
            log.clear(); chat["memory"].clear(); st.rerun()
        with st.popover("Who writes the answers", icon=":material/tune:"):
            engine_choice("chat")
    head("Assistant", "Ask about patients and the day's work, how to use the system, or a medical question.", actions)
    if s:
        about(s)
    name, _, ready = ai()
    st.caption((f":material/auto_awesome: Medical answers are written by {name.split(' (')[0]} from our checked text." if ready else ":material/menu_book: Medical answers quote our checked text, with links to the sources.") +
               " Not medical advice: a doctor decides. Answers about patients come straight from the records and never leave this system.")
    question = None if log else suggestions(s)
    for i, m in enumerate(log):
        question = message(m, i, i == len(log) - 1, s, log) or question
    question = st.chat_input("Ask about this scan or this patient" if s else "Ask about a patient, today's work or a condition", key=f"ci_{s['id'] if s else 0}") or question
    if question:
        with st.chat_message("user", avatar=ME):
            st.markdown(esc(question))
        with st.chat_message("assistant", avatar=BOT), st.spinner("Writing… free AI services can take up to a minute." if ready else "Looking it up…"):
            log += [{"role": "user", "content": question}, reply(question, kb, s, chat)]
        st.rerun()


def about(s):
    """Which scan the chat is about."""
    with st.container(border=True, key="card_about", horizontal=True, vertical_alignment="center"):
        pic = db().pictures(s["id"], first_only=True)
        if pic:
            with st.container(key="thumb_about", width="content"):
                st.image(pic[0]["data"], width=64)
        st.markdown(f"**{esc(s['patient'])}** :gray[{person(s)}]  \n{label(s['module'])} · {scan_code(s['id'])} · {said(s['created'])}  \n{result_badges(s)} {status_badge(s)}", width="stretch")
        if st.button("Open scan", icon=":material/open_in_full:"):
            goto("review", case=s["id"])
        if st.button("Ask in general", icon=":material/link_off:"):
            S.about = None; st.rerun()


def suggestions(s):
    """Questions to start with; returns the one that was pressed."""
    picked = None
    with st.chat_message("assistant", avatar=BOT):
        st.markdown(f"Ask me anything about this {test_name(s['module'])} or about the patient." if s else f"Hello {esc(S.user['name'])}. What do you need?")
        for group, items in (SCAN_START if s else START).items():
            items = [q for q, right in items if not right or may(right)]
            if items:
                st.markdown(f":gray[{group}]")
                with st.container(horizontal=True, gap="small"):
                    for q in items:
                        if st.button(q, key=f"sugg_{q}"):
                            picked = q
    return picked


def message(m, i, last, s, log):
    """One message with its sources and buttons; returns a follow-up question that was pressed."""
    if m["role"] == "user":
        with st.chat_message("user", avatar=ME):
            st.markdown(esc(m["content"]))
        return None
    picked = None
    with st.chat_message("assistant", avatar=BOT):
        if m.get("error"):
            st.warning(m["error"], icon=":material/cloud_off:")
        st.markdown(m["content"])
        if m.get("written"):
            support_note(m["content"], m["hits"], m["asked"])
        if m.get("sources"):
            with st.expander("Sources", icon=":material/menu_book:"):
                st.markdown(m["sources"])
        if last:
            with st.container(horizontal=True, gap="small"):
                for words, page, state in m.get("links", ()):
                    if page in S._pages and st.button(words, key=f"link_{i}_{words}", type="primary" if words == m["links"][0][0] else "secondary", icon=":material/arrow_forward:"):
                        goto(page, **state)
                for key in m.get("ask", ()):
                    if st.button(label(key), key=f"ask_{i}_{key}"):
                        picked = f"{m['asked'].rstrip('?. ')} ({test_name(key)})"
                for q in m.get("choose", ()):
                    if st.button(q, key=f"choose_{i}_{q}"):
                        picked = q
                if not m.get("links") and not m.get("ask") and m.get("sources"):
                    for q in medical.more([x["content"] for x in log if x["role"] == "user"], s):
                        if st.button(q, key=f"more_{i}_{q}", icon=":material/help:"):
                            picked = q
    return picked


def reply(question, kb, s, chat):
    """Records and how-to questions are looked up here; only the rest may go to an AI service, and without names."""
    d = db(); base = {"role": "assistant", "asked": question}
    r = Desk(d, S.user["role"], may, esc, when, said, now, person, engine.model_card, engine.intents()).answer(question, s, chat["memory"].get("patient"))
    if r:
        if r.patient and not s:  # "when is her appointment?", "what are the symptoms?"
            last = d.scans(patient_id=r.patient)[:1] if may("results") else []; chat["memory"] |= {"patient": r.patient, "topic": last[0]["module"] if last else None, "cls": None}
        return base | {"content": r.text, "links": r.links, "choose": r.ask, "local": True}
    name, key, ready = ai(); clean = lambda q: without_names(q, d)  # noqa: E731
    log = chat["log"]; talk = [m | {"content": clean(m["content"])} for i, m in enumerate(log)  # what was said about patients stays here
                               if not m.get("local") and not (m["role"] == "user" and i + 1 < len(log) and log[i + 1].get("local"))]
    return base | medical.answer(question, kb, scan=s, memory=chat["memory"], engine=name, key=key, ready=ready, clean=clean, safe=esc, history=talk)
