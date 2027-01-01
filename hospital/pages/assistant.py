"""Questions and answers from the curated medical text, in general or about one scan."""
import streamlit as st

import rag
from config import MODULES
from hospital import engine
from hospital.departments import TESTS, label, test_name
from hospital.pages.settings import engine_choice
from hospital.parts import head, support_note
from hospital.state import S, ai, db, need
from hospital.store import scan_code

STARTERS = ("Why does this happen?", "How should I take care?", "Which doctor should I consult?")


def show():
    need("assistant"); kb = engine.knowledge_base(); s = db().scan(S.about) if S.get("about") else None

    def actions():
        with st.popover("Who writes the answers", icon=":material/tune:"):
            engine_choice("chat")
    head("Assistant", "Causes, symptoms, care and which doctor to see. Answers come only from checked sources, with links.", actions)
    if s:
        key = s["module"]; last = s["pred"]
        with st.container(horizontal=True, vertical_alignment="center"):
            st.info(f"About {scan_code(s['id'])}, {test_name(key)}: **{last}**{' (the AI is not sure)' if s['unsure'] else ''}. The patient's name is never sent to an AI service.",
                    icon=":material/link:", width="stretch")
            if st.button("Ask in general", icon=":material/link_off:"):
                S.about = None; st.rerun()
        detail = f"{last} ({s['result']['confidence']:.0%} calibrated confidence{'; the model is NOT SURE' if s['unsure'] else ''})"
    else:
        last = detail = None
        key = st.pills("Topic", list(TESTS), default=S.setdefault("cfg", {}).get("topic", "brain"), format_func=label, key="w_topic", required=True) or "brain"; S.cfg["topic"] = key
    name, llm_key, ready = ai(); history = S.setdefault("chats", {}).setdefault((key, s["id"] if s else None), []); title = MODULES[key]["title"]
    st.caption(f":material/auto_awesome: Answers are written by {name.split(' (')[0]}. Don't type names or phone numbers." if ready else
               ":material/menu_book: Free mode: answers quote our medical text.")
    question = None
    spot = st.empty()
    if not history:
        with spot.container(horizontal=True):
            for q in STARTERS if s else ("What are the symptoms?", "Which doctor should I consult?"):
                if st.button(q, key=f"sugg_{key}_{q}"):
                    question = q
    for m in history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander("Sources"):
                    st.markdown(m["sources"])
    question = st.chat_input("Ask a question", key=f"ci_{key}") or question
    if question:
        spot.empty(); answer_to(question, kb, key, title, last, detail, history, name, llm_key, ready)
    if history and st.button("Clear chat", icon=":material/delete_sweep:", type="tertiary"):
        history.clear(); st.rerun()


def answer_to(question, kb, key, title, last, detail, history, name, llm_key, ready):
    with st.chat_message("user"):
        st.markdown(question)
    hits = (kb.context if ready else kb.search)(question, key, last)  # an AI engine reads the whole module, best passages first
    with st.chat_message("assistant"):
        answer = None if last else kb.ask_which(question, key); hits = [] if answer else hits
        if ready and hits:
            with st.spinner("Writing… free AI services can take up to a minute."):
                try:
                    answer = rag.generate(name, question, hits, f"{title}: {detail}" if last else None, history, llm_key)
                except Exception as e:
                    st.warning(f"{rag.why_failed(e)} Answering from our medical text instead.")
        distress = bool(rag.DISTRESS.search(question)); written = answer is not None and bool(hits) and not distress
        if answer is None:
            hits = kb.search(question, key, last); answer = rag.generate("", question, hits)
        st.markdown(answer)
        if written:
            support_note(answer, hits, question)
        src = "" if distress else rag.sources_md(hits, answer)
        if src:
            with st.expander("Sources"):
                st.markdown(src)
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer, "sources": src}]
