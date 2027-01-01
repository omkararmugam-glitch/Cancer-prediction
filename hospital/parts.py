"""Pieces shared by the pages: headers, badges, scan rows, the AI result, patient information, dialogs."""
import re

import altair as alt
import pandas as pd
import streamlit as st

import rag
from config import MODULES
from hospital import engine, report
from hospital.departments import label
from hospital.state import S, ai, db, goto, me, now, stamp, when
from hospital.store import SIGNED, patient_code, scan_code

BLUE, RED, GRAY = "#0078a0", "#d6453d", "#b8c4ca"  # blue and red checked for colour-blind readers
SAFETY = "Research demo, not a medical device. The AI can be wrong. A doctor must check every result."

CSS = """<style>
[data-testid="stMainBlockContainer"] {max-width: 1240px; padding-top: 4.6rem; padding-bottom: 3rem}
h1 {font-size: 1.85rem !important; line-height: 1.25 !important; letter-spacing: -.01em; padding: 0 0 .55rem !important}
h3 {font-size: 1.2rem !important; padding: .6rem 0 .2rem !important}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums}
[class*="st-key-kpis"] [data-testid="stMetric"] {background: #ffffff}
[class*="st-key-card"] {background: #ffffff}
[class*="st-key-thumb"] img {height: 64px; width: 64px; object-fit: cover; border-radius: 6px}
[data-testid="stImage"] img {border-radius: 6px}
@media (max-width: 640px) {
  [class*="st-key-kpis"] [data-testid="stHorizontalBlock"] {display: grid !important; grid-template-columns: 1fr 1fr; gap: .75rem}
  [class*="st-key-kpis"] [data-testid="stColumn"] {min-width: 0 !important; width: auto !important}
  [class*="st-key-card_patient"] [data-testid="stSelectbox"] {min-width: 250px}
}
@media (prefers-reduced-motion: reduce) {* {transition: none !important; animation: none !important}}
</style>"""


def head(title, text="", actions=None):
    """Page title with its main buttons on the right. actions: function that draws them."""
    with st.container(horizontal=True, vertical_alignment="bottom", horizontal_alignment="distribute"):
        with st.container(width="stretch", gap="xxsmall"):
            st.title(title, anchor=False)
            if text:
                st.caption(text)
        if actions:
            with st.container(horizontal=True, width="content"):
                actions()


def esc(text):
    """Typed text (names, notes) shown as it is, never as formatting or links."""
    return re.sub(r"([\\`*_\[\]()#<>$:~|!{}])", r"\\\1", str(text or ""))


def card(key, **kw):
    return st.container(border=True, key=f"card_{key}", **kw)


def person(p):
    """"54, male, Pune" from a patient row (or a scan row joined with its patient)."""
    age = f"{now().year - p['birth_year']}" if p.get("birth_year") else ""
    return ", ".join(x for x in (age, (p.get("sex") or "").lower(), esc(p.get("city"))) if x)


def result_badges(s):
    out = []
    if s["flagged"]:
        out.append(":red-badge[:material/priority_high: Suspicious]")
    if s["unsure"]:
        out.append(":orange-badge[:material/help: AI not sure]")
    return " ".join(out or [":green-badge[:material/check: Not flagged]"])


def status_badge(s):
    return ":blue-badge[:material/verified: Signed]" if s["status"] == SIGNED else ":gray-badge[:material/schedule: Waiting for a doctor]"


def ai_answer(s):
    return f"Not sure, leaning {s['pred']}" if s["unsure"] else s["pred"]


def scan_row(s, place, show_patient=True):
    """One scan as a row: picture, patient, AI answer, status, Open button."""
    with card(f"{place}_{s['id']}"):
        with st.container(horizontal=True, vertical_alignment="center"):
            pic = db().pictures(s["id"], first_only=True)
            if pic:
                with st.container(key=f"thumb_{place}_{s['id']}", width="content"):
                    st.image(pic[0]["data"], width=64)
            with st.container(width="stretch", gap=None):
                st.markdown((f"**{esc(s['patient'])}** :gray[{person(s)}]  \n" if show_patient else "") + f"{label(s['module'])} :gray[· {scan_code(s['id'])} · {when(s['created'])}]")
                st.markdown(f"AI: {ai_answer(s)} {result_badges(s)} {status_badge(s)}" + (f"  \nDoctor: **{esc(s['diagnosis'])}**" if s["diagnosis"] else ""))
            if st.button("Open", key=f"open_{place}_{s['id']}", icon=":material/open_in_full:", help=f"Open {scan_code(s['id'])}, {s['patient']}"):
                goto("review", case=s["id"])


# ------------------------------------------------ charts
def prob_chart(classes, probs, pred):
    df = pd.DataFrame({"Class": classes, "Probability": probs, "Predicted": [c == pred for c in classes]})
    base = alt.Chart(df).encode(
        y=alt.Y("Class:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=170, ticks=False, domain=False)),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1.12]), axis=None),
        tooltip=[alt.Tooltip("Class:N"), alt.Tooltip("Probability:Q", format=".1%")])
    bars = base.mark_bar(cornerRadiusEnd=4, height=16).encode(color=alt.condition("datum.Predicted", alt.value(BLUE), alt.value(GRAY)))
    return (bars + base.mark_text(align="left", dx=5).encode(text=alt.Text("Probability:Q", format=".1%"))).properties(height=32 * len(classes) + 10)


def draw(chart):
    st.altair_chart(chart.properties(background="transparent"), width="stretch")


def table(rows, filename, key):
    df = pd.DataFrame(rows).round(3)
    st.dataframe(df, hide_index=True, width="stretch", column_config={  # refused images have no scores
        "Confidence": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "Cancer probability": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    st.download_button("Download as CSV", df.to_csv(index=False), filename, "text/csv", key=key, icon=":material/download:")


# ------------------------------------------------ one AI result
def verdict(r, wide=False):
    """The alert, the AI's answer and the probability chart (beside the answer when there is room)."""
    if r["risk"] >= r["limit"]:
        st.error(f"**Suspicious for cancer.** {'Cancer probability' if len(r['positive']) == 1 else 'Combined probability of ' + ', '.join(r['positive']) + ':'} {r['risk']:.1%}", icon=":material/priority_high:")
    else:
        st.success(f"**Not flagged.** Cancer probability {r['risk']:.1%}", icon=":material/check_circle:")
    a, b = st.columns([1, 1.5], gap="medium") if wide else [st.container()] * 2
    if r["unsure"]:
        a.metric("AI answer", "Not sure", f"leaning {r['pred']}, {r['confidence']:.1%}", delta_color="off", delta_arrow="off")
        a.warning(f"**The AI is not sure** because {r['why']}. Answering only above this cut-off makes far fewer mistakes on held-out images.",
                   icon=":material/help:")
    else:
        a.metric("AI answer", r["pred"], f"{r['confidence']:.1%} confidence", delta_color="off", delta_arrow="off",
                  help="Calibrated: of all answers given with 80% confidence, about 80% are right.")
    with b:
        draw(prob_chart(r["classes"], r["probs"], r["pred"]))


def pictures(pics, crop=None):
    """Scan and heatmap side by side; several images of one patient in tabs."""
    spots = st.tabs([f"Image {i + 1}" for i in range(len(pics))]) if len(pics) > 1 else [st.container()]
    for spot, p in zip(spots, pics):
        with spot:
            a, b = st.columns(2)
            a.image(p["data"], caption=esc(p["name"]), width="stretch")
            if p["map"] is not None:
                b.image(p["map"], caption=p["caption"], width="stretch")
            if crop is not None:
                a.image(crop, caption="The lump the AI zoomed in on. If this is the wrong spot, don't trust the answer.", width="stretch")


def support_note(answer, hits, asked=""):
    """Under an AI-written answer: how much of it the cited passages back up (rag.check_answer)."""
    chk = rag.check_answer(answer, hits, engine.knowledge_base().emb, context=asked)
    weak = [x for x, ok in chk["sentences"] if not ok]
    if chk["bad_citations"]:
        weak.append(f"cites passage(s) {chk['bad_citations']} that were not given to it")
    if weak:
        with st.expander(f"{len(weak)} statement(s) not found in the sources: check these", icon=":material/warning:"):
            for w in weak:
                st.markdown(f"- {w}")
    elif chk["sentences"]:
        st.caption(f":material/check: All {len(chk['sentences'])} statements are backed by the cited sources.")


def patient_information(r, key, expanded=False):
    """What the result means, what to do and who to see, from the knowledge base (and rewritten by the AI engine on request)."""
    sections = engine.knowledge_base().explain(r["module"], r["pred"]); used = [(c, 1.0) for _, c in sections]; name, llm_key, ready = ai()
    title = MODULES[r["module"]]["title"]
    with st.expander(f"Information for the patient: what “{r['pred']}” means, what to do, who to see", expanded=expanded, icon=":material/description:"):
        if ready and st.button(f"Write it in simple words with {name.split(' (')[0]}", key=f"llm_{key}", icon=":material/auto_awesome:"):
            q = (f"The image was classified as '{r['pred']}' ({r['confidence']:.0%} calibrated confidence"
                 f"{'; the model flagged itself as NOT SURE, so stress that this needs expert review' if r['unsure'] else ''}) by the {title} model. "
                 "Explain what this means, why it happens, recommendations and next steps, how to take care, and which specialist to consult.")
            with st.spinner("Writing…"):
                try:
                    ans = rag.generate(name, q, used, f"{title}: {r['pred']}", key=llm_key); st.markdown(ans); support_note(ans, used, q)
                except Exception as e:
                    st.warning(f"{rag.why_failed(e)} The text from the knowledge base is shown below.")
        for lab, c in sections:
            st.markdown(f"**{lab}**"); st.markdown(c.text)
        if sections:
            st.caption("Sources: " + " · ".join(f"[{n}]({u})" for n, u in sections[0][1].sources)); rv = sections[0][1].reviewed
            st.caption(f"Medical review: checked by {rv}." if rv else
                       "Medical review: written from the sources above and checked against them, but not yet signed off by a doctor.")
        st.caption(rag.DISCLAIMER)


def similar_cases(near):
    if near:
        with st.expander("Most similar confirmed cases", icon=":material/compare:"):
            for col, (thumb, lab, sim) in zip(st.columns(len(near)), near):
                col.image(thumb, caption=f"{lab}, similarity {sim:.2f}", width="stretch")
            st.caption("Almost identical to a training image: the AI may simply recognise it, so its answer here says little." if near[0][2] >= 0.98 else
                       "Training images that the AI considers closest to this one, with their confirmed answers.")


def pdf_button(key, r, pics, *, near=(), patient=None, scan=None, reviews=(), name="report"):
    """Builds the PDF for a result on screen or a saved scan. A failing report never breaks the page."""
    try:
        d = db(); hospital = {k: d.setting(k) for k in ("hospital", "address", "phone")}
        data = report.build(r, pics, sections=engine.knowledge_base().explain(r["module"], r["pred"]), meta=engine.model_card(r["module"]), near=near,
                            hospital=hospital, patient=patient, scan=scan, reviews=reviews, now=now(), when=stamp)
        st.download_button("Download PDF report", data, f"{name}.pdf", "application/pdf", key=f"pdf_{key}", icon=":material/picture_as_pdf:")
    except Exception as e:
        st.caption(f"PDF report unavailable ({type(e).__name__}).")


# ------------------------------------------------ patient form
BLOOD = ["Not known", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
SEX = ["Female", "Male", "Other", "Not given"]


@st.dialog("Patient details", width="large", icon=":material/person:")
def patient_form(p=None, then=None):
    """Register a patient or change one. then: page to open afterwards with the patient chosen."""
    p = p or {}
    with st.form("patient_form", border=False):
        a, b, c = st.columns([2, 1, 1])
        name = a.text_input("Full name *", p.get("name") or "", max_chars=80)
        age = b.number_input("Age *", 0, 120, now().year - p["birth_year"] if p.get("birth_year") else None)
        sex = c.selectbox("Sex", SEX, SEX.index(p["sex"]) if p.get("sex") in SEX else None, placeholder="Choose")
        a, b, c = st.columns([1, 1, 1])
        phone = a.text_input("Phone", p.get("phone") or "", max_chars=20); city = b.text_input("Town", p.get("city") or "", max_chars=60)
        blood = c.selectbox("Blood group", BLOOD, BLOOD.index(p["blood"]) if p.get("blood") in BLOOD else 0)
        symptoms = st.text_area("Symptoms", p.get("symptoms") or "", height=70, max_chars=1000)
        a, b = st.columns(2)
        history = a.text_area("Medical and family history", p.get("history") or "", height=70, max_chars=1000)
        allergies = b.text_area("Allergies", p.get("allergies") or "", height=70, max_chars=500)
        doctor = st.text_input("Doctor in charge", p.get("doctor") or (me() if S.user["role"] == "Doctor" else ""), max_chars=80)
        consent = st.checkbox("The patient agrees that AI software reads their images", bool(p.get("consent")))
        if not st.form_submit_button("Save patient", type="primary"):
            return
    data = dict(name=name, sex=sex, birth_year=now().year - age if age is not None else None, phone=phone.strip(), city=city.strip(), blood=blood,
                symptoms=symptoms.strip(), history=history.strip(), allergies=allergies.strip(), doctor=doctor.strip(), consent=consent)
    if not name.strip() or age is None:
        st.error("Enter the patient's name and age."); return
    twin = None if p.get("id") else db().same_patient(name, phone)
    if twin:
        st.error(f"{esc(twin['name'])} with this phone number is already registered as {patient_code(twin['id'])}."); return
    pid = db().save_patient(data, me(), p.get("id")); S.notice = f"Saved {esc(data['name'].strip())} as {patient_code(pid)}."
    S.pop("w_scan_patient", None)
    if then:
        goto(then, patient=pid)
    S.patient = pid; st.rerun()


def notices():
    """A message left by the page before."""
    if S.get("notice"):
        st.toast(S.pop("notice"), icon=":material/check_circle:")
