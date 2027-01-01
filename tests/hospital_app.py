"""Walks through the hospital app without a browser: every page for every role, a new scan, signing, the PDF and staff accounts.

usage: python tests/hospital_app.py          (about a minute; needs the models)
"""
import io, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
os.environ["ONCO_RECORDS"] = tempfile.mkdtemp()  # never touches real records
from streamlit.testing.v1 import AppTest  # noqa: E402

from hospital.state import MAY  # noqa: E402

bad = []


def check(name, ok, info=""):
    print("ok " if ok else "BAD", name, "" if ok else info, flush=True)
    if not ok:
        bad.append(name)


def fine(a, name):
    check(name, not a.exception, [e.value[:300] for e in a.exception])


def button(a, key):
    """By key or by the words on it."""
    hits = [b for b in a.button if b.key == key or b.label == key]
    assert hits, (key, [(b.key, b.label) for b in a.button])
    return hits[0]


def text(a):
    return "\n".join(str(e.value) for kind in (a.title, a.markdown, a.caption, a.error, a.success, a.info, a.warning, a.subheader) for e in kind)


def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()


def menu(a):
    return a.session_state["_pages"]


def go(a, page):
    """AppTest has no menu to click, so ask the app itself to switch."""
    a.session_state["_goto"] = page
    return a.run()


# ------------------------------------------------ demo: every page for every role
a = app(); fine(a, "start page"); button(a, "open_demo").click().run(); fine(a, "demo opens on the dashboard"); check("16 made-up patients", a.metric[0].value == "16")
for role in MAY:
    [s for s in a.selectbox if s.key == "demo_role"][0].select(role).run(); pages = list(menu(a))
    titles = set()
    for page in pages:
        go(a, page); fine(a, f"{role}: {page}"); titles.add(a.title[0].value)
    check(f"{role}: every page has its own title", len(titles) == len(pages), titles)
    check(f"{role}: menu fits the role", ("scan" in pages) == ("scan" in MAY[role]) and ("review" in pages) == ("results" in MAY[role]) and ("settings" in pages) == ("settings" in MAY[role]), pages)
    if role == "Reception":
        go(a, "patients"); a.session_state["patient"] = 16; a.run(); check("reception sees no medical result", "Glioma" not in text(a) and "Suspicious" not in text(a), text(a)[:300])

# ------------------------------------------------ technician saves a scan, doctor signs it
[s for s in a.selectbox if s.key == "demo_role"][0].select("Technician").run(); a.session_state["patient"] = 13; go(a, "scan")
[s for s in a.segmented_control if s.key == "src_brain"][0].set_value("Sample image").run(); fine(a, "new scan: sample read")
button(a, "save_0").click().run(); fine(a, "new scan: saved"); check("saved as SC-00017", "SC-00017" in text(a)); again = len([b for b in a.button if b.key == "save_0"]); check("can't be saved twice", again == 0)
a.session_state["case"] = 17; go(a, "review"); check("technician can't sign", not [b for b in a.button if b.label.startswith("Sign as")])
[s for s in a.selectbox if s.key == "demo_role"][0].select("Doctor").run(); a.session_state["case"] = 17; go(a, "review")
sign = lambda: [b for b in a.button if b.label.startswith("Sign as")][0]  # noqa: E731
sign().click().run(); check("signing needs a decision", "Choose a decision" in text(a))
[r for r in a.radio if r.key.startswith("dec_17")][0].set_value("Agree with the AI"); [t for t in a.text_input if t.key.startswith("dia_17")][0].set_value("Glioma *x* [a](http://b)")
sign().click().run(); fine(a, "signed"); check("typed text is not turned into a link", "[a](http" not in text(a) and "\\[a\\]" in text(a))
check("waiting list is shorter", "Review list (6)" in [p.title for p in menu(a).values()], [p.title for p in menu(a).values()])

# ------------------------------------------------ assistant: one chat for records, help and medical questions
import rag  # noqa: E402

sent = []


def fake_ai(question, hits, prediction, history=None, key=None):
    sent.append(" ".join([question, prediction or "", *(m["content"] for m in history or [])])); return "Radiotherapy can cause fatigue [1]."


def tell(a, words):
    a.chat_input[0].set_value(words).run(); fine(a, f"assistant: {words}")
    return a.session_state["chats"][(a.session_state["user"]["role"], a.session_state["about"] if "about" in a.session_state and a.session_state["user"]["role"] != "Reception" else None)]["log"][-1]


rag.PROVIDERS["ollama"] = fake_ai; go(a, "assistant"); fine(a, "assistant opens"); button(a, "sugg_Who should I see first?").click().run(); fine(a, "assistant: a suggestion"); check("the most urgent patient", "Imran Shaikh" in text(a), text(a)[-300:])
m = tell(a, "show meera nair"); check("patient card with buttons", [x[0] for x in m["links"]] == ["Open the scan", "Open patient", "Ask about this scan"], m)
m = tell(a, "what are the symptoms"); check("the chat knows who was meant", "Breast cancer: symptoms" in m["content"], m["content"][:80]); m = tell(a, "and can it be cured?"); check("follow-up question", "outlook" in m["content"], m["content"][:80])
m = tell(a, "how do i <b>register</b> [a](http://x) patient"); check("typed text is not turned into a link in the chat", "[a](http" not in text(a))
button(a, f"link_{len(a.session_state['chats'][('Doctor', None)]['log']) - 1}_Open Patients").click().run(); check("a button opens the page", a.title[0].value == "Patients", a.title[0].value)
a.session_state["about"] = 14; go(a, "assistant"); fine(a, "assistant about a scan"); m = tell(a, "is this cancer?"); check("about the scan on screen", "82.0%" in m["content"], m["content"][:120])
engine_box = lambda: [s for s in a.selectbox if s.key == "w_engine_chat"][0]  # noqa: E731
engine_box().select("Ollama (free, runs on your computer)").run(); m = tell(a, "does Imran lose his hair from radiotherapy, call 98765 43210"); check("an AI writes the answer", m.get("written") and sent, m)
check("no name, number or record is sent to the AI", sent and not any(w in sent[-1] for w in ("Imran", "Shaikh", "98765", "82.0%", "Smoker")), sent[-1:]); check("the closing line is shown once, at the top", "Not medical advice" not in m["content"])
rag.PROVIDERS["ollama"] = lambda *x, **k: 1 / 0; m = tell(a, "what are the side effects of chemotherapy"); check("a failing AI falls back to the medical text", m["error"] and "fatigue" in m["content"], m)
engine_box().select(next(iter(rag.ENGINES))).run(); [s for s in a.selectbox if s.key == "demo_role"][0].select("Reception").run(); go(a, "assistant"); fine(a, "reception: assistant"); check("reception gets a fresh chat without the scan", "Imran" not in text(a) and "Malignant" not in text(a), text(a)[:300])
m = tell(a, "show imran shaikh"); check("reception sees no result in the chat", "Chest medicine" in m["content"] and "Malignant" not in m["content"] and "Smoker" not in m["content"], m["content"])
[s for s in a.selectbox if s.key == "demo_role"][0].select("Doctor").run()

# ------------------------------------------------ PDF of a signed, an unsigned and a refuted scan
import pypdfium2  # noqa: E402

from hospital import demo, engine, report  # noqa: E402
from hospital.state import now, stamp  # noqa: E402

d = demo.build(now())


def pdf(sid):
    s = d.scan(sid); r = s["result"]
    data = report.build(r, d.pictures(sid), sections=engine.knowledge_base().explain(r["module"], r["pred"]), meta=engine.model_card(r["module"]),
                        hospital={"hospital": "H"}, patient=d.patient(s["patient_id"]), scan=s, reviews=d.reviews(sid), now=now(), when=stamp)
    doc = pypdfium2.PdfDocument(io.BytesIO(data))
    return " ".join("".join(p.get_textpage().get_text_range() for p in doc).split())


byname = {s["patient"]: s["id"] for s in d.scans()}
t = pdf(byname["George Fernandes"]); check("PDF: signed", "Signed by" in t and "DRAFT" not in t and "George Fernandes" in t)
t = pdf(byname["Ravi Kulkarni"]); check("PDF: unsigned is a draft", "DRAFT" in t and "Signed by" not in t)
t = pdf(byname["Nisha Verma"]); check("PDF: no patient text for a refuted AI answer", "missed by the AI" in t and "Information for the patient" not in t)
p = {**d.patient(1), "name": "मीरा नायर"}; check("PDF: name in another script falls back to the number", report.name_or_code(p) == "see OV-00001")

# ------------------------------------------------ staff accounts
a = app(); f = {t.label: t for t in a.text_input}
f["Hospital name"].set_value("Test Hospital"); f["Your name"].set_value("Admin One"); f["User name"].set_value("admin"); f["Password (at least 8 characters)"].set_value("short")
button(a, "Create").click().run(); check("short password refused", "at least 8" in text(a))
[t for t in a.text_input if t.label.startswith("Password")][0].set_value("long-enough-1"); button(a, "Create").click().run(); fine(a, "administrator created")
check("own hospital starts empty", a.metric[0].value == "0", a.metric[0].value)
for page in menu(a):
    go(a, page); fine(a, f"empty hospital: {page}")
b = app(); check("second visitor has to sign in", "Staff sign-in" in text(b) and "Create" not in [x.label for x in b.button])
f = {t.label: t for t in b.text_input}; f["User name"].set_value("admin"); f["Password"].set_value("wrong-password"); button(b, "Sign in").click().run(); check("wrong password refused", "not right" in text(b))
f = {t.label: t for t in b.text_input}; f["User name"].set_value("admin"); f["Password"].set_value("long-enough-1"); button(b, "Sign in").click().run(); check("right password accepted", b.title[0].value == "Dashboard")
button(b, "sign_out").click().run(); check("signed out", "user" not in b.session_state)

print("problems:", len(bad), bad)
sys.exit(bool(bad))
