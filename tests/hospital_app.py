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
    check(f"{role}: menu fits the role", ("scan" in pages) == ("scan" in MAY[role]) and ("review" in pages) == ("results" in MAY[role]) and ("settings" in pages) == ("assistant" in MAY[role]), pages)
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
