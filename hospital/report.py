"""The PDF report: hospital header, patient, AI result with pictures, the doctor's decision, information for the patient."""
from __future__ import annotations

import io, re

import numpy as np
from fpdf import FPDF
from PIL import Image

from hospital.departments import department, test_name
from hospital.store import patient_code, scan_code

INK, BLUE, RED, GREEN, GREY, AMBER, LINE = (20, 35, 43), (0, 100, 133), (190, 50, 45), (35, 125, 75), (100, 112, 120), (165, 100, 0), (205, 217, 223)

_LATIN = {"\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2022": "-",
          "\u2265": ">=", "\u2264": "<=", "\u00d7": "x", "\u2026": "...", "\u2192": "->", "\u00a0": " ", "\u2011": "-"}


def latin(text: str) -> str:
    """The built-in PDF fonts only cover Latin-1: map common symbols, drop the rest (emoji)."""
    for k, v in _LATIN.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "ignore").decode("latin-1")


def plain(md: str) -> str:
    md = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md)  # links -> their text
    return latin(re.sub(r"[*_`#>]", "", md)).strip()


def _jpg(img):
    """(file, width, height) of a picture given as JPEG/PNG bytes, array or PIL image."""
    if isinstance(img, bytes):
        img = Image.open(io.BytesIO(img))
    elif isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    b = io.BytesIO(); img = img.convert("RGB"); img.save(b, "JPEG", quality=90); b.seek(0)
    return b, *img.size


class _Page(FPDF):
    final = False; title_line = ""

    def para(self, w, h, text, **kw):
        self.multi_cell(w, h, latin(text), new_x="LMARGIN", new_y="NEXT", **kw)

    def line_text(self, h, text, size=9, style="", color=INK):
        self.set_font("Helvetica", style, size); self.set_text_color(*color); self.para(0, h, text, align="L")

    def section(self, text):
        if self.will_page_break(22):
            self.add_page()
        self.ln(3); self.line_text(6, text, 11, "B", BLUE); self.set_draw_color(*LINE); y = self.get_y(); self.line(15, y, self.w - 15, y); self.ln(1.5)

    def footer(self):
        self.set_y(-14); self.set_font("Helvetica", "", 7.5); self.set_text_color(*GREY)
        self.para(0, 3.5, f"{self.title_line}\nOncoVision research demo. Not a medical device. The AI can be wrong: a doctor must check every result. "
                          f"Page {self.page_no()}", align="C")


def name_or_code(p):
    """The built-in PDF fonts print Latin letters only; a name in another script falls back to the patient number."""
    name = latin(p["name"]).strip()
    return name if len(name) >= 0.7 * len(p["name"]) else f"see {patient_code(p['id'])}"


def build(r, pics, *, sections, meta, near=(), hospital=None, patient=None, scan=None, reviews=(), now, when) -> bytes:
    """r: reading from hospital.engine; pics: [{name, caption, data, map}]; patient/scan: rows of the records, None for a quick check."""
    pdf = _Page(format="A4"); pdf.set_auto_page_break(True, 20); pdf.set_margins(15, 14, 15); W = pdf.w - 30; signed = reviews[0] if reviews else None
    hospital = hospital or {}
    pdf.title_line = "  |  ".join(x for x in (hospital.get("hospital") or "OncoVision", scan and scan_code(scan["id"]), patient and patient_code(patient["id"])) if x)
    pdf.add_page()

    pdf.line_text(7, hospital.get("hospital") or "OncoVision", 16, "B", BLUE)
    where = "  |  ".join(x for x in (hospital.get("address"), hospital.get("phone") and f"Phone {hospital['phone']}") if x)
    if where:
        pdf.line_text(4.5, where, 9, "", GREY)
    pdf.set_draw_color(*BLUE); pdf.set_line_width(.6); pdf.line(15, pdf.get_y() + 1.5, pdf.w - 15, pdf.get_y() + 1.5); pdf.set_line_width(.2); pdf.ln(4)
    pdf.line_text(6.5, f"{test_name(r['module'])} report", 13, "B")

    cells = []
    if patient:
        age = str(now.year - patient["birth_year"]) if patient.get("birth_year") else ""
        cells += [("Patient", name_or_code(patient)), ("Patient number", patient_code(patient["id"])), ("Age and sex", ", ".join(x for x in (age, patient.get("sex")) if x)),
                  ("Phone", patient.get("phone"))]
    cells += [("Department", department(r["module"])), ("Report number", scan and scan_code(scan["id"])), ("Scan taken", scan and when(scan["created"])),
              ("Images read", str(r["n_images"])), ("Doctor in charge", patient and patient.get("doctor")), ("Printed", f"{now.day} {now:%b %Y, %H:%M}")]
    cells = [(a, b) for a, b in cells if b]
    for i in range(0, len(cells), 2):
        y = pdf.get_y()
        for j, (a, b) in enumerate(cells[i:i + 2]):
            pdf.set_xy(15 + j * W / 2, y); pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*GREY); pdf.cell(31, 5, latin(a))
            pdf.set_text_color(*INK); pdf.set_font("Helvetica", "B", 9); pdf.cell(W / 2 - 32, 5, latin(str(b))[:52])
        pdf.set_xy(15, y + 5)
    if scan and scan.get("comment"):
        pdf.ln(1); pdf.line_text(4.5, f"Symptoms or reason: {scan['comment']}")

    pdf.section("Doctor's decision")
    if signed:
        pdf.line_text(6, signed["diagnosis"], 12, "B")
        if signed["notes"]:
            pdf.line_text(4.8, signed["notes"], 9.5)
        pdf.line_text(4.8, f"{signed['decision']}. Signed by {signed['doctor']}, {when(signed['created'])}.", 9, "", GREY)
    else:
        pdf.line_text(5.5, "DRAFT: not yet checked by a doctor. Do not act on the AI answer below.", 10.5, "B", AMBER)

    pdf.section("AI reading")
    flagged = r["risk"] >= r["limit"]
    pdf.line_text(5.5, f"{'Suspicious for cancer' if flagged else 'Not flagged'}: cancer probability {r['risk']:.1%} (warning from {r['limit']:.0%})", 10.5, "B", RED if flagged else GREEN)
    pdf.line_text(5, f"The AI is not sure, leaning {r['pred']} ({r['confidence']:.1%}), because {r['why']}." if r["unsure"] else
                  f"AI answer: {r['pred']} ({r['confidence']:.1%} calibrated confidence)", 10, "", AMBER if r["unsure"] else INK)
    if r.get("note"):
        pdf.line_text(4.5, r["note"], 9, "", GREY)
    pdf.ln(1); pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*INK)
    for c, p in sorted(zip(r["classes"], r["probs"]), key=lambda x: -x[1]):
        y = pdf.get_y(); pdf.cell(52, 5, latin(c)); pdf.set_fill_color(228, 234, 237); pdf.rect(67, y + 1, 90, 3, style="F")
        pdf.set_fill_color(*(BLUE if c == r["pred"] else GREY)); pdf.rect(67, y + 1, max(.5, 90 * float(p)), 3, style="F")
        pdf.set_x(160); pdf.cell(0, 5, f"{p:.1%}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    for q in pics[:3]:
        side = (W - 6) / 2 if len(pics) == 1 else (W - 6) / 2 * .72; top = 80 if len(pics) == 1 else 52
        f, iw, ih = _jpg(q["data"]); h = min(side * ih / iw, top); w = h * iw / ih
        if pdf.will_page_break(h + 8):
            pdf.add_page()
        y = pdf.get_y(); pdf.image(f, x=15, y=y, w=w, h=h)
        if q.get("map") is not None:
            f, iw, ih = _jpg(q["map"]); mh = min(side * ih / iw, top); pdf.image(f, x=15 + side + 6, y=y, w=mh * iw / ih, h=mh); h = max(h, mh)
        pdf.set_xy(15, y + h + .5); pdf.line_text(4, f"Left: {q['name']}. " + (f"Right: {q['caption']}." if q.get("map") is not None else ""), 8, "", GREY); pdf.ln(1)
    if near:
        if pdf.will_page_break(38):
            pdf.add_page()
        pdf.line_text(5, "Most similar confirmed training cases", 9, "B"); y = pdf.get_y()
        for k, (thumb, lab, sim) in enumerate(near):
            f, iw, ih = _jpg(thumb); h = min(26, 26 * ih / iw); pdf.image(f, x=15 + k * 46, y=y, h=h); pdf.set_xy(15 + k * 46, y + 26.5)
            pdf.set_font("Helvetica", "", 7.5); pdf.set_text_color(*GREY); pdf.cell(44, 4, latin(f"{lab} ({sim:.2f})"))
        pdf.set_xy(15, y + 32)

    if sections and not (signed and signed["decision"] == "Disagree with the AI"):  # text about a wrong answer would mislead the patient
        pdf.section(f"Information for the patient: {r['pred']}"); seen = []
        if not signed:
            pdf.line_text(4.5, "General information about the AI answer. Your doctor decides whether it applies to you.", 9, "", GREY); pdf.ln(1)
        elif signed["decision"] != "Agree with the AI":
            pdf.line_text(4.5, "General information about the AI answer, which the doctor has not confirmed. Follow the doctor's decision above.", 9, "B", AMBER); pdf.ln(1)
        for lab, c in sections:
            pdf.line_text(5, lab, 10, "B"); pdf.line_text(4.4, plain(c.text)); pdf.ln(1.5); seen += [s for s in c.sources if s not in seen]
        pdf.line_text(5, "Sources", 9, "B")
        for name, url in seen:
            pdf.set_font("Helvetica", "", 8); pdf.set_text_color(*BLUE); pdf.para(W, 4, f"{name}: {url}", link=url, align="L")
    cal = meta.get("calibration") or {}
    pdf.section("How reliable is this AI?")
    pdf.line_text(4.4, f"Tested on {meta['n_test']} images it never saw in training: accuracy {meta['test_accuracy']:.1%}, cancer found {meta['test_cancer_sensitivity']:.1%}, "
                       f"cancer-free cleared {meta['test_cancer_specificity']:.1%}, cancer AUC {meta['test_cancer_auc']:.3f}."
                       + (f" It answers {cal['test_coverage']:.0%} of the images and is then right {cal['test_accuracy_when_answering']:.1%} of the time." if cal.get("test_accuracy_when_answering") else "")
                       + (f" {r['proof']}" if r.get("proof") else "") + " At other hospitals the results can be lower.", 8.5)
    return bytes(pdf.output())
