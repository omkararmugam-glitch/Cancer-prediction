"""One-page-plus PDF report for a single analysed image: prediction, calibrated probabilities, cancer alert,
input image next to its Grad-CAM heatmap, the most similar training cases, care advice from the knowledge base
with sources, and how the model was tested. Built with fpdf2 (pure Python, free)."""
from __future__ import annotations

import io
import re
from datetime import datetime

import numpy as np
from fpdf import FPDF
from PIL import Image

BLUE, RED, GREEN, GREY, AMBER = (37, 125, 224), (200, 50, 50), (40, 140, 70), (110, 110, 110), (190, 120, 0)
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


def _png(img) -> io.BytesIO:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    b = io.BytesIO(); img.convert("RGB").save(b, "PNG"); b.seek(0)
    return b


class _PDF(FPDF):
    def para(self, w, h, text, **kw):
        """multi_cell that returns to the left margin afterwards (fpdf2 defaults to the right edge)."""
        self.multi_cell(w, h, text, new_x="LMARGIN", new_y="NEXT", **kw)

    def footer(self):
        self.set_y(-13); self.set_font("Helvetica", "I", 7.5); self.set_text_color(*GREY)
        self.para(0, 3.5, latin("OncoVision research demo - not a medical device and not a diagnosis. "
                                      f"Discuss any result with a qualified clinician. Page {self.page_no()}"), align="C")


def build(*, module_title, modality, image_name, image, cam, classes, probs, pred, unsure, why, risk, threshold,
          positive, sections, cases=(), meta=None, note=None) -> bytes:
    """Returns the PDF as bytes. sections: [(label, Chunk)] from rag.KnowledgeBase.explain;
    cases: [(PIL thumbnail, class name, similarity)]."""
    meta = meta or {}
    pdf = _PDF(format="A4"); pdf.set_auto_page_break(True, 16); pdf.set_margins(15, 14, 15); pdf.add_page()
    W = pdf.w - 30

    pdf.set_font("Helvetica", "B", 17); pdf.set_text_color(*BLUE); pdf.cell(0, 9, "OncoVision analysis report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*GREY)
    pdf.cell(0, 5, latin(f"{module_title}  |  {modality}  |  image: {image_name}  |  {datetime.now():%Y-%m-%d %H:%M}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    flagged = risk >= threshold
    pdf.set_fill_color(*(RED if flagged else GREEN)); pdf.set_text_color(255, 255, 255); pdf.set_font("Helvetica", "B", 12)
    pdf.cell(W, 9, latin(f"  {'SUSPICIOUS FOR CANCER' if flagged else 'NOT FLAGGED'}  -  cancer probability {risk:.1%} "
                         f"(alert threshold {threshold:.2f})"), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2); pdf.set_text_color(0, 0, 0); pdf.set_font("Helvetica", "B", 11)
    if unsure:
        pdf.set_text_color(*AMBER)
        pdf.para(W, 5.5, latin(f"Model is NOT SURE (leaning {pred}, {probs[classes.index(pred)]:.1%}) because {why}. "
                                     "This image needs expert review."))
    else:
        pdf.cell(0, 6, latin(f"Predicted class: {pred}  ({probs[classes.index(pred)]:.1%} calibrated confidence)"),
                 new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    if note:  # several images of one patient, or a photo plus the patient's answers
        pdf.set_font("Helvetica", "I", 9); pdf.para(W, 4.5, latin(note))
    pdf.ln(1)

    # probabilities as small bars
    pdf.set_font("Helvetica", "", 9)
    for c, p in sorted(zip(classes, probs), key=lambda x: -x[1]):
        y = pdf.get_y()
        pdf.cell(48, 5, latin(c + (" (cancer)" if c in positive else "")))
        pdf.set_fill_color(225, 225, 225); pdf.rect(63, y + 1, 90, 3, style="F")
        pdf.set_fill_color(*(BLUE if c == pred else GREY)); pdf.rect(63, y + 1, max(0.5, 90 * float(p)), 3, style="F")
        pdf.set_x(156); pdf.cell(0, 5, f"{p:.1%}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # images
    y = pdf.get_y(); side = (W - 6) / 2
    ar = image.size[1] / image.size[0]; h = min(side * ar, 80); w = h / ar
    pdf.image(_png(image), x=15, y=y, w=w, h=h)
    if cam is not None:
        pdf.image(_png(cam), x=15 + side + 6, y=y, w=w, h=h)
    pdf.set_y(y + h + 1); pdf.set_font("Helvetica", "I", 8); pdf.set_text_color(*GREY)
    pdf.cell(side + 6, 4, "Input image"); pdf.cell(0, 4, latin(f"Grad-CAM: regions that drove '{pred}'"), new_x="LMARGIN", new_y="NEXT")
    if cases:
        pdf.ln(2); pdf.set_font("Helvetica", "B", 10); pdf.set_text_color(0, 0, 0)
        pdf.cell(0, 5, "Most similar confirmed training cases", new_x="LMARGIN", new_y="NEXT")
        y = pdf.get_y(); tw = 28
        for k, (thumb, lab, sim) in enumerate(cases):
            pdf.image(_png(thumb), x=15 + k * (tw + 20), y=y, w=tw, h=tw * thumb.size[1] / thumb.size[0])
            pdf.set_xy(15 + k * (tw + 20), y + tw + 1); pdf.set_font("Helvetica", "", 7.5)
            pdf.cell(tw + 18, 4, latin(f"{lab} (similarity {sim:.2f})"))
        pdf.set_y(y + tw + 7)
    pdf.set_text_color(0, 0, 0)

    # care advice from the knowledge base
    if sections:
        pdf.ln(2); pdf.set_font("Helvetica", "B", 13); pdf.set_text_color(*BLUE)
        pdf.cell(0, 7, latin(f"About '{pred}': what it means and what to do"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)
        seen = []
        for label, c in sections:
            pdf.set_font("Helvetica", "B", 10); pdf.para(W, 5, latin(label))
            pdf.set_font("Helvetica", "", 9); pdf.para(W, 4.4, plain(c.text)); pdf.ln(1.5)
            seen += [s for s in c.sources if s not in seen]
        if seen:
            pdf.set_font("Helvetica", "B", 9); pdf.cell(0, 5, "Sources", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 8); pdf.set_text_color(*BLUE)
            for name, url in seen:
                pdf.para(W, 4, latin(f"{name}: {url}"), link=url, align="L")
            pdf.set_text_color(0, 0, 0)

    # how the model was tested
    if meta:
        pdf.ln(2); pdf.set_font("Helvetica", "B", 10); pdf.cell(0, 5, "How reliable is this model?", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 8.5)
        cal = meta.get("calibration", {})
        txt = (f"On {meta.get('n_test')} held-out test images, split by patient/scan so no near-copy was seen in training: "
               f"accuracy {meta.get('test_accuracy', 0):.1%}, cancer AUC {meta.get('test_cancer_auc', 0):.3f}, "
               f"sensitivity {meta.get('test_cancer_sensitivity', 0):.1%}, specificity {meta.get('test_cancer_specificity', 0):.1%} "
               f"at the default threshold.")
        if cal:
            txt += (f" The model answers {cal.get('test_coverage', 1):.0%} of test images; when it answers it is right "
                    f"{cal.get('test_accuracy_when_answering') or 0:.1%} of the time.")
        pdf.para(W, 4.2, latin(txt))
    return bytes(pdf.output())
