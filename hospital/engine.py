"""Loads the networks and turns images into one reading. The numbers are the same as in the first version of the app:
trust.decide / trust.decide_patient pick and calibrate them, this file only collects what the screens and the PDF need."""
import hashlib, json

import numpy as np
import streamlit as st
import torch

import rag
import trust
from common import BodyCrop, build_model, make_eval_tf
from config import MODELS
from gradcam import gradcam, overlay
from hospital.departments import kind, label
from hospital.imaging import predict

torch.set_num_threads(4)
KEEP = 5  # modules held in memory at once; the free Streamlit hosting has 2.7 GB


@st.cache_resource(show_spinner="Loading knowledge base…")
def knowledge_base():
    return rag.KnowledgeBase()


@st.cache_resource(show_spinner=False)
def intents():
    """Recognises what people want from the assistant when they word it freely."""
    from hospital.intents import Intents
    kb = knowledge_base()
    return Intents(kb.emb, medical_words=kb.vocab)


@st.cache_data
def model_card(key):
    """Classes, thresholds and test results of a module, without loading its networks."""
    return json.loads((MODELS / f"{key}.json").read_text())


@st.cache_resource(show_spinner="Loading model…", max_entries=KEEP)
def load(key):
    """[(model, transform), ...]. Several members = an ensemble whose probabilities are averaged."""
    meta = model_card(key); members = []
    for sp in meta.get("members") or [{"file": f"{key}.pt", "arch": "efficientnet_b0", "img": 224}]:
        m = build_model(len(meta["classes"]), arch=sp["arch"])
        m.load_state_dict(torch.load(MODELS / sp["file"], map_location="cpu"))
        members.append((m.eval(), make_eval_tf(sp["img"], sp.get("prep"))))
    return members


@st.cache_resource(show_spinner="Loading image check…")
def gate():
    try:
        return trust.Gate()
    except Exception:  # gate files missing: the app still works, without the check
        return None


@st.cache_resource(show_spinner=False)
def cases(key):
    try:
        return trust.Cases(key)
    except Exception:
        return None


@st.cache_data
def report(name):
    return trust.json_or_empty(name)


@st.cache_resource(show_spinner="Loading the second look…", max_entries=KEEP)
def zoom_reader(key):
    """Breast, kidney and lung CT, lung tissue: a second network that looks closer (lump.py)."""
    spec = model_card(key).get("zoom")
    if not spec:
        return None
    from lump import second_look
    return second_look(spec)


@st.cache_data(show_spinner=False, max_entries=600)
def read_image(key, digest, _img, tta, check):
    """Everything the networks say about one image: the wrong-image check, each member's probabilities and the second look.
    Cached by image content, so a click elsewhere in the app does not read a whole scan again."""
    g = gate() if check else None
    chk = g.check(_img) if g is not None else None
    if chk and (chk["unfamiliar"] or chk["module"] != key and chk["module_prob"] >= 0.8):
        return {"refused": chk}
    mp, seen, box = predict(load(key), _img, tta), None, None
    zoom = zoom_reader(key)
    if zoom is not None:
        seen, boxes = zoom.read([_img]); mp = zoom.blend(mp, seen[0]); seen = seen[0]
        box = boxes[0] if boxes else None
    return {"refused": None, "members": mp, "seen": seen, "box": box, "unusual": bool(chk and chk["unusual"])}


def look(key, img, tta, check):
    return read_image(key, hashlib.md5(img.tobytes()).hexdigest(), img, tta, check)


def heatmap(key, img, i, seen):
    """Picture, caption and the network it came from: a tumour map for lung and kidney CT, Grad-CAM for the rest."""
    zoom = zoom_reader(key); classes = model_card(key)["classes"]
    other = zoom.view(seen) if hasattr(zoom, "view") else None  # lung CT: the network that handled this display setting
    net, tf = other or load(key)[0]
    x = tf(img).unsqueeze(0)
    shown = np.array(tf.transforms[0](img) if isinstance(tf.transforms[0], BodyCrop) else img)  # the view the model saw
    if hasattr(net, "outline"):
        spot = zoom.spots(img, seen, net.outline(x)[0]) if hasattr(zoom, "spots") else net.outline(x)[0]
        return overlay(shown, spot), f"Where the AI sees tumour (strongest spot {float(spot.max()):.0%})", (net, tf)
    return overlay(shown, gradcam(net, x, i)), f"Where the AI looked for “{classes[i]}”", (net, tf)


def refusal(key, chk):
    """Why the wrong-image check turned an image down."""
    if chk["unfamiliar"]:
        return (f"**This doesn't look like a {kind(key)}.** It is unlike every image the AI was trained on, so any answer would be a guess. "
                "Upload the original scan or photo.")
    return (f"**This looks like a {kind(chk['module'])}, not a {kind(key)}** ({chk['module_prob']:.0%} sure). "
            f"Choose the test {label(chk['module'])} above.")


def _reading(key, probs, unsure, why, limit, **more):
    meta = model_card(key); classes = meta["classes"]; i = int(probs.argmax())
    return {"module": key, "classes": classes, "positive": meta["positive"], "probs": [float(x) for x in probs], "pred": classes[i],
            "confidence": float(probs[i]), "risk": float(sum(probs[classes.index(c)] for c in meta["positive"])), "limit": float(limit),
            "unsure": bool(unsure), "why": why, **more}


def similar(key, net, img):
    """The closest confirmed training images: [(thumbnail, class, similarity)]."""
    cs = cases(key); classes = model_card(key)["classes"]
    return [(t, classes[lab], float(sim)) for t, lab, sim in cs.nearest(trust.Cases.embed(*net, img))] if cs is not None else []


def read_one(key, name, img, *, tta=True, check=True, cam=True, limit=None, answers=None):
    """One image on its own. {"refused": ...} or (reading to keep as JSON, extras only for the screen)."""
    meta = model_card(key); limit = float(meta.get("threshold", 0.5)) if limit is None else limit
    res = look(key, img, tta, check)
    if res["refused"]:
        return {"refused": res["refused"]}, {}
    probs, unsure, why = trust.decide(res["members"], meta); alone = probs; note = ""; warn = []
    if answers is not None:
        probs = trust.with_answers(probs, answers, meta["questions"]); cut = meta["calibration"]["abstain_below"]
        unsure = bool(probs.max() < cut); why = f"confidence {probs.max():.0%} is below the {cut:.0%} cut-off" if unsure else ""
        note = f"Photo plus the patient's answers. The photo alone gave a cancer probability of {alone[1]:.1%}."
    out = _reading(key, probs, unsure, why, limit, note=note, n_images=1, rows=[])
    if answers is not None and alone[1] >= limit > out["risk"]:
        warn.append("**The photo alone looked suspicious**, and the answers lowered the result. Some skin cancers cause no symptoms, so a doctor "
                    "should still see this spot.")
    if res["unusual"]:
        warn.append("This image is the right kind, but it looks different from most training images (light, angle or zoom). The answer is less "
                    "reliable. A sharp close-up in good light works best.")
    if min(img.size) < 64:
        warn.append("This image is very small, so the answer is unreliable. Upload the original scan or photo.")
    i = int(probs.argmax()); cam_img, text, net = heatmap(key, img, i, res["seen"]) if cam else (None, "", load(key)[0])
    box, crop = res["box"], None
    if box is not None and out["pred"] != "Normal" and box[3] >= 0.5:
        cx, cy, r = box[0], box[1], 0.7 * box[2]
        crop = img.crop((max(0, round(cx - r)), max(0, round(cy - r)), min(img.width, round(cx + r)), min(img.height, round(cy + r))))
    out["warnings"] = warn
    return out, {"pictures": [{"name": name, "caption": text, "data": img, "map": cam_img}], "crop": crop, "similar": similar(key, net, img)}


def read_together(key, images, *, tta=True, check=True, cam=True, limit=None, progress=lambda done, total: None):
    """All images belong to one patient: one combined answer, the three most suspicious images and a row for every image."""
    meta = model_card(key); pat = report("patients.json")[key]; rule = pat["rule"]; classes = meta["classes"]
    pos = [classes.index(c) for c in meta["positive"]]; ct = "scan_from" in rule; reads = []
    for n, (_, img) in enumerate(images):
        reads.append(look(key, img, tta, check)); progress(n + 1, len(images))
    ok = [j for j, r in enumerate(reads) if not r["refused"]]
    rows = [{"Image": name, "AI answer": "Refused: wrong image type", "Confidence": None, "Cancer probability": None, "Used": "No"} for name, _ in images]
    if not ok:
        return {"refused": reads[0]["refused"]}, {}
    P = np.array([trust.decide(reads[j]["members"], meta)[0] for j in ok]); each = P[:, pos].sum(1)
    probs, unsure, why = trust.decide_patient(P, rule, pos) if len(ok) > 1 else trust.decide(reads[ok[0]]["members"], meta)
    few = ct and len(ok) < rule["scan_from"]; order = np.argsort(-each); warn = []
    limit = rule["alert"] if limit is None else limit  # its own level, chosen on validation patients; a moved slider wins
    if len(ok) < len(images):
        warn.append(f"{len(images) - len(ok)} of {len(images)} images don't look like a {kind(key)} and were left out.")
    if few:
        warn.append(f"**Only {len(ok)} slices.** In our tests 2 to 5 slices were no more accurate than one. Add more: {rule['scan_from']} to 20 slices "
                    "spread over the whole organ work best.")
    for j, q in zip(ok, P):
        rows[j] = {"Image": images[j][0], "AI answer": classes[int(q.argmax())], "Confidence": float(q.max()), "Cancer probability": float(q[pos].sum()),
                   "Used": "Yes"}
    t = pat["test"]["few" if few else "scan"]["together"]; proof = ""
    if t["cancer_found"] is not None and t["cancer_free_cleared"] is not None:
        proof = (f"On held-out patients, reading {'3 to 5 slices' if few else 'all images'} together found {t['cancer_found']:.0%} of {t['cancer']} "
                 f"{'sets' if few else 'patients'} with cancer and cleared {t['cancer_free_cleared']:.0%} of {t['cancer_free']} without.")
    out = _reading(key, probs, unsure, why, limit, n_images=len(ok), rows=rows, warnings=warn, proof=proof,
                   note=f"One answer from {len(ok)} images of the same patient. The first picture is the most suspicious one.")
    pictures, net = [], None
    for j in order[:3]:
        name, img = images[ok[j]]; top = pos[int(P[j][pos].argmax())] if out["risk"] >= limit else int(P[j].argmax())
        cam_img, text, n_ = heatmap(key, img, top, reads[ok[j]]["seen"]) if cam else (None, "", load(key)[0]); net = net or n_
        pictures.append({"name": name, "caption": f"{text}. Cancer probability of this image {each[j]:.0%}".lstrip(". "), "data": img, "map": cam_img})
    return out, {"pictures": pictures, "crop": None, "similar": similar(key, net, images[ok[order[0]]][1])}
