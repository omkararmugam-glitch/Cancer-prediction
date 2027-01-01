"""OncoVision: multi-organ cancer detection from medical images (research demo).

Run:  streamlit run app.py
"""
import hashlib, io, json
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from common import BodyCrop, build_model, make_eval_tf
from config import MODELS, MODULES, ROOT
from gradcam import gradcam, overlay
import rag
import report_pdf
import trust

st.set_page_config(page_title="OncoVision · Cancer detection", page_icon="🩺", layout="wide")
torch.set_num_threads(4)

BLUE, GRAY, RED = "#257de0", "#b8b8b8", "#ec4647"


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading knowledge base…")
def knowledge_base():
    return rag.KnowledgeBase()


@st.cache_resource(show_spinner="Loading model…")
def load(key):
    """Returns ([(model, transform), ...], meta). Several members = an ensemble whose probabilities are averaged."""
    meta = json.loads((MODELS / f"{key}.json").read_text())
    specs = meta.get("members") or [{"file": f"{key}.pt", "arch": "efficientnet_b0", "img": 224}]
    members = []
    for sp in specs:
        m = build_model(len(meta["classes"]), arch=sp["arch"])
        m.load_state_dict(torch.load(MODELS / sp["file"], map_location="cpu"))
        members.append((m.eval(), make_eval_tf(sp["img"], sp.get("prep"))))
    return members, meta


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


@st.cache_resource(show_spinner="Loading lump finder…")
def zoom_reader(key):
    """Breast only: finds the lump and judges it zoomed in (lump.py)."""
    spec = json.loads((MODELS / f"{key}.json").read_text()).get("zoom")
    if not spec:
        return None
    from lump import second_look
    return second_look(spec)


def available():
    return [k for k in MODULES if (MODELS / f"{k}.pt").exists() and (MODELS / f"{k}.json").exists()]


@torch.no_grad()
def predict(members, img, tta):
    """(n_members, n_classes) probabilities; the app averages and calibrates them with trust.decide."""
    probs = []
    for model, tf in members:
        x = tf(img).unsqueeze(0)
        p = model(x).softmax(1)
        if tta:  # average with a horizontally flipped copy
            p = (p + model(torch.flip(x, dims=[3])).softmax(1)) / 2
        probs.append(p[0])
    return torch.stack(probs).numpy()


@st.cache_data(show_spinner=False, max_entries=600)
def read_image(key, digest, _img, tta, check):
    """Everything the networks say about one image: the wrong-image check, each member's probabilities and the second look.
    Cached by image content, so a click elsewhere in the app does not read a whole scan again."""
    g = gate() if check else None
    chk = g.check(_img) if g is not None else None
    if chk and (chk["unfamiliar"] or chk["module"] != key and chk["module_prob"] >= 0.8):
        return {"refused": chk}
    mp, seen, box = predict(load(key)[0], _img, tta), None, None
    zoom = zoom_reader(key)
    if zoom is not None:
        seen, boxes = zoom.read([_img]); mp = zoom.blend(mp, seen[0]); seen = seen[0]
        box = boxes[0] if boxes else None
    return {"refused": None, "members": mp, "seen": seen, "box": box, "unusual": bool(chk and chk["unusual"])}


def heatmap(key, img, i, seen):
    """Picture, caption and the network it came from: a tumour map for lung and kidney CT, Grad-CAM for the rest."""
    zoom = zoom_reader(key); classes = load(key)[1]["classes"]
    other = zoom.view(seen) if hasattr(zoom, "view") else None  # lung CT: the network that handled this display setting
    net, tf = other or load(key)[0][0]
    x = tf(img).unsqueeze(0)
    shown = np.array(tf.transforms[0](img) if isinstance(tf.transforms[0], BodyCrop) else img)  # the view the model saw
    if hasattr(net, "outline"):
        spot = zoom.spots(img, seen, net.outline(x)[0]) if hasattr(zoom, "spots") else net.outline(x)[0]
        return overlay(shown, spot), f"Where the model sees tumour (strongest spot {float(spot.max()):.0%})", (net, tf)
    return overlay(shown, gradcam(net, x, i)), f"Grad-CAM for “{classes[i]}”", (net, tf)


# ---------------------------------------------------------------- charts
def prob_chart(classes, probs, pred):
    df = pd.DataFrame({"Class": classes, "Probability": probs, "Predicted": [c == pred for c in classes]})
    base = alt.Chart(df).encode(
        y=alt.Y("Class:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", grid=False), title=None),
        tooltip=[alt.Tooltip("Class:N"), alt.Tooltip("Probability:Q", format=".1%")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.condition("datum.Predicted", alt.value(BLUE), alt.value(GRAY)))
    text = base.mark_text(align="left", dx=4).encode(text=alt.Text("Probability:Q", format=".1%"))
    return (bars + text).properties(height=34 * len(classes) + 36)


def confusion_chart(classes, cm):
    rows = [{"Actual": a, "Predicted": p, "Count": cm[i][j], "Row %": cm[i][j] / max(1, sum(cm[i]))}
            for i, a in enumerate(classes) for j, p in enumerate(classes)]
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=classes, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Actual:N", sort=classes),
        tooltip=["Actual", "Predicted", "Count", alt.Tooltip("Row %:Q", format=".0%")],
    )
    heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("Row %:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), legend=None))
    text = base.mark_text(fontSize=14).encode(
        text="Count:Q", color=alt.condition("datum['Row %'] > 0.5", alt.value("white"), alt.value("#191919")))
    return (heat + text).properties(height=70 * len(classes))


def history_chart(hist):
    df = pd.DataFrame(hist); df = df.melt("epoch", [c for c in ("val_acc", "val_f1") if c in df], "Metric", "Score")
    df["Metric"] = df["Metric"].map({"val_acc": "Validation accuracy", "val_f1": "Validation macro-F1"})
    return alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, grid=False)),
        y=alt.Y("Score:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="%")),
        color=alt.Color("Metric:N", scale=alt.Scale(range=[BLUE, "#f47230"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Metric", "epoch", alt.Tooltip("Score:Q", format=".1%")],
    ).properties(height=260)


def line_chart(df, x, y, color, x_title, y_title, diagonal=False):
    base = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=40), strokeWidth=2).encode(
        x=alt.X(f"{x}:Q", title=x_title, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", grid=False)),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(zero=False), axis=alt.Axis(format="%")),
        color=alt.Color(f"{color}:N", scale=alt.Scale(range=[GRAY, BLUE]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[color, alt.Tooltip(f"{x}:Q", format=".0%"), alt.Tooltip(f"{y}:Q", format=".1%")])
    if diagonal:
        ref = alt.Chart(pd.DataFrame({"a": [0, 1], "b": [0, 1]})).mark_line(strokeDash=[4, 4], color="#999").encode(x="a:Q", y="b:Q")
        return (ref + base).properties(height=240)
    return base.properties(height=240)


def kind(m):
    """Name of the image type inside a sentence, e.g. "chest CT slice"."""
    return " ".join(w if w.isupper() else w.lower() for w in m["modality"].split())


def pct(v):
    return "–" if v is None else f"{v:.1%}"


def performance_extras():
    """Leakage report card, calibration, outside-hospital test and sanity checks for the active module."""
    leak, ext, aud = report("leakage.json").get(key), report("external.json").get(key), report("audits.json").get(key)
    if leak:
        st.divider(); st.subheader("🧪 Leakage report card")
        st.caption(f"{leak['images']} images form {leak['groups']} groups of near-copies (same scan, patient or tissue tile; "
                   f"normalised cross-correlation ≥ {leak['threshold_ncc']}"
                   + (", plus a published group list" if leak.get("published_groups") else "") +
                   "). The current model is trained and tested on a split where no group crosses sides.")
        old, clean = leak.get("old_model_on_old_test", {}), leak.get("old_model_on_clean_remnant", {})
        rows = [
            {"Evaluation": "Old random image split (what most papers report)", "Test images": old.get("n"),
             "Test images with a near-copy in training": pct(leak["old_test_sharing_group_with_train"]),
             "Accuracy": pct(old.get("accuracy")), "Macro F1": pct(old.get("macro_f1"))},
            {"Evaluation": "Old model, only its leak-free test images", "Test images": clean.get("n"),
             "Test images with a near-copy in training": "0%", "Accuracy": pct(clean.get("accuracy")), "Macro F1": pct(clean.get("macro_f1"))},
            {"Evaluation": "New model, group split (this app)", "Test images": meta["n_test"],
             "Test images with a near-copy in training": pct(leak["new_test_with_near_copy_in_train"]),
             "Accuracy": pct(meta["test_accuracy"]), "Macro F1": pct(meta["test_macro_f1"])},
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if clean.get("n", 99) < 30:
            st.caption(f"Only {clean.get('n')} old test images were leak-free, too few to score reliably.")
    if meta.get("test_by_source"):
        st.divider(); st.subheader("🏥 Scores per hospital / data source")
        st.caption("This module is trained on images from more than one source. Each row scores only that source's test images.")
        st.dataframe(pd.DataFrame([{"Source": k, "Test images": v["images"], "Accuracy": pct(v["accuracy"]),
                                    "Cancer AUC": "–" if v["cancer_auc"] is None else f"{v['cancer_auc']:.3f}",
                                    "Sensitivity": pct(v["sensitivity"]), "Specificity": pct(v["specificity"])}
                                   for k, v in meta["test_by_source"].items()]), hide_index=True, width="stretch")
    for fresh in (report("external_fresh.json").get(key), report("external_fresh2.json").get(key), report("external_fresh3.json").get(key),
                  report("external_fresh4.json").get(key), report("external_fresh5.json").get(key), report("external_fresh6.json").get(key)):
        if not fresh:
            continue
        st.divider(); st.subheader("🌍 Stress test: a hospital it has never seen")
        st.caption(f"[{fresh['dataset']}]({fresh['url']}), {fresh['images']} images. {fresh.get('note') or 'Never used for training or any choice.'} "
                   "A big drop means the model only works on images like its training data (same scanner, sequence, stain or camera).")
        c = st.columns(4)
        c[0].metric("Accuracy there", pct(fresh["accuracy"]), f"{fresh['accuracy'] - fresh['internal_test_accuracy']:+.1%} vs our test", delta_color="normal")
        c[1].metric("Cancer AUC", "–" if fresh.get("cancer_auc") is None else f"{fresh['cancer_auc']:.3f}")
        c[2].metric("Answers given", pct(fresh["answered"]))
        c[3].metric("Passed the wrong-image check", pct(fresh["gate_accepts"]))
        st.dataframe(pd.DataFrame([{"Class": k, "Images": v["images"], "Correct": pct(v["correct"])}
                                   for k, v in fresh["per_class"].items()]), hide_index=True, width="stretch")
    pat = report("patients.json").get(key)
    if pat and pat["test"]["scan"]["together"]["right_class"] is not None:
        st.divider(); st.subheader("👥 Several images of one patient")
        st.caption("Held-out test patients. “One image” scores each picture on its own; “together” gives one answer per patient with the "
                   "app's *These images are one patient* switch. The combining rule and its alert level were chosen on validation patients."
                   + (" Cancer-free CT scans are partly the tumour-free slices of patients whose tumour lies elsewhere in the scan, because the "
                      "hospital collections hold few healthy people." if key in ("lung", "kidney") else ""))
        names = {"scan": "Whole scan (6 slices or more)" if key in ("lung", "kidney") else "All images of the patient", "few": "3 to 5 slices"}
        st.dataframe(pd.DataFrame([{"Set": names[n], "Read": {"one_image": "One image", "together": "Together"}[w], "With cancer": v[w]["cancer"],
                                    "Cancer found": pct(v[w]["cancer_found"]), "Cancer-free": v[w]["cancer_free"],
                                    "Cancer-free cleared": pct(v[w]["cancer_free_cleared"]), "Cancer AUC": "–" if v[w]["auc"] is None else f"{v[w]['auc']:.3f}", "Right class": pct(v[w]["right_class"])}
                                   for n in names if n in pat["test"] for v in [pat["test"][n]] for w in ("one_image", "together")]),
                     hide_index=True, width="stretch")
    qs = meta.get("questions")
    if qs:
        st.divider(); st.subheader("🙋 Photo plus the patient's answers")
        st.caption("PAD-UFES phone photos (Brazil), held-out patients. Spots that were never biopsied were judged benign by a doctor's eye only, "
                   "so the biopsy-confirmed row is the stricter test.")
        st.dataframe(pd.DataFrame([{"Photos": {"all": "All", "biopsy_confirmed": "Biopsy-confirmed only"}[g], "Number": qs["test"][g]["patients_photos"],
                                    "Read": {"photo": "Photo alone", "photo_and_answers": "Photo + answers"}[w], "Accuracy": pct(qs["test"][g][w]["accuracy"]),
                                    "Cancer AUC": f"{qs['test'][g][w]['auc']:.3f}", "Cancer found": pct(qs["test"][g][w]["cancer_found"]),
                                    "Benign cleared": pct(qs["test"][g][w]["cancer_free_cleared"])}
                                   for g in ("all", "biopsy_confirmed") for w in ("photo", "photo_and_answers")]), hide_index=True, width="stretch")
    cal = meta.get("calibration")
    if cal:
        st.divider(); st.subheader("🎯 Calibration and “not sure” answers")
        c = st.columns(4)
        c[0].metric("Calibration error (ECE)", f"{cal['test_ece_after']:.3f}", f"{cal['test_ece_after'] - cal['test_ece_before']:+.3f} vs uncalibrated",
                    delta_color="inverse", help="Gap between stated confidence and actual accuracy on test images; lower is better.")
        c[1].metric("Brier score", f"{cal['test_brier_after']:.3f}", f"{cal['test_brier_after'] - cal['test_brier_before']:+.3f}", delta_color="inverse")
        c[2].metric("Answers given", pct(cal["test_coverage"]), help=f"Share of test images above the {cal['abstain_below']:.0%} confidence cut-off"
                    + (" with both networks agreeing" if cal.get("abstain_if_members_disagree") else ""))
        c[3].metric("Accuracy when answering", pct(cal["test_accuracy_when_answering"]), f"vs {meta['test_accuracy']:.1%} on all", delta_color="off")
        l, r = st.columns(2)
        rel = pd.DataFrame([{**d, "Model": "Before calibration"} for d in cal["reliability_before"]] +
                           [{**d, "Model": f"After (temperature {cal['temperature']:.2f})"} for d in cal["reliability_after"]])
        with l:
            st.markdown("**Reliability: stated confidence vs actual accuracy**")
            if len(rel):
                st.altair_chart(line_chart(rel, "confidence", "accuracy", "Model", "Stated confidence", "Actual accuracy", diagonal=True), width="stretch")
        rc = pd.DataFrame([d for d in cal["risk_coverage"] if d["accuracy"] is not None]).drop_duplicates("coverage")
        rc["Model"] = "Test images"
        with r:
            st.markdown("**Answer fewer, answer better**")
            if len(rc):
                st.altair_chart(line_chart(rc, "coverage", "accuracy", "Model", "Share of images answered", "Accuracy on answered images"), width="stretch")
        st.caption("Temperature, cut-off and alert threshold were chosen on validation or held-out images, never on this test set.")
    if ext:
        st.divider(); st.subheader("🏥 Outside-hospital test")
        if ext.get("leave_one_out"):
            st.markdown(f"**[{ext['dataset']}]({ext['url']})**, {ext['images']} images. {ext['note']} That earlier model had never "
                        "seen this hospital, so this is how a single-hospital model fares elsewhere. The current model now "
                        "learns from both sources; see the per-source scores above.")
        else:
            st.markdown(f"Scored on **[{ext['dataset']}]({ext['url']})**, a collection the model never saw: {ext['images']} images "
                        f"after removing {ext['removed_as_near_copies_of_ours']} near-copies of our own data.")
        c = st.columns(4)
        c[0].metric("Cancer AUC, outside", f"{ext['cancer_auc']:.3f}", f"{ext['cancer_auc'] - ext['internal_cancer_auc']:+.3f} vs its home test set", delta_color="normal")
        c[1].metric("Sensitivity", pct(ext["sensitivity"]))
        c[2].metric("Specificity", pct(ext["specificity"]))
        c[3].metric("Alert threshold", f"{ext['threshold']:.2f}")
        st.caption("A drop here is normal: scanners, settings and patients differ between hospitals. Most published "
                   "papers on these datasets never report it.")
    if aud:
        st.divider(); st.subheader("🔎 Sanity checks")
        sc, gc = aud["shortcut"], aud["gradcam"]
        msg = (f"**Shortcut probe:** a simple model that sees only 20 image statistics (size, brightness, colour, file type), "
               f"never the anatomy, reaches {sc['probe_balanced_accuracy']:.0%} balanced accuracy (chance {sc['chance']:.0%}, our CNN "
               f"{sc['model_balanced_accuracy']:.0%}). Strongest clues: {', '.join(sc['top_features'])}.")
        (st.warning if sc["probe_balanced_accuracy"] - sc["chance"] > 0.5 * (sc["model_balanced_accuracy"] - sc["chance"]) else st.info)(msg)
        if gc.get("randomisation_rank_correlation") is not None:
            rho = gc["randomisation_rank_correlation"]
            (st.info if rho < 0.5 else st.warning)(
                f"**Grad-CAM randomisation test:** after scrambling the network's last layers the heatmaps keep a rank correlation of "
                f"{rho:.2f} with the real ones ({'they depend on what the network learned' if rho < 0.5 else 'too similar: treat the heatmaps with caution'}).")
        if gc.get("lung_focus_score") is not None:
            st.info(f"**Lung focus score:** {gc['lung_focus_score']:.0%} of the Grad-CAM heat falls inside the lungs, which cover "
                    f"{gc['lung_area_share']:.0%} of the image ({gc['lung_masks_found']} test slices).")


# ---------------------------------------------------------------- sidebar
ready = available()
st.sidebar.title("🩺 OncoVision")
st.sidebar.caption("Deep-learning cancer screening from medical images")
if not ready:
    st.error("No trained models found in `models/`. Run `python train.py <module>` first.")
    st.stop()
key = st.sidebar.radio("Detection module", ready, format_func=lambda k: f"{MODULES[k]['icon']}  {MODULES[k]['title']}")
mod = MODULES[key]
members, meta = load(key)
classes, positive = meta["classes"], meta["positive"]

st.sidebar.divider()
show_cam = st.sidebar.toggle("Grad-CAM heatmap", value=True, help="Highlights the regions that most influenced the prediction.")
tta = st.sidebar.toggle("Test-time augmentation", value=True, help="Averages predictions over the image and its mirror.")
check_input = st.sidebar.toggle("Wrong-image check", value=True,
                                help="Refuses images that don't look like this module's training images "
                                     "(for example a selfie in the brain MRI module) and suggests the right module.")
thresh = st.sidebar.slider("Cancer alert threshold", 0.05, 0.95, float(meta.get("threshold", 0.5)), 0.05,
                           key=f"thr_{key}",
                           help="Flag the image when the summed probability of the cancer classes reaches this value. "
                                "Lower = more sensitive, more false alarms.")
st.sidebar.divider()
st.sidebar.markdown("**🩺 AI health assistant**")
engines = list(rag.ENGINES)
engine = st.sidebar.selectbox("Answer engine", engines, index=engines.index(rag.default_engine()),
                              help="The free knowledge-base mode needs nothing. Gemini and Groq give free API keys; "
                                   "Ollama runs a model on your own computer. See the README for setup.")
provider, key_env, needs_key = rag.ENGINES[engine]
llm_key = None
if needs_key:
    typed = st.sidebar.text_input(f"{engine.split(' (')[0]} API key", type="password",
                                  help=f"Or set {key_env} in Streamlit secrets. Kept only for this browser session.")
    llm_key = typed or rag.secret(key_env)
    if not llm_key:
        st.sidebar.caption("Add a key to turn this on. Until then answers come from the knowledge base.")
use_llm = provider == "ollama" or (provider != "kb" and bool(llm_key))
st.sidebar.caption(f"✨ AI answers via {engine.split(' (')[0]}" if use_llm else
                   "📚 Free mode: answers quote the curated knowledge base")
st.sidebar.divider()
st.sidebar.warning("**Research demo, not a medical device.** Results must not be used for diagnosis. "
                   "Always consult a qualified clinician.", icon="⚠️")

# ---------------------------------------------------------------- main
st.title(f"{mod['icon']} {mod['title']}")
st.caption(mod["about"])
tab_an, tab_chat, tab_perf, tab_about = st.tabs(["🔍 Analyze", "💬 Ask the assistant", "📊 Model performance", "ℹ️ About"])
kb = knowledge_base()


def show_explanation(pred, n, prob, unsure=False):
    """RAG panel under a prediction: causes, care, next steps and specialist, with sources."""
    sections = kb.explain(key, pred)
    used = [(c, 1.0) for _, c in sections]
    with st.expander(f"🩺 About “{pred}”: why it happens, what to do, who to consult", expanded=(n == 0)):
        if use_llm and st.button(f"✨ Personalised explanation ({engine.split(' (')[0]})", key=f"llm_{key}_{n}"):
            q = (f"The image was classified as '{pred}' ({prob:.0%} calibrated confidence"
                 f"{'; the model flagged itself as NOT SURE, so stress that this needs expert review' if unsure else ''}) "
                 f"by the {mod['title']} model. "
                 "Explain what this means, why it happens, recommendations and next steps, how to take care, "
                 "and which specialist to consult.")
            with st.spinner("Writing explanation…"):
                try:
                    ans = rag.generate(engine, q, used, f"{mod['title']}: {pred}", key=llm_key)
                    st.markdown(ans)
                    support_note(ans, used, q)
                except Exception as e:
                    st.warning(f"{rag.why_failed(e)} The knowledge base is shown below.")
        for label, c in sections:
            st.markdown(f"**{label}**")
            st.markdown(c.text)
        st.caption("Sources: " + " · ".join(f"[{n_}]({u})" for n_, u in sections[0][1].sources) if sections else "")
        if sections:
            rv = sections[0][1].reviewed
            st.caption(f"Medical review: checked by {rv}." if rv else
                       "Medical review: written from the sources above and checked against them, but not yet signed off by a doctor.")
        st.info(rag.DISCLAIMER, icon="ℹ️")

def support_note(answer, hits, asked=""):
    """Under an LLM answer: how much of it the cited passages back up (rag.check_answer)."""
    chk = rag.check_answer(answer, hits, kb.emb, context=asked)
    weak = [x for x, ok in chk["sentences"] if not ok]
    if chk["bad_citations"]:
        weak.append(f"cites passage(s) {chk['bad_citations']} that were not given to it")
    if weak:
        with st.expander(f"⚠️ {len(weak)} statement(s) not found in the sources: check these"):
            for w in weak:
                st.markdown(f"- {w}")
    elif chk["sentences"]:
        st.caption(f"✅ All {len(chk['sentences'])} statements are backed by the cited sources.")


MAX_SIDE = 1600  # larger images are shrunk: the model sees 224 px anyway and display stays fast


def to_rgb(img):
    """Any PIL image (phone photo, 16-bit, palette, CMYK, transparent) -> upright 8-bit RGB."""
    img = ImageOps.exif_transpose(img)  # phone photos are often stored sideways
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):  # 16/32-bit scans: rescale instead of clipping
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = np.percentile(arr, (0.5, 99.5))
        img = Image.fromarray((np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))  # transparent areas become black, like a scan background
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def read_dicom(data):
    """DICOM scan -> RGB image: middle frame of multi-frame files, VOI/window applied, MONOCHROME1 inverted."""
    import pydicom
    from pydicom.pixels import apply_voi_lut

    ds = pydicom.dcmread(io.BytesIO(data))
    arr = ds.pixel_array
    frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    if frames > 1:
        arr = arr[frames // 2]
    if getattr(ds, "SamplesPerPixel", 1) == 1:
        try:
            arr = apply_voi_lut(arr, ds)
        except Exception:
            pass
    arr = arr.astype(np.float32)
    arr = (arr - arr.min()) / max(1e-6, float(arr.max() - arr.min())) * 255
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = 255 - arr  # MONOCHROME1 stores bright as low values
    return to_rgb(Image.fromarray(arr.astype(np.uint8)))


def read_upload(f):
    """Open an uploaded image or DICOM file; raises ValueError with a readable message."""
    data = f.getvalue()
    if not data:
        raise ValueError("the file is empty")
    if f.name.lower().endswith(".dcm") or data[128:132] == b"DICM":
        try:
            return read_dicom(data)
        except Exception as e:
            raise ValueError(f"not a readable DICOM image ({e})") from e
    try:
        return to_rgb(Image.open(io.BytesIO(data)))
    except Exception as e:
        raise ValueError("not a supported image, or the file is damaged") from e


def refusal(chk):
    """(icon, text) when the wrong-image check turns an image down."""
    other = MODULES[chk["module"]]
    if chk["unfamiliar"]:
        return "🚫", (f"**This doesn't look like a {kind(mod)}.** It is unlike every image the models were trained on, so any "
                      "answer would be a guess. Please upload the original scan or photo.")
    return "🔀", (f"**This looks like a {kind(other)}, not a {kind(mod)}** ({chk['module_prob']:.0%} sure). "
                  f"Switch to {other['icon']} *{other['title']}* in the sidebar.")


def verdict(probs, risk, limit, unsure, why):
    """The coloured alert, the predicted class and the probability chart."""
    i = int(probs.argmax()); pred = classes[i]
    if risk >= limit:
        st.error(f"**Suspicious for cancer** — {risk:.1%} combined probability of {', '.join(positive)}", icon="⚠️")
    else:
        st.success(f"**Not flagged** — cancer probability {risk:.1%}", icon="✅")
    if unsure:
        st.metric("Predicted class", "Not sure", f"leaning {pred}, {probs[i]:.1%}", delta_color="off")
        st.warning(f"**The model is not sure** because {why}. Answering only above this cut-off "
                   "makes far fewer mistakes on held-out images. Treat this as needing expert review.", icon="🤔")
    else:
        st.metric("Predicted class", pred, f"{probs[i]:.1%} confidence (calibrated)", delta_color="off")
    st.altair_chart(prob_chart(classes, probs, pred), width="stretch")


def similar_cases(net, img):
    cs = cases(key)
    if cs is None:
        return []
    near = cs.nearest(trust.Cases.embed(*net, img))
    with st.expander("🗂️ Most similar training cases", expanded=False):
        for col, (thumb, lab, sim) in zip(st.columns(len(near)), near):
            col.image(thumb, caption=f"{classes[lab]} · similarity {sim:.2f}", width="stretch")
        st.caption("⚠️ Almost identical to a training image: the model may simply recognise it, so its answer here says little."
                   if near and near[0][2] >= 0.98 else
                   "Confirmed training images that the model considers closest to this one, with their true labels.")
    return near


def finish(n, name, img, cam_img, near, probs, risk, limit, unsure, why, note=None):
    """Explanation, PDF report and the memory used by the assistant tab."""
    i = int(probs.argmax()); pred = classes[i]
    show_explanation(pred, n, probs[i], unsure)
    try:
        pdf = report_pdf.build(
            module_title=mod["title"], modality=mod["modality"], image_name=name, image=img, cam=cam_img,
            classes=classes, probs=[float(x) for x in probs], pred=pred, unsure=unsure, why=why, risk=risk,
            threshold=limit, positive=positive, sections=kb.explain(key, pred),
            cases=[(t, classes[lab], sim) for t, lab, sim in near], meta=meta, note=note)
        st.download_button("📄 Download PDF report", pdf, file_name=f"oncovision_{key}_{n + 1}.pdf",
                           mime="application/pdf", key=f"pdf_{key}_{n}_{name}")
    except Exception as e:  # never let the report break the analysis itself
        st.caption(f"PDF report unavailable ({type(e).__name__}).")
    st.session_state[f"last_pred_{key}"] = pred
    st.session_state[f"last_detail_{key}"] = f"{pred} ({probs[i]:.0%} calibrated confidence{'; the model is NOT SURE' if unsure else ''})"


def ask_patient(spec):
    """Skin: optional questions. Returns the answers, or None when the person leaves them out."""
    with st.expander("🙋 Optional: answer a few questions about the spot (phone or close-up photos)"):
        st.caption("Tested on phone photos only. Leave this off for dermoscope images, or if you don't know the answers.")
        if not st.toggle("Use my answers", key=f"ask_{key}"):
            return None
        cols = st.columns(3); out = {}
        for j, (q, text) in enumerate(spec["ask"].items()):
            out[q] = cols[j % 3].checkbox(f"It {text}", key=f"q_{key}_{q}")
        cols = st.columns(2)
        out["age"] = cols[0].number_input("Age (optional)", 0, 120, None, key=f"q_{key}_age")
        site = cols[1].selectbox("Where is it? (optional)", ["Not given"] + [g.capitalize() for g in spec["site"]], key=f"q_{key}_site")
        out["site"] = None if site == "Not given" else site.upper()
    return out


def show_one(name, img, n, answers):
    """One image on its own. Returns its row of the batch table."""
    st.divider(); st.markdown(f"#### {name}")
    res = read_image(key, hashlib.md5(img.tobytes()).hexdigest(), img, tta, check_input)
    if res["refused"]:
        a, b = st.columns([1, 2.2]); a.image(img, caption="Input", width="stretch")
        icon, text = refusal(res["refused"]); b.error(text, icon=icon)
        b.caption("You can turn this check off in the sidebar (Wrong-image check) if you are sure the image is right.")
        return {"Image": name, "Prediction": "Refused: wrong image type", "Confidence": None, "Cancer probability": None, "Flag": "🚫 Not analysed"}
    probs, unsure, why = trust.decide(res["members"], meta); alone = probs; note = None
    if answers is not None:
        probs = trust.with_answers(probs, answers, meta["questions"]); cut = meta["calibration"]["abstain_below"]
        unsure = bool(probs.max() < cut); why = f"confidence {probs.max():.0%} is below the {cut:.0%} cut-off" if unsure else ""
        note = f"Photo plus the patient's answers. The photo alone gave a cancer probability of {alone[1]:.1%}."
    i = int(probs.argmax()); pred = classes[i]; risk = float(sum(probs[classes.index(c)] for c in positive))
    a, b, c = st.columns([1, 1, 1.2]); a.image(img, caption="Input", width="stretch")
    cam_img, text, net = heatmap(key, img, i, res["seen"]) if show_cam else (None, "", members[0])
    if show_cam:
        b.image(cam_img, caption=text, width="stretch")
    box = res["box"]
    if box is not None and pred != "Normal" and box[3] >= 0.5:
        cx, cy, r = box[0], box[1], 0.7 * box[2]
        b.image(img.crop((max(0, round(cx - r)), max(0, round(cy - r)), min(img.width, round(cx + r)), min(img.height, round(cy + r)))),
                caption="Lump the model found and zoomed in on. If this is the wrong spot, don't trust the answer.", width="stretch")
    with c:
        verdict(probs, risk, thresh, unsure, why)
        if note:
            st.caption(note)
            if alone[1] >= thresh > risk:
                st.warning("**The photo alone looked suspicious**, and the answers lowered the result. Some skin cancers cause no symptoms, "
                           "so still show this spot to a doctor.", icon="👩‍⚕️")
        if res["unusual"]:
            st.warning("This image is the right kind, but it looks different from most training images (light, angle or zoom). "
                       "The answer is less reliable. A sharp close-up in good light works best.", icon="📷")
        if min(img.size) < 64:
            st.warning("This image is very small, so the prediction is unreliable. Upload the original scan or photo.", icon="🔍")
    finish(n, name, img, cam_img, similar_cases(net, img), probs, risk, thresh, unsure, why, note)
    return {"Image": name, "Prediction": f"Not sure (leaning {pred})" if unsure else pred, "Confidence": probs[i], "Cancer probability": risk,
            "Flag": "⚠️ Suspicious" if risk >= thresh else "✅ Not flagged"}


def show_patient(images, pat):
    """All images belong to one patient: one combined answer, the slices behind it, and a table of every image."""
    rule, ct = pat["rule"], "scan_from" in pat["rule"]; pos = [classes.index(c) for c in positive]
    bar = st.progress(0.0, text="Reading the images…"); reads = []
    for n, (name, img) in enumerate(images):
        reads.append(read_image(key, hashlib.md5(img.tobytes()).hexdigest(), img, tta, check_input))
        bar.progress((n + 1) / len(images), text=f"Reading the images… {n + 1} of {len(images)}")
    bar.empty()
    ok = [j for j, r in enumerate(reads) if not r["refused"]]
    rows = [{"Image": name, "Prediction": "Refused: wrong image type", "Confidence": None, "Cancer probability": None, "Used": "🚫 Left out"} for name, _ in images]
    if len(ok) < len(images):
        st.warning(f"{len(images) - len(ok)} of {len(images)} images don't look like a {kind(mod)} and were left out.", icon="🚫")
    if not ok:
        st.error(refusal(reads[0]["refused"])[1], icon="🚫"); return
    P = np.array([trust.decide(reads[j]["members"], meta)[0] for j in ok]); each = P[:, pos].sum(1)
    probs, unsure, why = trust.decide_patient(P, rule, pos) if len(ok) > 1 else trust.decide(reads[ok[0]]["members"], meta)
    risk = float(probs[pos].sum()); order = np.argsort(-each); few = ct and len(ok) < rule["scan_from"]
    limit = thresh if thresh != float(meta.get("threshold", 0.5)) else rule["alert"]  # its own level, chosen on validation patients; a moved slider wins
    st.divider(); st.markdown(f"#### One answer from {len(ok)} images")
    if few:
        st.warning(f"**Only {len(ok)} slices.** In our tests 2 to 5 slices were no more accurate than one. Add more: {rule['scan_from']} to 20 slices "
                   "spread over the whole organ work best.", icon="➕")
    a, b = st.columns([2, 1.2]); cams = {}
    with a:
        st.markdown("**Most suspicious images**" if risk >= limit else "**Images closest to suspicious**")
        for col, j in zip(st.columns(min(3, len(ok))), order[:3]):
            name, img = images[ok[j]]; top = pos[int(P[j][pos].argmax())] if risk >= limit else int(P[j].argmax())
            cams[j] = heatmap(key, img, top, reads[ok[j]]["seen"]) if show_cam else (None, "", members[0])
            col.image(cams[j][0] if show_cam else img, caption=f"{name}: cancer probability {each[j]:.0%}", width="stretch")
        t = pat["test"]["few" if few else "scan"]["together"]
        if t["cancer_found"] is not None and t["cancer_free_cleared"] is not None:
            st.caption(f"How good is this? On held-out patients, reading {'3 to 5 slices' if few else 'all images'} together found {t['cancer_found']:.0%} of "
                       f"{t['cancer']} {'sets' if few else 'patients'} with cancer and cleared {t['cancer_free_cleared']:.0%} of {t['cancer_free']} without.")
    with b:
        verdict(probs, risk, limit, unsure, why)
    for j, q in zip(ok, P):
        rows[j] = {"Image": images[j][0], "Prediction": classes[int(q.argmax())], "Confidence": float(q.max()), "Cancer probability": float(q[pos].sum()), "Used": "✅"}
    with st.expander(f"📋 Every image on its own ({len(images)})"):
        table(rows, f"{key}_one_patient.csv")
    name, img = images[ok[order[0]]]; cam_img, _, net = cams[order[0]]
    finish(0, f"{len(ok)} images of one patient; shown: {name}", img, cam_img, similar_cases(net, img), probs, risk, limit, unsure, why,
           f"One answer from {len(ok)} images of the same patient. The picture shown is the most suspicious one.")


def table(rows, filename):
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width="stretch", column_config={  # refused images have no scores
        "Confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
        "Cancer probability": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
    st.download_button("Download CSV", df.to_csv(index=False), filename, "text/csv")


with tab_an:
    st.subheader("📤 Upload an image")
    sample_patients = sorted(p for p in (ROOT / "samples" / "patients").glob(f"{key}_*") if p.is_dir())
    source = st.radio("Image source", ["Upload files", "Camera", "Sample image"] + ["Sample patient"] * bool(sample_patients), horizontal=True,
                      key=f"src_{key}", label_visibility="collapsed")
    images, together = [], False; pat = report("patients.json").get(key)
    if source == "Upload files":
        files = st.file_uploader(
            f"Drag and drop one or more {kind(mod)} images (JPG, PNG, BMP, TIFF or DICOM)",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp", "dcm"],
            accept_multiple_files=True, key=f"up_{key}")
        for f in files or []:
            try:
                images.append((f.name, read_upload(f)))
            except Exception as e:  # unreadable or corrupt file
                st.error(f"Could not read **{f.name}**: {e}.")
        if pat:
            what = {"skin": "photos of one spot", "oral": "photos of one spot"}.get(key, "images of one patient")
            together = st.toggle(f"👥 These are all {what}", key=f"one_{key}",
                                 help="Gives one answer from all the images together instead of one answer per image. "
                                      "Don't use it for images of different people.")
            if together and len(images) < 2:
                st.caption("Add at least two images to read them together." if key not in ("lung", "kidney") else
                           "Add the slices of the scan: 6 to 20, spread over the whole organ.")
            elif not images:
                st.caption("A tumour shows on a few slices only. For a CT scan, upload 6 to 20 slices and switch this on: one answer for the whole "
                           "scan is clearly more reliable than one slice." if key in ("lung", "kidney") else
                           "Have several images? Switch this on to get one combined answer.")
    elif source == "Camera":
        shot = st.camera_input("Take a photo", key=f"cam_{key}")
        if shot:
            images.append(("camera photo", to_rgb(Image.open(shot))))
    elif source == "Sample patient":
        pick = st.selectbox("Held-out test patient (never seen in training)", [p.name.split("_", 1)[1].replace("_", " ") for p in sample_patients], key=f"sp_{key}")
        folder = next(p for p in sample_patients if p.name == f"{key}_{pick.replace(' ', '_')}"); together = True
        images = [(f.name, Image.open(f).convert("RGB")) for f in sorted(folder.iterdir())]
    else:
        samples = sorted((ROOT / "samples" / key).glob("*"))
        pick = st.selectbox("Held-out test image (never seen in training)", [p.name for p in samples], key=f"s_{key}")
        if pick:
            images.append((f"sample: {pick}", Image.open(ROOT / "samples" / key / pick).convert("RGB")))
    if not images:
        st.info(f"Upload a {kind(mod)} to get a prediction. The model expects the same kind of image it was trained on.")
    answers = ask_patient(meta["questions"]) if images and meta.get("questions") and not (together and len(images) > 1) else None

    if together and pat and len(images) > 1:
        show_patient(images, pat)
    else:
        summary = [show_one(name, img, n, answers) for n, (name, img) in enumerate(images)]
        if len(summary) > 1:
            st.divider(); st.subheader("Batch summary"); table(summary, f"{key}_predictions.csv")

with tab_chat:
    last = st.session_state.get(f"last_pred_{key}")
    st.caption(f"Ask about causes, symptoms, care, prevention or which doctor to see for **{mod['title'].lower()}**. "
               + (f"Latest prediction in this module: **{last}**." if last else "Analyze an image first to get answers about your result.")
               + " Answers come only from the curated knowledge base, with sources.")
    hist_key = f"chat_{key}"
    history = st.session_state.setdefault(hist_key, [])
    if not history:
        cols = st.columns(3)
        for col, q in zip(cols, ["Why does this happen?", "How should I take care?", "Which doctor should I consult?"]):
            if col.button(q, key=f"sugg_{key}_{q}"):
                st.session_state[f"pending_{key}"] = q
    for m_ in history:
        with st.chat_message(m_["role"]):
            st.markdown(m_["content"])
            if m_.get("sources"):
                with st.expander("Sources"):
                    st.markdown(m_["sources"])
    question = st.chat_input("Ask a question…", key=f"ci_{key}") or st.session_state.pop(f"pending_{key}", None)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        hits = (kb.context if use_llm else kb.search)(question, key, last)  # an AI engine reads the whole module, best passages first
        with st.chat_message("assistant"):
            answer = None if last else kb.ask_which(question, key); hits = [] if answer else hits
            if use_llm and hits:
                with st.spinner("Thinking… free AI tiers can take up to a minute."):
                    try:
                        detail = st.session_state.get(f"last_detail_{key}", last)
                        answer = rag.generate(engine, question, hits, f"{mod['title']}: {detail}" if last else None,
                                              history, llm_key)
                    except Exception as e:
                        st.warning(f"{rag.why_failed(e)} Answering from the knowledge base.")
            distress = bool(rag.DISTRESS.search(question)); llm_answered = answer is not None and bool(hits) and not distress
            if answer is None:
                hits = kb.search(question, key, last); answer = rag.generate("", question, hits)
            st.markdown(answer)
            if llm_answered:
                support_note(answer, hits, question)
            src = "" if distress else rag.sources_md(hits, answer)
            if src:
                with st.expander("Sources", expanded=False):
                    st.markdown(src)
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer, "sources": src}]
    if history and st.button("Clear chat", key=f"clr_{key}"):
        st.session_state[hist_key] = []
        st.rerun()

with tab_perf:
    arch_name = {"efficientnet_b0": "EfficientNet-B0", "efficientnet_b2": "EfficientNet-B2"}
    model_desc = " + ".join(arch_name.get(m["arch"], m["arch"]) for m in meta.get("members", [{"arch": "efficientnet_b0"}]))
    st.caption(f"{model_desc}{' ensemble' if len(meta.get('members', [])) > 1 else ''} fine-tuned from ImageNet. "
               f"Default cancer alert threshold {meta.get('threshold', 0.5):.2f} (chosen on validation images). Trained on {meta['n_train']} images, "
               f"model selected on {meta['n_val']}, scored once on {meta['n_test']} held-out test images. "
               "Split by patient/scan group, so no near-copy of a test image was seen in training.")
    ci = meta.get("test_ci") or {}
    m = st.columns(5)
    m[0].metric("Test accuracy", f"{meta['test_accuracy']:.1%}",
                help=(f"95% interval {ci['accuracy_95ci'][0]:.0%}–{ci['accuracy_95ci'][1]:.0%} from resampling the "
                      f"{ci['test_groups']} test groups." if ci.get("accuracy_95ci") else None))
    m[1].metric("Macro F1", f"{meta['test_macro_f1']:.1%}")
    m[2].metric("Cancer AUC", f"{meta['test_cancer_auc']:.3f}")
    m[3].metric("Sensitivity", f"{meta['test_cancer_sensitivity']:.1%}", help="Share of cancer images flagged at the default alert threshold.")
    m[4].metric("Specificity", f"{meta['test_cancer_specificity']:.1%}", help="Share of non-cancer images not flagged at the default alert threshold.")
    l, r = st.columns(2)
    with l:
        st.markdown("**Confusion matrix (test set)**")
        st.altair_chart(confusion_chart(classes, meta["confusion_matrix"]), width="stretch")
    with r:
        st.markdown("**Training curve**")
        st.altair_chart(history_chart(meta["history"]), width="stretch")
    rep = pd.DataFrame(meta["report"]).T.loc[classes, ["precision", "recall", "f1-score", "support"]]
    st.markdown("**Per-class report**")
    st.dataframe(rep.style.format({"precision": "{:.1%}", "recall": "{:.1%}", "f1-score": "{:.1%}", "support": "{:.0f}"}),
                 width="stretch")
    performance_extras()

with tab_about:
    st.markdown(f"""
**Classes:** {', '.join(classes)}  ·  **Counted as cancer:** {', '.join(positive)}

**Data source:** {mod['source']}

**How it works**
1. A wrong-image check (a frozen ImageNet EfficientNet-B0 plus a distance test) refuses images unlike any training image and points to the right module.
2. The image is resized and normalised; one or more EfficientNet networks output a probability per class. Breast, kidney and lung CT also get a second look: the lump, each kidney or each lung is cut out and judged at full detail. Lung tissue gets a second opinion from a pathology network.
3. With several images of one patient, the app can give one combined answer: it looks at the most suspicious slices and at the scan as a whole.
4. The probabilities are calibrated with temperature scaling, so "80% confident" means right about 80% of the time on validation images.
5. When confidence is below a cut-off chosen on validation images, or the networks of a module disagree, the app says **not sure** instead of guessing.
6. The cancer classes are summed into a *cancer probability* and compared with the alert threshold.
7. A heatmap shows where the network looked, and the closest confirmed training cases are shown for comparison.

**How it was tested**
- Images were grouped into near-copies (same scan, patient or tissue tile) and split 80/10/10 **by group**, so no
  patient or tile is in both training and test. Most published papers on these datasets split image by image,
  which lets near-copies leak into the test set and inflates scores; the *Model performance* tab shows both numbers.
- Every choice (model, temperature, thresholds, cut-offs) was made on validation images (for breast, also on two hospitals held out of training), never on the test set.
- Where a free outside dataset exists (brain MRI, lung CT), the model was also scored on it.

**Limitations**
- Public datasets are small and come from a few hospitals; accuracy on other scanners or populations will be lower,
  as the outside-hospital tests show.
- The group split is built from image similarity because the datasets have no patient IDs, so a few same-patient
  images may still cross the split.
- On lung CT and skin, simple image statistics (file size, brightness, colour) already predict the class well: the
  datasets contain shortcuts that a CNN can also exploit. See *Sanity checks* in the performance tab.
- The second network for lung tissue (Kaiko ViT-S/8 by Kaiko.ai) is licensed for non-commercial use only.
- Small test sets (breast, oral) make single scores swing widely; see the confidence intervals and the
  5-fold cross-validation in the README.
""")
