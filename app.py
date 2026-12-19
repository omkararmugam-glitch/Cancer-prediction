"""OncoVision: multi-organ cancer detection from medical images (research demo).

Run:  streamlit run app.py
"""
import io, json
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from common import build_model, make_eval_tf
from config import MODELS, MODULES, ROOT
from gradcam import gradcam, overlay
import rag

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
        members.append((m.eval(), make_eval_tf(sp["img"])))
    return members, meta


def available():
    return [k for k in MODULES if (MODELS / f"{k}.pt").exists() and (MODELS / f"{k}.json").exists()]


@torch.no_grad()
def predict(members, img, tta):
    probs = []
    for model, tf in members:
        x = tf(img).unsqueeze(0)
        p = model(x).softmax(1)
        if tta:  # average with a horizontally flipped copy
            p = (p + model(torch.flip(x, dims=[3])).softmax(1)) / 2
        probs.append(p[0])
    return torch.stack(probs).mean(0).numpy()


# ---------------------------------------------------------------- charts
def prob_chart(classes, probs, pred):
    df = pd.DataFrame({"Class": classes, "Probability": probs, "Predicted": [c == pred for c in classes]})
    base = alt.Chart(df).encode(
        y=alt.Y("Class:N", sort="-x", title=None),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", grid=False), title=None),
        tooltip=[alt.Tooltip("Class:N"), alt.Tooltip("Probability:Q", format=".1%")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.condition("datum.Predicted", alt.value(BLUE), alt.value(GRAY)))
    text = base.mark_text(align="left", dx=4).encode(text=alt.Text("Probability:Q", format=".1%"))
    return (bars + text).properties(height=34 * len(classes))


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
    df = pd.DataFrame(hist).melt("epoch", ["val_acc", "val_f1"], "Metric", "Score")
    df["Metric"] = df["Metric"].map({"val_acc": "Validation accuracy", "val_f1": "Validation macro-F1"})
    return alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, grid=False)),
        y=alt.Y("Score:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="%")),
        color=alt.Color("Metric:N", scale=alt.Scale(range=[BLUE, "#f47230"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Metric", "epoch", alt.Tooltip("Score:Q", format=".1%")],
    ).properties(height=260)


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


def show_explanation(pred, n, prob):
    """RAG panel under a prediction: causes, care, next steps and specialist, with sources."""
    sections = kb.explain(key, pred)
    used = [(c, 1.0) for _, c in sections]
    with st.expander(f"🩺 About “{pred}”: why it happens, what to do, who to consult", expanded=(n == 0)):
        if use_llm and st.button(f"✨ Personalised explanation ({engine.split(' (')[0]})", key=f"llm_{key}_{n}"):
            q = (f"The image was classified as '{pred}' ({prob:.0%} confidence) by the {mod['title']} model. "
                 "Explain what this means, why it happens, recommendations and next steps, how to take care, "
                 "and which specialist to consult.")
            with st.spinner("Writing explanation…"):
                try:
                    st.markdown(rag.generate(engine, q, used, f"{mod['title']}: {pred}", key=llm_key))
                except Exception as e:
                    st.warning(f"The AI engine is unavailable ({type(e).__name__}: {str(e)[:120]}). The knowledge base is shown below.")
        for label, c in sections:
            st.markdown(f"**{label}**")
            st.markdown(c.text)
        st.caption("Sources: " + " · ".join(f"[{n_}]({u})" for n_, u in sections[0][1].sources) if sections else "")
        st.info(rag.DISCLAIMER, icon="ℹ️")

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


with tab_an:
    st.subheader("📤 Upload an image")
    source = st.radio("Image source", ["Upload files", "Camera", "Sample image"], horizontal=True,
                      key=f"src_{key}", label_visibility="collapsed")
    images = []
    if source == "Upload files":
        files = st.file_uploader(
            f"Drag and drop one or more {mod['modality'].lower()} images (JPG, PNG, BMP, TIFF or DICOM)",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp", "dcm"],
            accept_multiple_files=True, key=f"up_{key}")
        for f in files or []:
            try:
                images.append((f.name, read_upload(f)))
            except Exception as e:  # unreadable or corrupt file
                st.error(f"Could not read **{f.name}**: {e}.")
    elif source == "Camera":
        shot = st.camera_input("Take a photo", key=f"cam_{key}")
        if shot:
            images.append(("camera photo", to_rgb(Image.open(shot))))
    else:
        samples = sorted((ROOT / "samples" / key).glob("*"))
        pick = st.selectbox("Held-out test image (never seen in training)", [p.name for p in samples], key=f"s_{key}")
        if pick:
            images.append((f"sample: {pick}", Image.open(ROOT / "samples" / key / pick).convert("RGB")))
    if not images:
        st.info(f"Upload a {mod['modality'].lower()} to get a prediction. The model expects the same kind of image it was trained on.")

    summary = []
    for name, img in images:
        probs = predict(members, img, tta)
        i = int(probs.argmax()); pred = classes[i]
        risk = float(sum(probs[classes.index(c)] for c in positive))
        flagged = risk >= thresh
        summary.append({"Image": name, "Prediction": pred, "Confidence": probs[i], "Cancer probability": risk,
                        "Flag": "⚠️ Suspicious" if flagged else "✅ Not flagged"})

        st.divider()
        st.markdown(f"#### {name}")
        a, b, c = st.columns([1, 1, 1.2])
        a.image(img, caption="Input", width="stretch")
        if show_cam:
            cam_model, cam_tf = members[0]
            cam = gradcam(cam_model, cam_tf(img).unsqueeze(0), i)
            b.image(overlay(np.array(img), cam), caption=f"Grad-CAM for “{pred}”", width="stretch")
        with c:
            if flagged:
                st.error(f"**Suspicious for cancer** — {risk:.1%} combined probability of {', '.join(positive)}", icon="⚠️")
            else:
                st.success(f"**Not flagged** — cancer probability {risk:.1%}", icon="✅")
            st.metric("Predicted class", pred, f"{probs[i]:.1%} confidence", delta_color="off")
            if min(img.size) < 64:
                st.warning("This image is very small, so the prediction is unreliable. Upload the original scan or photo.", icon="🔍")
            if probs[i] < 0.6:
                st.warning("Low confidence. The image may be ambiguous or not the expected modality.", icon="🤔")
            st.altair_chart(prob_chart(classes, probs, pred), width="stretch")
        show_explanation(pred, len(summary) - 1, probs[i])
        st.session_state[f"last_pred_{key}"] = pred

    if len(summary) > 1:
        st.divider(); st.subheader("Batch summary")
        df = pd.DataFrame(summary)
        st.dataframe(df, hide_index=True, width="stretch", column_config={
            "Confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
            "Cancer probability": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
        st.download_button("Download CSV", df.to_csv(index=False), f"{key}_predictions.csv", "text/csv")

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
        hits = kb.search(question, key, last)
        with st.chat_message("assistant"):
            answer = None
            if use_llm and hits:
                with st.spinner("Thinking… free AI tiers can take up to a minute."):
                    try:
                        answer = rag.generate(engine, question, hits, f"{mod['title']}: {last}" if last else None,
                                              history, llm_key)
                    except Exception as e:
                        st.warning(f"The AI engine is unavailable ({type(e).__name__}: {str(e)[:120]}). "
                                   "Answering from the knowledge base.")
            answer = answer or rag.extractive_answer(hits)
            st.markdown(answer)
            src = rag.sources_md(hits)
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
               f"model selected on {meta['n_val']}, scored once on {meta['n_test']} held-out test images.")
    m = st.columns(5)
    m[0].metric("Test accuracy", f"{meta['test_accuracy']:.1%}")
    m[1].metric("Macro F1", f"{meta['test_macro_f1']:.1%}")
    m[2].metric("Cancer AUC", f"{meta['test_cancer_auc']:.3f}")
    m[3].metric("Sensitivity", f"{meta['test_cancer_sensitivity']:.1%}", help="Share of cancer images flagged (at 0.5).")
    m[4].metric("Specificity", f"{meta['test_cancer_specificity']:.1%}", help="Share of non-cancer images not flagged (at 0.5).")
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

with tab_about:
    st.markdown(f"""
**Classes:** {', '.join(classes)}  ·  **Counted as cancer:** {', '.join(positive)}

**Data source:** {mod['source']}

**How it works**
1. The image is resized to 224×224 and normalised with ImageNet statistics.
2. An EfficientNet-B0 CNN (transfer learning from ImageNet) outputs a probability per class.
3. The probabilities of the cancer classes are summed into a *cancer probability* and compared with the alert threshold.
4. Grad-CAM back-propagates the predicted class score to the last convolutional layer to show where the network looked.

**Limitations**
- Public datasets are small and come from a few hospitals; accuracy on other scanners or populations will be lower.
- Each model only understands its own modality. A photo uploaded to the MRI module will still get an answer, so check the input.
- Grad-CAM shows the skin model sometimes relies on dermoscopy rulers and the lung model on areas outside the body, both dataset shortcuts.
- LC25000 histopathology images are augmented copies of fewer originals, and the oral 'normal' photos differ in style from the clinical ones, so those scores are inflated.
- CT slices from the same patient (lung, kidney) can appear in both training and test sets, so the lung scores are likely optimistic.
""")
