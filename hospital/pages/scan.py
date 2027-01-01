"""New scan: choose the patient and the test, add images, read the AI's answer, save it for a doctor."""
import hashlib

import streamlit as st

from config import MODULES, ROOT
from hospital import engine
from hospital.departments import available, kind, label
from hospital.imaging import name_in_file, read_upload, same_name, to_rgb
from hospital.parts import card, esc, head, notices, patient_form, patient_information, pdf_button, pictures, similar_cases, table, verdict
from hospital.state import S, cfg, db, goto, keep, me, need
from hospital.store import patient_code, scan_code

UPLOAD, CAMERA, SAMPLE, SAMPLE_PATIENT = "Upload files", "Camera", "Sample image", "Sample patient"


def show():
    need("scan"); notices(); head("New scan", "The AI reads the images and suggests an answer. A doctor checks it before it counts.")
    ready = available()
    if not ready:
        st.error("No trained models found in `models/`. Run `python train.py <module>` first."); return
    patient = choose_patient()
    with card("test"):
        st.markdown("**2. Test**")
        if cfg("test") not in ready:
            S.setdefault("cfg", {})["test"] = ready[0]
        key = st.pills("Test", ready, default=cfg("test"), format_func=label, key="w_test", label_visibility="collapsed", required=True) or cfg("test"); S.cfg["test"] = key
        st.caption(MODULES[key]["about"])
    images, together, sample = choose_images(key, patient)
    if not images:
        return
    meta = engine.model_card(key); answers = ask_patient(key, meta["questions"]) if meta.get("questions") and not together else None
    opt = {"tta": cfg("tta", True), "check": cfg("check", True), "cam": cfg("cam", True), "limit": cfg(f"limit_{key}")}
    if together:
        bar = st.progress(0.0, text="Reading the images…")
        res = reading(key, images, opt, None, lambda n, t: bar.progress(n / t, text=f"Reading the images… {n} of {t}")); bar.empty()
        result(key, res, 0, f"One answer from {len(images)} images", patient, sample)
        return
    rows = [result(key, reading(key, [im], opt, answers), n, im[0], patient, sample) for n, im in enumerate(images)]
    if len(rows) > 1:
        st.subheader("All images", anchor=False); table(rows, f"{key}_results.csv", "csv_batch")


def choose_patient():
    people = {p["id"]: p for p in db().patients()}
    with card("patient"):
        st.markdown("**1. Patient**")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            ids = [0, *people]; now_ = S.get("patient") if S.get("patient") in people else 0
            pid = st.selectbox("Patient", ids, ids.index(now_), key=f"w_scan_patient_{now_}", label_visibility="collapsed",
                               format_func=lambda i: "No patient: quick check, not saved" if not i else f"{people[i]['name']} ({patient_code(i)})")
            if st.button("Register new patient", icon=":material/person_add:"):
                patient_form(then="scan")
        if pid != now_:
            S.patient = pid or None; st.rerun()
        p = people.get(pid)
        if p:
            st.caption(" · ".join(x for x in (esc(p["symptoms"]), p["history"] and f"History: {esc(p['history'])}", p["allergies"] and f"Allergies: {esc(p['allergies'])}") if x) or "No symptoms noted.")
            if not p["consent"]:
                st.warning("This patient has not agreed to AI reading. Ask first, then tick the box under Change details.", icon=":material/warning:")
    return p


def choose_images(key, patient):
    """([(name, image)], read them together?, are they samples?)"""
    folders = {p.name: p for p in sorted((ROOT / "samples" / "patients").glob(f"{key}_*")) if p.is_dir()}; pat = engine.report("patients.json").get(key); images = []
    with card("images"):
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
            st.markdown("**3. Images**", width="content")
            with st.popover("Reading options", icon=":material/tune:", type="tertiary"):
                options(key)
        source = st.segmented_control("Where are the images?", [UPLOAD, CAMERA, SAMPLE] + [SAMPLE_PATIENT] * bool(folders), default=UPLOAD, key=f"src_{key}",
                                      label_visibility="collapsed", required=True) or UPLOAD
        together = False
        if source == UPLOAD:
            files = st.file_uploader(f"Add one or more {kind(key)} images (JPG, PNG, BMP, TIFF or DICOM)", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp", "dcm"],
                                     accept_multiple_files=True, key=f"up_{key}"); other = set()
            for f in files or []:
                try:
                    images.append((f.name, read_upload(f)))
                    who = name_in_file(f.name, f.getvalue())
                    if patient and who and not same_name(who, patient["name"]):
                        other.add(who)
                except Exception as e:  # unreadable or corrupt file
                    st.error(f"Could not read **{esc(f.name)}**: {esc(e)}.")
            if other:
                st.error(f"**Check the patient.** The file belongs to {esc(', '.join(sorted(other)))}, but you chose {esc(patient['name'])}.", icon=":material/person_alert:")
            if pat and len(images) > 1:
                spot = key in ("skin", "oral")  # several photos may show different spots, so ask
                together = st.toggle("These photos all show the same spot" if spot else "These images all belong to one patient", value=bool(patient) and not spot, key=f"one_{key}",
                                     help="Gives one answer from all the images together instead of one answer per image.")
            elif key in ("lung", "kidney"):
                st.caption("A tumour shows on a few slices only. Upload 6 to 20 slices of the scan: one answer for the whole scan is clearly more reliable than one slice.")
        elif source == CAMERA:
            shot = st.camera_input("Take a photo", key=f"cam_{key}")
            if shot:
                from PIL import Image
                images.append(("camera photo", to_rgb(Image.open(shot))))
        else:
            from PIL import Image
            if source == SAMPLE_PATIENT:
                pick = st.selectbox("Test patient (never seen in training)", list(folders), format_func=lambda n: n.split("_", 1)[1].replace("_", " ").capitalize(), key=f"sp_{key}")
                files, together = sorted(folders[pick].iterdir()), True
            else:
                all_ = {p.name: p for p in sorted((ROOT / "samples" / key).glob("*"))}
                files = [all_[st.selectbox("Test image (never seen in training)", list(all_), key=f"s_{key}")]]
            images = [(f.name, Image.open(f).convert("RGB")) for f in files]
    return images, together and len(images) > 1, source in (SAMPLE, SAMPLE_PATIENT)


def options(key):
    normal = float(engine.model_card(key).get("threshold", 0.5))
    keep(st.toggle, "Check for wrong images", "check", True, help="Refuses images that don't fit the chosen test, for example a selfie instead of a brain MRI.")
    keep(st.toggle, "Show heatmap", "cam", True, help="Marks where the AI looked.")
    keep(st.toggle, "Read a mirrored copy too", "tta", True, help="Averages both answers. Slower, a little more accurate.")
    v = st.slider("Warn from this cancer probability", 0.05, 0.95, cfg(f"limit_{key}") or normal, 0.05, key=f"w_limit_{key}",
                  help=f"Lower finds more cancers but gives more false alarms. Tested value: {normal:.2f}.")
    S.cfg[f"limit_{key}"] = None if abs(v - normal) < 1e-6 else v  # None = the tested value (whole scans have their own)


def ask_patient(key, spec):
    """Skin: optional questions. Returns the answers, or None when they are left out."""
    with st.expander("Optional: questions about the spot (phone or close-up photos)", icon=":material/quiz:"):
        st.caption("Tested on phone photos only. Leave this off for dermoscope images, or if the patient doesn't know the answers.")
        if not st.toggle("Use these answers", key=f"ask_{key}"):
            return None
        cols = st.columns(3); out = {}
        for j, (q, text) in enumerate(spec["ask"].items()):
            out[q] = cols[j % 3].checkbox(f"It {text}", key=f"q_{key}_{q}")
        cols = st.columns(2)
        out["age"] = cols[0].number_input("Age (optional)", 0, 120, None, key=f"q_{key}_age")
        site = cols[1].selectbox("Where is it? (optional)", ["Not given"] + [g.capitalize() for g in spec["site"]], key=f"q_{key}_site")
        out["site"] = None if site == "Not given" else site.upper()
    return out


def reading(key, images, opt, answers, progress=None):
    """The engine's answer, remembered so that a click elsewhere on the page doesn't compute it again."""
    sig = hashlib.md5(repr((key, [(n, hashlib.md5(i.tobytes()).hexdigest()) for n, i in images], sorted(opt.items(), key=str), answers)).encode()).hexdigest()
    done = S.setdefault("readings", {})
    if sig not in done:
        while len(done) >= 12:
            done.pop(next(iter(done)))
        done[sig] = engine.read_together(key, images, progress=progress, **opt) if progress else engine.read_one(key, *images[0], answers=answers, **opt)
    return sig, *done[sig]


def result(key, res, n, name, patient, sample):
    """One answer on screen. Returns its row of the table under several images."""
    sig, r, extra = res
    with card(f"result_{n}"):
        st.markdown(f"**{'Result' if n == 0 else 'Result ' + str(n + 1)}: {esc(name)}**")
        if r.get("refused"):
            st.error(engine.refusal(key, r["refused"]), icon=":material/block:"); st.caption("If you are sure the image is right, switch the check off under Reading options.")
            return {"Image": name, "AI answer": "Refused: wrong image type", "Confidence": None, "Cancer probability": None, "Warning": ""}
        a, b = st.columns([1.7, 1], gap="medium")
        with a:
            pictures(extra["pictures"], extra["crop"])
            if r.get("proof"):
                st.caption(f"How good is this? {r['proof']}")
        with b:
            verdict(r)
            if r["note"]:
                st.caption(r["note"])
            for w in r["warnings"]:
                st.warning(w, icon=":material/info:")
            save(r, extra, sig, n, patient, sample)
        if r["rows"]:
            with st.expander(f"Every image on its own ({len(r['rows'])})", icon=":material/table_rows:"):
                table(r["rows"], f"{key}_one_patient.csv", f"csv_{n}")
    similar_cases(extra["similar"]); patient_information(r, f"scan_{sig[:8]}_{n}", expanded=False)
    return {"Image": name, "AI answer": f"Not sure (leaning {r['pred']})" if r["unsure"] else r["pred"], "Confidence": r["confidence"], "Cancer probability": r["risk"],
            "Warning": "Suspicious" if r["risk"] >= r["limit"] else "Not flagged"}


def save(r, extra, sig, n, patient, sample):
    sid = S.setdefault("saved", {}).get((sig, patient and patient["id"])); s = db().scan(sid) if sid else None
    with st.container(horizontal=True):
        if s:
            st.success(f"Saved as {scan_code(sid)}. It waits for a doctor.", icon=":material/task_alt:")
            if st.button("Open it", key=f"go_{n}", icon=":material/open_in_full:"):
                goto("review", case=sid)
        elif patient and sample and S.mode == "staff":
            st.info("Sample images can't be saved to a real patient.", icon=":material/info:")
        elif patient and not patient["consent"]:
            st.info("Saving needs the patient's agreement to AI reading.", icon=":material/info:")
        elif patient:
            if st.button(f"Save to {esc(patient['name'])}'s record", type="primary", key=f"save_{n}", icon=":material/save:"):
                S.saved[(sig, patient["id"])] = db().add_scan(patient["id"], r, extra["pictures"], me(), patient["symptoms"] or ""); st.rerun()
        else:
            st.caption("Quick check: nothing is saved. Choose a patient in step 1 to keep the result.")
        if not s:
            pdf_button(f"scan_{n}", r, extra["pictures"], near=extra["similar"], patient=patient, name=f"oncovision_{r['module']}_{n + 1}")
