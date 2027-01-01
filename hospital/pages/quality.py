"""How well each test works: scores, other hospitals, calibration and sanity checks. Same numbers as the README."""
import altair as alt
import pandas as pd
import streamlit as st

from hospital.departments import available, label
from hospital.engine import model_card, report
from hospital.parts import BLUE, GRAY, draw, head
from hospital.state import S, need


def show():
    need("quality"); head("Model quality", "How each test did on images it never saw in training, at home and at other hospitals.")
    ready = available(); key = st.pills("Test", ready, default=S.setdefault("cfg", {}).get("quality", ready[0]), format_func=label, key="w_quality", required=True) or ready[0]
    S.cfg["quality"] = key; meta = model_card(key); classes = meta["classes"]
    scores(key, meta, classes); extras(key, meta)


def pct(v):
    return "–" if v is None else f"{v:.1%}"


def scores(key, meta, classes):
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
        draw(confusion_chart(classes, meta["confusion_matrix"]))
    with r:
        st.markdown("**Training curve**")
        draw(history_chart(meta["history"]))
    rep = pd.DataFrame(meta["report"]).T.loc[classes, ["precision", "recall", "f1-score", "support"]]
    st.markdown("**Per-class report**")
    st.dataframe(rep.style.format({"precision": "{:.1%}", "recall": "{:.1%}", "f1-score": "{:.1%}", "support": "{:.0f}"}),
                 width="stretch")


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
        color=alt.Color("Row %:Q", scale=alt.Scale(range=["#f1f7fa", BLUE], domain=[0, 1]), legend=None))
    text = base.mark_text(fontSize=14).encode(
        text="Count:Q", color=alt.condition("datum['Row %'] > 0.5", alt.value("white"), alt.value("#191919")))
    return (heat + text).properties(height=70 * len(classes))


def history_chart(hist):
    df = pd.DataFrame(hist); df = df.melt("epoch", [c for c in ("val_acc", "val_f1") if c in df], "Metric", "Score")
    df["Metric"] = df["Metric"].map({"val_acc": "Validation accuracy", "val_f1": "Validation macro-F1"})
    return alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, grid=False)),
        y=alt.Y("Score:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="%")),
        color=alt.Color("Metric:N", scale=alt.Scale(range=[BLUE, "#e08a00"]), legend=alt.Legend(orient="bottom", title=None)),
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


def extras(key, meta):
    """Leakage report card, calibration, outside-hospital test and sanity checks for the active module."""
    leak, ext, aud = report("leakage.json").get(key), report("external.json").get(key), report("audits.json").get(key)
    if leak:
        st.divider(); st.subheader("Leakage report card")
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
        st.divider(); st.subheader("Scores per hospital / data source")
        st.caption("This module is trained on images from more than one source. Each row scores only that source's test images.")
        st.dataframe(pd.DataFrame([{"Source": k, "Test images": v["images"], "Accuracy": pct(v["accuracy"]),
                                    "Cancer AUC": "–" if v["cancer_auc"] is None else f"{v['cancer_auc']:.3f}",
                                    "Sensitivity": pct(v["sensitivity"]), "Specificity": pct(v["specificity"])}
                                   for k, v in meta["test_by_source"].items()]), hide_index=True, width="stretch")
    for fresh in (report("external_fresh.json").get(key), report("external_fresh2.json").get(key), report("external_fresh3.json").get(key),
                  report("external_fresh4.json").get(key), report("external_fresh5.json").get(key), report("external_fresh6.json").get(key)):
        if not fresh:
            continue
        st.divider(); st.subheader("Stress test: a hospital it has never seen")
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
        st.divider(); st.subheader("Several images of one patient")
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
        st.divider(); st.subheader("Photo plus the patient's answers")
        st.caption("PAD-UFES phone photos (Brazil), held-out patients. Spots that were never biopsied were judged benign by a doctor's eye only, "
                   "so the biopsy-confirmed row is the stricter test.")
        st.dataframe(pd.DataFrame([{"Photos": {"all": "All", "biopsy_confirmed": "Biopsy-confirmed only"}[g], "Number": qs["test"][g]["patients_photos"],
                                    "Read": {"photo": "Photo alone", "photo_and_answers": "Photo + answers"}[w], "Accuracy": pct(qs["test"][g][w]["accuracy"]),
                                    "Cancer AUC": f"{qs['test'][g][w]['auc']:.3f}", "Cancer found": pct(qs["test"][g][w]["cancer_found"]),
                                    "Benign cleared": pct(qs["test"][g][w]["cancer_free_cleared"])}
                                   for g in ("all", "biopsy_confirmed") for w in ("photo", "photo_and_answers")]), hide_index=True, width="stretch")
    cal = meta.get("calibration")
    if cal:
        st.divider(); st.subheader("Calibration and “not sure” answers")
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
                draw(line_chart(rel, "confidence", "accuracy", "Model", "Stated confidence", "Actual accuracy", diagonal=True))
        rc = pd.DataFrame([d for d in cal["risk_coverage"] if d["accuracy"] is not None]).drop_duplicates("coverage")
        rc["Model"] = "Test images"
        with r:
            st.markdown("**Answer fewer, answer better**")
            if len(rc):
                draw(line_chart(rc, "coverage", "accuracy", "Model", "Share of images answered", "Accuracy on answered images"))
        st.caption("Temperature, cut-off and alert threshold were chosen on validation or held-out images, never on this test set.")
    if ext:
        st.divider(); st.subheader("Outside-hospital test")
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
        st.divider(); st.subheader("Sanity checks")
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
