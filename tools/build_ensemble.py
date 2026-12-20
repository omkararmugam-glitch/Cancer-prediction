"""Pick the final model for a module using the VALIDATION split only, then score it once on the test split.

Candidates: the original EfficientNet-B0, the EfficientNet-B2 (train.py --tag _b2), and their average.
Also picks the cancer-alert threshold on validation: the highest threshold (max 0.5, min 0.2) that still
flags at least 95% of validation cancers.

usage: python tools/build_ensemble.py breast
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import build_model, make_eval_tf  # noqa: E402
from config import DATA, MODELS, SPLITS  # noqa: E402

B0 = {"arch": "efficientnet_b0", "img": 224}


@torch.no_grad()
def probs_for(key, spec, n_cls, split):
    m = build_model(n_cls, arch=spec["arch"]); m.load_state_dict(torch.load(MODELS / spec["file"], map_location="cpu")); m.eval()
    tf = make_eval_tf(spec["img"], spec.get("prep"))
    rows = list(csv.DictReader(open(SPLITS / f"{key}_{split}.csv")))
    P, Y = [], []
    for i in range(0, len(rows), 32):
        batch = rows[i:i + 32]
        x = torch.stack([tf(Image.open(DATA / r["path"]).convert("RGB")) for r in batch])
        P.append(m(x).softmax(1)); Y += [int(r["label"]) for r in batch]
    return torch.cat(P).numpy(), np.array(Y)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("module"); a = ap.parse_args()
    key = a.module
    base = json.loads((MODELS / f"{key}.json").read_text())
    if "previous" in base:  # already built once: start from the original B0 metrics
        base = base["previous"]
    classes, positive = base["classes"], base["positive"]
    pos = [classes.index(c) for c in positive]
    b0 = {"file": f"{key}.pt", **B0, "prep": base.get("prep")}
    b2_meta = json.loads((MODELS / f"{key}_b2.json").read_text())
    b2 = {"file": f"{key}_b2.pt", "arch": b2_meta["arch"], "img": b2_meta["img"], "prep": b2_meta.get("prep")}
    p0v, yv = probs_for(key, b0, len(classes), "val"); p0t, yt = probs_for(key, b0, len(classes), "test")
    z = np.load(MODELS / f"{key}_b2_probs.npz"); p2v, p2t = z["val"], z["test"]
    assert (z["val_y"] == yv).all() and (z["test_y"] == yt).all()
    cands = {"B0": ([b0], p0v, p0t), "B2": ([b2], p2v, p2t), "B0+B2": ([b2, b0], (p0v + p2v) / 2, (p0t + p2t) / 2)}
    scored = []
    for name, (mem, pv, pt) in cands.items():
        f1 = f1_score(yv, pv.argmax(1), average="macro"); ll = log_loss(yv, pv, labels=range(len(classes)))
        scored.append((round(f1, 4), -ll, name))
        print(f"{key:7s} {name:6s} val macro-F1 {f1:.3f}  val log-loss {ll:.3f}  (test acc {accuracy_score(yt, pt.argmax(1)):.3f}, not used)")
    name = max(scored)[2]
    mem, pv, pt = cands[name]
    risk_v, cancer_v = pv[:, pos].sum(1), np.isin(yv, pos)
    thr = 0.5
    for t in np.arange(0.5, 0.19, -0.05):
        thr = round(float(t), 2)
        if ((risk_v >= t) & cancer_v).sum() >= 0.95 * cancer_v.sum():
            break
    yh = pt.argmax(1); risk_t, cancer_t = pt[:, pos].sum(1), np.isin(yt, pos)
    hist = b2_meta["history"] if name != "B0" else base["history"]
    meta = {
        "arch": " + ".join(m["arch"] for m in mem), "members": mem, "selected": name, "threshold": thr,
        "classes": classes, "positive": positive,
        "n_train": base["n_train"], "n_val": base["n_val"], "n_test": base["n_test"],
        "test_accuracy": accuracy_score(yt, yh), "test_macro_f1": f1_score(yt, yh, average="macro"),
        "test_cancer_auc": roc_auc_score(cancer_t, risk_t),
        "test_cancer_sensitivity": float(((risk_t >= thr) & cancer_t).sum() / cancer_t.sum()),
        "test_cancer_specificity": float(((risk_t < thr) & ~cancer_t).sum() / (~cancer_t).sum()),
        "confusion_matrix": confusion_matrix(yt, yh).tolist(),
        "report": classification_report(yt, yh, target_names=classes, output_dict=True),
        "history": hist, "previous": base,
    }
    (MODELS / f"{key}.json").write_text(json.dumps(meta, indent=1))
    print(f"{key}: chose {name} on validation, alert threshold {thr}. TEST: acc {base['test_accuracy']:.3f} -> "
          f"{meta['test_accuracy']:.3f}, macro-F1 {base['test_macro_f1']:.3f} -> {meta['test_macro_f1']:.3f}, "
          f"cancer sensitivity {base['test_cancer_sensitivity']:.3f} -> {meta['test_cancer_sensitivity']:.3f}, "
          f"specificity {base['test_cancer_specificity']:.3f} -> {meta['test_cancer_specificity']:.3f}")


if __name__ == "__main__":
    main()
