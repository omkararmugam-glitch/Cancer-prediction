"""Does a frozen ViT-B/16 (ImageNet-21k) feature probe transfer to new hospitals better than our fine-tuned CNN?

Fits logistic regression on the TRAIN split features (C chosen on VAL macro-F1), then a fusion weight w for
p = w*p_vit + (1-w)*p_cnn, also chosen on VAL. Never-seen hospitals are scored once, after every choice is made.

usage: python tools/fm_probe.py breast|skin  -> models/fm_probe_{key}.json
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evalkit import MODELS, meta, members, member_probs, positives  # noqa: E402
from calibrate import boost, scale  # noqa: E402

import os
_fm = os.environ.get("FM", "b16")
FM = Path(__file__).resolve().parents[2] / "work" / ("fm" if _fm == "b16" else f"fm_{_fm}")
key = sys.argv[1]; m = meta(key); pos = positives(key, m); n = len(m["classes"]); cal = m.get("calibration", {})
bias = np.array(cal.get("class_bias") or [0.0] * n); T = cal.get("temperature", 1.0)
L = {s: np.load(FM / f"{key}_{s}.npz") for s in ("train", "val", "test")}
sc = StandardScaler().fit(L["train"]["X"])
best = None
for C in (0.001, 0.003, 0.01, 0.03, 0.1):
    lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(L["train"]["X"]), L["train"]["y"])
    f = f1_score(L["val"]["y"], lr.predict(sc.transform(L["val"]["X"])), average="macro")
    if best is None or f > best[0]: best = (f, C, lr)
_, C, lr = best
z = np.load(MODELS / f"{key}_eval.npz")
cnn = {s: scale(boost(z[f"{s}_members"].mean(0), bias), T) for s in ("val", "test")}
vit = {s: lr.predict_proba(sc.transform(L[s]["X"])) for s in ("val", "test")}
yv = L["val"]["y"]; assert (z["val_y"] == yv).all()
ws = [(round(f1_score(yv, (w * vit["val"] + (1 - w) * cnn["val"]).argmax(1), average="macro"), 4), w) for w in np.arange(0, 1.01, 0.1)]
w = round(float(max(ws)[1]), 1)
out = {"vit_C": C, "val_macro_f1_by_weight": {f"{b:.1f}": a for a, b in ws}, "chosen_vit_weight": w}


def score(p, y):
    yb = np.isin(y, pos); risk = p[:, pos].sum(1)
    return {"class_accuracy": round(float((p.argmax(1) == y).mean()), 4), "cancer_auc": round(float(roc_auc_score(yb, risk)), 4),
            "cancer_vs_not_accuracy": round(float(((risk >= 0.5) == yb).mean()), 4)}


out["own_test"] = {"cnn": score(cnn["test"], L["test"]["y"]), "vit": score(vit["test"], L["test"]["y"]),
                   "fused": score(w * vit["test"] + (1 - w) * cnn["test"], L["test"]["y"])}
mems = members(key, m)
for f in sorted(FM.glob(f"{key}_ext_*.npz")):
    e = np.load(f); name = f.stem.split("_ext_")[1]
    pc = scale(boost(member_probs(mems, list(e["paths"]), root=Path("/")).mean(0), bias), T)
    pv = lr.predict_proba(sc.transform(e["X"]))
    out[name] = {"images": int(len(e["y"])), "cnn": score(pc, e["y"]), "vit": score(pv, e["y"]), "fused": score(w * pv + (1 - w) * pc, e["y"])}
print(json.dumps(out, indent=1))
(MODELS / f"fm_probe_{key}{'' if _fm == 'b16' else '_' + _fm}.json").write_text(json.dumps(out, indent=1))
