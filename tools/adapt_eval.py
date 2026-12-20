"""New-hospital study for breast and skin: what helps on a hospital the model never trained on?

For one outside set (tools/fresh_external.py SETS2 or EXTRA below) it compares, on the SAME images:
  1. zero-shot      the shipped model as is (class accuracy, and cancer-vs-not accuracy at the shipped alert threshold)
  2. + TTA          averaged over 8 flips/rotations (skin) or the mirror image (breast); needs no labels
  3. local threshold  a hospital labels a small sample (20%, stratified); the cancer-alert threshold is re-chosen on it
                      (best balanced accuracy); scored on the other 80%
  4. local probe    same 20% sample; logistic regression on the frozen network features (+ risk); scored on the other 80%
Steps 3 and 4 are repeated over 10 random 20/80 draws and averaged. Nothing here changes the shipped model.

usage: python tools/adapt_eval.py ROOT breast|skin [set name] -> models/adapt_{key}.json
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evalkit import MODELS, DATA, meta, members, positives, split_rows  # noqa: E402
from fresh_external import SETS2, files  # noqa: E402
from near_dups import similarity, vector  # noqa: E402
from calibrate import boost, scale  # noqa: E402

EXTRA = {"skin_sd198": ("skin", {"name": "SD-198 clinical photo subset (DermQuest atlas)", "url": "https://github.com/julieannsalido/Dataset_subSD198",
         "classes": {"Malignant": ["sd/Mel", "sd/Basal_Cell_Carcinoma"], "Benign": ["sd/Nevus", "sd/SebKer", "sd/Dermatofibroma", "sd/Angioma"]}})}


def views(im, key, tta):
    if not tta:
        return [im]
    if key == "skin":
        out = []
        for r in (0, 90, 180, 270):
            x = im.rotate(r, expand=True); out += [x, x.transpose(Image.FLIP_LEFT_RIGHT)]
        return out
    return [im, im.transpose(Image.FLIP_LEFT_RIGHT)]


@torch.no_grad()
def run(mems, paths, key, tta):
    P, F = [], []
    for p in paths:
        im = Image.open(p).convert("RGB"); vs = views(im, key, tta)
        pp, ff = [], []
        for net, tf in mems:
            x = torch.stack([tf(v) for v in vs])
            f = net.forward_head(net.forward_features(x), pre_logits=True)
            pp.append(net.get_classifier()(f).softmax(1).mean(0)); ff.append(f.mean(0))
        P.append(torch.stack(pp).mean(0).numpy()); F.append(torch.cat(ff).numpy())
    return np.array(P), np.array(F)


def main(root, key, set_name=None):
    spec = EXTRA[set_name][1] if set_name else SETS2[key]
    m = meta(key); classes = m["classes"]; pos = positives(key, m); cal = m.get("calibration", {})
    paths, y = [], []
    for c, ds in spec["classes"].items():
        for d in ds:
            fs = files(Path(root), d); paths += fs; y += [classes.index(c)] * len(fs)
    y = np.array(y)
    ours = [p for s in ("train", "val", "test") for p, _ in split_rows(key, s)]
    dup = similarity(np.stack([vector(p) for p in paths]), np.stack([vector(DATA / p) for p in ours]), False).max(1) >= 0.95
    paths = [p for p, d in zip(paths, dup) if not d]; y = y[~dup]; yb = np.isin(y, pos)
    mems = members(key, m); out = {"dataset": spec["name"], "url": spec["url"], "images": len(paths), "removed_as_near_copies": int(dup.sum())}
    bias = np.array(cal.get("class_bias") or [0.0] * len(classes)); T = cal.get("temperature", 1.0); thr = m.get("threshold", 0.5)
    for tta in (False, True):
        P, F = run(mems, paths, key, tta); P = scale(boost(P, bias), T); risk = P[:, pos].sum(1)
        out["tta" if tta else "zero_shot"] = {
            "class_accuracy": round(float((P.argmax(1) == y).mean()), 4),
            "cancer_vs_not_accuracy": round(float(((risk >= thr) == yb).mean()), 4),
            "balanced_accuracy": round(float((((risk >= thr) & yb).sum() / yb.sum() + ((risk < thr) & ~yb).sum() / (~yb).sum()) / 2), 4),
            "cancer_auc": round(float(roc_auc_score(yb, risk)), 4)}
        print(key, "TTA" if tta else "zero-shot", out["tta" if tta else "zero_shot"], flush=True)
    feats, risks = F, risk  # always use the TTA version for the local steps (fixed rule, decided before seeing results)
    res = {"threshold": [], "probe": []}
    for seed in range(10):
        tr, te = next(StratifiedShuffleSplit(1, test_size=0.8, random_state=seed).split(feats, yb))
        ts = np.unique(risks[tr]); best = max(ts, key=lambda t: (((risks[tr] >= t) & yb[tr]).sum() / yb[tr].sum() + ((risks[tr] < t) & ~yb[tr]).sum() / (~yb[tr]).sum()))
        res["threshold"].append(((risks[te] >= best) == yb[te]).mean())
        X = np.c_[feats, np.log(risks + 1e-6)]; sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), yb[tr])
        res["probe"].append((lr.predict(sc.transform(X[te])) == yb[te]).mean())
    out["local_20pct_threshold"] = {"cancer_vs_not_accuracy_mean": round(float(np.mean(res["threshold"])), 4), "sd": round(float(np.std(res["threshold"])), 4)}
    out["local_20pct_probe"] = {"cancer_vs_not_accuracy_mean": round(float(np.mean(res["probe"])), 4), "sd": round(float(np.std(res["probe"])), 4)}
    print(key, "local threshold", out["local_20pct_threshold"], "local probe", out["local_20pct_probe"], flush=True)
    name = f"adapt_{set_name or key}.json"
    (MODELS / name).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
