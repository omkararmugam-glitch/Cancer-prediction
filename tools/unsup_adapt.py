"""Label-free adaptation to a new hospital: needs a batch of that hospital's images, never their labels.

  AdaBN  re-estimates every BatchNorm layer's mean/variance on the new hospital's images (Li et al. 2017).
  EM     re-estimates how common each class is there and re-weights the probabilities (Saerens et al. 2002),
         which fixes a cut-off tuned for our training mix.
Scores the shipped model, +EM, +AdaBN and +AdaBN+EM on each outside set (accuracy, cancer-vs-not accuracy at the
shipped alert threshold, cancer AUC).

usage: [UNSUP_OUT=suffix] python tools/unsup_adapt.py breast|skin name=dir:class,dir:class ...   -> models/unsup_{key}{suffix}.json
"""
import copy, csv, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evalkit import MODELS, SPLITS, meta, members, positives  # noqa: E402
from calibrate import boost, scale  # noqa: E402

IMG = {".png", ".jpg", ".jpeg", ".bmp", ".tif"}


@torch.no_grad()
def probs(net, tf, paths, adabn=False):
    if adabn:
        net = copy.deepcopy(net)
        for mod in net.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.reset_running_stats(); mod.momentum = None
        net.train()
        for i in range(0, len(paths), 32):
            net(torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + 32]]))
        net.eval()
    out = [net(torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + 32]])).softmax(1) for i in range(0, len(paths), 32)]
    return torch.cat(out).numpy()


def em(p, prior, it=100):
    q = prior.copy()
    for _ in range(it):
        a = p * (q / prior); a /= a.sum(1, keepdims=True); q = 0.5 * q + 0.5 * a.mean(0)  # damped
    return a


def main(key, sets):
    m = meta(key); classes = m["classes"]; pos = positives(key, m); cal = m.get("calibration", {})
    bias = np.array(cal.get("class_bias") or [0.0] * len(classes)); T = cal.get("temperature", 1.0); thr = m.get("threshold", 0.5)
    ytr = np.array([int(r["label"]) for r in csv.DictReader(open(SPLITS / f"{key}_train.csv"))])
    prior = np.bincount(ytr, minlength=len(classes)) / len(ytr)
    mems = members(key, m); out = {}
    for spec in sets:
        name, parts = spec.split("=", 1); paths, y = [], []
        for part in parts.split(","):
            d, c = part.rsplit(":", 1)
            fs = sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in IMG); paths += fs; y += [classes.index(c)] * len(fs)
        y = np.array(y); yb = np.isin(y, pos); res = {"images": len(paths)}
        for ada in (False, True):
            P = np.mean([probs(net, tf, paths, ada) for net, tf in mems], 0); P = scale(boost(P, bias), T)
            for use_em in (False, True):
                Q = em(P, prior) if use_em else P; risk = Q[:, pos].sum(1)
                res[("adabn" if ada else "plain") + ("+em" if use_em else "")] = {
                    "accuracy": round(float((Q.argmax(1) == y).mean()), 4),
                    "cancer_vs_not_accuracy": round(float(((risk >= thr) == yb).mean()), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y, Q.argmax(1))), 4),
                    "cancer_auc": round(float(roc_auc_score(yb, risk)), 4)}
        out[name] = res; print(key, name, json.dumps(res), flush=True)
    import os
    (MODELS / f"unsup_{key}{os.environ.get('UNSUP_OUT', '')}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
