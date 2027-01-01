"""Three checks that catch models which are right for the wrong reason.

1. Shortcut probe. A logistic regression sees only 20 global numbers per image (width, height, file size,
   format, colour means and spreads, brightness percentiles, share of black/white pixels, edge density,
   entropy), never the anatomy. If it scores well, the classes differ in how the images were made, and a
   CNN can exploit that. Audits of BUSI and brain MRI found exactly this in 2026.
2. Grad-CAM randomisation test (Adebayo et al. 2018). Re-initialise the last block and the classifier and
   compare the heatmaps. A trustworthy heatmap should change (low rank correlation); one that does not
   change is just an edge detector.
3. Lung focus score (lung CT only). Share of the Grad-CAM heat inside an automatic lung mask, next to the
   share of the image that is lung (what a random heatmap would score).

usage: python tools/audit_checks.py [module ...]   -> models/audits.json
"""
from __future__ import annotations

import copy
import json
import sys

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from evalkit import DATA, MODELS, MODULES, load_image, member_probs, members, split_rows
from gradcam import gradcam  # noqa: E402  (repo root is on sys.path via evalkit)

STAT_NAMES = ["width", "height", "aspect", "file_kb", "is_png", "r_mean", "g_mean", "b_mean", "r_std", "g_std",
              "b_std", "p1", "p25", "p50", "p75", "p99", "black", "white", "edges", "entropy"]


def stats(path):
    p = DATA / path
    raw = cv2.imread(str(p), cv2.IMREAD_COLOR)
    h, w = raw.shape[:2]
    small = cv2.resize(raw, (256, 256))
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(g.ravel(), minlength=256) / g.size
    b, gg, r = [small[:, :, i].astype(np.float32) for i in range(3)]
    return [w, h, w / h, p.stat().st_size / 1024, float(p.suffix.lower() == ".png"), r.mean(), gg.mean(), b.mean(),
            r.std(), gg.std(), b.std(), *np.percentile(g, [1, 25, 50, 75, 99]), (g < 10).mean(), (g > 245).mean(),
            (cv2.Canny(g, 50, 150) > 0).mean(), float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())]


def shortcut(key):
    tr, te = split_rows(key, "train"), split_rows(key, "test")
    Xtr = np.array([stats(p) for p, _ in tr]); Xte = np.array([stats(p) for p, _ in te])
    ytr, yte = np.array([y for _, y in tr]), np.array([y for _, y in te])
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    probe = balanced_accuracy_score(yte, clf.predict(sc.transform(Xte)))
    P = member_probs(members(key), [p for p, _ in te]).mean(0)
    model = balanced_accuracy_score(yte, P.argmax(1))
    top = np.argsort(-np.abs(clf.coef_).max(0))[:3]
    return {"probe_balanced_accuracy": round(float(probe), 4), "model_balanced_accuracy": round(float(model), 4),
            "chance": round(1 / len(np.unique(ytr)), 4), "top_features": [STAT_NAMES[i] for i in top]}


def randomised(net):
    r = copy.deepcopy(net)
    torch.manual_seed(0)
    last = [r.u.enc.blocks[-1], r.u.up, r.u.head, r.sp, r.fc] if hasattr(r, "outline") else [r.blocks[-1], r.conv_head, r.bn2, r.classifier]
    for mod in last:
        for p in mod.modules():
            if hasattr(p, "reset_parameters"):
                p.reset_parameters()
    return r.eval()


def lung_mask(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, body = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(body)
    if n < 2:
        return None
    big = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cnts, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(big); cv2.drawContours(filled, cnts, -1, 1, -1)
    lungs = (filled == 1) & (big == 0)
    lungs = cv2.morphologyEx(lungs.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return lungs.astype(bool) if lungs.mean() > 0.02 else None


def cams(key, n=20):
    net, tf = members(key)[0]
    net = net.to(memory_format=torch.contiguous_format)
    rnd = randomised(net)
    rows = split_rows(key, "test")
    idx = np.random.default_rng(0).choice(len(rows), min(n, len(rows)), replace=False)
    rhos, focus, area = [], [], []
    for i in idx:
        img = load_image(rows[i][0])
        x = tf(img).unsqueeze(0)
        c = int(net(x).argmax())
        a, b = gradcam(net, x, c), gradcam(rnd, x, c)
        if a.std() > 0 and b.std() > 0:
            rhos.append(spearmanr(a.ravel(), b.ravel()).correlation)
        if key == "lung":
            rgb = np.array(img); m = lung_mask(rgb)
            if m is not None:
                cam = cv2.resize(a, (rgb.shape[1], rgb.shape[0]))
                focus.append(float(cam[m].sum() / (cam.sum() + 1e-8))); area.append(float(m.mean()))
    out = {"randomisation_rank_correlation": round(float(np.mean(rhos)), 4) if rhos else None, "images": len(idx)}
    if focus:
        out.update({"lung_focus_score": round(float(np.mean(focus)), 4), "lung_area_share": round(float(np.mean(area)), 4),
                    "lung_masks_found": len(focus)})
    return out


def main(keys):
    path = MODELS / "audits.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for key in keys:
        res[key] = {"shortcut": shortcut(key), "gradcam": cams(key)}
        print(key, res[key], flush=True)
        path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODULES))
